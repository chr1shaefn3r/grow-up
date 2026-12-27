"""Say where one photo went, and what would bring it back.

A photo can be good and still be on neither review page. The contact sheet holds
only the best few of each bucket, so one that passed every filter and ranked
sixth is nowhere. The rejects page holds only the first `MAX_REJECT_SAMPLES` of
each reason. And one that stopped before `analyze` -- no face box, a failed
download -- was never in the running for either. Each stage's summary counts
those photos; none of them names one.

Everything is read from the manifest, so this works offline, like `status`. It
decides nothing itself: the rules come from `metrics`, the ranking from
`select.placings`, and the page limits from `review`. An explanation with its
own idea of any of those would send you looking in the wrong place.
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from . import select
from .immich import UUID
from .metrics import RULES, FaceMetrics, hard_reject, violates
from .review import MAX_REJECT_SAMPLES, PER_SCREEN, Choices

# A day can hold dozens of photos. Past this many, a narrower question is more
# use than a longer answer.
MAX_SHOWN = 20

APPLY = "`grow-up select && grow-up align`"
RENDER = "`grow-up select && grow-up align && grow-up encode`"


@dataclass(frozen=True)
class Settings:
    """What the last `select` should have used, for judging what it did."""

    limits: dict
    choices: Choices
    cadence: str
    per_bucket: int
    alternates: int


def _fold(text: str | None) -> str:
    # Normalised as well as folded: macOS hands over "ü" as two characters
    # where Immich usually stored one, and the two never compare equal.
    return unicodedata.normalize("NFC", text or "").casefold()


def matching(conn: sqlite3.Connection, query: str) -> list[sqlite3.Row]:
    """The photos `query` names: an Immich address or id, a file name, or a date."""
    rows = conn.execute(
        "SELECT id, local_datetime, original_file_name, source FROM assets"
        " ORDER BY local_datetime, id").fetchall()

    # The last id in the path: a person's or an album's comes before the photo's
    # in Immich's addresses, and what follows the "?" only says how you got there.
    ids = UUID.findall(query.split("?")[0])
    if ids:
        return [r for r in rows if r["id"].lower() == ids[-1].lower()]

    wanted = _fold(query.strip())
    if not wanted:
        return []
    # An exact name beats a partial one, or IMG_12 would also bring IMG_1234.
    exact = [r for r in rows if wanted in (_fold(r["original_file_name"]),
                                           _fold(Path(r["original_file_name"] or "").stem))]
    if exact:
        return exact
    dated = re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", wanted)
    return [r for r in rows
            if wanted in _fold(r["original_file_name"])
            or (dated and (r["local_datetime"] or "").startswith(wanted))]


def report(conn: sqlite3.Connection, query: str, settings: Settings,
           name_accounts: bool = False) -> list[str]:
    found = matching(conn, query)
    if not found:
        return _never_indexed(query)
    lines = []
    for asset in found[:MAX_SHOWN]:
        account = f"  [{asset['source']}]" if name_accounts and asset["source"] else ""
        lines.append(f"{_name(asset)}  {_date(asset)}  {asset['id']}{account}")
        lines += [f"  {line}" for line in explain(conn, asset, settings)]
        path = conn.execute("SELECT path FROM downloads WHERE asset_id = ?",
                            (asset["id"],)).fetchone()
        if path:
            lines.append(f"  file: {path['path']}")
        lines.append("")
    if len(found) <= MAX_SHOWN:
        return lines[:-1]
    return lines + [f"{len(found) - MAX_SHOWN} more match; a file name or the photo's "
                    "address in Immich narrows it down."]


def describe(conn: sqlite3.Connection, asset_id: str) -> str:
    """One photo in a few words, for a message that mentions it."""
    asset = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
    return f"{_name(asset)} ({_date(asset)})" if asset else asset_id


def _name(asset: sqlite3.Row) -> str:
    return asset["original_file_name"] or "(no file name)"


def _date(asset: sqlite3.Row) -> str:
    return (asset["local_datetime"] or "")[:10] or "undated"


def _never_indexed(query: str) -> list[str]:
    return [
        f"No indexed photo matches {query!r}.",
        "  A file name has to be the one Immich shows for the photo. Its address in",
        "  Immich always works: open the photo there and paste the URL.",
        "",
        "  If that finds nothing either, Immich has never listed the photo for this",
        "  person. Check there that the face is tagged, with this person and not a",
        "  second one of the same name, and that it is not a video or in the trash.",
        "  Then run `grow-up run --full`.",
    ]


def explain(conn: sqlite3.Connection, asset: sqlite3.Row, settings: Settings) -> list[str]:
    """How far this photo got, why no further, and where it can be seen."""
    row = conn.execute("SELECT * FROM metrics WHERE asset_id = ?",
                       (asset["id"],)).fetchone()
    # Metrics decide, not the face row: `select` and both pages read the metrics
    # without consulting `faces`.
    if row is None:
        return _not_analyzed(conn, asset["id"])
    if row["filtered_at"] is None:
        return ["Analyzed, but not filtered yet. Run `grow-up select`."]

    measured = select.measured(row)
    decided = row["reject_reason"]
    now = hard_reject(measured, settings.limits) or (
        select.MANUAL if asset["id"] in settings.choices.rejected else None)
    if now != decided:
        return [f"The last `grow-up select` made it {decided or 'accepted'}, but config.toml or "
                f"rejects.json has changed since: it is now {now or 'accepted'}.",
                f"Run {APPLY}, then ask again."]
    if asset["id"] in settings.choices.pinned:
        return _pinned(conn, asset, measured, decided, settings)
    if decided:
        return _rejected(conn, asset, measured, decided, settings)
    return _accepted(conn, asset, row["score"], settings)


def _not_analyzed(conn: sqlite3.Connection, asset_id: str) -> list[str]:
    face = conn.execute("SELECT status, stale FROM faces WHERE asset_id = ?",
                        (asset_id,)).fetchone()
    if face is None:
        return ["Indexed, but its face has not been looked up yet. Run `grow-up run`."]
    if face["status"] == "error":
        return ["Never analyzed: Immich did not answer when asked where the face is.",
                "`grow-up run` asks again."]
    if face["stale"]:
        return ["Never analyzed: Immich has tagged this person in it since the last "
                "look. `grow-up run` looks again."]
    if face["status"] != "ok":
        return ["Never analyzed: Immich has no face in it that belongs to this person.",
                "Tag the face in Immich, then run `grow-up run --full`."]
    if not conn.execute("SELECT 1 FROM downloads WHERE asset_id = ?",
                        (asset_id,)).fetchone():
        return ["Never analyzed: it has not been downloaded. `grow-up run` tries again, "
                "and says why if it fails."]
    return ["Downloaded, but not analyzed yet. Run `grow-up analyze`."]


def _pinned(conn: sqlite3.Connection, asset: sqlite3.Row, m: FaceMetrics,
            reason: str | None, settings: Settings) -> list[str]:
    """A pin outranks every filter and score, so what is left to say is whether
    it could be kept, and what stood in the way if not."""
    if not m.detected:
        return ["Pinned, but no face was found in it, so there are no eyes to align it by "
                "and it cannot be in the video.", "A higher `analyze.effort` might find it."]
    if select.parse_when(asset["local_datetime"]) is None:
        return ["Pinned, but it has no date, so it has no place in the timeline.",
                "Set its date in Immich, then run `grow-up run --full`."]
    if asset["id"] in select.pins_unapplied(conn, settings.choices.pinned):
        return ["Pinned since the last `grow-up select`, so it is not in the video yet.",
                f"Run {RENDER}."]

    chosen = _selected(conn, asset["id"])
    lines = ["Pinned, so it comes before every photo in its bucket that is not."]
    if reason:
        lines.append(f"The filters would reject it: {reason}. The pin overrides them.")
    if chosen["alternate"]:
        # Nothing but a later pin gets ahead of a pin `select` has seen.
        first = conn.execute("SELECT asset_id FROM selection WHERE bucket = ? AND rank = 0",
                             (chosen["bucket"],)).fetchone()
        lines.append(f"{describe(conn, first['asset_id'])} was pinned after it, and leads.")
    return lines + _chosen(conn, chosen)


def _rejected(conn: sqlite3.Connection, asset: sqlite3.Row, m: FaceMetrics, reason: str,
              settings: Settings) -> list[str]:
    if reason == select.MANUAL:
        return ["Rejected by hand, in rejects.json. The contact sheet shows it at the "
                "bottom, under \"Rejected by hand\";",
                "click it there to keep it again."] + _undrawable(conn, asset)

    lines = [f"Rejected by the filters: {reason}."]
    if not m.detected:
        lines.append("No face was found where Immich has one, so no threshold brings it "
                     "back. A higher `analyze.effort` might.")
    # Every check it fails and not only the one it is filed under: relaxing that
    # one alone would only move it to the next.
    for rule in RULES:
        if not m.detected or not violates(rule, m, settings.limits):
            continue
        if rule.op == "flag":
            # Its label names the switch, not the fault, so with a value beside
            # it the line would read as the opposite of what happened.
            lines.append(f"  {rule.reason}, and {rule.limit} = false")
            continue
        values = " / ".join(_number(getattr(m, field)) for field in rule.fields)
        lines.append(f"  {rule.label}: {values}, against {rule.limit} = "
                     f"{_number(settings.limits[rule.limit])}")

    use = [f"To use it anyway, pin it: `grow-up pin {asset['id']}`, then {RENDER}."
           ] if m.detected else []
    # In the order `review` lists them, or the count below would be a guess.
    filed = [r["asset_id"] for r in conn.execute(
        "SELECT m.asset_id FROM metrics m JOIN assets a ON a.id = m.asset_id"
        " WHERE m.reject_reason = ? ORDER BY a.local_datetime ASC, a.id ASC", (reason,))
        if r["asset_id"] not in {*settings.choices.rejected, *settings.choices.pinned}]
    # Absent when it is in rejects.json too: that page leaves those out.
    if asset["id"] not in filed:
        return lines + ["You also rejected it by hand, so the contact sheet shows it, "
                        "under \"Rejected by hand\"."] + _undrawable(conn, asset)
    place = filed.index(asset["id"]) + 1
    if place > MAX_REJECT_SAMPLES:
        return lines + [
            f"rejects.html does not show it. That page stops at the first "
            f"{MAX_REJECT_SAMPLES} of the {len(filed)} photos under {reason}, oldest "
            f"first, and this is number {place}.", *use]
    return lines + [f"rejects.html shows it under {reason}. If it is not there, the page is "
                    "out of date: run `grow-up review`.", *_undrawable(conn, asset), *use]


def _undrawable(conn: sqlite3.Connection, asset: sqlite3.Row) -> list[str]:
    """A rejected photo is shown as downloaded, and few browsers can draw HEIC."""
    row = conn.execute("SELECT path, source FROM downloads WHERE asset_id = ?",
                       (asset["id"],)).fetchone()
    # A preview is a JPEG or WebP whatever the original's name ends in.
    if (row is None or row["source"] != "original"
            or Path(row["path"]).suffix.lower() not in (".heic", ".heif")):
        return []
    return [f"It is a HEIC file, which most browsers cannot draw: look for an empty tile "
            f"dated {_date(asset)}."]


def _number(value: float | None) -> str:
    return "none" if value is None else f"{value:.5g}"


def _selected(conn: sqlite3.Connection, asset_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT s.bucket, s.rank, s.alternate, f.path FROM selection s"
        "  LEFT JOIN frames f ON f.asset_id = s.asset_id WHERE s.asset_id = ?",
        (asset_id,)).fetchone()


def _accepted(conn: sqlite3.Connection, asset: sqlite3.Row, score: float,
              settings: Settings) -> list[str]:
    chosen = _selected(conn, asset["id"])
    if chosen:
        return _chosen(conn, chosen)

    if select.parse_when(asset["local_datetime"]) is None:
        return ["Passed every filter, but has no date, so it has no place in the timeline "
                "and is on neither page.",
                "Set its date in Immich, then run `grow-up run --full`."]

    placed = select.placings(conn, settings.cadence, settings.choices.pinned)
    mine = next(p for p in placed if p.asset_id == asset["id"])
    depth = settings.per_bucket + max(0, settings.alternates)
    known = conn.execute("SELECT 1 FROM selection WHERE bucket = ?",
                         (mine.bucket,)).fetchone()
    if mine.rank < depth or not known:
        # Ranking it by a cadence the pages were not made with would describe a
        # bucket nobody has seen.
        return [f"Passed every filter. The last `grow-up select` was not made with "
                f"cadence = {settings.cadence}, {settings.per_bucket} per bucket and "
                f"{settings.alternates} alternates, so where it stands is unknown.",
                f"Run {APPLY}, then ask again. If you pass `--cadence` there, pass it here."]

    bucket = [p for p in placed if p.bucket == mine.bucket]
    first = describe(conn, bucket[0].asset_id)
    return [
        f"Passed every filter, but is on neither page: it ranks {mine.rank + 1} of "
        f"{len(bucket)} in {mine.bucket}, and the contact sheet gets the best {depth}.",
        f"Its score is {score:.3f}. First there is {first}, "
        + ("which is pinned." if bucket[0].asset_id in settings.choices.pinned
           else f"with {bucket[0].score:.3f}."),
        f"To put it in the video, pin it: `grow-up pin {asset['id']}`, then {RENDER}.",
        f"To only see it beside the others, set `alternates = "
        f"{mine.rank + 1 - settings.per_bucket}` under [select] in config.toml and run "
        f"{APPLY}. Every bucket gets that many prepared, so `align` takes longer.",
    ]


def _chosen(conn: sqlite3.Connection, chosen: sqlite3.Row) -> list[str]:
    rank, bucket = chosen["rank"], chosen["bucket"]
    if chosen["path"] is None:
        return [f"Chosen for {bucket}, but not aligned yet, so the contact sheet does not "
                "have it. Run `grow-up align`."]
    if rank == 0:
        return [f"In the video, first in {bucket}. It has its own card on the "
                "contact sheet."]
    # The card carries its first photo's date and nothing else to know it by.
    first = conn.execute(
        "SELECT a.* FROM selection s JOIN assets a ON a.id = s.asset_id"
        " WHERE s.bucket = ? ORDER BY s.rank LIMIT 1", (bucket,)).fetchone()
    where = ("among the thumbnails" if rank <= PER_SCREEN
             else "behind the \"more\" button, in compare")
    return [f"{'Not in the video: a runner-up' if chosen['alternate'] else 'In the video'}, "
            f"number {rank + 1} in {bucket}.",
            f"The contact sheet has it on the card dated {_date(first)}, {where}."]
