"""Stage orchestration.

Every stage is independently re-runnable and skips work the manifest already
records, so interrupting any of them costs only the item in flight.
"""

from __future__ import annotations

import asyncio
import math
import shutil
import sqlite3
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import align, analyze, annotate, config, db, images, morph, review, select, timing
from .encode import encode, face_morph_steps, fingerprint, moving_seconds
from .immich import AspectMismatch, Face, ImmichClient, pick_face, scale_bbox
from .progress import Progress

Log = Callable[[str], None]

# Past this many identical-looking failures, further lines add nothing; the
# summary at the end of the stage carries the detail.
MAX_LOGGED_ERRORS = 5


class StageFailed(RuntimeError):
    """A stage failed so comprehensively that continuing would waste the run."""


def _log_error(log: Log, errors: list[str], what: str, exc: BaseException) -> None:
    """Log the real error, not just its class name.

    A stage that prints `HTTPStatusError` 832 times says nothing about whether
    the problem is a permission, content negotiation or a wrong path. The status
    code is the entire diagnosis, so it has to survive to the terminal.
    """
    if len(errors) <= MAX_LOGGED_ERRORS:
        log(f"  ! {what}: {exc}")
        if len(errors) == MAX_LOGGED_ERRORS:
            log(f"  ! (further errors suppressed; {MAX_LOGGED_ERRORS} shown)")


def _abort_if_hopeless(stage: str, succeeded: int, errors: list[str], attempted: int) -> None:
    """Stop the run when a stage achieved nothing.

    Returning 0 and letting `run` continue means `analyze` finds no images,
    `select` picks no frames, and the failure surfaces several minutes later as
    an empty video rather than at its cause.
    """
    if not errors:
        return
    if succeeded == 0:
        raise StageFailed(
            f"every {stage} failed ({len(errors)}/{attempted}). First error:\n"
            f"    {errors[0]}"
        )
    if len(errors) > attempted * 0.1:
        # Not fatal, but a tenth of the corpus silently missing would skew the
        # timelapse without ever looking wrong.
        raise StageFailed(
            f"{len(errors)} of {attempted} {stage} attempts failed. First error:\n"
            f"    {errors[0]}\n"
            "  Re-run to retry; nothing already fetched is lost."
        )


@dataclass(frozen=True)
class Watermark:
    """The `updatedAfter` bound for the index stage, and where it came from."""

    value: str | None
    source: str

    @property
    def is_full(self) -> bool:
        return self.value is None


def resolve_watermark(conn: sqlite3.Connection, person_id: str, since: str | None,
                      full: bool) -> Watermark:
    """Decide the index window before any network call.

    A bare `run` picks up the stored watermark; the flags are escape hatches.
    """
    if full:
        return Watermark(None, "full: --full")
    if since:
        return Watermark(since, "flag: --since")
    state = db.get_sync_state(conn, person_id)
    if state is None:
        return Watermark(None, "full: first run")
    return Watermark(state.watermark, "stored")


def detect_drift(stored_count: int | None, current_count: int | None,
                 newly_indexed: int) -> bool:
    """True when the incremental window provably missed a change.

    Tagging a person in an *old* photo need not bump that asset's `updatedAt` --
    Immich writes the association to the face and person tables -- so an
    `updatedAfter` query can silently skip it. The person's asset count is
    authoritative, and comparing *deltas* rather than absolute totals makes the
    check immune to the constant offset from videos and trashed assets, which
    the count includes but this image-only pipeline does not.

    A count that grew by less than what was indexed is a change too: a photo
    untagged or deleted. Only a full listing can say which, and acting on what
    it leaves out is what takes that photo out of the video -- without this, an
    untagging waited for somebody to think of `--full`.

    A video newly tagged or untagged can trigger a false positive here. That
    costs one unnecessary full re-index, seconds and no downloads, which is the
    right way round to be wrong.
    """
    if stored_count is None or current_count is None:
        return False
    return (current_count - stored_count) != newly_indexed


async def stage_index(client: ImmichClient, conn: sqlite3.Connection, person_id: str,
                      watermark: Watermark, page_size: int, log: Log,
                      source: str = config.LEGACY_SOURCE_NAME) -> tuple[int, int]:
    """Index assets, returning (seen, newly_added).

    An asset already in the manifest can still be news. Tagging the subject in
    a photo some earlier index pulled in -- before their face was looked up, or
    while the account was pointed at somebody else -- moves neither the id nor
    `updatedAt`, so the search returning it is the only sign. Its stored face
    verdict is requeued for `faces` to look up again. A full index also reads
    the listing the other way: a photo it leaves out is no longer the subject's,
    and its face box and measurements are withdrawn.
    """
    known = {row[0] for row in conn.execute("SELECT id FROM assets")}
    seen = new = requeued = 0
    # Only a full index enumerates the person completely, and only a complete
    # enumeration says anything about what it leaves out.
    listed: set[str] | None = set() if watermark.is_full else None

    async for item in client.search_assets(person_id, watermark.value, page_size):
        seen += 1
        if item["id"] not in known:
            new += 1
        if listed is not None:
            listed.add(item["id"])
        exif = item.get("exifInfo") or {}
        db.upsert_asset(conn, {
            "id": item["id"],
            "local_datetime": item.get("localDateTime") or item.get("fileCreatedAt"),
            "file_created_at": item.get("fileCreatedAt"),
            "updated_at": item.get("updatedAt"),
            "width": exif.get("exifImageWidth"),
            "height": exif.get("exifImageHeight"),
            "checksum": item.get("checksum"),
            "original_file_name": item.get("originalFileName"),
            "source": source,
        })
        requeued += db.mark_face_stale(conn, item["id"], person_id)
        if seen % 500 == 0:
            log(f"  index: {seen} assets so far…")

    log(f"  index: {seen} assets ({new} new)")
    if requeued:
        log(f"  index: {requeued} already-indexed photo(s) the person is now tagged in "
            "had no face box for them; queued to be looked up again")
    if listed is not None:
        withdrawn = db.withdraw_absent_faces(conn, person_id, source, listed)
        if withdrawn:
            log(f"  index: {len(withdrawn)} photo(s) are no longer tagged with this "
                "person in Immich; taken out of the video, with their measurements")
    return seen, new


def _source_clause(source: str | None) -> tuple[str, tuple]:
    """Restrict a pending query to one account's assets.

    A face lookup or a download must go to the account that owns the asset --
    another account's key answers 400 or 404 for an id it cannot see. `None`
    means every source, which is what a single-account run wants and what the
    stage-level tests use.
    """
    if source is None:
        return "", ()
    return " AND a.source = ?", (source,)


def _limit_clause(limit: int | None) -> str:
    """Deterministic sample of the pending work.

    Ordering by id is both stable and effectively random with respect to date,
    resolution and file size, because Immich asset ids are random UUIDs. That
    makes a trial reproducible while still being representative of the average
    photo -- which ordering by date would not be, since cameras and file sizes
    change over the years being sampled.
    """
    return f" ORDER BY a.id LIMIT {int(limit)}" if limit else " ORDER BY a.id"


def eventual_workload(conn: sqlite3.Connection) -> dict[str, int]:
    """How many items each stage will process before the library is finished.

    Distinct from `pending_counts`, which answers "what is actionable right
    now". A projection needs the eventual total: at the start of a trial nothing
    has been downloaded yet, so the actionable count for `analyze` is zero, and
    multiplying a measured per-image cost by zero reported a full run as 0ms.

    Downstream stages are therefore sized off the *population* they will see
    rather than the rows that happen to exist. Assets whose face box has not
    been looked up yet are assumed to resolve at the same rate as those already
    checked -- the only available estimate, and exact once `faces` has run.
    """
    def scalar(sql: str) -> int:
        return int(conn.execute(sql).fetchone()[0])

    total = scalar("SELECT count(*) FROM assets")
    checked = scalar("SELECT count(*) FROM faces WHERE stale = 0 AND status != 'error'")
    usable = scalar("SELECT count(*) FROM faces WHERE status = 'ok' AND stale = 0")
    downloaded = scalar("SELECT count(*) FROM downloads")
    analyzed = scalar("SELECT count(*) FROM metrics")

    usable_rate = usable / checked if checked else 1.0
    expected = round(usable + (total - checked) * usable_rate)

    return {
        "faces": max(0, total - checked),
        "fetch": max(0, expected - downloaded),
        "analyze": max(0, expected - analyzed),
    }


# An asset `faces` still owes an answer about: never asked, contradicted since by
# the person search, or asked when Immich did not answer. The last is not a
# verdict. Stored as one, a single 502 took that photo out of every later run,
# with nothing on either review page to show for it.
NEEDS_LOOKUP = "(f.asset_id IS NULL OR f.stale = 1 OR f.status = 'error')"


def pending_counts(conn: sqlite3.Connection,
                   source: str | None = None) -> dict[str, int]:
    """Work each stage can act on *right now*, for progress-bar denominators.

    Downstream stages are gated on upstream rows existing, so these are zero
    until the stage before has run. Use `eventual_workload` for projections.
    `source` narrows to one account, which is what apportioning a sample across
    several of them needs.
    """
    where, params = _source_clause(source)

    def count(sql: str) -> int:
        return int(conn.execute(sql + where, params).fetchone()[0])

    return {
        "faces": count(
            "SELECT count(*) FROM assets a LEFT JOIN faces f ON f.asset_id = a.id"
            f" WHERE {NEEDS_LOOKUP}"),
        "fetch": count(
            "SELECT count(*) FROM assets a"
            "  JOIN faces f ON f.asset_id = a.id AND f.status = 'ok'"
            "  LEFT JOIN downloads d ON d.asset_id = a.id"
            " WHERE d.asset_id IS NULL"),
        "analyze": count(
            "SELECT count(*) FROM assets a"
            "  JOIN faces f ON f.asset_id = a.id AND f.status = 'ok' AND f.stale = 0"
            "  JOIN downloads d ON d.asset_id = a.id"
            "  LEFT JOIN metrics m ON m.asset_id = a.id"
            " WHERE m.asset_id IS NULL"),
    }


def split_limit(limit: int, weights: list[int]) -> list[int]:
    """Divide a sample across accounts in proportion to what each has pending.

    A trial projects the full run from what it measured, so processing `limit`
    per account instead of `limit` in total would silently double the sample and
    make the projection wrong in a way nothing on screen would reveal.

    Largest-remainder, capped at each account's own pending count -- there is no
    sense asking for eighty from an account that only has nine left.
    """
    total = sum(max(0, w) for w in weights)
    if not weights:
        return []
    if total <= 0:
        # Nothing pending anywhere, or no idea: an even split is as good a guess
        # as any, and every stage no-ops on an empty queue regardless.
        base, extra = divmod(limit, len(weights))
        return [base + (1 if i < extra else 0) for i in range(len(weights))]

    exact = [limit * max(0, w) / total for w in weights]
    shares = [min(int(value), max(0, w)) for value, w in zip(exact, weights)]

    # Hand out what flooring dropped, biggest fractional part first, skipping
    # anyone already at their own ceiling.
    order = sorted(range(len(weights)), key=lambda i: exact[i] - int(exact[i]), reverse=True)
    for i in order:
        if sum(shares) >= min(limit, total):
            break
        if shares[i] < max(0, weights[i]):
            shares[i] += 1
    return shares


async def stage_faces(client: ImmichClient, conn: sqlite3.Connection, person_id: str,
                      log: Log, concurrency: int = 16,
                      limit: int | None = None, source: str | None = None,
                      label: str = "faces") -> tuple[int, int]:
    """Fetch the subject's face box per asset. Immich associates it, so no recognition.

    Looks up assets with no verdict yet, those whose last lookup failed, and those
    `index` requeued because the person search contradicted their verdict. A
    requeued asset brings its old box along: if the new one differs, the
    measurements taken around the old one are dropped, or `analyze` -- which
    skips anything already measured -- would keep numbers about somebody else's
    face, and `select` would use them.
    """
    where, params = _source_clause(source)
    pending = conn.execute(
        "SELECT a.id, f.status AS was_status, f.x1 AS was_x1, f.y1 AS was_y1,"
        "       f.x2 AS was_x2, f.y2 AS was_y2"
        "  FROM assets a LEFT JOIN faces f ON f.asset_id = a.id"
        f" WHERE {NEEDS_LOOKUP}" + where + _limit_clause(limit),
        params,
    ).fetchall()
    if not pending:
        log("  faces: nothing new to look up")
        return 0, 0

    retries = sum(1 for row in pending if row["was_status"] == "error")
    if retries:
        log(f"  faces: {retries} of {len(pending)} are tried again, because the last "
            "lookup failed")
    rechecks = sum(1 for row in pending if row["was_status"] not in (None, "error"))
    if rechecks:
        log(f"  faces: {rechecks} of {len(pending)} are looked up again, because the "
            "person search contradicts what was stored")
    sem = asyncio.Semaphore(concurrency)
    ok = missing = remeasure = 0
    errors: list[str] = []
    first_failures: list[str] = []
    lock = asyncio.Lock()
    # `pending` is capped by --limit; the summary should still report position
    # in the whole job, so ask how much is outstanding overall.
    total_assets = conn.execute("SELECT count(*) FROM assets").fetchone()[0]
    outstanding = pending_counts(conn)["faces"]
    bar = Progress(label, len(pending), emit=log,
                   overall=total_assets, already_done=total_assets - outstanding)

    async def one(row: sqlite3.Row) -> None:
        nonlocal ok, missing, remeasure
        asset_id = row["id"]
        async with sem:
            try:
                faces = await client.faces_for_asset(asset_id)
            except Exception as exc:  # noqa: BLE001 - one bad asset must not stop the stage
                async with lock:
                    conn.execute(
                        "INSERT OR REPLACE INTO faces (asset_id, status, person_id, stale,"
                        " n_candidates, fetched_at) VALUES (?, 'error', ?, 0, 0, ?)",
                        (asset_id, person_id, db.iso_z(db.now_utc())),
                    )
                    errors.append(str(exc))
                    if row["was_status"] != "error":
                        first_failures.append(str(exc))
                _log_error(bar.log, errors, f"faces {asset_id}", exc)
                bar.advance(failed=1)
                return

        face, n = pick_face(faces, person_id)
        async with lock:
            if face is None:
                conn.execute(
                    "INSERT OR REPLACE INTO faces (asset_id, status, person_id, stale,"
                    " n_candidates, fetched_at) VALUES (?, 'no_face', ?, 0, 0, ?)",
                    (asset_id, person_id, db.iso_z(db.now_utc())),
                )
                missing += 1
            else:
                conn.execute(
                    "INSERT OR REPLACE INTO faces (asset_id, status, x1, y1, x2, y2,"
                    " image_width, image_height, source_type, person_id, stale,"
                    " n_candidates, fetched_at)"
                    " VALUES (?, 'ok', ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
                    (asset_id, face.x1, face.y1, face.x2, face.y2, face.image_width,
                     face.image_height, face.source_type, person_id, n,
                     db.iso_z(db.now_utc())),
                )
                ok += 1
            remeasure += int(_discard_superseded_metrics(conn, row, face))
        bar.advance()

    await asyncio.gather(*(one(row) for row in pending))
    bar.close()
    log(f"  faces: {ok} found, {missing} without a usable detection"
        + (f", {len(errors)} failed, to be tried again next run" if errors else ""))
    if remeasure:
        log(f"  faces: {remeasure} photo(s) now have a different face box, so their "
            "measurements were dropped and `analyze` takes them again")
    # One photo Immich can never answer for is retried on every run, and alone in
    # the queue it is a lookup stage that achieved nothing. That must not stop
    # every run from then on, so a repeat counts against the stage only while no
    # lookup has ever worked -- when it is the endpoint that is broken.
    works = conn.execute("SELECT 1 FROM faces WHERE status = 'ok' LIMIT 1").fetchone()
    blocking = first_failures if works else errors
    _abort_if_hopeless("face lookup", ok, blocking,
                       len(pending) - (len(errors) - len(blocking)))
    return ok, missing + len(errors)


def _discard_superseded_metrics(conn: sqlite3.Connection, before: sqlite3.Row,
                                after) -> bool:
    """Drop the measurements taken around a face box that has just changed.

    Nothing is dropped when the box comes back the same, which is the usual
    outcome of a re-check and keeps re-tagging from costing a re-analysis of the
    library. Returns whether anything was dropped.
    """
    if before["was_status"] is None:
        return False
    was = (before["was_status"], before["was_x1"], before["was_y1"],
           before["was_x2"], before["was_y2"])
    now = (("ok", after.x1, after.y1, after.x2, after.y2) if after is not None
           else ("no_face", None, None, None, None))
    if was == now:
        return False
    cur = conn.execute("DELETE FROM metrics WHERE asset_id = ?", (before["id"],))
    return bool(cur.rowcount)


async def stage_fetch(client: ImmichClient, conn: sqlite3.Connection, cache_dir: Path,
                      source: str, log: Log, concurrency: int = 8,
                      limit: int | None = None, account: str | None = None,
                      label: str = "fetch") -> int:
    """Download originals, skipping anything already cached.

    `source` is the Immich rendition (original | preview); `account` is which
    configured source's assets to download. Two different things that both
    wanted the same word, so the older one keeps it.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    where, params = _source_clause(account)
    pending = conn.execute(
        "SELECT a.id, a.original_file_name FROM assets a"
        "  JOIN faces f ON f.asset_id = a.id AND f.status = 'ok'"
        "  LEFT JOIN downloads d ON d.asset_id = a.id"
        " WHERE d.asset_id IS NULL" + where + _limit_clause(limit), params
    ).fetchall()
    if not pending:
        log("  fetch: nothing new to download")
        return 0

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    done = 0
    errors: list[str] = []
    # Originals run to several MB each, so throughput is the number that tells
    # you whether the run is minutes or hours.
    downloadable = conn.execute(
        "SELECT count(*) FROM faces WHERE status = 'ok'").fetchone()[0]
    outstanding = pending_counts(conn)["fetch"]
    bar = Progress(label, len(pending), emit=log, show_bytes=True,
                   overall=downloadable, already_done=downloadable - outstanding)

    async def one(asset_id: str, filename: str | None) -> None:
        nonlocal done
        suffix = Path(filename or "").suffix.lower() or ".jpg"
        target = cache_dir / f"{asset_id}{suffix}"
        async with sem:
            if not target.exists():
                try:
                    await client.download_to(asset_id, target, source)
                except Exception as exc:  # noqa: BLE001
                    async with lock:
                        errors.append(str(exc))
                    _log_error(bar.log, errors, f"download {asset_id}", exc)
                    bar.advance(failed=1)
                    return
        size = target.stat().st_size
        async with lock:
            conn.execute(
                "INSERT OR REPLACE INTO downloads (asset_id, path, bytes, source, fetched_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (asset_id, str(target), size, source, db.iso_z(db.now_utc())),
            )
            done += 1
        bar.advance(nbytes=size)

    await asyncio.gather(*(one(r["id"], r["original_file_name"]) for r in pending))
    bar.close()
    _abort_if_hopeless("download", done, errors, len(pending))
    return done


def stage_analyze(conn: sqlite3.Connection, opts: analyze.AnalyzeOptions, workers: int,
                  log: Log, reanalyze: bool = False, limit: int | None = None,
                  persist: bool = True,
                  collect: list[tuple[str, object]] | None = None) -> int:
    """Landmark every downloaded face and store its metrics.

    A box waiting to be looked up again is left alone: the person search has
    already contradicted it, so measuring around it only earns the work of
    measuring again.
    """
    where = "" if reanalyze else " LEFT JOIN metrics m ON m.asset_id = a.id WHERE m.asset_id IS NULL"
    rows = conn.execute(
        "SELECT a.id, d.path, f.x1, f.y1, f.x2, f.y2, f.image_width, f.image_height,"
        "       f.source_type"
        "  FROM assets a"
        "  JOIN faces f ON f.asset_id = a.id AND f.status = 'ok' AND f.stale = 0"
        "  JOIN downloads d ON d.asset_id = a.id"
        f"{where}" + _limit_clause(limit)
    ).fetchall()
    if not rows:
        log("  analyze: nothing new to analyze")
        return 0

    jobs = [(r["id"], r["path"], {
        "x1": r["x1"], "y1": r["y1"], "x2": r["x2"], "y2": r["y2"],
        "image_width": r["image_width"], "image_height": r["image_height"],
        "source_type": r["source_type"],
    }) for r in rows]

    if workers:
        log(f"  analyze: {len(jobs)} images across {workers} workers (from config), "
            f"effort={opts.effort}")
    else:
        workers = analyze.physical_cores()
        log(f"  analyze: {len(jobs)} images across {workers} workers "
            f"({analyze.available_cpus()} CPUs visible), effort={opts.effort}")

    # Chunk finely enough that the tail stays short. Fixed coarse chunks leave
    # stragglers on heterogeneous cores -- an M1's efficiency cores run maybe a
    # third the speed of its performance cores, so a chunk landing on one at the
    # end holds up the whole stage.
    chunksize = max(1, min(16, len(jobs) // (workers * 4) or 1))

    done = 0
    stamp = db.iso_z(db.now_utc())
    analyzable = conn.execute(
        "SELECT count(*) FROM downloads d"
        "  JOIN faces f ON f.asset_id = d.asset_id AND f.status = 'ok'"
        "   AND f.stale = 0").fetchone()[0]
    outstanding = pending_counts(conn)["analyze"]
    bar = Progress("analyze", len(jobs), emit=log,
                   overall=analyzable, already_done=analyzable - outstanding)
    with ProcessPoolExecutor(max_workers=workers, initializer=analyze.init_worker,
                             initargs=(opts,)) as pool:
        for asset_id, m in pool.map(analyze.analyze_one, jobs, chunksize=chunksize):
            # `persist=False` lets `trial --compare` measure an effort level
            # without overwriting the metrics the pipeline is actually using.
            if persist:
                _store_metrics(conn, asset_id, m, stamp)
            if collect is not None:
                collect.append((asset_id, m))
            done += 1
            bar.advance()

    bar.close()
    return done


def _store_metrics(conn: sqlite3.Connection, asset_id: str, m, stamp: str) -> None:
    payload = m.as_dict()
    payload["asset_id"] = asset_id
    payload["analyzed_at"] = stamp
    columns = ", ".join(payload)
    placeholders = ", ".join(f":{k}" for k in payload)
    conn.execute(
        f"INSERT OR REPLACE INTO metrics ({columns}) VALUES ({placeholders})", payload
    )


def _report_fit(rows: Iterable, eye_distance: float, eye_level: float,
                aspect: float, margin: float, log: Log) -> None:
    """Say which frames clip, and what setting would fit them.

    A default framing is a guess about someone else's photos, so rather than
    leave the user to spot a cropped forehead in the contact sheet, work it out
    from the spans recorded during analysis.
    """
    clipped = 0
    unjudged = 0
    tightest = None

    for row in rows:
        spans = (row["span_w"], row["span_up"], row["span_down"])
        if any(span is None for span in spans):
            unjudged += 1
            continue
        span_w, span_up, span_down = (float(s) for s in spans)
        if not align.head_fits(eye_distance, eye_level, span_w, span_up, span_down,
                               aspect, margin):
            clipped += 1
        limit = align.fitting_eye_distance(span_w, span_up, span_down, eye_level,
                                           aspect, margin)
        tightest = limit if tightest is None else min(tightest, limit)

    if clipped and tightest is not None:
        # Round down, so the suggestion lands inside the limit rather than on it.
        suggestion = math.floor(tightest * 100) / 100
        log(f"  align: {clipped} frames clip the face at eye_distance="
            f"{eye_distance:g}; {suggestion:g} would fit them all")
    if unjudged:
        log(f"  align: {unjudged} frames analyzed before face spans were recorded, "
            "so their framing was not checked — `grow-up analyze --reanalyze` fills "
            "them in")


def stage_align(conn: sqlite3.Connection, frames_dir: Path, output: dict,
                log: Log, workers: int = 0, framing: dict | None = None) -> int:
    """Warp selected frames onto canonical eye positions.

    Each frame is named after the photograph it holds, never after its place in
    the timeline. Places shift whenever the selection does -- one rejection in a
    sparse month moves every later frame along by one -- and anything still
    holding an old path then shows a different photograph without looking
    wrong: a contact sheet written before this run, a tab left open on it, or
    this manifest itself if a run fails part-way, since the files are written
    before the rows that point at them. Named by asset, a path holds its own
    photograph or nothing.
    """
    import cv2

    framing = dict(framing or {})

    rows = select.selected_in_order(conn)
    if not rows:
        log("  align: nothing selected")
        return 0
    previous = [row[0] for row in conn.execute("SELECT path FROM frames")]

    frames_dir.mkdir(parents=True, exist_ok=True)
    width, height = int(output["width"]), int(output["height"])
    eye_distance = float(framing.get("eye_distance", 0.20))
    eye_level = float(framing.get("eye_level", 0.42))
    fill = str(framing.get("fill", "blur"))
    dst_left, dst_right = align.target_eyes_from(width, height, eye_distance, eye_level)

    _report_fit(rows, eye_distance, eye_level, width / height,
                float(framing.get("fit_margin", 1.5)), log)

    eye_pairs = [(np.array([row["left_eye_x"], row["left_eye_y"]]),
                  np.array([row["right_eye_x"], row["right_eye_y"]]))
                 for row in rows]
    matrices = align.transforms_for(eye_pairs, dst_left, dst_right)
    smoothed = [align.decompose_affine(m) for m in matrices]

    workers = workers or max(4, analyze.physical_cores())
    strays: list[sqlite3.Row] = []

    def one(index_row_param: tuple[int, sqlite3.Row, align.TransformParams]) -> tuple:
        seq, row, p = index_row_param
        bgr = images.load_bgr(row["path"])
        if not _analyzed_the_tagged_face(row, bgr.shape[1], bgr.shape[0]):
            strays.append(row)
        warped = align.warp(bgr, align.build_affine(p), width, height, fill=fill)
        out_path = frames_dir / f"{row['asset_id']}.jpg"
        cv2.imwrite(str(out_path), warped, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        luma = float(np.median(cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)[:, :, 0]))
        return row["asset_id"], str(out_path), seq, p, luma

    results = []
    bar = Progress("align", len(rows), emit=log)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(one, [
            (i, row, p) for i, (row, p) in enumerate(zip(rows, smoothed), start=1)
        ]):
            results.append(result)
            bar.advance()
    bar.close()

    results.sort(key=lambda r: r[2])
    stamp = db.iso_z(db.now_utc())
    with conn:
        conn.execute("BEGIN")
        conn.execute("DELETE FROM frames")
        conn.executemany(
            "INSERT INTO frames (asset_id, path, seq, tx, ty, angle, scale, warped_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(a, p, s, tp.tx, tp.ty, tp.angle, tp.scale, stamp)
             for a, p, s, tp, _ in results],
        )

    if output.get("flicker_match", False):
        _damp_flicker(results, log)

    _remove_superseded(previous, [r[1] for r in results], frames_dir)
    log(f"  align: wrote {len(results)} frames to {frames_dir}")
    if strays:
        dates = sorted((r["local_datetime"] or r["asset_id"])[:10] for r in strays)
        shown = ", ".join(dates[:8]) + (" and more" if len(dates) > 8 else "")
        log(f"  ! align: {len(strays)} photo(s) were analyzed on someone other than the "
            f"person tagged in Immich, so their frames are centred on that other "
            f"person: {shown}")
        log("    They predate analyze choosing the tagged face. Run "
            "`grow-up analyze --reanalyze`, then "
            "`grow-up select && grow-up align && grow-up encode`.")
    return len(results)


def _analyzed_the_tagged_face(row: sqlite3.Row, width: int, height: int) -> bool:
    """Whether the eyes `analyze` stored are inside Immich's box for the tagged face.

    `analyze` now only keeps a face inside that box, but its results are kept
    from run to run, and one made before could have taken whoever its crop held
    -- a person behind the subject, centred and morphed as them. `align` reads
    every selected photo anyway, which makes this check free here. A row with
    no box to compare against is given the benefit of the doubt.
    """
    keys = ("face_x1", "face_y1", "face_x2", "face_y2", "face_width", "face_height")
    if any(k not in row.keys() or row[k] is None for k in keys):
        return True
    try:
        box = scale_bbox(Face(x1=row["face_x1"], y1=row["face_y1"], x2=row["face_x2"],
                              y2=row["face_y2"], image_width=row["face_width"],
                              image_height=row["face_height"], source_type=None),
                         width, height)
    except AspectMismatch:
        return True
    return analyze.eyes_in_box(np.array([row["left_eye_x"], row["left_eye_y"]]),
                               np.array([row["right_eye_x"], row["right_eye_y"]]), box)


def _remove_superseded(previous: Iterable[str], current: Iterable[str],
                       frames_dir: Path) -> None:
    """Delete the frames an earlier `align` wrote that this one did not.

    Only after the new rows are committed, so a failed run never leaves the
    manifest pointing at a file that is gone. Only paths the manifest recorded,
    and only inside `frames_dir`: these are align's own outputs, and a row left
    from before `paths.frames` moved is not this run's to clean up.

    A page still pointing at a removed frame shows a broken image, which says
    it is out of date. Keeping the file would show a photo the video no longer
    has, and frames named by asset would otherwise pile up with every change to
    the selection.
    """
    home = frames_dir.resolve()
    keep = {Path(path).resolve() for path in current}
    for path in previous:
        stale = Path(path).resolve()
        if stale not in keep and stale.parent == home:
            stale.unlink(missing_ok=True)


def _damp_flicker(results: list[tuple], log: Log, window: int = 9) -> None:
    """Second pass: pull each frame's brightness toward its neighbours' median.

    Done as a separate pass rather than in the warp loop because the reference is
    a rolling window over frames that have not been written yet at that point.
    """
    import cv2

    luma = np.array([r[4] for r in results], dtype=np.float64)
    if len(luma) < 3:
        return
    half = max(1, window // 2)
    adjusted = 0
    for i, (_, path, _, _, _) in enumerate(results):
        lo, hi = max(0, i - half), min(len(luma), i + half + 1)
        reference = float(np.median(luma[lo:hi]))
        if abs(reference - luma[i]) < 1.0:
            continue
        frame = cv2.imread(path)
        if frame is None:
            continue
        cv2.imwrite(path, align.match_luma(frame, reference),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        adjusted += 1
    log(f"  flicker: adjusted {adjusted} frames")


def stage_encode(conn: sqlite3.Connection, out_dir: Path, encode_cfg: dict,
                 log: Log, workers: int = 0, force: bool = False,
                 analyze_opts: analyze.AnalyzeOptions | None = None) -> list[Path]:
    """Encode the aligned frames, honouring manual rejects from the contact sheet.

    Returns every video *written* -- so a run that finds both already current
    returns nothing, and the caller's "wrote" lines stay true. Skipped videos are
    reported here instead, with their path, since nothing downstream will.

    With annotation on there are two renders: the plain video and an annotated
    one. Both, deliberately -- a date format or a language is a preference, and
    it should never cost you the clean video.

    A render is skipped when the video is already on disk and the manifest
    records it as coming from exactly these frames and these settings. `force`
    overrides that. The two are judged separately: changing only the footer
    language re-renders the annotated video and leaves the plain one alone.

    `analyze_opts` is the landmarker face-morph finds each face with -- the
    same model and thresholds `analyze` used. Nothing else reads it.
    """
    # `select` already excludes these, which is what lets a bucket fall through
    # to its runner-up. Kept here as well so `grow-up encode` on its own still
    # honours a freshly edited file -- that path leaves a gap rather than
    # promoting, because promotion needs `select` and `align` to run again.
    # Anything this filter actually removes is therefore a rejection `select`
    # has not seen, which `_warn_about_unpromoted` reports.
    choices = review.load_choices(out_dir / "rejects.json")
    # `align` warps the runner-ups too, so the contact sheet can show what a
    # rejection would promote. They have frames rows like any other, and the
    # join to selection is the only thing keeping them out of the video.
    rows = conn.execute(
        "SELECT f.asset_id, f.path, f.warped_at, a.local_datetime FROM frames f"
        "  JOIN assets a ON a.id = f.asset_id"
        "  JOIN selection s ON s.asset_id = f.asset_id"
        " WHERE s.alternate = 0 ORDER BY f.seq ASC").fetchall()
    kept = [r for r in rows if r["asset_id"] not in choices.rejected]
    frames = [Path(r["path"]) for r in kept]

    _warn_about_unpromoted(rows, kept, log)
    # A pin cannot be honoured here at all: the photo may not even be aligned.
    unapplied = len(select.pins_unapplied(conn, choices.pinned))
    if unapplied:
        log(f"  ! encode: {unapplied} photo(s) were pinned since the last select, so this "
            "video does not have them yet.")
        log("    Run: grow-up select && grow-up align && grow-up encode")
    if not frames:
        raise RuntimeError("no frames left to encode")

    settings = dict(
        fps=float(encode_cfg.get("fps", 10)),
        codec=str(encode_cfg.get("codec", "libx264")),
        crf=int(encode_cfg.get("crf", 18)),
        interpolate=bool(encode_cfg.get("interpolate", False)),
        transition=str(encode_cfg.get("transition", "none")),
        playback_fps=float(encode_cfg.get("playback_fps", 30)),
        transition_seconds=float(encode_cfg.get("transition_seconds", 1.0)),
    )
    # Kept out of `settings`, which is fingerprinted whole and handed to ffmpeg:
    # a new key there would change the digest of every video already made and
    # re-render them all on upgrade. It reaches the digest through `made_by`
    # below, and only when it is on.
    neutral = bool(encode_cfg.get("neutral_background", False))
    face_morph = _resolved_transition(settings) == "face-morph"
    filename = str(encode_cfg.get("filename", "timelapse.mp4"))
    log(f"  encode: {len(frames)} frames at {settings['fps']:g} fps")
    _log_transition(settings, len(frames), log)
    if neutral and not face_morph:
        # face-morph is the only transition that reads the pixels itself; the
        # others are ffmpeg filters over the aligned frames as they are.
        log("  ! encode: neutral_background applies to face-morph only, so this "
            "video keeps each photograph's own background.")

    # One entry per photograph, and what `align` last did to it. This is what a
    # skip is judged against, so it is built from the same rows the render is.
    inputs = [(r["asset_id"], r["path"], r["warped_at"]) for r in kept]

    # Both renders are prepared before either starts. The annotated one consumes
    # the footer layers, so they cannot still be drawing when it begins -- and
    # the skip is decided before that, so an unchanged annotated video costs no
    # Pillow work either.
    renders = []
    skipped = []

    def skip(path: Path) -> None:
        skipped.append(path)
        log(f"  encode: skipped {path} -- same frames and settings as last time")

    plain_out = out_dir / filename
    # face-morph's frames are made by code here, not by ffmpeg, so which
    # version of it ran is an input too. Nothing for the other transitions,
    # whose digests -- and so whose skips -- stay exactly what they were.
    made_by = {}
    if face_morph:
        made_by["face_morph"] = morph.REVISION
        if neutral:
            made_by["neutral_background"] = True
    plain_print = fingerprint(inputs, settings, made_by or None)
    if not force and _already_rendered(conn, plain_out, plain_print):
        skip(plain_out)
    else:
        renders.append((frames, plain_out, {}, plain_print))

    footer = annotate.Annotation.from_config(encode_cfg.get("annotate"))
    if footer.enabled:
        # A transition keeps the footer off the frames and hands it to ffmpeg
        # as a separate layer, so the pictures dissolve and the text does not.
        moving = _resolved_transition(settings) != "none"
        annotated_out = out_dir / _annotated_name(filename)
        # The birth date is an input to the drawing, not a setting: correcting it
        # in Immich changes every age on screen and must re-render.
        annotated_print = fingerprint(inputs, settings, {
            "footer": asdict(footer), "birth": db.birth_date(conn),
            "dates": [r["local_datetime"] for r in kept], "layers": moving,
            **made_by,
        })
        if not force and _already_rendered(conn, annotated_out, annotated_print):
            skip(annotated_out)
        else:
            annotated = _annotated_frames(conn, kept, footer, log, as_layers=moving)
            if annotated:
                renders.append((frames if moving else annotated, annotated_out,
                                {"overlays": annotated if moving else None},
                                annotated_print))

    if not renders:
        log("  encode: nothing to render; `grow-up encode --force` renders anyway")
        return []

    # Made only now, once a render is certain: an unchanged face-morph video is
    # skipped above without landmarking a single frame. Both videos share them.
    # Where they go is known before any is made, so a morph that fails part-way
    # is cleaned up as surely as an ffmpeg that does.
    scratch = _morph_scratch(frames) if face_morph else ()
    try:
        with timing.stopwatch() as stage_elapsed:
            if face_morph:
                stills, inbetweens = _face_morph_frames(
                    conn, kept, settings, neutral,
                    analyze_opts or analyze.AnalyzeOptions(), workers, log)
                # With the background cut away, the held frames are the
                # cut-outs too, in both videos: a film that switched between a
                # real background and a plain one on every photograph would
                # flicker. Without it, `stills` is `frames`.
                renders = [(stills, out, {**extra, "inbetweens": inbetweens}, digest)
                           for _, out, extra, digest in renders]
            results = _run_renders([r[:3] for r in renders], settings, workers, log)
    finally:
        for directory in scratch:
            # Purely derived, and large -- hundreds of megabytes for a year of
            # weeks. The video holds everything they were for, and the next
            # render makes them afresh rather than trusting any left behind.
            shutil.rmtree(directory, ignore_errors=True)

    for (_, out_path, _, digest), (written, _) in zip(renders, results):
        db.record_render(conn, written or out_path, digest)

    for path, elapsed in results:
        log(f"  encode: {path.name} in {timing.format_duration(elapsed)}")
    # Only worth saying when it is not the previous line over again. The gap
    # between this and the renders above is the footer drawing, which has its
    # own line already.
    if len(results) > 1:
        log(f"  encode: stage took {timing.format_duration(stage_elapsed())}")
    return [path for path, _ in results]


def _subject_eyes(conn: sqlite3.Connection,
                  rows: list) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Where the subject's irises are in each of these aligned frames.

    The eyes `analyze` found -- inside Immich's box for the tagged face --
    carried through the transform `align` stored for that frame. Read from the
    manifest rather than worked out from `[align]`, which may have changed
    since the frames were warped. None for a frame missing either half.
    """
    known = {}
    for row in conn.execute(
            "SELECT f.asset_id, f.tx, f.ty, f.angle, f.scale, m.left_eye_x,"
            "       m.left_eye_y, m.right_eye_x, m.right_eye_y"
            "  FROM frames f JOIN metrics m ON m.asset_id = f.asset_id"):
        if any(row[k] is None for k in row.keys()):
            continue
        matrix = align.build_affine(align.TransformParams(
            row["tx"], row["ty"], row["angle"], row["scale"]))
        eyes = np.array([[row["left_eye_x"], row["left_eye_y"], 1.0],
                         [row["right_eye_x"], row["right_eye_y"], 1.0]]) @ matrix.T
        known[row["asset_id"]] = (eyes[0], eyes[1])
    return [known.get(r["asset_id"]) for r in rows]


def _morph_scratch(frames: list[Path]) -> tuple[Path, Path]:
    """Where face-morph writes what it makes: the in-betweens, and the cut-outs."""
    home = frames[0].parent
    return home / "morph", home / "neutral"


def _date_of(row) -> str:
    """How the run names a frame for someone to find it on the contact sheet."""
    return (row["local_datetime"] or Path(row["path"]).stem)[:10]


def _face_morph_frames(conn: sqlite3.Connection, rows: list, settings: dict,
                       neutral: bool, opts: analyze.AnalyzeOptions, workers: int,
                       log: Log) -> tuple[list[Path], list[list[Path]]]:
    """The pictures a face-morph video is made of: the frame each photograph is
    held on, and the in-between frames for every pair.

    The subject's face is found in each frame by where its eyes are, not taken
    as whatever face the model returns: a second person in the background was
    morphed as the subject when it was. A frame where the subject is not found
    dissolves into its neighbours instead of morphing, and the run names it by
    date so it can be found on the contact sheet -- one odd photo should not
    cost the whole video its morph. Not found in any frame is something else:
    the landmarker is not seeing what `analyze` saw, and a video of plain
    dissolves stored as face-morph would be kept by every later run, so that
    stops the encode instead.

    With `neutral`, the held frames are the cut-outs and the morphs are made
    from them. The faces are still found in the aligned frames: the cut-out
    moves no pixel, so the meshes are the same either way.
    """
    frames = [Path(r["path"]) for r in rows]
    morph_dir, neutral_dir = _morph_scratch(frames)
    eyes = _subject_eyes(conn, rows)
    count = face_morph_steps(settings["fps"], settings["playback_fps"],
                             settings["transition_seconds"])

    meshes = None
    if count and len(frames) >= 2:
        log(f"  morph: finding the subject's face in {len(frames)} aligned frames")
        meshes = morph.landmarks_for(frames, opts, eyes)
        faceless = [_date_of(r) for r, mesh in zip(rows, meshes) if mesh is None]
        if len(faceless) == len(frames):
            raise RuntimeError(
                'transition = "face-morph" did not find the subject\'s face in any aligned '
                "frame, so there is nothing to morph. Check that `grow-up fetch-model` has "
                "the model `analyze` used, or choose crossfade.")
        if faceless:
            shown = ", ".join(faceless[:8]) + (" and more" if len(faceless) > 8 else "")
            log(f"  ! morph: the subject's face was not found where `align` put it in "
                f"{len(faceless)} aligned frame(s), which dissolve into their neighbours "
                f"instead: {shown}")

    # Cut out even when there is no room for an in-between: the held frames are
    # most of the film.
    stills = (_neutral_stills(rows, frames, eyes, opts, neutral_dir, log)
              if neutral else frames)
    if meshes is None:
        return stills, [[] for _ in frames[1:]]
    return stills, morph.render(stills, meshes, morph_dir, count, workers, log)


def _neutral_stills(rows: list, frames: list[Path], eyes: list, opts: analyze.AnalyzeOptions,
                    out_dir: Path, log: Log) -> list[Path]:
    """Every frame on the neutral field, or the photograph where the cut-out lost the subject.

    One photograph keeping its background is visible, and the run names it by
    date. A cut-out that lost the subject in every frame means the segmenter is
    not seeing a person at all, and a video of plain photographs stored as the
    neutral one would be kept by every later run -- so that stops the encode,
    as a landmarker that finds no face does.
    """
    model = morph.segment_model_beside(opts.model_path)
    cut = morph.neutral_frames(frames, eyes, model, out_dir, opts.verbose, log)
    missed = [_date_of(r) for r, path in zip(rows, cut) if path is None]
    if len(missed) == len(frames):
        raise RuntimeError(
            "neutral_background = true, but the segmenter did not find the subject in "
            f"any aligned frame, so there is nothing to cut out. Check {model}, or set "
            "neutral_background = false.")
    if missed:
        shown = ", ".join(missed[:8]) + (" and more" if len(missed) > 8 else "")
        log(f"  ! morph: the cut-out lost the subject in {len(missed)} frame(s), which "
            f"keep their own background instead: {shown}")
    return [path or frame for path, frame in zip(cut, frames)]


def _already_rendered(conn: sqlite3.Connection, out_path: Path, digest: str) -> bool:
    """Is the video on disk the one these inputs would produce?

    Both halves are load-bearing. The manifest alone would skip a render whose
    output someone has since deleted; the file alone would keep a video made
    from different frames or different settings. The size check catches an
    ffmpeg killed early enough to leave nothing but the file it had opened.
    """
    if not out_path.exists() or out_path.stat().st_size == 0:
        return False
    return db.render_fingerprint(conn, out_path) == digest


def _run_renders(renders: list[tuple], settings: dict, workers: int,
                 log: Log) -> list[tuple[Path, float]]:
    """Render the videos, together where the machine has room for it.

    ffmpeg cannot spread one of these across cores: `minterpolate` is
    single-threaded, so a morph pins one core and leaves the rest idle no matter
    what `-threads` is set to. The two videos are independent, though -- same
    photographs, one with the footer overlaid -- so running them at once turns
    the stage's wall time from the sum of the renders into the longer of them.

    Threads rather than processes because `subprocess.run` releases the GIL for
    the whole of ffmpeg's run; there is nothing here for a second interpreter to
    do. Results come back in submission order, so the plain video stays first
    whichever finishes first.
    """
    if len(renders) > 1 and (workers or analyze.physical_cores()) > 1:
        log(f"  encode: rendering {len(renders)} videos in parallel")
        with ThreadPoolExecutor(max_workers=len(renders)) as pool:
            futures = [pool.submit(_render, f, out, **{**settings, **extra})
                       for f, out, extra in renders]
            return [future.result() for future in futures]
    return [_render(f, out, **{**settings, **extra}) for f, out, extra in renders]


def _render(frames: list[Path], out_path: Path, **settings) -> tuple[Path, float]:
    """One video, and what it cost. Measures only -- logging is the caller's.

    Two workers writing to the terminal can interleave mid-line, and which of
    them finishes first is a race, so the lines are formatted in the parent
    where the order is still the order they were started in.
    """
    with timing.stopwatch() as elapsed:
        written = encode(frames, out_path, **settings)
    return written, elapsed()


def _warn_about_unpromoted(rows: list, kept: list, log: Log) -> None:
    """Say so when a rejection is about to leave a hole rather than promote.

    A rejection that has been through `select` is gone from `selection`
    entirely, so it never reaches the rows here and this stage's filter removes
    nothing. Anything it *does* remove is a rejection `select` has not seen --
    which means the bucket will simply be empty, and the video will be short a
    week while looking entirely plausible.

    Silence in the healthy case is the point. Announcing the rejects on every
    run made the broken path look exactly like the working one, and `select`
    already reports them where the work actually happens.
    """
    missing = len(rows) - len(kept)
    if not missing:
        return
    subject = ("1 rejection has" if missing == 1
               else f"{missing} rejections have")
    bucket = "its bucket" if missing == 1 else "their buckets"
    log(f"  ! encode: {subject} not been through select, so {bucket} will be "
        "left empty instead of falling through to the runner-up.")
    log("    Run: grow-up select && grow-up align && grow-up encode")


def _resolved_transition(settings: dict) -> str:
    """What `encode` will actually do, including the legacy `interpolate` name."""
    if settings["transition"] == "none" and settings["interpolate"]:
        return "morph"
    return settings["transition"]


def _log_transition(settings: dict, frames: int, log: Log) -> None:
    """Report what the transition settings resolved to, and what they will cost.

    There are no command-line overrides for any of this, so a config edit's only
    feedback is the video itself -- minutes away, and easy to misread. The
    effective dissolve matters most: it is clamped to the hold, so a value
    longer than a photo stays on screen becomes a continuous blend rather than
    an error.
    """
    transition = _resolved_transition(settings)
    if transition == "none":
        return

    hold = 1.0 / settings["fps"]
    rate = settings["playback_fps"]
    asked = settings["transition_seconds"]
    # Reported for every transition. Printing it for only one is how a setting
    # that was being silently discarded went unnoticed through a whole release.
    moving = moving_seconds(settings["fps"], asked)
    # Judged before face-morph rounds to whole frames, which would otherwise
    # report a clamp for any value that is not a whole number of them.
    clamped = moving < asked
    detail = f", {moving:g}s moving and {hold - moving:g}s still per {hold:g}s photo"
    if transition == "face-morph":
        # Its in-betweens are whole frames, so say what it will actually make.
        steps = face_morph_steps(settings["fps"], rate, asked)
        moving = steps / rate
        detail = (f", {steps} in-between frame{'s' if steps != 1 else ''} "
                  f"({moving:.3g}s) and {hold - moving:.3g}s still per {hold:g}s photo")
        if steps == 0:
            detail += " -- no room for any at these rates, so the photos cut"
    if clamped:
        detail += " (clamped: a transition cannot outlast the photo)"
    log(f"  encode: {transition} at {rate:g} fps{detail}")
    log(f"  encode: ffmpeg will write about {round(frames * hold * rate)} frames "
        f"from {frames} photos")


def _annotated_name(filename: str) -> str:
    """`timelapse.mp4` -> `timelapse-annotated.mp4`."""
    stem, dot, suffix = filename.rpartition(".")
    return f"{stem}-annotated{dot}{suffix}" if dot else f"{filename}-annotated"


def _annotated_frames(conn: sqlite3.Connection, rows: list, footer,
                      log: Log, as_layers: bool = False) -> list[Path]:
    """Redraw the selected frames with a footer, into a subdirectory.

    Regenerated on every encode rather than cached: they are derived from frames
    that already exist, cost about a second, and a stale set left behind after a
    date format changed would be worse than the second.

    With `as_layers`, writes the footer alone on transparent pixels instead of
    over the picture. That is what a transition needs: ffmpeg composites these
    after the photographs have dissolved, so the date and age switch cleanly
    instead of ghosting from one value to the next.
    """
    from PIL import Image

    birth = db.birth_date(conn)
    if footer.wants_age and birth is None:
        log("  ! encode.annotate.age is set but Immich has no birth date for this "
            "person; annotating with the date only.")
        log("    Add it under the person in Immich, then re-run "
            "`grow-up index` and `grow-up encode`.")
    born = _as_date(birth)

    out_dir = Path(rows[0]["path"]).parent / ("footers" if as_layers else "annotated")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for row in rows:
        source = Path(row["path"])
        when = _as_date(row["local_datetime"])
        left, right = footer.texts(when, born) if when else ("", "")
        if as_layers:
            with Image.open(source) as image:
                size = image.size
            drawn = annotate.footer_layer(size, left, right,
                                          configured_font=footer.font)
            # PNG, and never JPEG: the alpha channel is the entire point.
            target = out_dir / f"{source.stem}.png"
            drawn.save(target)
        else:
            with Image.open(source) as image:
                drawn = annotate.draw_footer(image, left, right,
                                             configured_font=footer.font)
            target = out_dir / source.name
            drawn.save(target, quality=95)
        written.append(target)

    # Named after the frame each was drawn from, so a copy left by an earlier
    # encode belongs to a photo that is no longer in the video. Nothing reads
    # those, and with frames named by asset they would only accumulate.
    keep = set(written)
    for leftover in out_dir.glob(f"*{written[0].suffix}"):
        if leftover.is_file() and leftover not in keep:
            leftover.unlink()

    log(f"  encode: {len(written)} annotated frames -> {out_dir}")
    return written


def _as_date(value: str | None) -> datetime.date | None:
    """The date part of an Immich timestamp, or of a plain `YYYY-MM-DD`."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except ValueError:
        return None


def report_rejects(conn: sqlite3.Connection, log: Log) -> None:
    for line in select.format_reject_summary(conn):
        log(line)
