"""`grow-up find` says where a photo went, and the pages bear it out.

Reported as "a really good picture is not in contact-sheet.html, but also not in
rejects.html". Nothing was broken in the way that suggests: the sheet holds the
best few of each bucket and the rejects page the first 48 of each reason, so a
good photo in a busy week, or a rejected one in a common category, is on
neither. No page and no summary named it.

An explanation is only worth having if it is right, so the main test here checks
it against the pages themselves, for every photo in a library.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata

import pytest

from grow_up import cli, config, db, find, pipeline, review, select

LIMITS = {
    "max_yaw": 20.0, "max_pitch": 18.0, "max_roll": 25.0, "max_gaze": 0.35,
    "max_blink": 0.45, "max_oob_frac": 0.005, "allow_bbox_clipped": False,
    "min_interocular_px": 10.0, "min_sharpness": 12.0,
    "min_exposure_lo": 8.0, "max_exposure_hi": 250.0,
}
WEIGHTS = {"w_pose": 1.0, "w_gaze": 1.0, "w_eyes_open": 1.0,
           "w_sharpness": 1.0, "w_size": 0.5}
STAMP = "2026-01-01T00:00:00.000Z"


def uuid(n: int) -> str:
    return f"{n:08x}-0000-4000-8000-{n:012x}"


class Library:
    def __init__(self, tmp_path):
        self.root = tmp_path
        self.conn = db.connect(tmp_path / "t.sqlite")
        self.n = 0
        self.manual: set[str] = set()
        self.pinned: list[str] = []
        self.limits = dict(LIMITS)

    def index(self, name="IMG.jpg", when="2024-05-15T10:00:00.000Z") -> str:
        self.n += 1
        asset = uuid(self.n)
        db.upsert_asset(self.conn, {
            "id": asset, "local_datetime": when, "file_created_at": None,
            "updated_at": None, "width": None, "height": None, "checksum": None,
            "original_file_name": name, "source": "default"})
        return asset

    def face(self, asset, status="ok", stale=0):
        self.conn.execute("INSERT INTO faces (asset_id, status, stale, fetched_at)"
                          " VALUES (?, ?, ?, ?)", (asset, status, stale, STAMP))

    def download(self, asset, suffix=".jpg", source="original"):
        self.conn.execute(
            "INSERT INTO downloads (asset_id, path, source, fetched_at) VALUES (?, ?, ?, ?)",
            (asset, str(self.root / "cache" / f"{asset}{suffix}"), source, STAMP))

    def photo(self, name="IMG.jpg", when="2024-05-15T10:00:00.000Z", suffix=".jpg",
              source="original", **measured) -> str:
        asset = self.index(name, when)
        self.face(asset)
        self.download(asset, suffix, source)
        row = {"detected": 1, "yaw": 0, "pitch": 0, "roll": 0, "gaze_x": 0, "gaze_y": 0,
               "blink_l": 0, "blink_r": 0, "oob_frac": 0, "bbox_clipped": 0,
               "interocular_px": 40, "sharpness": 90, "exposure_lo": 40,
               "exposure_hi": 200, **measured, "asset_id": asset, "analyzed_at": STAMP}
        self.conn.execute(
            f"INSERT INTO metrics ({', '.join(row)})"
            f" VALUES ({', '.join(':' + k for k in row)})", row)
        return asset

    def settings(self, **changed) -> find.Settings:
        return find.Settings(**{"limits": self.limits, "choices": self.choices(),
                                "cadence": "week", "per_bucket": 1, "alternates": 4,
                                **changed})

    def choices(self) -> review.Choices:
        return review.Choices(frozenset(self.manual), tuple(self.pinned))

    def select(self, cadence="week", per_bucket=1, alternates=4):
        select.apply_filters(self.conn, self.limits, WEIGHTS, self.manual)
        select.select_frames(self.conn, cadence, per_bucket, alternates, self.pinned)

    def align(self):
        """The rows `align` leaves, without the warping."""
        self.conn.execute("DELETE FROM frames")
        self.conn.execute(
            "INSERT INTO frames (asset_id, path, seq, warped_at)"
            " SELECT s.asset_id, ? || s.asset_id || '.jpg', row_number() OVER"
            " (ORDER BY a.local_datetime), ? FROM selection s"
            " JOIN assets a ON a.id = s.asset_id", (str(self.root / "frames") + "/", STAMP))

    def ask(self, asset, **changed) -> str:
        row = self.conn.execute("SELECT * FROM assets WHERE id = ?", (asset,)).fetchone()
        return "\n".join(find.explain(self.conn, row, self.settings(**changed)))


@pytest.fixture()
def library(tmp_path):
    return Library(tmp_path)


def on_the_sheet(library) -> set[str]:
    page = library.root / "out" / "contact-sheet.html"
    review.write_contact_sheet(library.conn, page, library.manual, library.pinned)
    text = page.read_text()
    buckets = json.loads(text.split('id="buckets">')[1].split("</script>")[0])
    by_hand = re.findall(r'class="rejected" data-id="([^"]+)"', text)
    return {c["id"] for b in buckets for c in b["candidates"]} | set(by_hand)


def on_the_rejects_page(library) -> set[str]:
    page = library.root / "out" / "rejects.html"
    review.write_rejects_gallery(library.conn, page, limits=library.limits,
                                 manual=library.manual, pinned=library.pinned)
    shown = page.read_text().split('id="reject-groups">')[1].split("<script>")[0]
    return set(re.findall(r'<figure data-id="([^"]+)"', shown))


class TestItAgreesWithThePages:

    def test_for_every_photo_in_a_library(self, library):
        """The claim and the page, side by side: on the sheet, on the rejects
        page, or on neither -- and with both cut-offs in play."""
        week = [library.photo(sharpness=90 - n) for n in range(12)]
        # All on one day, so the 48 shown are decided by the tie-break.
        turned = [library.photo(yaw=45) for _ in range(60)]
        both = library.photo(yaw=45)
        library.manual = {week[1], both}
        library.select()
        library.align()

        sheet, rejects = on_the_sheet(library), on_the_rejects_page(library)
        neither = 0
        for asset in [*week, *turned, both]:
            said = library.ask(asset)
            if asset in sheet:
                assert "contact sheet shows it" in said or "on the contact sheet" in said \
                    or "contact sheet has it" in said, said
            elif asset in rejects:
                assert "rejects.html shows it" in said, said
            else:
                neither += 1
                assert "on neither page" in said or "does not show it" in said, said
        assert neither == 6 + 12, "the library should put photos beyond both cut-offs"

    def test_a_photo_ranked_too_low_is_told_what_would_show_it(self, library):
        """And the number it gives is enough, with nothing to spare."""
        library.photo("BEST.jpg", sharpness=90)
        for n in range(1, 7):
            library.photo(sharpness=90 - n)
        lost = library.photo("LOST.jpg", sharpness=80)
        library.select()

        said = library.ask(lost)
        assert "ranks 8 of 8 in 2024-W20" in said and "BEST.jpg" in said
        needed = int(re.search(r"alternates = (\d+)", said).group(1))
        for alternates, shown in ((needed - 1, False), (needed, True)):
            library.select(alternates=alternates)
            library.align()
            assert (lost in on_the_sheet(library)) is shown

    def test_a_runner_up_is_found_by_the_date_on_its_card(self, library):
        """A card is dated by the photo at the top of it, not by this one."""
        library.photo(when="2024-05-13T10:00:00.000Z", sharpness=90)
        ups = [library.photo(when="2024-05-17T10:00:00.000Z", sharpness=80 - n)
               for n in range(5)]
        library.select(alternates=5)
        library.align()

        first, last = library.ask(ups[0]), library.ask(ups[4])
        assert "card dated 2024-05-13" in first and "thumbnails" in first
        assert "compare" in last and "thumbnails" not in last
        assert "Not in the video" in first
        library.select(per_bucket=2)
        library.align()
        assert library.ask(ups[0]).startswith("In the video")


class TestEveryPlaceItCanStop:

    @pytest.mark.parametrize("status, stale, says", [
        ("error", 0, "did not answer"), ("no_face", 0, "no face in it that belongs"),
        ("no_face", 1, "since the last look"), ("ok", 0, "not been downloaded")])
    def test_before_it_was_analyzed(self, library, status, stale, says):
        asset = library.index()
        library.face(asset, status, stale)
        assert says in library.ask(asset)

    def test_before_its_face_was_looked_up(self, library):
        assert "not been looked up yet" in library.ask(library.index())

    def test_downloaded_and_no_further(self, library):
        asset = library.index()
        library.face(asset)
        library.download(asset)
        assert "`grow-up analyze`" in library.ask(asset)

    def test_analyzed_and_not_filtered(self, library):
        assert "`grow-up select`" in library.ask(library.photo())

    def test_chosen_and_not_aligned(self, library):
        asset = library.photo()
        library.select()
        assert "`grow-up align`" in library.ask(asset)

    def test_without_a_date(self, library):
        """`select` passes over it, and says nothing about having done so."""
        asset = library.photo(when=None)
        library.select()
        assert "has no date" in library.ask(asset)

    def test_never_indexed(self, library):
        said = "\n".join(find.report(library.conn, uuid(999), library.settings()))
        assert "has never listed" in said and "--full" in said


class TestARejectedPhoto:

    def test_names_every_check_it_fails(self, library):
        """It is filed under the first; relaxing only that one gains nothing."""
        asset = library.photo(yaw=31.2, sharpness=5, bbox_clipped=1)
        library.select()
        said = library.ask(asset)
        assert "bbox_clipped, and allow_bbox_clipped = false" in said
        assert "31.2, against max_yaw = 20" in said
        assert "5, against min_sharpness = 12" in said

    def test_a_value_just_past_its_limit_does_not_print_as_equal(self, library):
        asset = library.photo(yaw=20.04)
        library.select()
        assert "20.04, against max_yaw = 20" in library.ask(asset)

    def test_no_face_found_blames_no_threshold(self, library):
        asset = library.photo(detected=0)
        library.select()
        said = library.ask(asset)
        assert "no threshold brings it back" in said and "against" not in said

    def test_a_heic_original_is_an_empty_tile(self, library):
        """The rejects page shows the file as downloaded."""
        heic = library.photo(suffix=".heic", yaw=45)
        preview = library.photo(suffix=".heic", source="preview", yaw=45)
        library.select()
        assert "empty tile dated 2024-05-15" in library.ask(heic)
        assert "HEIC" not in library.ask(preview)


class TestItKnowsWhenThePagesAreOutOfDate:
    """Explaining the pages by settings they were not made with would be wrong
    in exactly the case where somebody has just changed something."""

    def test_a_threshold_changed_since(self, library):
        asset = library.photo(yaw=15)
        library.select()
        said = library.ask(asset, limits={**LIMITS, "max_yaw": 10.0})
        assert "made it accepted" in said and "now head_turned" in said

    def test_rejected_by_hand_since(self, library):
        asset = library.photo()
        library.select()
        assert "now manual" in library.ask(
            asset, choices=review.Choices(frozenset({asset})))

    def test_selected_with_another_cadence(self, library):
        lost = [library.photo(sharpness=90 - n) for n in range(8)][-1]
        library.select(cadence="month")
        assert "is unknown" in library.ask(lost)
        assert "ranks 8 of 8 in 2024-05" in library.ask(lost, cadence="month")


class TestNamingAPhoto:

    @pytest.fixture()
    def named(self, library):
        library.index("IMG_12.HEIC", "2024-05-15T10:00:00.000Z")
        library.index("IMG_1234.HEIC", "2024-06-15T10:00:00.000Z")
        library.index("Übergabe.jpg", "2024-06-16T10:00:00.000Z")
        return lambda query: [r["original_file_name"]
                              for r in find.matching(library.conn, query)]

    @pytest.mark.parametrize("address", [
        "https://immich.example/photos/{photo}",
        "https://immich.example/people/{other}/photos/{photo}",
        "https://immich.example/photos/{photo}?previousRoute=/people/{other}",
        "cache/{photo}.heic", "{photo}"])
    def test_by_its_address_in_immich(self, named, address):
        """The ids of the person and the album stand in the same address."""
        assert named(address.format(photo=uuid(2), other=uuid(1))) == ["IMG_1234.HEIC"]

    def test_an_exact_name_beats_a_longer_one(self, named):
        assert named("img_12.heic") == named("IMG_12") == ["IMG_12.HEIC"]
        assert named("IMG_1") == ["IMG_12.HEIC", "IMG_1234.HEIC"]

    def test_by_date(self, named):
        assert named("2024-06-15") == ["IMG_1234.HEIC"]
        assert named("2024-06") == ["IMG_1234.HEIC", "Übergabe.jpg"]

    def test_an_umlaut_typed_on_a_mac(self, named):
        assert named(unicodedata.normalize("NFD", "übergabe")) == ["Übergabe.jpg"]

    def test_nothing_is_not_everything(self, named):
        assert named(" ") == []


class TestTheCommands:

    @pytest.fixture()
    def opened(self, library, monkeypatch):
        cfg = config.Config(raw={
            "paths": {"frames": "frames", "out": "out"},
            "filter": library.limits, "score": WEIGHTS,
            "select": {"cadence": "week", "per_bucket": 1, "alternates": 4},
        }, root=library.root)
        lines: list[str] = []
        monkeypatch.setattr(cli, "_open", lambda _args: (cfg, library.conn))
        monkeypatch.setattr(cli, "log", lines.append)
        return cfg, lines

    def test_find_reads_the_settings_select_would(self, library, opened):
        for n in range(6):
            library.photo(f"IMG_{n}.jpg", sharpness=90 - n)
        library.select()
        assert cli.app(["find", "IMG_5.jpg"]) == 0
        assert "ranks 6 of 6" in "\n".join(opened[1])

    def test_find_changes_nothing(self, library, opened):
        library.photo("A.jpg")
        library.select()
        before = list(library.conn.iterdump())
        cli.app(["find", "A.jpg"])
        assert list(library.conn.iterdump()) == before

    def test_align_rewrites_both_pages(self, library, opened, monkeypatch):
        """Only the sheet was, so a photo that a tightened threshold had just
        dropped was gone from one page and not yet on the other."""
        monkeypatch.setattr(pipeline, "stage_align", lambda *a, **k: library.align())
        asset = library.photo(yaw=15)
        args = argparse.Namespace(cadence=None)
        out = library.root / "out"
        cli.cmd_select(args), cli.cmd_align(args), cli.cmd_review(args)
        assert asset in (out / "contact-sheet.html").read_text()

        library.limits["max_yaw"] = 10.0
        cli.cmd_select(args), cli.cmd_align(args)

        assert asset not in (out / "contact-sheet.html").read_text()
        assert f'data-id="{asset}" data-label="2024-05-15  head_turned"' in (
            out / "rejects.html").read_text()
