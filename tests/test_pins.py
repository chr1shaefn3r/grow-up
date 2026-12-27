"""A pinned photo comes first in its bucket, whatever else is there.

Asked for by the owner after months of use: some buckets hold a photo that has
to be the one, and nothing measured about it says so. Choosing it in compare was
not enough. That rejects what is ahead of it today, and the next photo to score
higher takes the bucket all the same.

A pin is applied by `select` and previewed by the contact sheet, and the two
have to agree about more than the pin: taking one off must show what `select`
would fall back to, which can be a photo the page does not hold. So the main
test here clicks about at random on the shipped page and gives `select` every
file the page would have downloaded on the way.
"""

from __future__ import annotations

import json
import random
import sqlite3

import pytest
from test_find import Library, on_the_rejects_page, on_the_sheet
from test_screens_browser import in_chromium, needs_browser
from test_tuner import needs_node, run_page

from grow_up import cli, config, db, pipeline, review, select


@pytest.fixture()
def library(tmp_path):
    return Library(tmp_path)


def video(library, bucket: str | None = None) -> list[str]:
    return [r["asset_id"] for r in library.conn.execute(
        "SELECT asset_id FROM selection WHERE alternate = 0"
        " AND (? IS NULL OR bucket = ?) ORDER BY bucket, rank", (bucket, bucket))]


class TestAPinnedPhotoComesFirst:

    def test_ahead_of_every_better_score_now_and_later(self, library):
        photos = [library.photo(sharpness=90 - n) for n in range(8)]
        library.pinned = [photos[7]]
        library.select()
        assert video(library) == [photos[7]]

        library.photo("NEW.jpg", sharpness=96)
        library.select()
        assert video(library) == [photos[7]], "a better photo taken later took the bucket"

    def test_the_rest_of_the_bucket_keeps_its_order(self, library):
        a, b, c = (library.photo(sharpness=s) for s in (90, 80, 70))
        library.pinned = [c]
        library.select()
        assert [r[0] for r in library.conn.execute(
            "SELECT asset_id FROM selection ORDER BY rank")] == [c, a, b]

    def test_even_when_a_filter_rejects_it(self, library):
        library.photo()
        special = library.photo(yaw=45)
        library.pinned = [special]
        library.select()
        assert video(library) == [special]

    def test_the_filters_still_count_it_as_what_it_is(self, library):
        """Or loosening a threshold would seem to gain fewer photos than it does."""
        library.pinned = [library.photo(yaw=45)]
        library.select()
        assert select.reject_summary(library.conn) == [("head_turned", 1)]

    def test_but_not_without_a_face(self, library):
        """`align` would have no eyes to put anywhere, and stop."""
        other, faceless = library.photo(), library.photo(detected=0)
        library.pinned = [faceless]
        library.select()
        assert video(library) == [other]

    def test_other_buckets_are_untouched(self, library):
        june = [library.photo(when="2024-06-15T10:00:00Z", sharpness=s) for s in (90, 80)]
        may = [library.photo(sharpness=s) for s in (90, 80)]
        library.pinned = [may[1]]
        library.select()
        assert video(library) == [may[1], june[0]]

    def test_unpinning_puts_everything_back(self, library):
        a, b = library.photo(sharpness=90), library.photo(sharpness=80)
        library.pinned = [b]
        library.select()
        library.pinned = []
        library.select()
        assert video(library) == [a]


class TestTwoPinsInOneBucket:
    """Pins made week by week share a month once the cadence changes."""

    @pytest.fixture()
    def pins(self, library):
        library.photo(when="2024-05-02T10:00:00Z")
        pins = [library.photo(when=f"2024-05-{day}T10:00:00Z", sharpness=s)
                for day, s in (("06", 60), ("13", 70), ("20", 50))]
        library.pinned = [pins[0], pins[2], pins[1]]
        return pins

    def test_the_later_pin_leads(self, library, pins):
        library.select("month")
        assert video(library) == [pins[1]]

    def test_each_still_has_its_own_week(self, library, pins):
        library.select("week")
        assert set(pins) < set(video(library))

    def test_with_two_to_a_bucket_both_are_in(self, library, pins):
        library.select("month", per_bucket=2)
        assert video(library) == [pins[1], pins[2]]

    def test_a_pin_is_prepared_even_past_the_runner_ups(self, library, pins):
        """Off the sheet, it could not be unpinned there."""
        library.select("month", alternates=0)
        library.align()
        assert set(pins) <= on_the_sheet(library)


class TestAPinThatIsNotInTheVideo:

    def test_is_named_by_select(self, library):
        library.photo()
        faceless = library.photo(detected=0)
        library.pinned = [faceless]
        library.select()
        assert select.pins_left_out(library.conn, library.pinned) == [faceless]

    def test_is_told_apart_from_one_select_has_not_seen(self, library):
        """`encode` asks for another `select`. For a photo no `select` can use,
        it would ask on every run for ever."""
        old, new, faceless, outranked = (
            library.photo(sharpness=90), library.photo(sharpness=80),
            library.photo(detected=0), library.photo(sharpness=70))
        library.pinned = [outranked, faceless, old]
        library.select()
        assert select.pins_unapplied(library.conn, library.pinned) == []
        assert select.pins_unapplied(library.conn, [*library.pinned, new]) == [new]
        # Pinned again, and so now the later of the two.
        assert select.pins_unapplied(library.conn, [old, outranked]) == [outranked]

    def test_a_photo_that_leads_already_needs_no_new_select(self, library):
        first = library.photo()
        library.select()
        assert select.pins_unapplied(library.conn, [first]) == []

    @pytest.mark.parametrize("applied", [True, False])
    def test_encode_says_so_when_a_pin_came_after_select(self, library, applied, monkeypatch):
        library.photo(sharpness=90)
        special = library.photo(sharpness=80)
        library.pinned = [special] if applied else []
        library.select()
        library.align()
        out = library.root / "out"
        review.save_choices(out / "rejects.json", review.Choices(pinned=(special,)))
        monkeypatch.setattr(pipeline, "encode", lambda frames, target, **kw: target)
        lines: list[str] = []
        pipeline.stage_encode(library.conn, out, {}, lines.append)
        said = "\n".join(lines)
        assert ("pinned since the last select" in said) is not applied


class TestTheFile:

    def test_one_from_before_pins_reads_as_it_did(self, tmp_path):
        path = tmp_path / "rejects.json"
        for old in ({"rejected": ["a"]}, ["a"]):
            path.write_text(json.dumps(old))
            assert review.load_choices(path) == review.Choices(frozenset({"a"}))
        assert review.load_choices(tmp_path / "none.json") == review.Choices()

    def test_it_survives_being_written_and_read(self, tmp_path):
        """In order: of two pins in a bucket, the later one leads."""
        choices = review.Choices(frozenset({"r"}), ("z", "a", "m"))
        review.save_choices(tmp_path / "out" / "rejects.json", choices)
        assert review.load_choices(tmp_path / "out" / "rejects.json") == choices
        assert [p.name for p in (tmp_path / "out").iterdir()] == ["rejects.json"]

    def test_a_photo_named_as_both_is_rejected(self, tmp_path):
        """Only a hand edit can do it. `encode` would leave the photo out, so
        promising it the bucket would lose the bucket."""
        path = tmp_path / "rejects.json"
        path.write_text(json.dumps({"rejected": ["a"], "pinned": ["a", "b"]}))
        assert review.load_choices(path).pinned == ("b",)

    def test_pinning_takes_a_rejection_back_and_pinning_again_makes_it_latest(self):
        choices = review.Choices(frozenset({"a"}), ("b", "c"))
        assert choices.with_pin("a") == review.Choices(frozenset(), ("b", "c", "a"))
        assert choices.with_pin("b").pinned == ("c", "b")


class TestThePageShowsWhatSelectWillDo:
    """Clicks at random on the shipped page: reject, keep, pin, unpin, choose."""

    STEPS = 40

    def build(self, library, rng) -> None:
        photos = []
        for month in range(1, 6):
            # From fewer photos than the page holds to far more.
            for n in range(rng.choice([1, 2, 3, 5, 9])):
                photos.append(library.photo(
                    when=f"2024-{month:02d}-{n + 1:02d}T10:00:00Z",
                    sharpness=rng.uniform(20, 95), yaw=rng.choice([0, 0, 0, 45])))
        library.pinned = rng.sample(photos, 4)
        library.manual = set(rng.sample([p for p in photos if p not in library.pinned], 2))
        library.select("month", alternates=2)
        library.align()

    def listing(self, library) -> list[dict]:
        page = library.root / "out" / "contact-sheet.html"
        review.write_contact_sheet(library.conn, page, library.manual, library.pinned)
        return json.loads(page.read_text().split('id="buckets">')[1].split("</script>")[0])

    def clicks(self, listing, rng) -> list[str]:
        steps = []
        for _ in range(self.STEPS):
            bucket = rng.choice(listing)
            one = json.dumps(rng.choice(bucket["candidates"])["id"])
            steps.append(rng.choice([
                f"toggleId({one})", f"toggleId({one})", f"togglePin({one})",
                f"chooseCandidate({json.dumps(bucket['bucket'])}, {one})"]))
        return steps

    @needs_node
    @pytest.mark.parametrize("seed", range(12))
    def test_after_every_click(self, library, tmp_path, seed):
        rng = random.Random(seed)
        self.build(library, rng)
        listing = self.listing(library)
        steps = self.clicks(listing, rng)
        look = ("({states: [...byBucket.keys()].map(bucketState),"
                " file: JSON.parse(payload())})")
        shown = run_page(
            tmp_path, listing, sorted(library.manual),
            f"[{look}, ...[" + ", ".join(f"() => {s}" for s in steps)
            + f"].map(step => {{ step(); return {look}; }})]", pinned=library.pinned)

        saved = tmp_path / "saved.json"
        for step, moment in zip(["(as opened)", *steps], shown):
            saved.write_text(json.dumps(moment["file"]))
            choices = review.load_choices(saved)
            assert set(moment["file"]["rejected"]).isdisjoint(moment["file"]["pinned"])
            library.manual, library.pinned = set(choices.rejected), list(choices.pinned)
            library.select("month", alternates=2)
            for bucket, state in zip(listing, moment["states"]):
                first = (video(library, bucket["bucket"]) or [None])[0]
                on_page = [c["id"] for c in bucket["candidates"]]
                if state["empty"]:
                    assert first is None, f"{step}: called empty"
                elif state["waiting"]:
                    assert first is not None and first not in on_page, f"{step}: more to see"
                else:
                    assert first == state["pick"]["id"], f"{step}: showed another photo"

    @needs_node
    def test_a_choice_always_gets_the_photo_chosen(self, library, tmp_path):
        """Also in a bucket with a pin, which no rejection gets a photo past."""
        rng = random.Random(7)
        self.build(library, rng)
        listing = self.listing(library)
        everything = [(b["bucket"], c["id"]) for b in listing for c in b["candidates"]]
        picks = run_page(
            tmp_path, listing, sorted(library.manual),
            f"{json.dumps(everything)}.map(([b, id]) => {{ chooseCandidate(b, id);"
            " return bucketState(b).pick.id; })", pinned=library.pinned)
        assert picks == [asset for _, asset in everything]


class TestPinningOnThePage:

    CANDIDATES = [{"id": f"p{n}", "date": f"2026-01-{n + 1:02d}", "seq": n + 1,
                   "src": f"{n}.jpg"} for n in range(5)]

    def drive(self, tmp_path, steps: str, pinned=(), rejected=(), candidates=None,
              more=0, **extra):
        buckets = [{"bucket": "2026-01", "candidates": candidates or self.CANDIDATES,
                    "more": more}]
        return run_page(tmp_path, buckets, list(rejected), "(() => {" + steps + "})()",
                        pinned=list(pinned), overlays=True, **extra)

    @needs_node
    def test_a_pin_drops_nothing(self, tmp_path):
        """Choosing rejects what is ahead of the choice; those photos are gone
        from every other cadence too. A pin leaves them where they were."""
        saved = self.drive(tmp_path, "togglePin('p3'); return JSON.parse(payload());")
        assert saved == {"rejected": [], "pinned": ["p3"]}

    @needs_node
    def test_choosing_past_a_pin_leaves_the_pinned_photo_unrejected(self, tmp_path):
        saved = self.drive(tmp_path, "chooseCandidate('2026-01', 'p2');"
                           " return JSON.parse(payload());", pinned=["p1"])
        assert saved == {"rejected": [], "pinned": ["p1", "p2"]}

    @needs_node
    def test_rejecting_a_pinned_photo_unpins_it(self, tmp_path):
        saved = self.drive(tmp_path, "toggleId('p1'); return JSON.parse(payload());",
                           pinned=["p1"])
        assert saved == {"rejected": ["p1"], "pinned": []}

    @needs_node
    def test_a_pin_on_no_card_is_in_the_download_all_the_same(self, tmp_path):
        """The download replaces the file, so what the page does not carry is gone."""
        saved = self.drive(tmp_path, "togglePin('p0'); return JSON.parse(payload());",
                           pinned=["elsewhere"])
        assert saved["pinned"] == ["elsewhere", "p0"]

    @needs_node
    def test_a_pin_in_another_window_counts_as_one_here(self, tmp_path):
        """And only for a photo of the bucket being compared."""
        result = self.drive(tmp_path, """
          const win = {closed: false, sent: [], postMessage(m) { this.sent.push(m); }};
          const from = (kind, extra) => onScreenMessage({source: win, data:
            Object.assign({growUp: true, kind: kind, screen: 2}, extra || {})});
          from('ready');
          openCompare('2026-01');
          from('pin', {id: 'elsewhere'});
          const stray = [...pinned];
          from('pin', {id: 'p3'});
          return {stray: stray, pinned: [...pinned], open: comparing !== null};""", screens=2)
        assert result == {"stray": [], "pinned": ["p3"], "open": False}

    def test_the_card_has_the_button_and_the_page_the_seed(self, library):
        asset = library.photo()
        library.select()
        library.align()
        page = library.root / "out" / "contact-sheet.html"
        review.write_contact_sheet(library.conn, page, pinned=["b", asset, "a"])
        text = page.read_text()
        assert '<button type="button" class="pin">pin</button>' in text
        assert f'id="pinned-seed">{json.dumps(["b", asset, "a"])}</script>' in text

    def test_a_selection_from_before_pins_ranks_as_it_did(self, library):
        for s in (90, 80, 70):
            library.photo(sharpness=s)
        library.select()
        library.align()
        library.conn.execute("UPDATE selection SET unpinned_rank = NULL")
        page = library.root / "out" / "contact-sheet.html"
        review.write_contact_sheet(library.conn, page)
        listing = json.loads(page.read_text().split('id="buckets">')[1].split("</script>")[0])
        assert [c["unpinned"] for c in listing[0]["candidates"]] == [0, 1, 2]

    def test_the_tuner_leaves_a_pinned_photo_alone(self, library):
        """No slider can add it or drop it, so offering to would be a lie."""
        special, other = library.photo(yaw=45), library.photo(yaw=45)
        library.pinned = [special]
        library.select()
        assert on_the_rejects_page(library) == {other}


@needs_browser
def test_the_buttons_and_the_key_in_a_real_browser(library, tmp_path):
    """What stubs cannot show: that a click on the pin in a comparison is not
    also a click on the photo under it, and that a card's three buttons fit the
    size the sheet opens at. With pin added beside compare and reject, the date
    wrapped and the rank was cut off."""
    photos = [library.photo(when=f"2024-05-{n + 1:02d}T10:00:00Z", sharpness=90 - n)
              for n in range(5)]
    library.photo(when="2024-06-01T10:00:00Z")
    library.select("month")
    library.align()
    page = library.root / "out" / "contact-sheet.html"
    review.write_contact_sheet(library.conn, page)

    outcome = in_chromium(tmp_path, page, """
      await page.setViewportSize({width: 1280, height: 900});
      const saved = async () => JSON.parse(await page.inputValue('#out'));
      const cut = await page.$$eval('figcaption',
        all => all.filter(c => c.scrollWidth > c.clientWidth).length);
      const card = page.locator('figure[data-bucket="2024-05"]');

      await card.locator('.compare-open').click();
      await page.locator('#compare [data-pin]').nth(2).click();
      const compared = {saved: await saved(), label: await card.locator('.rank').textContent(),
                        closed: await page.$eval('#compare', c => c.hidden)};
      await card.locator('button.pin').click();
      const unpinned = {saved: await saved(), label: await card.locator('.rank').textContent()};
      // There is no picture behind it in this test, and so no height to click on.
      await card.locator('> img').dispatchEvent('click');
      await page.keyboard.press('p');
      return {cut, compared, unpinned, keyed: await saved()};""")

    assert outcome["cut"] == 0
    assert outcome["compared"] == {"saved": {"rejected": [], "pinned": [photos[3]]},
                                   "label": "pinned", "closed": True}
    assert outcome["unpinned"] == {"saved": {"rejected": [], "pinned": []}, "label": "#1"}
    assert outcome["keyed"] == {"rejected": [], "pinned": [photos[0]]}


def test_a_database_from_before_pins_gains_the_column(tmp_path):
    path = tmp_path / "old.sqlite"
    db.connect(path).close()
    old = sqlite3.connect(path)
    old.execute("ALTER TABLE selection DROP COLUMN unpinned_rank")
    old.commit()
    old.close()
    assert "selection.unpinned_rank" in db.migrate(_rows(sqlite3.connect(path)))


def _rows(conn: sqlite3.Connection) -> sqlite3.Connection:
    conn.row_factory = sqlite3.Row
    return conn


class TestTheCommand:

    @pytest.fixture()
    def run(self, library, monkeypatch):
        cfg = config.Config(raw={
            "paths": {"frames": "frames", "out": "out"}, "filter": library.limits,
            "score": {"w_sharpness": 1.0},
            "select": {"cadence": "week", "per_bucket": 1, "alternates": 1},
        }, root=library.root)
        monkeypatch.setattr(cli, "_open", lambda _args: (cfg, library.conn))

        def run(*argv: str) -> tuple[int, str]:
            lines: list[str] = []
            monkeypatch.setattr(cli, "log", lines.append)
            return cli.app(list(argv)), "\n".join(lines)
        return run

    def saved(self, library) -> review.Choices:
        return review.load_choices(library.root / "out" / "rejects.json")

    def test_it_reaches_a_photo_the_sheet_has_no_card_for(self, library, run):
        for n in range(6):
            library.photo(sharpness=90 - n)
        lost = library.photo("LOST.jpg", sharpness=30)
        run("select")
        assert lost not in [r[0] for r in library.conn.execute("SELECT asset_id FROM selection")]

        code, said = run("pin", "lost")
        assert code == 0 and "grow-up select && grow-up align && grow-up encode" in said
        run("select")
        assert video(library) == [lost]

    def test_the_rejections_are_still_there(self, library, run):
        a, b = library.photo("A.jpg"), library.photo("B.jpg")
        review.save_choices(library.root / "out" / "rejects.json",
                            review.Choices(frozenset({a, "x"}), ("y",)))
        run("pin", "A.jpg")
        assert self.saved(library) == review.Choices(frozenset({"x"}), ("y", a))

    def test_the_sheet_on_disk_knows_of_it_at_once(self, library, run):
        """Its download replaces the file, and would drop a pin it never saw."""
        asset = library.photo("A.jpg")
        run("pin", "A.jpg")
        page = (library.root / "out" / "contact-sheet.html").read_text()
        assert f'id="pinned-seed">["{asset}"]</script>' in page

    def test_remove(self, library, run):
        library.photo("A.jpg")
        run("pin", "A.jpg")
        assert "unpinned A.jpg" in run("pin", "--remove", "A.jpg")[1]
        assert self.saved(library).pinned == ()
        assert "is not pinned" in run("pin", "--remove", "A.jpg")[1]

    def test_a_name_that_fits_two_photos_pins_neither(self, library, run, capsys):
        ids = [library.photo("IMG_1.jpg"), library.photo("IMG_1.jpg")]
        assert run("pin", "IMG_1.jpg")[0] == 1
        said = capsys.readouterr().err
        assert all(asset in said for asset in ids)
        assert not (library.root / "out" / "rejects.json").exists()

    def test_a_pin_that_cannot_be_kept_is_reported_by_name(self, library, run):
        library.photo("GOOD.jpg")
        library.photo("BACK_OF_HEAD.jpg", detected=0)
        run("pin", "BACK_OF_HEAD.jpg")
        said = run("select")[1]
        assert "not in the video: BACK_OF_HEAD.jpg (2024-05-15)" in said


class TestFindKnowsAboutPins:

    def test_a_pin_in_the_video(self, library):
        library.photo()
        special = library.photo(yaw=45)
        library.pinned = [special]
        library.select()
        library.align()
        said = library.ask(special)
        assert "In the video, first in 2024-W20" in said
        assert "would reject it: head_turned" in said

    def test_a_pin_select_has_not_seen(self, library):
        library.photo(sharpness=90)
        special = library.photo(sharpness=80)
        library.select()
        library.pinned = [special]
        assert "not in the video yet" in library.ask(special)

    def test_a_pin_behind_a_later_one(self, library):
        first, second = library.photo("ONE.jpg"), library.photo("TWO.jpg")
        library.pinned = [first, second]
        library.select()
        library.align()
        said = library.ask(first)
        assert "TWO.jpg (2024-05-15) was pinned after it" in said
        assert "Not in the video" in said

    @pytest.mark.parametrize("photo, why", [
        ({"detected": 0}, "no eyes to align it by"), ({"when": None}, "it has no date")])
    def test_a_pin_that_cannot_be_kept(self, library, photo, why):
        special = library.photo(**photo)
        library.pinned = [special]
        library.select()
        assert why in library.ask(special)

    def test_it_offers_a_pin_wherever_one_would_work(self, library):
        photos = [library.photo(sharpness=90 - n) for n in range(6)]
        turned, faceless = library.photo(yaw=45), library.photo(detected=0)
        library.select()
        for asset in (photos[5], turned):
            assert f"`grow-up pin {asset}`" in library.ask(asset)
        assert "grow-up pin" not in library.ask(faceless)

    def test_a_photo_ranked_behind_a_pin_the_filters_reject(self, library):
        """That pin has no score to compare with."""
        lost = [library.photo(sharpness=90 - n) for n in range(6)][-1]
        library.pinned = [library.photo("SPECIAL.jpg", yaw=45)]
        library.select()
        said = library.ask(lost)
        assert "ranks 7 of 7" in said and "SPECIAL.jpg (2024-05-15), which is pinned" in said
