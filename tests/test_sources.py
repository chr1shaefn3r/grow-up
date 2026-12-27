"""Two Immich accounts, one subject.

Immich scopes face recognition per account, so a partner's photos are invisible
to this account's person id no matter how the search is phrased. The fix is to
ask again as them -- which means credentials, a person id and now every asset
carry an account with them.

The first test here is the load-bearing one: 1.0.0 shipped a config shape, and a
file written against it has to keep working untouched. Everything else in this
file is new behaviour; that one is a promise.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

from grow_up import config, db, pipeline

LEGACY_ENV = {"IMMICH_URL": "https://immich.example.com", "IMMICH_API_KEY": "legacy-key"}


def cfg(raw: dict) -> config.Config:
    return config.Config(raw=raw, root=Path("."))


class TestTheReleasedConfigStillWorks:
    """1.0.0's shape, verbatim, with nothing added."""

    RELEASED = {"immich": {"person_name": "Their Name", "person_id": "person-1"}}

    def test_it_yields_exactly_one_source(self):
        assert len(config.sources(cfg(self.RELEASED))) == 1

    def test_that_source_carries_the_legacy_person_keys(self):
        source, = config.sources(cfg(self.RELEASED))
        assert (source.person_name, source.person_id) == ("Their Name", "person-1")

    def test_it_reads_the_legacy_environment_variables(self, monkeypatch):
        for name, value in LEGACY_ENV.items():
            monkeypatch.setenv(name, value)
        source, = config.sources(cfg(self.RELEASED))
        assert source.credentials() == config.credentials()

    def test_an_empty_immich_section_still_resolves(self):
        """No person configured is a runtime error, not a parse error."""
        source, = config.sources(cfg({"immich": {}}))
        assert source.person_id == "" and source.name == config.LEGACY_SOURCE_NAME

    def test_the_legacy_name_is_fixed(self):
        """It is written into assets.source; changing it orphans every row."""
        assert config.LEGACY_SOURCE_NAME == "default"


class TestDeclaredSources:
    TWO = {"immich": {"sources": [
        {"name": "me", "person_id": "person-a"},
        {"name": "partner", "person_id": "person-b", "key_env": "IMMICH_API_KEY_PARTNER"},
    ]}}

    def test_they_are_returned_in_order(self):
        assert [s.name for s in config.sources(cfg(self.TWO))] == ["me", "partner"]

    def test_each_keeps_its_own_person(self):
        me, partner = config.sources(cfg(self.TWO))
        assert (me.person_id, partner.person_id) == ("person-a", "person-b")

    def test_unset_credentials_fall_back_to_the_defaults(self):
        me, partner = config.sources(cfg(self.TWO))
        assert me.key_env == "IMMICH_API_KEY"
        assert partner.key_env == "IMMICH_API_KEY_PARTNER"
        assert me.url_env == partner.url_env == "IMMICH_URL"

    def test_each_reads_its_own_key(self, monkeypatch):
        for name, value in LEGACY_ENV.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setenv("IMMICH_API_KEY_PARTNER", "partner-key")
        me, partner = config.sources(cfg(self.TWO))
        assert me.credentials().api_key == "legacy-key"
        assert partner.credentials().api_key == "partner-key"

    def test_a_second_server_is_allowed(self, monkeypatch):
        monkeypatch.setenv("OTHER_URL", "https://other.example.com")
        monkeypatch.setenv("OTHER_KEY", "k")
        source, = config.sources(cfg({"immich": {"sources": [
            {"name": "other", "url_env": "OTHER_URL", "key_env": "OTHER_KEY"}]}}))
        assert source.credentials().url == "https://other.example.com/api"

    def test_a_missing_variable_names_the_source(self, monkeypatch):
        monkeypatch.delenv("IMMICH_API_KEY_PARTNER", raising=False)
        _, partner = config.sources(cfg(self.TWO))
        with pytest.raises(RuntimeError, match="partner.*IMMICH_API_KEY_PARTNER"):
            partner.credentials()


class TestConfigMistakesFailLoudly:
    def test_a_nameless_source_is_rejected(self):
        with pytest.raises(RuntimeError, match="no name"):
            config.sources(cfg({"immich": {"sources": [{"person_id": "p"}]}}))

    def test_a_repeated_name_is_rejected(self):
        """Two accounts merged under one identity would look like drift forever."""
        with pytest.raises(RuntimeError, match="same name"):
            config.sources(cfg({"immich": {"sources": [
                {"name": "me", "key_env": "A"}, {"name": "me", "key_env": "B"}]}}))

    def test_reusing_one_key_for_two_sources_is_rejected(self):
        """The copy-paste mistake, and it looks exactly like the bug being fixed.

        Both blocks would index the same account, so the partner's photos are
        still missing -- with nothing on screen to say why.
        """
        with pytest.raises(RuntimeError, match="same credentials"):
            config.sources(cfg({"immich": {"sources": [
                {"name": "me", "person_id": "a"},
                {"name": "partner", "person_id": "b"}]}}))


class TestTheDatabaseUpgrade:
    # assets, exactly as 1.0.0 created it: no source column.
    RELEASED_SCHEMA = """
    CREATE TABLE assets (
        id TEXT PRIMARY KEY, local_datetime TEXT, file_created_at TEXT,
        updated_at TEXT, width INTEGER, height INTEGER, checksum TEXT,
        original_file_name TEXT, indexed_at TEXT NOT NULL
    );
    """

    def released_database(self, path: Path) -> None:
        raw = sqlite3.connect(path)
        raw.executescript(self.RELEASED_SCHEMA)
        raw.executemany(
            "INSERT INTO assets (id, indexed_at) VALUES (?, '2026-01-01T00:00:00.000Z')",
            [("a",), ("b",)])
        raw.commit()
        raw.close()

    def test_migrate_adds_the_column(self, tmp_path):
        path = tmp_path / "released.sqlite"
        self.released_database(path)
        conn = db.connect(path)
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(assets)")}
        assert "source" in columns

    def test_existing_rows_survive_the_upgrade(self, tmp_path):
        path = tmp_path / "released.sqlite"
        self.released_database(path)
        assert db.count_assets(db.connect(path)) == 2

    def test_adopting_claims_them_for_the_first_source(self, tmp_path):
        path = tmp_path / "released.sqlite"
        self.released_database(path)
        conn = db.connect(path)

        assert db.adopt_unsourced(conn, "me") == 2
        assert [r["source"] for r in conn.execute("SELECT source FROM assets")] == ["me", "me"]

    def test_adopting_twice_claims_nothing_the_second_time(self, tmp_path):
        path = tmp_path / "released.sqlite"
        self.released_database(path)
        conn = db.connect(path)

        db.adopt_unsourced(conn, "me")
        assert db.adopt_unsourced(conn, "partner") == 0

    def test_it_never_steals_a_row_that_already_has_an_owner(self, tmp_path):
        conn = db.connect(tmp_path / "fresh.sqlite")
        db.upsert_asset(conn, {**BLANK_ASSET, "id": "x", "source": "partner"})

        db.adopt_unsourced(conn, "me")
        assert conn.execute("SELECT source FROM assets").fetchone()["source"] == "partner"


BLANK_ASSET = {
    "id": "", "local_datetime": "2026-01-01T00:00:00.000Z",
    "file_created_at": None, "updated_at": None, "width": None, "height": None,
    "checksum": None, "original_file_name": None,
}


class TestStagesStayInTheirOwnAccount:
    """The defect this guards: asking account A about account B's asset.

    Immich answers 404 for an id the key cannot see, so getting this wrong turns
    into a stage that fails on exactly the other account's half of the library.
    """

    @pytest.fixture()
    def conn(self, tmp_path):
        conn = db.connect(tmp_path / "t.sqlite")
        for asset_id, source in (("a1", "me"), ("a2", "me"), ("b1", "partner")):
            db.upsert_asset(conn, {**BLANK_ASSET, "id": asset_id, "source": source})
        return conn

    def pending_faces(self, conn, source):
        where, params = pipeline._source_clause(source)
        return [r[0] for r in conn.execute(
            "SELECT a.id FROM assets a LEFT JOIN faces f ON f.asset_id = a.id"
            " WHERE f.asset_id IS NULL" + where + " ORDER BY a.id", params)]

    def test_a_source_sees_only_its_own_assets(self, conn):
        assert self.pending_faces(conn, "me") == ["a1", "a2"]
        assert self.pending_faces(conn, "partner") == ["b1"]

    def test_no_source_means_the_whole_library(self, conn):
        assert self.pending_faces(conn, None) == ["a1", "a2", "b1"]

    def test_pending_counts_can_be_narrowed(self, conn):
        assert pipeline.pending_counts(conn, "me")["faces"] == 2
        assert pipeline.pending_counts(conn, "partner")["faces"] == 1
        assert pipeline.pending_counts(conn)["faces"] == 3

    def test_indexing_stamps_the_account(self, tmp_path):
        conn = db.connect(tmp_path / "i.sqlite")

        async def go():
            await pipeline.stage_index(
                FakeSearch(["p1", "p2"]), conn, "person-b",
                pipeline.Watermark(None, "full"), 1000, lambda _: None, "partner")

        asyncio.run(go())
        assert {r["source"] for r in conn.execute("SELECT source FROM assets")} == {"partner"}

    def test_reindexing_moves_an_asset_to_its_current_account(self, tmp_path):
        """Renaming a source re-indexes it; the rows have to follow."""
        conn = db.connect(tmp_path / "i.sqlite")
        db.upsert_asset(conn, {**BLANK_ASSET, "id": "p1", "source": "old-name"})

        async def go():
            await pipeline.stage_index(
                FakeSearch(["p1"]), conn, "person-b",
                pipeline.Watermark(None, "full"), 1000, lambda _: None, "new-name")

        asyncio.run(go())
        assert conn.execute("SELECT source FROM assets").fetchone()["source"] == "new-name"


class FakeSearch:
    """Just enough client for stage_index: it only calls search_assets."""

    def __init__(self, ids: list[str]):
        self.ids = ids

    async def search_assets(self, person_id, updated_after=None, page_size=1000):
        for asset_id in self.ids:
            yield {"id": asset_id, "localDateTime": "2026-01-01T00:00:00.000Z",
                   "fileCreatedAt": "2026-01-01T00:00:00.000Z", "updatedAt": None,
                   "checksum": None, "originalFileName": f"{asset_id}.jpg"}


class TestSplittingASample:
    """`trial -n 100` must measure a hundred photos, not a hundred per account.

    The projection multiplies a measured per-item cost by the whole workload, so
    a sample that is quietly twice the requested size makes the estimate wrong
    with nothing on screen to reveal it.
    """

    def test_the_shares_add_up_to_the_limit(self):
        assert sum(pipeline.split_limit(100, [500, 500])) == 100
        assert sum(pipeline.split_limit(100, [900, 100])) == 100
        assert sum(pipeline.split_limit(7, [10, 10, 10])) == 7

    def test_it_follows_how_much_each_has_pending(self):
        assert pipeline.split_limit(100, [900, 100]) == [90, 10]

    def test_nobody_is_asked_for_more_than_they_have(self):
        shares = pipeline.split_limit(100, [4, 500])
        assert shares[0] <= 4
        assert sum(shares) == 100

    def test_a_limit_larger_than_the_work_asks_only_for_the_work(self):
        assert pipeline.split_limit(500, [4, 6]) == [4, 6]

    def test_an_idle_library_splits_evenly_rather_than_dividing_by_zero(self):
        assert pipeline.split_limit(10, [0, 0]) == [5, 5]

    def test_one_account_gets_the_whole_limit(self):
        assert pipeline.split_limit(100, [900]) == [100]

    def test_no_accounts_is_not_an_error(self):
        assert pipeline.split_limit(100, []) == []


class TestWatermarksAreIndependentPerAccount:
    """Two accounts means two person records, and sync_state is already keyed on
    person id -- so this is an assertion that nothing needs to change, which is
    exactly the kind of claim that rots silently."""

    @pytest.fixture()
    def conn(self, tmp_path):
        return db.connect(tmp_path / "w.sqlite")

    def test_each_person_keeps_its_own_watermark(self, conn):
        started = db.now_utc()
        run_a = db.start_run(conn, "person-a", started, None, "full: first run")
        db.commit_watermark(conn, run_a, "person-a", started, 10, 10)

        assert db.get_sync_state(conn, "person-a") is not None
        assert db.get_sync_state(conn, "person-b") is None

    def test_advancing_one_leaves_the_other_alone(self, conn):
        first = db.now_utc()
        db.commit_watermark(
            conn, db.start_run(conn, "person-a", first, None, "full"), "person-a",
            first, 10, 10)
        before = db.get_sync_state(conn, "person-a").watermark

        later = first + db.SKEW_MARGIN * 100
        db.commit_watermark(
            conn, db.start_run(conn, "person-b", later, None, "full"), "person-b",
            later, 3, 3)

        assert db.get_sync_state(conn, "person-a").watermark == before
        assert db.get_sync_state(conn, "person-b").watermark != before

    def test_drift_is_measured_per_person(self, conn):
        """One account gaining photos must not make the other look drifted."""
        assert pipeline.detect_drift(stored_count=10, current_count=20, newly_indexed=2)
        assert not pipeline.detect_drift(stored_count=10, current_count=12, newly_indexed=2)


class TestEveryMissingVariableIsNamedAtOnce:
    """Setting up two accounts is when the reader is least sure what the whole
    list of variables should be, and it used to be revealed one account at a
    time: set the first account's two, re-run, discover the second's.
    """

    TWO = {"immich": {"sources": [
        {"name": "me", "person_id": "person-a"},
        {"name": "her", "person_id": "person-b", "key_env": "IMMICH_API_KEY_PARTNER"},
    ]}}

    def clear(self, monkeypatch, *names):
        for name in names:
            monkeypatch.delenv(name, raising=False)

    def test_one_message_carries_every_account_and_every_variable(self, monkeypatch):
        self.clear(monkeypatch, "IMMICH_URL", "IMMICH_API_KEY", "IMMICH_API_KEY_PARTNER")
        sources = config.sources(cfg(self.TWO))

        with pytest.raises(RuntimeError) as caught:
            config.check_credentials(sources)

        message = str(caught.value)
        for expected in ("me", "her", "IMMICH_URL", "IMMICH_API_KEY",
                         "IMMICH_API_KEY_PARTNER"):
            assert expected in message, f"{expected!r} missing from:\n{message}"

    def test_the_second_account_is_named_before_the_first_is_fixed(self, monkeypatch):
        """The actual complaint: the report must not stop at the first account."""
        self.clear(monkeypatch, "IMMICH_URL", "IMMICH_API_KEY", "IMMICH_API_KEY_PARTNER")

        with pytest.raises(RuntimeError, match="IMMICH_API_KEY_PARTNER"):
            config.check_credentials(config.sources(cfg(self.TWO)))

    def test_one_account_short_keeps_the_message_it_always_had(self, monkeypatch):
        """Only the genuinely new case gets the longer form; a single-account
        setup is the overwhelming majority and its output should not change."""
        monkeypatch.setenv("IMMICH_URL", "https://immich.example.com")
        monkeypatch.setenv("IMMICH_API_KEY", "k")
        self.clear(monkeypatch, "IMMICH_API_KEY_PARTNER")

        with pytest.raises(RuntimeError) as caught:
            config.check_credentials(config.sources(cfg(self.TWO)))

        message = str(caught.value)
        assert message == ("missing environment variable(s) for source 'her': "
                           "IMMICH_API_KEY_PARTNER")

    def test_a_complete_environment_raises_nothing(self, monkeypatch):
        monkeypatch.setenv("IMMICH_URL", "https://immich.example.com")
        monkeypatch.setenv("IMMICH_API_KEY", "k")
        monkeypatch.setenv("IMMICH_API_KEY_PARTNER", "k2")
        config.check_credentials(config.sources(cfg(self.TWO)))

    def test_a_shared_variable_is_reported_against_both_accounts(self, monkeypatch):
        """`her` inherits the default URL, so an unset IMMICH_URL is her problem
        too -- and a reader fixing only what is listed under `me` would re-run
        into the same wall."""
        self.clear(monkeypatch, "IMMICH_URL", "IMMICH_API_KEY", "IMMICH_API_KEY_PARTNER")

        with pytest.raises(RuntimeError) as caught:
            config.check_credentials(config.sources(cfg(self.TWO)))

        lines = str(caught.value).splitlines()
        hers = next(line for line in lines if "'her'" in line)
        assert "IMMICH_URL" in hers

    def test_it_runs_before_any_account_is_contacted(self, monkeypatch):
        """It is the first thing preflight does, so a variable that is not set
        is reported without a single request going out."""
        from grow_up import cli

        self.clear(monkeypatch, "IMMICH_URL", "IMMICH_API_KEY", "IMMICH_API_KEY_PARTNER")
        monkeypatch.setattr(cli, "_client", lambda *a, **k: pytest.fail(
            "a client was built before the environment was checked"))

        with pytest.raises(RuntimeError, match="IMMICH_API_KEY_PARTNER"):
            asyncio.run(cli.preflight_all(cfg(self.TWO), config.sources(cfg(self.TWO))))

    def test_status_still_works_with_no_credentials_at_all(self, monkeypatch, tmp_path):
        """The check belongs to the stages that talk to Immich. `status` reads
        the manifest, and putting the check where every command shares it would
        have made an offline report demand an API key."""
        from grow_up import cli

        self.clear(monkeypatch, "IMMICH_URL", "IMMICH_API_KEY", "IMMICH_API_KEY_PARTNER")
        db.connect(tmp_path / "g.sqlite").close()
        (tmp_path / "config.toml").write_text(
            '[paths]\ndb = "g.sqlite"\nout = "out"\n'
            '[[immich.sources]]\nname = "me"\n'
            '[[immich.sources]]\nname = "her"\nkey_env = "IMMICH_API_KEY_PARTNER"\n')

        assert cli.app(["--config", str(tmp_path / "config.toml"), "status"]) == 0


class TestABadAddressIsNamedBeforeAnyRequest:
    """Reported by a first-time user on Windows: `grow-up index` answered
    "GET /server/ping -> UnsupportedProtocol: Request URL is missing an 'http://'
    or 'https://' protocol" -- httpx's words, naming neither the variable nor
    what it held, after four retries with backoff. The address is now checked
    with the other variables, before any request, and the message says what to
    write instead."""

    def problem(self, monkeypatch, url: str, key: str = "k") -> str:
        monkeypatch.setenv("IMMICH_URL", url)
        monkeypatch.setenv("IMMICH_API_KEY", key)
        with pytest.raises(RuntimeError) as caught:
            config.check_credentials(config.sources(cfg({})))
        return str(caught.value)

    @pytest.mark.parametrize("url, suggested", [
        ("localhost:2283", "http://localhost:2283"),
        ("192.168.1.5:2283/", "http://192.168.1.5:2283"),
        ("//localhost:2283", "http://localhost:2283"),
        ("http//localhost:2283", "http://localhost:2283"),
        ("http:/localhost:2283", "http://localhost:2283"),
    ])
    def test_a_missing_scheme_is_named_with_the_address_to_use(self, monkeypatch,
                                                               url, suggested):
        message = self.problem(monkeypatch, url)
        assert message.startswith(f"IMMICH_URL is {url}, which has no http://")
        assert message.endswith(f"such as {suggested}")

    @pytest.mark.parametrize("url", ['"http://localhost:2283"', "'http://localhost:2283'",
                                     '"localhost:2283"'])
    def test_quote_marks_from_windows_cmd_are_named_as_the_cause(self, monkeypatch, url):
        """`set IMMICH_URL="http://..."` in cmd keeps the quotes, and httpx then
        says the scheme is missing while it is plainly there. The fix offered is
        a whole line that works, scheme included."""
        message = self.problem(monkeypatch, url)
        assert "quote marks included" in message
        assert message.endswith("set IMMICH_URL=http://localhost:2283")

    @pytest.mark.parametrize("url", ["ftp://x", "http://", "http://localhost:22a3"])
    def test_anything_else_that_is_not_a_web_address_is_refused(self, monkeypatch, url):
        assert "which is not a web address" in self.problem(monkeypatch, url)

    def test_a_quoted_key_is_named_without_being_printed(self, monkeypatch):
        """The message is printed and gets pasted into bug reports."""
        message = self.problem(monkeypatch, "http://localhost:2283", '"s3cr3t-key"')
        assert message.startswith("IMMICH_API_KEY has quote marks around it")
        assert "s3cr3t" not in message

    @pytest.mark.parametrize("url", ["http://localhost:2283", "https://immich.example.com/",
                                     "https://immich.example.com/api", " http://nas:2283 "])
    def test_a_working_address_passes_untouched(self, monkeypatch, url):
        monkeypatch.setenv("IMMICH_URL", url)
        monkeypatch.setenv("IMMICH_API_KEY", "k")
        config.check_credentials(config.sources(cfg({})))
        assert config.credentials().url == url.strip().rstrip("/").removesuffix("/api") + "/api"

    def test_stray_spaces_from_the_shell_are_not_part_of_the_key(self, monkeypatch):
        monkeypatch.setenv("IMMICH_URL", "http://localhost:2283")
        monkeypatch.setenv("IMMICH_API_KEY", "abc ")
        assert config.credentials().api_key == "abc"

    def test_building_credentials_any_other_way_says_the_same(self, monkeypatch):
        """Not every path goes through check_credentials first; none may reach
        httpx with an address it will refuse."""
        monkeypatch.setenv("IMMICH_URL", "localhost:2283")
        monkeypatch.setenv("IMMICH_API_KEY", "k")
        with pytest.raises(RuntimeError, match="IMMICH_URL is localhost:2283, which has no"):
            config.credentials()

    def test_a_bad_address_and_another_accounts_missing_key_come_together(self, monkeypatch):
        """Everything wrong with the environment in one message, as for the
        missing variables -- a second run should not reveal a second problem."""
        monkeypatch.setenv("IMMICH_URL", "localhost:2283")
        monkeypatch.setenv("IMMICH_API_KEY", "k")
        monkeypatch.delenv("IMMICH_API_KEY_PARTNER", raising=False)
        with pytest.raises(RuntimeError) as caught:
            config.check_credentials(config.sources(cfg(TestEveryMissingVariableIsNamedAtOnce.TWO)))
        message = str(caught.value)
        assert "IMMICH_API_KEY_PARTNER" in message
        assert message.count("IMMICH_URL is localhost:2283") == 1, (
            "one variable shared by both accounts is one fix, so it is said once")

    def test_index_says_so_without_contacting_immich(self, monkeypatch, tmp_path, capsys):
        """The reported command, end to end: the message the user sees, and no
        request -- so no retries to sit through first."""
        from grow_up import cli

        monkeypatch.setenv("IMMICH_URL", "192.168.1.5:2283")
        monkeypatch.setenv("IMMICH_API_KEY", "k")
        monkeypatch.setattr(cli, "_client", lambda *a, **k: pytest.fail(
            "a client was built before the address was checked"))
        (tmp_path / "config.toml").write_text(
            '[paths]\ndb = "g.sqlite"\nout = "out"\n[immich]\nperson_name = "Kid"\n')

        assert cli.app(["--config", str(tmp_path / "config.toml"), "index"]) == 1
        err = capsys.readouterr().err
        assert "error: IMMICH_URL is 192.168.1.5:2283, which has no http:// or https://" in err
        assert "such as http://192.168.1.5:2283" in err
        assert "UnsupportedProtocol" not in err


class TestHowManyRunnerUpsArePrepared:
    """`[select] alternates` decides how many replacements the contact sheet can
    offer, and every one of them costs a warp in `align`."""

    def test_four_are_prepared_by_default(self, monkeypatch, tmp_path):
        """Four, so a bucket whose first three replacements are also poor still
        has something to promote without a re-run. The fifth warp per bucket is
        what it costs, and the tray splits the row between however many there
        are rather than growing."""
        from grow_up import cli

        seen = {}
        monkeypatch.setattr(cli.select, "select_frames",
                            lambda conn, cadence, per_bucket, alternates, pinned: (
                                seen.update(alternates=alternates), 0)[1])
        monkeypatch.setattr(cli.select, "apply_filters", lambda *a, **k: (0, 0))
        monkeypatch.setattr(cli.pipeline, "report_rejects", lambda *a, **k: None)

        conn = db.connect(tmp_path / "t.sqlite")
        cli._select_frames(cfg({"paths": {"out": "out"}}), conn)
        assert seen["alternates"] == 4

    def test_the_config_example_matches_the_code(self):
        """The two defaults drifting would make the documented behaviour a lie
        for anyone who never copied the example file."""
        import re
        from pathlib import Path

        example = (Path(__file__).resolve().parent.parent / "config.example.toml").read_text()
        documented = int(re.search(r"^alternates = (\d+)", example, re.M).group(1))

        source = (Path(__file__).resolve().parent.parent
                  / "src" / "grow_up" / "cli.py").read_text()
        in_code = int(re.search(r'"select", "alternates", (\d+)', source).group(1))
        assert documented == in_code
