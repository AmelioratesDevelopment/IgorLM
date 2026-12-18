#!/usr/bin/env python3
"""Tests for igorlm/gate_journal.py — the one journal between the daemon and the gates.

The daemon writes `cite` records (ranges an answer cited and the server verified) and
`grant` records (an IgorLM call failed on these paths); the Read gate writes `deny` records
(the insist escape). The gates read the tail. Pinned (feature_igorlm_share_boost Phase A):

  T-A1  append and tail round trip, mode 0600, a partial last line skipped,
  T-A2  rotation at 512 KB; a reader still sees a record written before it, through `.1`,
  T-A3  cited_covers: slack ±20 lines, a 30-minute window, realpath through a symlink,
  EC-A5 a symlinked path against a cite on the realpath,
  EC-A6 corrupt or partial lines and a missing journal never raise,
  plus has_grant (a directory or glob root covers the files under it, 10 minutes) and
  denied_recently (the same key within 120 s).

Every fixture is a real temp state directory. Nothing is mocked.

Run: python3 tests/test_gate_journal.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import gate_journal as gj  # noqa: E402

NOW = 1_800_000_000.0


def _kinds(records):
    return [r["k"] for r in records]


def t_a1_append_and_tail_round_trip_and_a_partial_line_is_skipped():
    """T-A1 (NFR-4): records come back in order; the file is 0600; a torn last line (a
    writer cut mid-record) is ignored."""
    with tempfile.TemporaryDirectory() as d:
        gj.write([gj.record(gj.CITE, "/x/a.py", 1, 5, now=NOW),
                  gj.record(gj.GRANT, "/x", now=NOW + 1)], state=d)
        gj.write([gj.record(gj.DENY, "/x/b.py", session="s1", key="k1", now=NOW + 2)], state=d)
        path = gj.journal_path(d)
        assert os.stat(path).st_mode & 0o777 == 0o600, oct(os.stat(path).st_mode)
        with open(path, "ab") as f:
            f.write(b'{"t": 1, "k": "ci')
        recs = gj.tail_records(d)
        assert _kinds(recs) == ["cite", "grant", "deny"], recs
        cite = recs[0]
        assert (cite["p"], cite["a"], cite["b"]) == ("/x/a.py", 1, 5), cite
        assert (recs[2]["s"], recs[2]["h"]) == ("s1", "k1"), recs[2]
        assert "a" not in recs[1] and "s" not in recs[1], "absent fields are not written"


def t_a2_rotation_keeps_a_recent_record_visible_through_dot_1():
    """T-A2 (NFR-4): the journal rotates to `.1` once it reaches 512 KB; a cite written
    just before the rotation is still found by a reader of the last 128 KB."""
    with tempfile.TemporaryDirectory() as d:
        one = gj.record(gj.GRANT, "/filler/000000", now=NOW)
        size = len(json.dumps(one, separators=(",", ":"))) + 1
        gj.write([one] * ((gj.ROTATE_BYTES - 4 * size) // size), state=d)
        gj.write([gj.record(gj.CITE, "/x/a.py", 10, 20, now=NOW)], state=d)
        assert not os.path.exists(gj.journal_path(d) + ".1"), "still under 512 KB"
        while not os.path.exists(gj.journal_path(d) + ".1"):
            gj.write([one], state=d)
        gj.write([gj.record(gj.GRANT, "/after", now=NOW)], state=d)
        assert os.path.getsize(gj.journal_path(d)) < 1000, "a fresh journal after rotation"
        recs = gj.tail_records(d)
        assert gj.cited_covers(recs, "/x/a.py", 10, 20, NOW), "the cite crossed the rotation"
        assert recs[-1]["p"] == "/after", recs[-1]
        assert len(recs) <= gj.TAIL_BYTES // size + 2, "the tail is bounded"


def t_a3_cited_covers_slack_window_and_symlinks():
    """T-A3 and EC-A5 (FR-8): a range within ±20 lines of a cite from the last 30 minutes is
    covered; 21 lines out or 31 minutes old is not; a symlink resolves to the cited file."""
    with tempfile.TemporaryDirectory() as d:
        real = os.path.join(d, "real.c")
        with open(real, "w") as f:
            f.write("x\n")
        link = os.path.join(d, "link.c")
        os.symlink(real, link)
        recs = [gj.record(gj.CITE, real, 100, 150, now=NOW - 600)]
        assert gj.cited_covers(recs, real, 80, 170, NOW), "inside the ±20 slack"
        assert not gj.cited_covers(recs, real, 79, 150, NOW), "21 lines before the cite"
        assert not gj.cited_covers(recs, real, 100, 171, NOW), "21 lines after the cite"
        assert gj.cited_covers(recs, link, 100, 150, NOW), "a symlink resolves (EC-A5)"
        assert not gj.cited_covers(recs, os.path.join(d, "other.c"), 100, 150, NOW)
        old = [gj.record(gj.CITE, real, 100, 150, now=NOW - 31 * 60)]
        assert not gj.cited_covers(old, real, 100, 150, NOW), "31 minutes old"
        via_link = [gj.record(gj.CITE, link, 1, 9, now=NOW)]
        assert via_link[0]["p"] == real, "records hold the realpath"


def t_a3b_grants_cover_files_under_a_directory_or_glob_root_for_ten_minutes():
    """FR-8 (c): a grant on a file, a directory or a glob's static root covers the files
    under it for 10 minutes (EC-B8's 9 vs 11 minutes)."""
    with tempfile.TemporaryDirectory() as d:
        sub = os.path.join(d, "src")
        os.makedirs(sub)
        f = os.path.join(sub, "a.c")
        recs = [gj.record(gj.GRANT, gj.grant_root(sub), now=NOW - 9 * 60)]
        assert gj.has_grant(recs, f, NOW), "a directory grant covers its files"
        assert not gj.has_grant(recs, os.path.join(d, "srcx", "a.c"), NOW), "a prefix is not a dir"
        assert not gj.has_grant([gj.record(gj.GRANT, sub, now=NOW - 11 * 60)], f, NOW)
        glob_root = gj.grant_root(os.path.join(sub, "**", "*.c"))
        assert glob_root == os.path.realpath(sub), glob_root
        assert gj.has_grant([gj.record(gj.GRANT, glob_root, now=NOW)], f, NOW)


def t_a3c_denied_recently_matches_the_key_within_two_minutes():
    """FR-8 (d): the insist escape is the same key within 120 s."""
    recs = [gj.record(gj.DENY, "/x/a.py", session="s", key="abc", now=NOW - 30)]
    assert gj.denied_recently(recs, "abc", NOW)
    assert not gj.denied_recently(recs, "abd", NOW), "another input"
    assert not gj.denied_recently(recs, "abc", NOW + 100), "121 s later"
    twin = [gj.record(gj.DENY, "/x/a.py", session="s", key="abc", now=NOW - 0.2)]
    assert not gj.denied_recently(twin, "abc", NOW), "a parallel twin is not a repeat (EC-A8)"
    a = gj.input_key("s", "/x/a.py", 100, 300)
    assert a == gj.input_key("s", "/x/a.py", 100, 300) and len(a) == 16
    assert a != gj.input_key("s", "/x/a.py", 101, 300) != gj.input_key("t", "/x/a.py", 100, 300)


def ec_a6_corrupt_lines_and_a_missing_journal_never_raise():
    """EC-A6 (NFR-4): junk lines, non-object JSON and records missing fields are skipped; a
    missing journal is no records; an unreadable one is None (the gates then allow)."""
    with tempfile.TemporaryDirectory() as d:
        assert gj.tail_records(d) == []
        os.makedirs(d, exist_ok=True)
        with open(gj.journal_path(d), "w") as f:
            f.write("garbage\n[1,2]\n{\"k\": \"cite\"}\n\x00\x01\n")
            f.write(json.dumps(gj.record(gj.GRANT, "/ok", now=NOW)) + "\n")
        recs = gj.tail_records(d)
        assert _kinds(recs) == ["grant"], recs
        assert not gj.cited_covers(recs, "/ok", 1, 2, NOW)
        os.chmod(gj.journal_path(d), 0)
        try:
            if os.geteuid() != 0:
                assert gj.tail_records(d) is None, "unreadable is None, not []"
        finally:
            os.chmod(gj.journal_path(d), 0o600)
    with tempfile.TemporaryDirectory() as d:
        with open(gj.journal_path(d) + ".1", "w") as f:       # rotated, current not yet made
            f.write(json.dumps(gj.record(gj.CITE, "/r.c", 1, 2, now=NOW)) + "\n")
        assert _kinds(gj.tail_records(d)) == ["cite"]


def t_a1b_a_failed_write_raises_oserror():
    """The writer raises OSError when the state dir cannot be written (the Read gate then
    allows, EC-A7); the daemon's best-effort wrapper never raises."""
    with tempfile.TemporaryDirectory() as d:
        blocker = os.path.join(d, "file")
        with open(blocker, "w") as f:
            f.write("x")
        try:
            gj.write([gj.record(gj.GRANT, "/x", now=NOW)], state=os.path.join(blocker, "st"))
        except OSError:
            pass
        else:
            raise AssertionError("a write into an unusable state dir must raise OSError")
        gj.write_quietly([gj.record(gj.GRANT, "/x", now=NOW)], state=os.path.join(blocker, "s"))


TESTS = [t_a1_append_and_tail_round_trip_and_a_partial_line_is_skipped,
         t_a2_rotation_keeps_a_recent_record_visible_through_dot_1,
         t_a3_cited_covers_slack_window_and_symlinks,
         t_a3b_grants_cover_files_under_a_directory_or_glob_root_for_ten_minutes,
         t_a3c_denied_recently_matches_the_key_within_two_minutes,
         ec_a6_corrupt_lines_and_a_missing_journal_never_raise,
         t_a1b_a_failed_write_raises_oserror]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
