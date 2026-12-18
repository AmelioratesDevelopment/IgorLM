#!/usr/bin/env python3
"""Tests for igorlm/release/state.py and igorlm/release/state_guard.py (feature_release_updates
FR-8, FR-16, NFR-10; Task 2.7).

  * T-20  rollback across a state_schema rise is refused (`state-schema`) without a restore,
          allowed with one, and the restored files equal the snapshot;
  * T-29  the snapshot holds the config dir and the state dir's small files, and leaves out
          the release token, ledger.jsonl, run-*.out, search-*.out, *.html, large files and
          backups/ itself;
  * T-30  a snapshot is taken only when the new state_schema is higher;
  * T-34  release-state.json is written atomically (no temp file left, never partial) and a
          truncated or malformed one reads as unknown (None), never as a guess;
  * record_activation keeps current/previous/history; record_check keeps the newest
    `published` per channel (anti-replay memory).

Real files in temporary directories only.

Run: python3 tests/test_release_state.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_fixture import ROOT  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.release import state, state_guard  # noqa: E402


def write(path: str, data: bytes | str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data.encode() if isinstance(data, str) else data)


def user_dirs(tmp: str) -> tuple[str, str]:
    """A config and a state dir as a user has them."""
    config, st = os.path.join(tmp, "config"), os.path.join(tmp, "state")
    write(os.path.join(config, "backends.toml"), "[x]\n")
    write(os.path.join(config, "release-channel.json"), '{"channel": "pilot"}')
    write(os.path.join(config, "sub", "models.json"), "{}")
    write(os.path.join(config, "release-token"), "secret\n")
    write(os.path.join(st, "install.json"), '{"root": "/x"}')
    write(os.path.join(st, "model-overrides.json"), "{}")
    write(os.path.join(st, "ledger.jsonl"), "{}\n")
    write(os.path.join(st, "run-abc.out"), "out")
    write(os.path.join(st, "search-abc.out"), "out")
    write(os.path.join(st, "report.html"), "<html>")
    write(os.path.join(st, "big.json"), b"x" * (state_guard.SMALL_FILE_MAX + 1))
    write(os.path.join(st, "bench", "runs", "r1.json"), "{}")
    write(os.path.join(st, "backups", "pre-0.9.3", "state", "old.json"), "{}")
    return config, st


def t29_the_snapshot_set_is_exact():
    with tempfile.TemporaryDirectory() as tmp:
        config, st = user_dirs(tmp)
        got = state_guard.snapshot_files(config, st)
        assert got == ["config/backends.toml", "config/release-channel.json",
                       "config/sub/models.json", "state/install.json",
                       "state/model-overrides.json"], got


def t30_a_snapshot_only_when_the_new_schema_is_higher():
    assert state_guard.needs_snapshot(1, 2)
    assert not state_guard.needs_snapshot(2, 2)
    assert not state_guard.needs_snapshot(3, 2)
    with tempfile.TemporaryDirectory() as tmp:
        config, st = user_dirs(tmp)
        assert state_guard.take(config, st, "0.9.4", current_schema=2, new_schema=2) is None
        assert not os.path.exists(state_guard.snapshot_dir(st, "0.9.4"))
        dest = state_guard.take(config, st, "0.9.4", current_schema=1, new_schema=2)
        assert dest == state_guard.snapshot_dir(st, "0.9.4")
        assert os.path.isfile(os.path.join(dest, "config", "sub", "models.json"))
        assert not os.path.exists(os.path.join(dest, "state", "ledger.jsonl"))


def t20_rollback_across_a_schema_rise_needs_the_restore():
    with tempfile.TemporaryDirectory() as tmp:
        config, st = user_dirs(tmp)
        snap = state_guard.take(config, st, "0.9.4", current_schema=1, new_schema=2)
        why = state_guard.rollback_refusal(2, 1, restore=False, snapshot=snap)
        assert why is not None and why.reason == "state-schema", why
        assert "--restore-state" in why.message, why.message
        assert state_guard.rollback_refusal(2, 1, restore=True, snapshot=snap) is None
        assert state_guard.rollback_refusal(1, 1, restore=False, snapshot=None) is None
        assert state_guard.rollback_refusal(1, 2, restore=False, snapshot=None) is None
        missing = state_guard.rollback_refusal(2, 1, restore=True,
                                               snapshot=os.path.join(tmp, "absent"))
        assert missing is not None and missing.reason == "no-snapshot", missing


def t20_the_restore_puts_back_exactly_the_snapshot():
    with tempfile.TemporaryDirectory() as tmp:
        config, st = user_dirs(tmp)
        snap = state_guard.take(config, st, "0.9.4", current_schema=1, new_schema=2)
        write(os.path.join(config, "backends.toml"), "[changed by 0.9.4]\n")
        write(os.path.join(st, "install.json"), '{"root": "new"}')
        write(os.path.join(st, "ledger.jsonl"), "{}\n{}\n")
        restored = state_guard.restore(snap, config, st)
        assert sorted(restored) == state_guard.snapshot_files(config, st), restored
        for rel in restored:
            side, _, path = rel.partition("/")
            live = os.path.join(config if side == "config" else st, path)
            with open(live, "rb") as a, open(os.path.join(snap, rel), "rb") as b:
                assert a.read() == b.read(), rel
        with open(os.path.join(st, "ledger.jsonl")) as f:
            assert f.read() == "{}\n{}\n", "the restore touched an excluded file"


def t34_the_state_file_is_written_atomically():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "release-state.json")
        st = state.ReleaseState(current="0.9.4", previous="0.9.3")
        state.save(path, st)
        assert os.listdir(tmp) == ["release-state.json"], os.listdir(tmp)
        assert state.load(path) == st
        if os.name != "nt":
            assert os.stat(path).st_mode & 0o077 == 0, oct(os.stat(path).st_mode)


def t34_a_truncated_or_malformed_state_reads_as_unknown():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "release-state.json")
        assert state.load(path) == state.ReleaseState(), "a missing file is a fresh state"
        for bad in ('{"current": "0.9', "[]", '{"current": 5}', '{"seen": {"pilot": 1}}',
                    '{"schema": 99}', b"\xff\xfe"):
            write(path, bad)
            assert state.load(path) is None, bad


def t_record_activation_and_check():
    st = state.ReleaseState(current="0.9.3", previous="0.9.2")
    st = state.record_activation(st, new="0.9.4", old="0.9.3", when="2026-11-23T12:00:00Z",
                                 how="update")
    assert (st.current, st.previous) == ("0.9.4", "0.9.3")
    assert st.history[-1] == {"at": "2026-11-23T12:00:00Z", "from": "0.9.3", "to": "0.9.4",
                              "how": "update"}, st.history
    st = state.record_check(st, "pilot", published="2026-11-23T12:00:00Z",
                            answer="available 0.9.5", when="2026-11-23T13:00:00Z")
    st = state.record_check(st, "pilot", published="2026-11-20T00:00:00Z",
                            answer="refused replay", when="2026-11-23T14:00:00Z")
    assert st.seen == {"pilot": "2026-11-23T12:00:00Z"}, st.seen
    assert st.last_check == {"at": "2026-11-23T14:00:00Z", "channel": "pilot",
                             "answer": "refused replay"}, st.last_check
    many = st
    for i in range(state.HISTORY_MAX + 5):
        many = state.record_activation(many, new=f"1.0.{i}", old="x", when="t", how="update")
    assert len(many.history) == state.HISTORY_MAX


def t20_undoing_a_restore_removes_the_files_only_the_snapshot_had():
    """Phase 2's note: a failed rollback's undo puts the live settings back; a file the restore
    created (in the snapshot, not live before) is removed, not left behind."""
    with tempfile.TemporaryDirectory() as tmp:
        config, st = user_dirs(tmp)
        write(os.path.join(config, "old-only.json"), "{}")
        snap = state_guard.take(config, st, "0.9.4", current_schema=1, new_schema=2)
        os.remove(os.path.join(config, "old-only.json"))
        write(os.path.join(config, "new-only.json"), '{"made": "by 0.9.4"}')
        kept = state_guard.copy_live(config, st, os.path.join(tmp, "kept"))
        restored = state_guard.restore(snap, config, st)
        assert os.path.exists(os.path.join(config, "old-only.json"))
        state_guard.undo_restore(kept, restored, config, st)
        assert not os.path.exists(os.path.join(config, "old-only.json")), "a restored file stayed"
        with open(os.path.join(config, "new-only.json")) as f:
            assert "0.9.4" in f.read()
        live = state_guard.snapshot_files(config, st)
        assert "config/new-only.json" in live and "config/old-only.json" not in live, live


if __name__ == "__main__":
    fx.run([t29_the_snapshot_set_is_exact, t30_a_snapshot_only_when_the_new_schema_is_higher,
            t20_rollback_across_a_schema_rise_needs_the_restore,
            t20_the_restore_puts_back_exactly_the_snapshot,
            t20_undoing_a_restore_removes_the_files_only_the_snapshot_had,
            t34_the_state_file_is_written_atomically,
            t34_a_truncated_or_malformed_state_reads_as_unknown,
            t_record_activation_and_check])
