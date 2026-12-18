#!/usr/bin/env python3
"""Tests for igorlm/setting.py — the ONE enforcement site of "state file > env > default".

feature_offset_gaps_phase5 (T-07): routing mode, the footer mode and the view-gate
threshold are daemon-wide settings a person changes without a restart. They share one
precedence rule, one way to refuse garbage (fall to the next source, say so in a note, never
raise) and one atomic write. Pinned here: the precedence and the notes, the integer
validator, the atomic write and its refusal of a bad value, a path given as a callable
(read at call time, so a test that re-points a module's file is honoured), and that
routing_mode.read_mode, now a Setting, answers exactly as it did.

Real temp files; nothing is mocked.

Run: python3 tests/test_setting.py
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import setting as st  # noqa: E402
from igorlm import routing_mode as rm  # noqa: E402

ENV = "IGORLM_TEST_SETTING"


def _enum(path, **kw):
    return st.Setting("flavour", "plain", ENV, path, values=("plain", "spicy", "sweet"), **kw)


def _put(path, text):
    with open(path, "w") as f:
        f.write(text)


def t_07a_default_when_nothing_is_set():
    with tempfile.TemporaryDirectory() as d:
        assert _enum(os.path.join(d, "f")).read(env={}) == ("plain", "")


def t_07b_precedence_is_file_then_env_then_default():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "f")
        s = _enum(path)
        assert s.read(env={ENV: "sweet"}) == ("sweet", ""), "env beats the default"
        _put(path, "spicy\n")
        assert s.read(env={ENV: "sweet"}) == ("spicy", ""), "the file beats env"
        _put(path, "plain\n")
        assert s.read(env={ENV: "sweet"}) == ("plain", ""), "the file may say the default"
        _put(path, "\n")
        assert s.read(env={ENV: "sweet"}) == ("sweet", ""), "an empty file is no file"


def t_07c_garbage_falls_to_the_next_source_with_a_note():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "f")
        s = _enum(path)
        _put(path, "turbo")
        value, note = s.read(env={ENV: "sweet"})
        assert value == "sweet" and "turbo" in note and path in note, (value, note)
        value, note = s.read(env={})
        assert value == "plain" and "turbo" in note and "using plain" in note, (value, note)
        os.remove(path)
        value, note = s.read(env={ENV: "nope"})
        assert value == "plain" and ENV in note and "nope" in note and "using plain" in note, note
        _put(path, "turbo")
        value, note = s.read(env={ENV: "nope"})
        assert value == "plain" and "turbo" in note and "nope" in note, (value, note)


def t_07d_an_unreadable_file_is_noted_and_never_raises():
    with tempfile.TemporaryDirectory() as d:
        s = _enum(d)                    # a directory where a file should be: IsADirectoryError
        value, note = s.read(env={})
        assert value == "plain" and "unreadable" in note and "using plain" in note, (value, note)


def t_07e_integer_settings_are_range_checked():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "n")
        s = st.Setting("lines", 120, "IGORLM_TEST_N", path, parse=st.int_between(1, 100_000))
        assert s.read(env={"IGORLM_TEST_N": "60"}) == (60, "")
        _put(path, "75\n")
        assert s.read(env={"IGORLM_TEST_N": "60"}) == (75, "")
        for bad in ("0", "-5", "abc", "1e9", "100001", "3.5", " "):
            _put(path, bad + "\n")
            value, note = s.read(env={})
            if bad.strip():
                assert value == 120 and bad in note and "using 120" in note, (bad, value, note)
            else:
                assert (value, note) == (120, ""), "whitespace only is no file"


def t_07f_write_is_atomic_validated_and_creates_the_directory():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sub", "f")
        s = _enum(path)
        s.write("spicy")
        assert open(path).read() == "spicy\n"
        assert s.read(env={}) == ("spicy", "")
        assert [n for n in os.listdir(os.path.dirname(path)) if n.startswith(".")] == [], \
            "no temp file is left behind"
        try:
            s.write("turbo")
            raise AssertionError("write must refuse a value the setting would not read")
        except ValueError as e:
            assert "turbo" in str(e), e
        assert open(path).read() == "spicy\n", "a refused write changes nothing"
        s.clear()
        assert not os.path.exists(path) and s.read(env={}) == ("plain", "")
        s.clear()                                   # clearing nothing is fine


def t_07g_an_integer_is_written_as_text_and_read_back_as_an_int():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "n")
        s = st.Setting("lines", 120, "IGORLM_TEST_N", path, parse=st.int_between(1, 100_000))
        s.write(60)
        assert open(path).read() == "60\n" and s.read(env={}) == (60, "")
        try:
            s.write(0)
            raise AssertionError("0 is out of range")
        except ValueError:
            pass


def t_07h_a_callable_path_is_read_at_call_time():
    with tempfile.TemporaryDirectory() as d:
        where = {"p": os.path.join(d, "a")}
        s = _enum(lambda: where["p"])
        _put(where["p"], "sweet\n")
        assert s.read(env={}) == ("sweet", "")
        where["p"] = os.path.join(d, "b")
        assert s.read(env={}) == ("plain", ""), "the new path is honoured at once"


def t_07i_routing_mode_read_mode_answers_as_before():
    """RT: the notes are the ones read_mode always gave, and the state file stays a module
    attribute tests (and engine_mix) re-point."""
    saved = rm.STATE_FILE
    env = os.environ.pop("IGORLM_MODE", None)
    try:
        with tempfile.TemporaryDirectory() as d:
            rm.STATE_FILE = os.path.join(d, "mode")
            assert rm.read_mode() == ("local-first", "")
            _put(rm.STATE_FILE, "turbo")
            mode, note = rm.read_mode()
            assert mode == "local-first" and note == (
                f"⚠ unknown mode 'turbo' in {rm.STATE_FILE}; using local-first"), note
            os.remove(rm.STATE_FILE)
            os.environ["IGORLM_MODE"] = "nope"
            mode, note = rm.read_mode()
            assert mode == "local-first" and note == (
                "⚠ unknown IGORLM_MODE 'nope'; using local-first"), note
            os.environ["IGORLM_MODE"] = "balanced"
            assert rm.read_mode() == ("balanced", "")
    finally:
        rm.STATE_FILE = saved
        os.environ.pop("IGORLM_MODE", None)
        if env is not None:
            os.environ["IGORLM_MODE"] = env


TESTS = [t_07a_default_when_nothing_is_set, t_07b_precedence_is_file_then_env_then_default,
         t_07c_garbage_falls_to_the_next_source_with_a_note,
         t_07d_an_unreadable_file_is_noted_and_never_raises,
         t_07e_integer_settings_are_range_checked,
         t_07f_write_is_atomic_validated_and_creates_the_directory,
         t_07g_an_integer_is_written_as_text_and_read_back_as_an_int,
         t_07h_a_callable_path_is_read_at_call_time,
         t_07i_routing_mode_read_mode_answers_as_before]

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
