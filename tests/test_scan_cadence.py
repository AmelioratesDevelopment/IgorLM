#!/usr/bin/env python3
"""feature_dashboard Phase 6 (FR-20, FR-21, EC-30): the history scan's cadence setting and
Claude Code's transcript retention.

igorlm/scan_cadence.py owns both. Pinned here:

  * T-60  the cadence is a Setting (state file > IGORLM_HISTORY_SCAN_EVERY > "4"): the seven
          choices (Off, 1, 2, 4, 8, 12, 24 h) parse, everything else is refused, a refused write
          leaves the file untouched, garbage in the file falls back to the default and says so
          (EC-30), and the default is effectiveness.SCAN_INTERVAL_S. The interval in seconds
          (None for Off) and STALE_SCAN_S's scaling (6 x the interval, at least 24 h).
  * T-62  (its pure half) the retention Claude Code keeps transcripts for: cleanupPeriodDays from
          a staged settings.json when it is a whole number of days, else 30 days with a note;
          the file is only ever read (its bytes and mtime unchanged, a read-only file still
          read); the default path is $HOME/.claude/settings.json under the CURRENT $HOME; and
          the Off warning names the days and why history is lost.

HERMETIC: the home (HOME, and USERPROFILE where the system names it there: Python's `~` reads
that one on Windows) points into a throwaway directory before igorlm is imported, so the
default settings path is a staged one; every settings.json read here is a staged file. Nothing is
mocked (RULE 5): real files only.

Run: python3 tests/test_scan_cadence.py
"""
import json
import os
import shutil
import stat
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture  # noqa: E402  home_vars: every variable that names the home here
_SANDBOX = tempfile.mkdtemp(prefix="igorlm-scan-cadence-")
HOME = os.path.join(_SANDBOX, "home")
os.environ.update(bench_fixture.home_vars(HOME))
os.makedirs(HOME)
ENV = "IGORLM_HISTORY_SCAN_EVERY"
os.environ.pop(ENV, None)
try:
    from igorlm import scan_cadence as sc
except ImportError as _exc:                       # the red phase: each test fails on its own
    print(f"igorlm.scan_cadence not importable: {_exc}")
    sc = None
from igorlm import effectiveness as eff  # noqa: E402

H = 3600


def _state():
    return tempfile.mkdtemp(prefix="state-", dir=_SANDBOX)


def _put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


# ---- T-60: the cadence setting ----------------------------------------------------------
def t60_the_choices_and_the_default():
    assert sc.CHOICES == ("off", "1", "2", "4", "8", "12", "24"), sc.CHOICES
    assert sc.DEFAULT == "4" and sc.OFF == "off" and sc.ENV == ENV
    assert sc.interval_s(sc.DEFAULT) == eff.SCAN_INTERVAL_S, "one default, not two"
    assert set(sc.LABELS) == set(sc.CHOICES), sc.LABELS
    assert sc.LABELS["off"] == "Off" and "4" in sc.LABELS["4"], sc.LABELS


def t60_every_choice_parses_and_garbage_is_refused():
    s = sc.cadence_setting(_state())
    for value in sc.CHOICES:
        assert s.parse(value) == value, value
    for bad in ("0", "3", "5", "48", "-4", "4.0", "4h", "OFF", "Off", " ", "", "none",
                "1e1", "04"):
        try:
            s.parse(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} was accepted")


def t60_a_refused_write_leaves_the_file_as_it_was():
    state = _state()
    s = sc.cadence_setting(state)
    s.write("12")
    with open(s.path) as f:
        before = f.read()
    for bad in ("3", "garbage", "-1"):
        try:
            s.write(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"write({bad!r}) did not refuse")
    with open(s.path) as f:
        assert f.read() == before == "12\n", before
    assert sc.read(state, env={}) == ("12", "", "state file")


def t60_precedence_file_then_env_then_default():
    state = _state()
    assert sc.read(state, env={}) == ("4", "", "default")
    assert sc.read(state, env={ENV: "8"}) == ("8", "", "environment")
    sc.cadence_setting(state).write("off")
    assert sc.read(state, env={ENV: "8"}) == ("off", "", "state file")
    assert sc.cadence_setting(state).path == os.path.join(state, sc.FILE)


def ec30_garbage_in_the_file_falls_back_to_the_default_and_says_so():
    state = _state()
    _put(os.path.join(state, sc.FILE), "every tuesday\n")
    value, note, source = sc.read(state, env={})
    assert (value, source) == ("4", "default"), (value, source)
    assert "every tuesday" in note and note.startswith("⚠"), note
    _put(os.path.join(state, sc.FILE), "3\n")
    value, note, _src = sc.read(state, env={ENV: "garbage"})
    assert value == "4" and "'3'" in note and "garbage" in note, note
    assert sc.current_interval_s(state, env={}) == 4 * H, "garbage scans on the default"


def t60_the_interval_in_seconds_and_off_is_none():
    assert [sc.interval_s(v) for v in sc.CHOICES] == [None, H, 2 * H, 4 * H, 8 * H, 12 * H,
                                                      24 * H]
    state = _state()
    assert sc.current_interval_s(state, env={}) == 4 * H
    sc.cadence_setting(state).write("1")
    assert sc.current_interval_s(state, env={}) == H, "read at every call: no restart"
    sc.cadence_setting(state).write("off")
    assert sc.current_interval_s(state, env={}) is None


def t60_stale_scales_with_the_interval_at_least_a_day():
    assert eff.STALE_SCAN_S == 86400, "the floor stays a day (U-8)"
    assert sc.stale_scan_s(H) == 86400 and sc.stale_scan_s(4 * H) == 86400
    assert sc.stale_scan_s(8 * H) == 48 * H and sc.stale_scan_s(12 * H) == 72 * H
    assert sc.stale_scan_s(24 * H) == 6 * 24 * H
    assert sc.stale_scan_s(None) == 86400, "Off keeps the day floor: the views still warn"


def t60_the_process_setting_lives_in_the_state_dir_under_home():
    s = sc.cadence_setting()
    assert s.path == os.path.join(HOME, ".local", "state", "igorlm", sc.FILE)


# ---- T-62 (pure half): Claude Code's retention, read only ---------------------------------
def _claude_settings(doc_text):
    path = os.path.join(tempfile.mkdtemp(prefix="claude-", dir=_SANDBOX), "settings.json")
    _put(path, doc_text)
    return path


def t62_cleanup_period_days_is_read_from_a_staged_settings_file():
    path = _claude_settings(json.dumps({"cleanupPeriodDays": 7, "model": "x"}))
    r = sc.retention(path)
    assert (r.days, r.source, r.note) == (7, sc.FROM_SETTINGS, ""), r
    assert sc.retention(_claude_settings(json.dumps({"cleanupPeriodDays": 365}))).days == 365


def t62_without_the_key_or_the_file_it_is_30_days():
    missing = os.path.join(_SANDBOX, "nowhere", "settings.json")
    r = sc.retention(missing)
    assert (r.days, r.source, r.note) == (30, sc.FROM_DEFAULT, ""), r
    r = sc.retention(_claude_settings(json.dumps({"model": "x"})))
    assert (r.days, r.source, r.note) == (30, sc.FROM_DEFAULT, ""), r
    assert sc.RETENTION_DEFAULT_DAYS == 30


def t62_a_value_that_is_not_whole_days_is_30_with_a_note():
    for text in ("{not json", json.dumps([1, 2]), json.dumps({"cleanupPeriodDays": "7"}),
                 json.dumps({"cleanupPeriodDays": True}), json.dumps({"cleanupPeriodDays": -3}),
                 json.dumps({"cleanupPeriodDays": 7.5})):
        r = sc.retention(_claude_settings(text))
        assert r.days == 30 and r.source == sc.FROM_DEFAULT and r.note, (text, r)
    path = _claude_settings("")
    with open(path, "wb") as f:
        f.write(b'{"cleanupPeriodDays": 7, "x": "\xff\xfe"}')     # not UTF-8
    r = sc.retention(path)
    assert r.days == 30 and "not JSON" in r.note, r


def t62_the_settings_file_is_never_written():
    path = _claude_settings(json.dumps({"cleanupPeriodDays": 12}))
    os.utime(path, (1_700_000_000, 1_700_000_000))
    os.chmod(path, stat.S_IRUSR)                   # read-only: a write would fail loudly
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)     # 0400; Windows shows its flag as 0444
        assert not mode & stat.S_IWUSR, oct(mode)
        with open(path, "rb") as f:
            before = f.read()
        for _ in range(3):
            assert sc.retention(path).days == 12
        with open(path, "rb") as f:
            assert f.read() == before
        st = os.stat(path)
        assert st.st_mtime == 1_700_000_000 and stat.S_IMODE(st.st_mode) == mode, st
        assert sorted(os.listdir(os.path.dirname(path))) == ["settings.json"], "no temp file"
    finally:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)    # Windows deletes no read-only file


def t62_the_default_path_is_claude_settings_under_the_current_home():
    assert sc.claude_settings_path() == os.path.join(HOME, ".claude", "settings.json")
    other = os.path.join(_SANDBOX, "other-home")
    _put(os.path.join(other, ".claude", "settings.json"), json.dumps({"cleanupPeriodDays": 4}))
    os.environ.update(bench_fixture.home_vars(other))
    try:
        assert sc.claude_settings_path() == os.path.join(other, ".claude", "settings.json")
        assert sc.retention().days == 4, "the default path is read at call time"
    finally:
        os.environ.update(bench_fixture.home_vars(HOME))


def t62_the_off_warning_names_the_days_and_the_loss():
    text = sc.off_warning(sc.Retention(9, sc.FROM_SETTINGS, ""))
    assert "9 days" in text and "cleanupPeriodDays" in text and "off" in text, text
    assert "lost" in text, text
    text = sc.off_warning(sc.Retention(30, sc.FROM_DEFAULT, ""))
    assert "30 days" in text and "default" in text, text
    assert "1 day " in sc.off_warning(sc.Retention(1, sc.FROM_SETTINGS, "")) + " "


TESTS = [t60_the_choices_and_the_default,
         t60_every_choice_parses_and_garbage_is_refused,
         t60_a_refused_write_leaves_the_file_as_it_was,
         t60_precedence_file_then_env_then_default,
         ec30_garbage_in_the_file_falls_back_to_the_default_and_says_so,
         t60_the_interval_in_seconds_and_off_is_none,
         t60_stale_scales_with_the_interval_at_least_a_day,
         t60_the_process_setting_lives_in_the_state_dir_under_home,
         t62_cleanup_period_days_is_read_from_a_staged_settings_file,
         t62_without_the_key_or_the_file_it_is_30_days,
         t62_a_value_that_is_not_whole_days_is_30_with_a_note,
         t62_the_settings_file_is_never_written,
         t62_the_default_path_is_claude_settings_under_the_current_home,
         t62_the_off_warning_names_the_days_and_the_loss]


def main():
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:                                   # report and go on
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(_SANDBOX, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
