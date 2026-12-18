#!/usr/bin/env python3
"""Tests for igorlm/release/activate.py: the activate transaction, shared by update and
rollback (feature_release_updates FR-7, FR-8, FR-18, D-A5, D-A8; Task 2.4).

TM-1 (APPROVED by the user, 2026-11-23): a recording fake ServiceOps (stop_all / refresh /
start_all record their calls, and can be told to fail at one step) and a fake health probe
(answers healthy or not, in order). These are the ONLY test doubles here; the layout, the links,
the version directories and release-state.json are real files in a temporary directory.

  * stop precedes the switch (the fake records where `current` pointed when stop_all ran);
  * success: stop -> switch -> refresh(<app>/current) -> start -> health; the state records the
    new current and the old as previous; older versions are pruned; the log says "updated to";
  * a failure at refresh, at start, or an unhealthy start, switches back, refreshes the old root
    through the same stable path, starts again, health-checks, and the log carries
    "rolled back to <old>: <why>"; the state is unchanged and the failed version is kept;
  * a failure at stop switches nothing and tries to start the old services again;
  * a rollback that itself fails is reported as FAILED with both reasons, never as rolled back,
    and the old services are still started (IgorLM is never left stopped);
  * `prepare` (a rollback's state restore) runs after the stop and before the switch, and its
    undo runs after the switch back when the activation fails;
  * an incomplete target fails before anything is stopped;
  * how="rollback" records the swap of current and previous.

Run: python3 tests/test_release_activate.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_client_fixture import fake_complete_version  # noqa: E402
from release_fixture import ROOT  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.release import activate, layout, state  # noqa: E402
from igorlm.release.health import Health  # noqa: E402
from igorlm.release.service_ops import OpsError  # noqa: E402


class RecordingOps:
    """TM-1: a recording fake ServiceOps. `fail` maps a step name to how many of its calls
    fail (from the first); `calls` records (step, detail)."""

    name = "recording-fake"
    manages_services = True

    def __init__(self, lay: layout.Layout, fail: dict[str, int] | None = None) -> None:
        self.lay, self.fail, self.calls = lay, dict(fail or {}), []

    def _step(self, step: str, detail: str | None = None) -> None:
        self.calls.append((step, detail))
        if self.fail.get(step, 0) > 0:
            self.fail[step] -= 1
            raise OpsError(f"{step} broke (test)")

    def stop_all(self) -> None:
        self._step("stop", layout.current_version(self.lay))

    def refresh(self, root: str) -> None:
        self._step("refresh", root)

    def start_all(self) -> None:
        self._step("start", layout.current_version(self.lay))


class FakeHealth:
    """TM-1: a fake health probe answering from `answers` in order (the last one repeats)."""

    def __init__(self, *answers: bool) -> None:
        self.answers, self.asked = list(answers), 0

    def __call__(self) -> Health:
        ok = self.answers[min(self.asked, len(self.answers) - 1)]
        self.asked += 1
        return Health(ok, "healthy" if ok else "daemon port 1236 not listening (test)")


def app(tmp: str, *versions: str, current: str) -> layout.Layout:
    lay = layout.Layout(os.path.join(tmp, "app"))
    for v in versions:
        fake_complete_version(lay.versions, v)
    layout.switch(lay, current)
    state.save(lay.state_file, state.ReleaseState(current=current, previous=versions[0]))
    return lay


def go(lay, target, ops, health, how="update"):
    lines: list[str] = []
    result = activate.activate(lay, target, ops=ops, health=health, log=lines.append, how=how)
    return result, lines


def tm1_success_stops_before_the_switch_and_records_the_state():
    with tempfile.TemporaryDirectory() as tmp:
        lay = app(tmp, "0.9.2", "0.9.3", "0.9.4", current="0.9.3")
        ops, health = RecordingOps(lay), FakeHealth(True)
        r, lines = go(lay, "0.9.4", ops, health)
        assert (r.ok, r.outcome, r.current) == (True, "updated", "0.9.4"), r
        assert ops.calls == [("stop", "0.9.3"), ("refresh", lay.current), ("start", "0.9.4")], \
            ops.calls
        assert health.asked == 1
        st = state.load(lay.state_file)
        assert (st.current, st.previous) == ("0.9.4", "0.9.3"), st
        assert st.history[-1]["how"] == "update"
        assert layout.installed_versions(lay) == ["0.9.3", "0.9.4"], "0.9.2 was not pruned"
        assert "  updated to 0.9.4 (was 0.9.3)" in lines, lines


def _rolled_back(lay, ops, health, lines, r, why_word):
    assert (r.ok, r.outcome, r.current) == (False, "rolled-back", "0.9.3"), r
    assert layout.current_version(lay) == "0.9.3"
    st = state.load(lay.state_file)
    assert (st.current, st.previous) == ("0.9.3", "0.9.2"), st
    assert os.path.isdir(lay.version_dir("0.9.4")), "the failed version was removed"
    assert any(line.startswith("  rolled back to 0.9.3: ") and why_word in line
               for line in lines), lines


def tm1_a_failed_refresh_switches_back_refreshes_and_starts_the_old():
    with tempfile.TemporaryDirectory() as tmp:
        lay = app(tmp, "0.9.2", "0.9.3", "0.9.4", current="0.9.3")
        ops, health = RecordingOps(lay, {"refresh": 1}), FakeHealth(True)
        r, lines = go(lay, "0.9.4", ops, health)
        assert ops.calls == [("stop", "0.9.3"), ("refresh", lay.current),
                             ("refresh", lay.current), ("start", "0.9.3")], ops.calls
        assert health.asked == 1
        _rolled_back(lay, ops, health, lines, r, "refresh broke")


def tm1_a_failed_start_rolls_back():
    with tempfile.TemporaryDirectory() as tmp:
        lay = app(tmp, "0.9.2", "0.9.3", "0.9.4", current="0.9.3")
        ops, health = RecordingOps(lay, {"start": 1}), FakeHealth(True)
        r, lines = go(lay, "0.9.4", ops, health)
        assert [c[0] for c in ops.calls] == ["stop", "refresh", "start", "stop", "refresh",
                                             "start"], ops.calls
        assert ops.calls[-1] == ("start", "0.9.3")
        _rolled_back(lay, ops, health, lines, r, "start broke")


def tm1_an_unhealthy_start_rolls_back():
    with tempfile.TemporaryDirectory() as tmp:
        lay = app(tmp, "0.9.2", "0.9.3", "0.9.4", current="0.9.3")
        ops, health = RecordingOps(lay), FakeHealth(False, True)
        r, lines = go(lay, "0.9.4", ops, health)
        assert [c[0] for c in ops.calls] == ["stop", "refresh", "start", "stop", "refresh",
                                             "start"], ops.calls
        assert ops.calls[3] == ("stop", "0.9.4"), "the unhealthy new version was not stopped"
        assert health.asked == 2
        _rolled_back(lay, ops, health, lines, r, "not listening")


def tm1_a_failed_stop_switches_nothing_and_restarts_the_old():
    with tempfile.TemporaryDirectory() as tmp:
        lay = app(tmp, "0.9.2", "0.9.3", "0.9.4", current="0.9.3")
        ops, health = RecordingOps(lay, {"stop": 1}), FakeHealth(True)
        r, lines = go(lay, "0.9.4", ops, health)
        assert (r.ok, r.outcome, r.current) == (False, "failed", "0.9.3"), r
        assert ops.calls == [("stop", "0.9.3"), ("start", "0.9.3")], ops.calls
        assert layout.current_version(lay) == "0.9.3"
        assert any(line.startswith("  FAILED: ") and "stop broke" in line for line in lines), lines


def tm1_a_rollback_that_fails_too_is_failed_with_both_reasons():
    with tempfile.TemporaryDirectory() as tmp:
        lay = app(tmp, "0.9.2", "0.9.3", "0.9.4", current="0.9.3")
        ops, health = RecordingOps(lay, {"refresh": 2}), FakeHealth(True)
        r, lines = go(lay, "0.9.4", ops, health)
        assert (r.ok, r.outcome) == (False, "failed"), r
        assert layout.current_version(lay) == "0.9.3", "the link was not switched back"
        assert ops.calls[-1] == ("start", "0.9.3"), f"IgorLM was left stopped: {ops.calls}"
        text = "\n".join(lines)
        assert "rolled back to" not in text, text
        assert text.count("refresh broke") >= 2 and "FAILED" in text, text


def tm1_prepare_runs_while_stopped_and_its_undo_runs_on_failure():
    with tempfile.TemporaryDirectory() as tmp:
        lay = app(tmp, "0.9.2", "0.9.3", "0.9.4", current="0.9.4")
        ops, health = RecordingOps(lay, {"start": 1}), FakeHealth(True)

        def prepare():
            ops.calls.append(("prepare", layout.current_version(lay)))
            return lambda: ops.calls.append(("undo-prepare", layout.current_version(lay)))

        lines: list[str] = []
        r = activate.activate(lay, "0.9.3", ops=ops, health=health, log=lines.append,
                              how="rollback", prepare=prepare)
        assert (r.ok, r.outcome, r.current) == (False, "rolled-back", "0.9.4"), r
        assert [c[0] for c in ops.calls] == ["stop", "prepare", "refresh", "start", "stop",
                                             "undo-prepare", "refresh", "start"], ops.calls
        assert ops.calls[1] == ("prepare", "0.9.4") and ops.calls[5] == ("undo-prepare", "0.9.4")


def tm1_an_incomplete_target_fails_before_anything_is_stopped():
    with tempfile.TemporaryDirectory() as tmp:
        lay = app(tmp, "0.9.2", "0.9.3", current="0.9.3")
        os.makedirs(lay.version_dir("0.9.4"))
        ops, health = RecordingOps(lay), FakeHealth(True)
        r, _lines = go(lay, "0.9.4", ops, health)
        assert (r.ok, r.outcome) == (False, "failed"), r
        assert ops.calls == [] and health.asked == 0


def tm1_rollback_swaps_current_and_previous():
    with tempfile.TemporaryDirectory() as tmp:
        lay = app(tmp, "0.9.3", "0.9.4", current="0.9.4")
        ops, health = RecordingOps(lay), FakeHealth(True)
        r, lines = go(lay, "0.9.3", ops, health, how="rollback")
        assert (r.ok, r.current) == (True, "0.9.3"), r
        st = state.load(lay.state_file)
        assert (st.current, st.previous) == ("0.9.3", "0.9.4"), st
        assert st.history[-1]["how"] == "rollback"
        assert layout.installed_versions(lay) == ["0.9.3", "0.9.4"]
        assert "  rolled back to 0.9.3 (was 0.9.4)" in lines, lines


if __name__ == "__main__":
    fx.run([tm1_success_stops_before_the_switch_and_records_the_state,
            tm1_a_failed_refresh_switches_back_refreshes_and_starts_the_old,
            tm1_a_failed_start_rolls_back, tm1_an_unhealthy_start_rolls_back,
            tm1_a_failed_stop_switches_nothing_and_restarts_the_old,
            tm1_a_rollback_that_fails_too_is_failed_with_both_reasons,
            tm1_prepare_runs_while_stopped_and_its_undo_runs_on_failure,
            tm1_an_incomplete_target_fails_before_anything_is_stopped,
            tm1_rollback_swaps_current_and_previous])
