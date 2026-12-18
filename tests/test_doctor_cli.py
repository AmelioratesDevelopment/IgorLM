#!/usr/bin/env python3
"""bug_dashboard_followups Defect B: `igorlmctl doctor` re-renders after its repairs.

The CLI (`server.py --doctor`) printed the read-only report first, ran the chat-stack and
vision repairs, and never re-rendered, so its vision line said `NOT LOADED ... no resolution
yet` after a resolution had answered READY. Its unflushed stdout also came out after the
resolution's stderr line in a pipe. User decision D-B1: the report is flushed and headed
`(before repair)`, and an `after repair:` block reprints the LM Studio, chat, balancer and
vision lines.

  * RT-B1 (FR-B1, EC-B3): `_doctor_after_repair_lines(vision=True, stack=False)` renders the
    vision line from the state the resolution left (`ready` and its detail, never `no
    resolution yet`; a failed one says `last resolution failed`); with stack=True it also
    renders the LM Studio, chat and balancer lines
  * RTM-B1 (FR-B1..FR-B4): `_cli_doctor(True, out=<a block-buffered pipe>)` with stand-in
    resolvers, stderr on the same pipe: the `(before repair)` report comes first, then the
    resolution's stderr line, then `resolution: ready`, then `after repair:` with the four
    lines, the vision line agreeing with the resolution
  * EC-B1: `_cli_doctor(False)` (`--no-fix`) prints the report alone: no heading, no block

MOCKING (RULE 5): RTM-B1's stand-ins for `server._resolve_stack` and `server._resolve_vision`
(callables that call the real `_set_stack_state` / `_set_vision_state`, as the real resolvers
do, then return) are APPROVED by the user on 2026-11-20 (bug_dashboard_followups, "User
decisions"): the real ones launch LM Studio, load models and start llama-server. Nothing else
is doubled; tests/doctor_stage.py points server.py's dependencies at absent binaries and closed
ports (configuration, not doubles), and HOME is a throwaway directory.

Run: .venv/bin/python tests/test_doctor_cli.py (from the repo root)
"""
import io
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import doctor_stage  # noqa: E402

FILES = st.stage("doctor-cli-")
FILES.write_toml(st.toml_engine("local", st.closed_url()))
doctor_stage.stage_server()
from igorlm import server  # noqa: E402

DETAIL = "own llama-server (CPU) on :1237; image check answered in 1.3 s"
STACK_DETAIL = "stand-in: LM Studio, chat model and balancer up"
AFTER_PREFIXES = ("lm studio  :", "chat       :", "balancer   :", "vision     :")


def _reset():
    server._vision_state.update(state="unknown", detail="", ts=0.0)
    server._stack_state.update(state="unknown", detail="", ts=0.0, cause="")


def _vision_line(lines):
    found = [ln for ln in lines if ln.startswith("vision     :")]
    assert found, lines
    return found[0]


def rt_b1_the_after_repair_vision_line_follows_the_resolution():
    """RT-B1: before the fix there was no after-repair render (AttributeError)."""
    _reset()
    try:
        server._set_vision_state("ready", DETAIL)
        line = _vision_line(server._doctor_after_repair_lines(vision=True, stack=False))
        assert "ready" in line and DETAIL in line, line
        assert "no resolution yet" not in line, line
        server._set_vision_state("failed", "lms load failed")
        line = _vision_line(server._doctor_after_repair_lines(vision=True, stack=False))
        assert "last resolution failed" in line, line
    finally:
        _reset()


def rt_b1_the_stack_lines_are_rendered_when_the_stack_was_repaired():
    """RT-B1 / FR-B4 (D-B1): LM Studio, chat and balancer; vision only when it ran."""
    _reset()
    lines = server._doctor_after_repair_lines(vision=False, stack=True)
    assert [ln[:12] for ln in lines] == list(AFTER_PREFIXES[:3]), lines
    assert server._doctor_after_repair_lines(vision=False, stack=False) == []


class _Pipe:
    """stdout and stderr as a CLI under `2>&1 | cat` has them: one pipe, stdout
    block-buffered and stderr line-buffered, read to the end by a thread."""

    def __init__(self):
        r, w = os.pipe()
        self.out = open(w, "w", buffering=65536, closefd=True)
        self.err = open(os.dup(w), "w", buffering=1, closefd=True)
        self._chunks = []
        self._reader = threading.Thread(target=self._read, args=(r,), daemon=True)
        self._reader.start()

    def _read(self, fd):
        with open(fd, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                self._chunks.append(chunk)

    def text(self):
        """Close both ends and return everything written, in pipe order."""
        self.out.close()
        self.err.close()
        self._reader.join(10)
        return b"".join(self._chunks).decode()


def _stand_in_stack(force_launch=False):
    """RTM-B1 stand-in (APPROVED 2026-11-20) for _resolve_stack."""
    server._set_stack_state("ready", STACK_DETAIL)
    return "ready"


def _stand_in_vision(load=True):
    """RTM-B1 stand-in (APPROVED 2026-11-20) for _resolve_vision."""
    server._set_vision_state("ready", DETAIL)
    return "ready"


def rtm_b1_the_cli_flushes_the_report_repairs_then_renders_after_repair():
    """RTM-B1: before the fix the report came last in the pipe and nothing re-rendered."""
    _reset()
    pipe = _Pipe()
    saved = (server._resolve_stack, server._resolve_vision, sys.stderr)
    server._resolve_stack, server._resolve_vision = _stand_in_stack, _stand_in_vision
    sys.stderr = pipe.err
    try:
        server._cli_doctor(True, out=pipe.out)
    finally:
        server._resolve_stack, server._resolve_vision, sys.stderr = saved
        text = pipe.text()
        _reset()
    marks = ["(before repair)", "igorlm: stack resolution -> ready", "\nstack: ready",
             "igorlm: vision resolution -> ready", "\nresolution: ready", "\nafter repair:"]
    at = [text.find(m) for m in marks]
    assert -1 not in at, (dict(zip(marks, at)), text)
    assert at == sorted(at), (dict(zip(marks, at)), text)
    after = text[at[-1]:].splitlines()[1:]
    body = [ln for ln in after if ln[:12] in AFTER_PREFIXES]
    assert [ln[:12] for ln in body] == list(AFTER_PREFIXES), after
    vision = _vision_line(body)
    assert "ready" in vision and DETAIL in vision, vision
    assert "no resolution yet" not in vision, vision


def ec_b1_no_fix_prints_the_report_alone():
    """EC-B1: `--no-fix` is unchanged: the report, no heading and no after-repair block."""
    _reset()
    buf = io.StringIO()
    server._cli_doctor(False, out=buf)
    text = buf.getvalue()
    assert "vision     :" in text and "balancer   :" in text, text
    assert "(before repair)" not in text and "after repair:" not in text, text


TESTS = [rt_b1_the_after_repair_vision_line_follows_the_resolution,
         rt_b1_the_stack_lines_are_rendered_when_the_stack_was_repaired,
         rtm_b1_the_cli_flushes_the_report_repairs_then_renders_after_repair,
         ec_b1_no_fix_prints_the_report_alone]

if __name__ == "__main__":
    st.run(TESTS)
