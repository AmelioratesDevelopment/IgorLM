#!/usr/bin/env python3
"""feature_lmstudio_setup_assistant Phases 2-3: `igorlmctl setup` and `--fix ID`.

Covers T-S13 (`python -m igorlm.setup_check` with HOME at an empty temp tree and no LM
Studio: exit 1, S2 fails with the Linux guidance text, and the only file created under that
HOME is the state directory's summary), the `--summary`, `--json` and `--no-write` shapes, and
that bin/igorlmctl dispatches `setup`. Phase 3 (Task 3.5, D-S9): T-S14 (`--fix S6` with stdin
a pipe refuses with "needs a terminal", exit 1, and journals no "ran"), T-S15 (`--fix S6` under
a real pty, answered `n`: it shows what would run and how to undo it, nothing runs and the
journal says `declined`), and that there is no `--yes`.

T-S15's host is a managed one with LM Studio "installed": a temp LM Studio home whose
install-location file names a dummy program that nothing runs, and one engine on a closed
loopback port, so S6 fails and its start action is offered. The answer is always `n`: no test
here confirms an action, so nothing can start.

HERMETIC: every run is a subprocess with its own environment: HOME is a fresh temp tree,
IGORLM_LMS and IGORLM_NVIDIA_SMI name missing files, IGORLM_LMSTUDIO, IGORLM_BALANCER
and IGORLM_VISION_PORT name closed loopback ports, PATH holds the system tools only, and
there is no backends.toml, so the only URL the checklist asks is the closed IGORLM_LMSTUDIO
one. No `lms` exists to be run, and the real LM Studio, ports and state directory are never
touched.

MOCKING (RULE 5): none. No stand-in is used: the CLI is the real one, in a real terminal.

Run: .venv/bin/python tests/test_setup_cli.py (from the repo root; it imports the daemon)
"""
import json
import os
import pty
import select
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import ctl_fixture  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402
from igorlm.release import tree as release_tree  # noqa: E402

WANT_IDS = ["S0", "S1a", "S1b"] + [f"S{n}" for n in range(2, 19)]   # S17, S18: the keeper plan
SUMMARY = os.path.join(".local", "state", "igorlm", "setup-summary.json")
JOURNAL = os.path.join(".local", "state", "igorlm", "setup-actions.jsonl")
PROMPT = "Run it? [y/N]"


def _env(home):
    nowhere = os.path.join(home, "..", "nowhere")
    return {"HOME": home, "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
            "PYTHONIOENCODING": "utf-8",
            "IGORLM_LMS": os.path.join(nowhere, "lms"),
            "IGORLM_NVIDIA_SMI": os.path.join(nowhere, "nvidia-smi"),
            "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
            "IGORLM_BALANCER": st.closed_url() + "/v1",
            "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
            "IGORLM_AUTORESOLVE": "0", "IGORLM_EVIDENCE_HOLDOUT": "0"}


def run(home, *args, stdin_text=None):
    return subprocess.run([sys.executable, "-m", "igorlm.setup_check", *args], cwd=ROOT,
                          env=_env(home), capture_output=True, text=True, timeout=120,
                          input=stdin_text)


def journal(home):
    path = os.path.join(home, JOURNAL)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def managed_host(home):
    """HOME holds a backends.toml with one engine on a closed loopback port, and a temp LM
    Studio home whose install-location file names a dummy program (never run). Returns the
    environment for the CLI."""
    cfg = os.path.join(home, ".config", "igorlm")
    os.makedirs(cfg)
    with open(os.path.join(cfg, "backends.toml"), "w") as f:
        f.write(st.toml_engine("local", st.closed_url(), "qwen3.6-35b-a3b", budget=65536))
    lms_home = os.path.join(home, "lms-home")
    os.makedirs(os.path.join(lms_home, ".internal"))
    program = os.path.join(lms_home, "LM-Studio.AppImage")
    with open(program, "w") as f:
        f.write("#!/bin/sh\nexit 1\n")
    os.chmod(program, 0o755)
    with open(os.path.join(lms_home, ".internal", "app-install-location.json"), "w") as f:
        json.dump({"path": program}, f)
    return dict(_env(home), IGORLM_LMSTUDIO_HOME=lms_home)


def run_in_pty(environ, args, answer, timeout=90):
    """Run the CLI with a real terminal on stdin and stdout; when PROMPT appears, type
    `answer`. Returns (exit code, everything printed)."""
    master, slave = pty.openpty()
    proc = subprocess.Popen([sys.executable, "-m", "igorlm.setup_check", *args], cwd=ROOT,
                            env=environ, stdin=slave, stdout=slave, stderr=slave,
                            start_new_session=True)
    os.close(slave)
    out, answered, deadline = b"", False, time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            ready, _w, _x = select.select([master], [], [], 0.2)
            if ready:
                try:
                    chunk = os.read(master, 4096)
                except OSError:                       # the child closed the terminal
                    break
                if not chunk:
                    break
                out += chunk
            if not answered and PROMPT.encode() in out:
                os.write(master, answer.encode() + b"\n")
                answered = True
            if proc.poll() is not None and not ready:
                break
        rc = proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
        os.close(master)
    return rc, out.decode("utf-8", "replace")


def files_under(home):
    return sorted(os.path.relpath(os.path.join(base, f), home)
                  for base, _dirs, names in os.walk(home) for f in names)


class Home:
    """An empty temp HOME, removed afterwards."""

    def __enter__(self):
        self.root = tempfile.mkdtemp(prefix="igorlm-setup-cli-")
        self.home = os.path.join(self.root, "home")
        os.makedirs(self.home)
        return self.home

    def __exit__(self, *_exc):
        shutil.rmtree(self.root, ignore_errors=True)


# ---- T-S13 ----------------------------------------------------------------------------------
def t_s13_an_empty_home_exits_1_with_the_linux_guidance_and_one_file():
    with Home() as home:
        r = run(home)
        assert r.returncode == 1, (r.returncode, r.stdout[-600:], r.stderr[-600:])
        out = r.stdout
        assert "LM Studio setup:" in out and "not ready yet" in out, out[:300]
        lines = out.splitlines()
        s2 = next(i for i, ln in enumerate(lines) if ln.strip().startswith("✗ S2"))
        s3 = next(i for i, ln in enumerate(lines) if " S3 " in ln)
        block = "\n".join(lines[s2:s3])
        assert "LM Studio is installed" in block and "was not found" in block, block
        assert "curl -fsSL https://lmstudio.ai/install.sh | bash" in block, block
        assert "https://lmstudio.ai/download" in block and "(you do this)" in block, block
        assert any(ln.strip().startswith("✗ S1a") for ln in lines), out
        assert "./install.sh" in out, "S1a's fix: the installer writes the engine config"
        for check_id in WANT_IDS:
            assert any(f" {check_id} " in ln for ln in lines), check_id
        assert files_under(home) == [SUMMARY], files_under(home)
        with open(os.path.join(home, SUMMARY)) as f:
            doc = json.load(f)
        assert doc["ready"] is False and {"S1a", "S2"} <= set(doc["failing"]), doc


def t_s13_json_is_the_same_checklist_and_no_write_writes_nothing():
    with Home() as home:
        r = run(home, "--json", "--no-write")
        assert r.returncode == 1, (r.returncode, r.stderr[-600:])
        result = json.loads(r.stdout)
        assert [c["id"] for c in result["checks"]] == WANT_IDS
        by = {c["id"]: c for c in result["checks"]}
        assert by["S2"]["status"] == "fail" and by["S3"]["status"] == "waiting", by["S3"]
        assert by["S6"]["status"] == "fail" and by["S7"]["status"] == "waiting", by["S7"]
        assert all(c["fix"] is None or c["fix"]["kind"] != "act" or not c["fix"]["enabled"]
                   for c in result["checks"])
        assert files_under(home) == [], files_under(home)


def t_s13_summary_lists_only_what_wants_attention():
    with Home() as home:
        r = run(home, "--summary", "--no-write")
        assert r.returncode == 1, (r.returncode, r.stderr[-600:])
        lines = r.stdout.splitlines()
        assert lines[0].startswith("LM Studio setup:"), lines[:2]
        assert any(ln.strip().startswith("✗ S2 ") and "was not found" in ln for ln in lines)
        assert not any(" S0 " in ln or " S8 " in ln or " S10 " in ln for ln in lines), lines
        assert "curl -fsSL" not in r.stdout, "the summary carries no fix text"
        assert "igorlmctl setup" in lines[-1], lines[-1]
        assert files_under(home) == []


def d_s9_there_is_no_yes_and_fix_is_one_shape():
    with Home() as home:
        for args in (("--yes",), ("--fix", "S6", "--yes"), ("--fix", "S6", "-y")):
            r = run(home, *args)
            assert r.returncode == 2 and "unrecognized arguments" in r.stderr, (args, r)
        for args in (("--summary", "--json"), ("--fix", "S6", "--json"),
                     ("--fix", "S6", "--summary")):
            r = run(home, *args)
            assert r.returncode == 2, ("one shape at a time", args, r.stderr[-300:])
        r = run(home, "--help")
        assert "--fix" in r.stdout and "--yes" not in r.stdout, r.stdout
        assert files_under(home) == []


# ---- T-S14 and T-S15 (Task 3.5) -------------------------------------------------------------
def t_s14_fix_without_a_terminal_refuses_and_runs_nothing():
    with Home() as home:
        environ = managed_host(home)
        r = subprocess.run([sys.executable, "-m", "igorlm.setup_check", "--fix", "S6"],
                           cwd=ROOT, env=environ, capture_output=True, text=True,
                           timeout=120, input="y\n")
        assert r.returncode == 1, (r.returncode, r.stdout[-600:], r.stderr[-600:])
        assert "needs a terminal" in r.stdout and PROMPT not in r.stdout, r.stdout
        lines = journal(home)
        assert [ln["outcome"] for ln in lines] == ["refused:no-terminal"], lines
        assert lines[0]["confirmed_by"] == "cli" and lines[0]["action"] == "S6", lines
        assert not os.path.exists(os.path.join(home, SUMMARY)), "nothing was evaluated"
        assert not os.path.exists(os.path.join(home, ".local", "state", "igorlm",
                                               "lmstudio-launch.json")), "nothing launched"


def t_s15_fix_under_a_pty_answered_n_runs_nothing_and_journals_declined():
    with Home() as home:
        environ = managed_host(home)
        rc, out = run_in_pty(environ, ["--fix", "S6"], "n")
        assert PROMPT in out, out[-1500:]
        assert "IgorLM will run:" in out and "To undo:" in out, out[-1500:]
        assert "systemd-run --user" in out, "A1 says what the launcher would run"
        assert rc == 1 and "Nothing was run" in out, (rc, out[-800:])
        lines = journal(home)
        assert [ln["outcome"] for ln in lines] == ["declined"], lines
        assert lines[0]["action"] == "A1" and lines[0]["confirmed_by"] == "cli", lines
        assert lines[0]["before"]["status"] == "fail", lines
        assert not os.path.exists(os.path.join(home, ".local", "state", "igorlm",
                                               "lmstudio-launch.json")), "nothing launched"


def t_s15_fix_for_a_check_with_no_action_refuses_without_asking():
    with Home() as home:
        environ = managed_host(home)
        # Evaluator M4: never type "y" into the real CLI, so a regression that prompts here
        # cannot confirm the real launcher.
        rc, out = run_in_pty(environ, ["--fix", "S2"], "n")
        assert rc == 1 and PROMPT not in out, (rc, out[-800:])
        rc, out = run_in_pty(environ, ["--fix", "A4"], "n")
        assert rc == 1 and PROMPT not in out, (rc, out[-800:])
        outcomes = [ln["outcome"] for ln in journal(home)]
        assert outcomes == ["refused:unknown-action", "refused:unknown-action"], outcomes


def task22_igorlmctl_dispatches_setup():
    with open(ctl_fixture.SOURCE, encoding="utf-8") as f:
        text = f.read()
    assert '"setup": do_setup,' in text and '"igorlm.setup_check"' in text, \
        "the dispatch entry and the module"
    assert "  igorlmctl setup " in ctl_fixture.help_text(), "listed in --help"
    with Home() as home:
        r = subprocess.run(ctl_fixture.argv(ROOT, "setup", "--json", "--no-write"),
                           env=_env(home), capture_output=True, text=True, timeout=120)
        if hosttools.is_program(release_tree.venv_python(ROOT)):
            assert r.returncode == 1, (r.returncode, r.stderr[-400:])
            assert [c["id"] for c in json.loads(r.stdout)["checks"]] == WANT_IDS
        else:                       # this checkout has no venv yet: said plainly, not a crash
            assert r.returncode == 1 and "LM Studio setup: not checked" in r.stdout, r
            assert "./install.sh" in r.stdout, r.stdout
        assert files_under(home) == []


TESTS = [t_s13_an_empty_home_exits_1_with_the_linux_guidance_and_one_file,
         t_s13_json_is_the_same_checklist_and_no_write_writes_nothing,
         t_s13_summary_lists_only_what_wants_attention, d_s9_there_is_no_yes_and_fix_is_one_shape,
         task22_igorlmctl_dispatches_setup,
         t_s14_fix_without_a_terminal_refuses_and_runs_nothing,
         t_s15_fix_under_a_pty_answered_n_runs_nothing_and_journals_declined,
         t_s15_fix_for_a_check_with_no_action_refuses_without_asking]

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
