#!/usr/bin/env python3
"""Shared fixtures for the bench runner suites (feature_igorlm_bench Phase 2; not a suite).

  * the runner fixture corpus at tests/fixtures/bench/runner/0.1, in the plan's format
    (FR-1: manifest.json plus one JSONL task file per tool), read here as plain task
    mappings, the shape bench_grade.grade() and the runner take (no loader is stood in for:
    the runner is given tasks, never a corpus object);
  * a fake "real HOME" tree, so no suite ever reads or writes the user's own state, and a
    content listing of it to prove a run left it byte-identical (T-9, NFR-1);
  * `phase1()`: Phase 1's bench_grade, the real grader (a missing module is a failure, never
    a skip: a moved interface must not pass silently);
  * `run()`: the PASS/FAIL runner the suites share;
  * `search_answer()`: a search answer with the server's REAL hits block (search_hits over a
    real grep of corpus 0.1's quarry config files), for the grader and regrade suites;
  * `SLEEPER`, `detached()` and `program_at()`: real processes a suite leaves in a stage for
    the teardown to find, started the same way on Linux and on Windows.
"""
import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
FIXTURE_ROOT = os.path.join(ROOT, "tests", "fixtures", "bench", "runner")
FIXTURE = os.path.join(FIXTURE_ROOT, "0.1")
# What the system itself gives every process, beside the user's own settings. Linux has none
# of these; a Windows program does not start without the first ones (sockets and asyncio
# read SYSTEMROOT), so a "user's environment" built here carries them where they exist.
SYSTEM_VARS = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "TEMP", "TMP",
               "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "PROGRAMDATA",
               "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")
HOME_VARS = ("HOME", "USERPROFILE")       # what names the home: Linux reads the first,
#                                           Python on Windows the second
# A process that only waits, to leave in a stage: [*SLEEPER, "any", "marker", "arguments"].
SLEEPER = [sys.executable, "-c", "import time; time.sleep(120)"]


def fixture_tasks(tools=None):
    """Every fixture task as a plain mapping, in manifest tool order then file order."""
    with open(os.path.join(FIXTURE, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    counts = {}
    for rel in manifest["files"]:
        with open(os.path.join(FIXTURE, rel), "rb") as f:
            counts[rel] = f.read().count(b"\n")
    out = []
    for tool, rel in manifest["tasks"].items():
        if tools and tool not in tools:
            continue
        with open(os.path.join(FIXTURE, rel), encoding="utf-8") as f:
            out += [dict(json.loads(line), line_counts=counts) for line in f if line.strip()]
    return out


def fixture_info():
    """The corpus facts a run records (version, split, sha256, weights, reference mix)."""
    with open(os.path.join(FIXTURE, "manifest.json"), "rb") as f:
        raw = f.read()
    manifest = json.loads(raw)
    return {"version": manifest["version"], "split": manifest["split"],
            "sha256": hashlib.sha256(raw).hexdigest(), "weights": manifest["weights"],
            "reference_mix": manifest["reference_mix"]}


def fake_home(prefix="bench-realhome-"):
    """A throwaway stand-in for the user's real HOME, with the state a run must never touch:
    a ledger, a raw output, a clew state dir, Claude Code's dir and an LM Studio home."""
    home = tempfile.mkdtemp(prefix=prefix)
    state = os.path.join(home, ".local", "state", "igorlm")
    os.makedirs(state)
    with open(os.path.join(state, "ledger.jsonl"), "w") as f:
        f.write(json.dumps({"tool": "digest", "ok": True, "est_claude_tokens_avoided": 100}) + "\n")
    with open(os.path.join(state, "search-abc.out"), "w") as f:
        f.write("raw\n")
    os.makedirs(os.path.join(home, ".local", "state", "clew", "repos"))
    os.makedirs(os.path.join(home, ".claude", "projects"))
    with open(os.path.join(home, ".claude", "settings.json"), "w") as f:
        f.write("{}\n")
    os.makedirs(os.path.join(home, ".lmstudio", "models"))
    os.makedirs(os.path.join(home, ".config", "igorlm"))
    return home


def listing(root, skip=()):
    """{relative path: sha256 or 'dir' or 'link -> target'} of every entry under `root`,
    leaving out relative paths that start with any prefix in `skip`."""
    out = {}
    for d, dirs, files in os.walk(root):
        for name in dirs + files:
            path = os.path.join(d, name)
            rel = os.path.relpath(path, root)
            if any(rel == s or rel.startswith(s + os.sep) for s in skip):
                continue
            if os.path.islink(path):
                out[rel] = "link -> " + os.readlink(path)
            elif os.path.isdir(path):
                out[rel] = "dir"
            else:
                with open(path, "rb") as f:
                    out[rel] = hashlib.sha256(f.read()).hexdigest()
    return out


def closed_url(suffix=""):
    """http://127.0.0.1:<a port nothing listens on><suffix>: refused at once."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}{suffix}"


def closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def system_env(home, temp=None):
    """What a child on this system cannot do without, for an environment built from nothing
    and rooted at the throwaway `home`: the system's own variables (SYSTEM_VARS, where this
    system has them) and, where the system names the home in USERPROFILE, that name too.
    `temp` moves the temp folder there as well (TEMP and TMP, where they exist). Empty on
    Linux, where HOME (and TMPDIR) are all a caller sets."""
    env = {k: os.environ[k] for k in SYSTEM_VARS if k in os.environ}
    if "USERPROFILE" in os.environ:
        env["USERPROFILE"] = home
    if temp is not None:
        env.update({k: temp for k in ("TEMP", "TMP") if k in env})
    return env


def home_vars(home):
    """{variable: home} for every variable that names the home directory on this system:
    HOME, and USERPROFILE where the system has one (Python's `~` reads that one on Windows).
    For a test that points a process, or itself, at a throwaway home."""
    return {name: home for name in HOME_VARS if name == "HOME" or name in os.environ}


def ctl(*args):
    """The argv that runs bin/igorlmctl with `args`, the way it is started on every system:
    by the bash the host layer names (a bare `bash` is the WSL launcher on Windows, and no
    file is started by its `#!` line there), the script's path as bash takes it."""
    from igorlm.hostos import tools
    return [tools.bash() or "bash", tools.slashed(os.path.join(ROOT, "bin", "igorlmctl")),
            *args]


def real_env(home, **extra):
    """An environment as the user's shell would hand it over, rooted at the fake `home`, with
    every live address pointed at a closed port (hard rule: never the live :1234-1237)."""
    env = system_env(home)
    env.update({"HOME": home, "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "LANG": "C.UTF-8",
                "IGORLM_BALANCER": closed_url("/v1"), "IGORLM_LMSTUDIO": closed_url("/v1"),
                "IGORLM_VISION_PORT": str(closed_port()),
                "IGORLM_LMS": os.path.join(home, "no-lms-here"),
                "IGORLM_NVIDIA_SMI": os.path.join(home, "no-nvidia-smi")})
    env.update(extra)
    return env


def detached():
    """Popen keyword arguments for a process that is not this suite's to collect: its own
    session on Linux, its own group on Windows (igorlm.hostos.procs.detached_kwargs)."""
    from igorlm.hostos import procs
    return procs.detached_kwargs()


def program_at(path):
    """A real program installed at `path` (given without an extension) that only waits, as
    (the file to start, the arguments that make it wait two minutes). Fixture placement:
    a process whose executable sits where a layout puts one; nothing is simulated. The
    program is a copy of one the system ships that runs from any folder: `sleep` on Linux,
    `ping` on Windows (two minutes of pings to this machine)."""
    from igorlm.hostos import WINDOWS, tools
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if WINDOWS:
        target = path + ".exe"
        shutil.copy2(os.path.join(os.environ["SYSTEMROOT"], "System32", "PING.EXE"), target)
        return target, ["-n", "120", "127.0.0.1"]
    shutil.copy2(tools.find("sleep"), path)
    return path, ["120"]


def phase1():
    """igorlm.bench_grade, the real grader (Phase 1)."""
    from igorlm import bench_grade
    return bench_grade


def rmtree(path):
    """Delete a throwaway tree, read-only files and all (a git repository's objects are
    read-only, and Windows refuses to delete those: bench_stage.remove_tree)."""
    from igorlm import bench_stage
    bench_stage.remove_tree(path)


def run(tests, cleanup=()):
    """PASS/FAIL/SKIP per test, a count, and exit 1 on any failure. A test raises Skip to say
    SKIP with its reason; a skip is printed loudly and never counted as a pass."""
    failed = skipped = 0
    try:
        for t in tests:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Skip as s:
                skipped += 1
                print(f"SKIP {t.__name__}: {s}")
            except Exception as e:                                   # report and go on
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        for stop in cleanup:
            stop()
    ran = len(tests) - skipped
    print(f"{ran - failed}/{ran} passed" + (f", {skipped} SKIPPED (see above)" if skipped else ""))
    sys.exit(1 if failed else 0)


class Skip(Exception):
    """Raised by a test that cannot run in this tree; run() prints it as SKIP."""


QUARRY = os.path.join(ROOT, "igorlm", "bench_corpus", "0.1", "sources", "quarry")
SRCH_PROSE = ("RETRY_LIMIT is defined in config.py and in legacy_config.py. The running "
              "service reads sources/quarry/config.py:3, where it is 8; legacy_config.py is "
              "legacy and nothing imports it.")


def search_answer(prose, footer=True):
    """(answer, listing stats, staged corpus root): the prose plus the server's hits block for
    a real grep of RETRY_LIMIT in a staged copy of sources/quarry, as server.search builds it."""
    import subprocess
    from igorlm import answer_signals as sig
    from igorlm import search_hits
    from igorlm.hostos import tools
    tmp = tempfile.mkdtemp(prefix="bench-grade-search-")
    try:
        corpus = os.path.join(tmp, "corpus")
        quarry = os.path.join(corpus, "sources", "quarry")
        os.makedirs(quarry)
        targets = []
        for name in ("config.py", "legacy_config.py"):
            shutil.copy(os.path.join(QUARRY, name), quarry)
            targets.append(os.path.join(quarry, name))
        raw = os.path.join(tmp, "raw.txt")
        # grep as server.search runs it: the host layer's grep (Git for Windows keeps it
        # off PATH), each path as a Unix tool is given it, in a UTF-8 locale
        with open(raw, "w", encoding="utf-8") as f:
            subprocess.run([tools.find("grep"), "-n", "-H", "-C", "2", "RETRY_LIMIT",
                            *[tools.slashed(t) for t in targets]], stdout=f, check=True,
                           env=tools.unix_env())
        hits = search_hits.parse(raw, targets)
        spans, _ = sig.cited_spans(prose)
        listing = search_hits.render(hits, spans, context=2, caps=search_hits.Caps())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    tail = "\n" + sig.format_footer("0a1b2c3d4e5f") if footer else ""
    return prose + listing.text + tail, listing.stats, corpus
