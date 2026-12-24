"""The catalog plan's two approved stand-ins (feature_lmstudio_model_catalog, RULE 5), shared by
the suites that use them. Nothing else is added to either; both are test code only.

  TM-1 (approved 2026-11-14; the GET /v1/models route approved 2026-11-16, "Approve"):
      FakeLMStudio, a stdlib http.server LM Studio on an ephemeral port serving
      POST /api/v1/models/download, GET /api/v1/models/download/status/<id>, /api/v1/models,
      /api/v0/models and /v1/models from fixtures. test_catalog_jobs.py drives the download
      flow on it; test_catalog_healer.py uses only its /v1/models answer, so the `lms` wake
      gate (server._lms_gate_open's probe) stays on for TM-2's healer tests.
      bug_mmproj_beside_chat_entry RTM-01 (APPROVED 2026-11-27, "the install job against the
      approved fake LM Studio port, extended"): `extra` files written beside the model on
      "completion", as LM Studio's downloader places a repo's mmproj-F32.gguf.
  TM-2 (approved 2026-11-14, re-scoped to the healer 2026-11-15/16; option (a) approved
      2026-11-16, "Both"): fake_lms(), a fake `lms` executable in a temp dir (the multi_engine
      TM-3 pattern) that prints fixture JSON for `ps --json`/`ls --json`, exits per a scenario
      file, appends each argv to a log and, under option (a), answers `ps` per call by call
      order and makes `load` block until the test releases a file. T-41 uses a scenario of
      one static `ps` answer only. It is installed with tests/standin.py, so the code under
      test starts it by path on Linux and on Windows alike (FakeLms.exe is that path).
"""
import contextlib
import http.server
import json
import os
import tempfile
import threading
import time

import sparse_file                     # beside this file: a big placeholder that stores nothing
import standin                         # tests/ is on sys.path of every suite that uses this

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def tree(root):
    """{relative path: (size, mtime_ns)} of everything under `root`: the snapshot that
    bug_mmproj_beside_chat_entry RT-08 compares before and after (a helper, not a stand-in)."""
    out = {}
    for base, dirs, files in os.walk(root):
        for n in dirs + files:
            p = os.path.join(base, n)
            s = os.lstat(p)
            out[os.path.relpath(p, root)] = (s.st_size, s.st_mtime_ns)
    return out


def _fixture(name):
    with open(os.path.join(FIXTURES, name)) as f:
        return json.load(f)


class FakeLMStudio:
    """TM-1 (approved): a stdlib http.server LM Studio on an ephemeral port.

    `download` is the POST's answer (a captured fixture, or "malformed"). Each status poll
    answers the next of `statuses` (the last repeats): {"status", "downloaded_bytes"}, or 404
    when `known` is False. On poll number `complete_at` (or on the POST when `write_on_post`)
    it writes `content` to `path` ("completion"), and each (path, size) of `extra` as a
    sparse file (RTM-01: the projector LM Studio places beside the model)."""

    def __init__(self, path, content, download="downloading", statuses=None, complete_at=None,
                 write_on_post=False, known=True, extra=()):
        self.path, self.content, self.extra = path, content, tuple(extra)
        self.download = download
        self.statuses = statuses or [{"status": "downloading", "downloaded_bytes": 1}]
        self.complete_at, self.write_on_post, self.known = complete_at, write_on_post, known
        self.posts, self.polls = [], 0
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body):
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/api/v1/models":
                    return self._send(200, {"models": []})
                if self.path in ("/api/v0/models", "/v1/models"):
                    return self._send(200, {"object": "list", "data": []})
                prefix = "/api/v1/models/download/status/"
                if self.path.startswith(prefix):
                    return self._send(*fake.status(self.path[len(prefix):]))
                return self._send(404, {"error": "Unexpected endpoint or method"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path != "/api/v1/models/download":
                    return self._send(404, {"error": "Unexpected endpoint or method"})
                fake.posts.append(body)
                if fake.write_on_post:
                    fake.complete()
                if fake.download == "malformed":
                    return self._send(200, b"<html>not json</html>")
                name = {"downloading": "lmstudio_download_downloading.json",
                        "already": "lmstudio_download_already.json"}[fake.download]
                return self._send(200, _fixture(name))

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def complete(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(self.content)
        for path, size in self.extra:
            sparse_file.make(path, size)

    def status(self, job_id):
        self.polls += 1
        if self.complete_at is not None and self.polls == self.complete_at:
            self.complete()
        if not self.known or job_id != "job_34acf11ad1":
            return 404, {"error": f"No download job with id {job_id}"}
        item = self.statuses[min(self.polls - 1, len(self.statuses) - 1)]
        return 200, dict({"job_id": job_id, "total_size_bytes": len(self.content),
                          "started_at": "2026-11-18T15:59:12.225Z", "bytes_per_second": 1,
                          "estimated_completion": None}, **item)

    def down(self):
        self.srv.shutdown()
        self.srv.server_close()


# ---- TM-2: the fake `lms` ------------------------------------------------------------------
_FAKE_LMS = r"""import json, os, sys, time
HERE = {here!r}
args = sys.argv[1:]
with open(os.path.join(HERE, "argv.log"), "a") as f:
    f.write(" ".join(args) + "\n")
with open(os.path.join(HERE, "scenario.json")) as f:
    scenario = json.load(f)


def nth(kind):
    path = os.path.join(HERE, kind + ".count")
    n = int(open(path).read()) if os.path.exists(path) else 0
    with open(path, "w") as f:
        f.write(str(n + 1))
    seq = scenario.get(kind) or [None]
    return seq[min(n, len(seq) - 1)]


cmd = args[0] if args else ""
if cmd in ("ps", "ls"):
    # `ps` by call order (option (a)); `ls` is one static answer, as approved.
    rows = nth("ps") if cmd == "ps" else (scenario.get("ls") or [[]])[0]
    if rows is None:
        sys.stderr.write("lms " + cmd + " failed (scenario)\n")
        sys.exit(1)
    print(json.dumps(rows))
    sys.exit(0)
if cmd == "load":
    step = nth("load") or {{}}
    if step.get("block"):
        open(os.path.join(HERE, "load.started"), "w").close()
        while not os.path.exists(os.path.join(HERE, "release")):
            time.sleep(0.02)
    sys.stdout.write(step.get("out", ""))
    sys.exit(step.get("rc", 0))
if cmd == "unload":
    sys.exit(scenario.get("unload_rc", 0))
sys.exit(0)
"""


class FakeLms:
    """TM-2's fake `lms` in its own temp dir: `exe` is its path (server.LMS_BIN in the test),
    `scenario` what it answers: {"ps": [rows per call, the last repeats; None = exit 1],
    "ls": [one static rows answer], "load": [{"rc", "out", "block"} per call], "unload_rc"}."""

    def __init__(self, scenario):
        self.dir = tempfile.mkdtemp(prefix="igorlm-tm2-lms-")
        with open(os.path.join(self.dir, "scenario.json"), "w") as f:
            json.dump(scenario, f)
        # started by path on Linux and on Windows (tests/standin.py)
        self.exe = standin.program(self.dir, "lms", _FAKE_LMS.format(here=self.dir))

    def argv(self):
        """Every argv the fake was run with, in order."""
        path = os.path.join(self.dir, "argv.log")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [line.split(" ") if line else [] for line in f.read().split("\n")[:-1]]

    def loads(self):
        return [a for a in self.argv() if a[:1] == ["load"]]

    def wait_load_started(self, timeout=30.0):
        """Block until a blocking `load` has started (True), or the timeout passes."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if os.path.exists(os.path.join(self.dir, "load.started")):
                return True
            time.sleep(0.02)
        return False

    def release(self):
        open(os.path.join(self.dir, "release"), "w").close()

    def remove(self):
        import shutil
        shutil.rmtree(self.dir, True)


@contextlib.contextmanager
def fake_lms(scenario):
    """FakeLms for the duration of the block, removed afterwards."""
    fake = FakeLms(scenario)
    try:
        yield fake
    finally:
        fake.release()                       # never leave a blocked load behind
        fake.remove()
