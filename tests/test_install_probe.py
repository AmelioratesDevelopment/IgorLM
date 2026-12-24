#!/usr/bin/env python3
"""The installer's first engine config (step 5): T-35 (D11 "Never guess") and RT-18..RT-20
(bug_release_install_fresh_findings D4, FR-12).

T-35: the probe never picks a model from LM Studio's listing. /api/v0/models rows carry no
device field: a live listing shows a device-prefixed instance id (an LM Link peer's) and a
bare model key side by side, and nothing says which device holds either (gate H1).
probe_local() therefore returns None whenever LM Studio answers and says so, pointing at
Settings. It no longer claims that install.sh's next line says "not reachable" (D4 retired
that sentence). Unreachable stays a quiet None.

RT-18..RT-20: backends.first_config() and its CLI
`python3 -m igorlm.backends first-config PATH --chat-model M --context N
--local-copy yes|no|unknown [--url U]` (the B/D contract) write `[engine.local]` naming M
and N, the values install.sh takes from IGORLM_CHAT_MODEL / IGORLM_CHAT_CTX, never a
model read from the listing, so an LM Link row never becomes an engine. Exit 0 = written and
LM Studio answered; 3 = written and LM Studio did not answer; 1 = error, nothing written.
One output line, which never says "not reachable" after an answer and never says "edit
before first use". PATH is written atomically and never overwritten.

No test double: RTM-02 (a fake `lms`, end to end) is Phase B's, in
tests/test_install_release.py, and is not written here. Every case runs the real code
against a real stdlib http.server (SimpleHTTPRequestHandler, its access log silenced)
serving recorded /api/v0/models payloads as static files from a temp directory on an
ephemeral port, or against a closed port; the CLI runs as a real `python3 -m` subprocess.
"Never spawns" is watched with a real CPython audit hook (sys.addaudithook), which only
records events.

Hermetic: IGORLM_MODELS_FILE, IGORLM_BACKENDS and IGORLM_BALANCER point at temp paths
or a closed port before any igorlm import, and the CLI subprocesses get a temp HOME.
Nothing here contacts LM Studio (:1234), the balancer (:1235) or the daemon (:1236).

Run: python3 tests/test_install_probe.py
"""
import atexit
import functools
import http.server
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(ROOT, "tests"))
import release_install_fixture as rif  # noqa: E402  (home_vars, WINDOWS_KEEP)
SAFE = tempfile.mkdtemp(prefix="igorlm-install-probe-test-")
atexit.register(shutil.rmtree, SAFE, True)


def _closed_port():
    """A loopback port nothing listens on (bound, read, released)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# The probe never posts anywhere but the URL it is given; the balancer is pointed at a
# closed port anyway, so nothing here could reach the user's :1235 (T-39's rule).
HERMETIC = {"IGORLM_MODELS_FILE": os.path.join(SAFE, "absent", "models.json"),
            "IGORLM_BACKENDS": os.path.join(SAFE, "backends.toml"),
            "IGORLM_BALANCER": f"http://127.0.0.1:{_closed_port()}/v1"}
os.environ.update(HERMETIC)
from igorlm import backends  # noqa: E402

KEY = "qwen3.6-35b-a3b"
CTX = 172032
ANSWERED_WORDS = ("LM Studio answered", "Settings", "igorlmctl settings",
                  "igorlmctl models")
NEVER_SAID = ("not reachable", "edit [engine.local]", "before first use")
SPAWN_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn",
                "os.fork", "os.forkpty", "pty.spawn")
SPAWNED = []


def _watch(event, args):
    """Audit hook: record every process-creation event (it records, never alters)."""
    if event in SPAWN_EVENTS:
        SPAWNED.append((event, repr(args)[:200]))


sys.addaudithook(_watch)


# ---- recorded payloads (the shape of LM Studio's /api/v0/models) ---------------------------
def model(ident, state="loaded", ctx=CTX, kind="llm"):
    """One /api/v0/models row (no device field, as live); `loaded_context_length` only for a
    loaded row."""
    r = {"id": ident, "object": "model", "type": kind, "publisher": "unsloth",
         "arch": "qwen35moe", "compatibility_type": "gguf", "quantization": "IQ3_XXS",
         "state": state, "max_context_length": 262144}
    if state == "loaded":
        r["loaded_context_length"] = ctx
    return r


EMBED = model("text-embedding-nomic-embed-text-v1.5", state="not-loaded", kind="embeddings")
LINK_IDS = (f"desk-{KEY}", f"remote-{KEY}", "laptop-qwen3-8b")
LISTINGS = {
    # The live shape (2026-11-14): a device-prefixed instance id beside the bare key.
    "live": [model(f"desk-{KEY}"), model(KEY), EMBED],
    "live-bare-not-loaded": [model(KEY, state="not-loaded"), model(f"desk-{KEY}"), EMBED],
    "single-prefixed": [model(f"desk-{KEY}")],
    "peer-prefixed": [model(KEY, state="not-loaded"), model(f"remote-{KEY}")],
    "bare-only": [model(KEY), EMBED],
    "duplicated": [model(KEY), model(KEY, ctx=131072), EMBED],
    "two-instances": [model(f"desk-{KEY}"), model(f"remote-{KEY}"),
                      model(KEY, state="not-loaded")],
    # LM Link peers only: the approved model and another model, both on other devices.
    "link-only": [model(f"remote-{KEY}"), model("laptop-qwen3-8b", ctx=32768)],
    "nothing-loaded": [model(KEY, state="not-loaded"), EMBED],
    "empty": [],
    "garbage-rows": ["x", 7, None, {"id": 3, "state": "loaded"}],
}


# ---- the real HTTP servers -----------------------------------------------------------------
class _QuietFiles(http.server.SimpleHTTPRequestHandler):
    """The stdlib static-file handler with its access log silenced; nothing else changed."""

    def log_message(self, format, *args):  # noqa: A002 - the stdlib's parameter name
        return


def _start_server(www):
    """A real stdlib HTTP server on an ephemeral loopback port serving `www` as static
    files; its base URL (a bare http://host:port)."""
    handler = functools.partial(_QuietFiles, directory=www)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    atexit.register(srv.server_close)
    atexit.register(srv.shutdown)          # atexit runs LIFO: shutdown, then close
    return f"http://127.0.0.1:{srv.server_address[1]}"


def _write_models(root, body):
    """root/api/v0/models = `body` (a list of rows is wrapped as LM Studio wraps it; a str
    is served verbatim)."""
    d = os.path.join(root, "api", "v0")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "models"), "w") as f:
        f.write(body if isinstance(body, str) else json.dumps({"object": "list", "data": body}))


@functools.lru_cache(maxsize=None)
def static_server():
    """One shared server for the probe cases: each case's payload is <case>/api/v0/models."""
    www = os.path.join(SAFE, "www")
    os.makedirs(www, exist_ok=True)
    return www, _start_server(www)


def serve(case, body):
    """The (path-prefixed) base URL under which /api/v0/models is `body`."""
    www, base = static_server()
    _write_models(os.path.join(www, case), body)
    return f"{base}/{case}"


NOT_JSON = "{not json"


@functools.lru_cache(maxsize=None)
def lmstudio(case):
    """A server of its own for LISTINGS[case] (or, for "not-json", a body that is not JSON)
    at a bare http://127.0.0.1:<port>, the only URL form an engine config takes
    (backends.url_problem)."""
    www = os.path.join(SAFE, "lmstudio", case)
    _write_models(www, NOT_JSON if case == "not-json" else LISTINGS[case])
    return _start_server(www)


def probe(url):
    """probe_local(url) with what it printed captured: (result, text)."""
    out = io.StringIO()
    result = backends.probe_local(url, out=out)
    return result, out.getvalue()


def answered(got, said, case):
    assert got is None, (case, got)
    for word in ANSWERED_WORDS:
        assert word in said, (case, word, said)
    for word in NEVER_SAID:
        assert word not in said, (case, word, said)


def fresh(name):
    """A path in an empty directory of its own (so leftovers can be seen)."""
    d = tempfile.mkdtemp(dir=SAFE, prefix=f"{name}-")
    return os.path.join(d, "backends.toml")


def text_of(path):
    """The file's text."""
    with open(path) as f:
        return f.read()


def written(path):
    """The written file's text and its [engine.*] tables (parsed by tomllib)."""
    text = text_of(path)
    return text, tomllib.loads(text)["engine"]


def assert_config(path, url, chat_model=KEY, ctx=CTX):
    """PATH holds exactly one engine, `local` at `url` naming `chat_model` and `ctx`, which
    backends.load() accepts as is; no LM Link id appears; nothing else is in the directory."""
    text, engines = written(path)
    assert list(engines) == ["local"], engines
    e = engines["local"]
    assert (e["url"], e["model"], e["context_budget"]) == (url, chat_model, ctx), e
    assert e["parallel"] == 1 and e["suppresses_reasoning"] is True, e
    for ident in LINK_IDS:
        assert ident not in text, (ident, text)
    loaded = backends.load(path)
    assert [x["name"] for x in loaded] == ["local"], loaded
    assert os.listdir(os.path.dirname(path)) == ["backends.toml"], os.listdir(
        os.path.dirname(path))
    return text


def assert_line(line, path, chat_model=KEY):
    """One line naming the file and the model, and never the old misleading words."""
    assert "\n" not in line.strip(), line
    assert path in line and chat_model in line, line
    for word in NEVER_SAID:
        assert word not in line, (word, line)


# ---- T-35 ----------------------------------------------------------------------------------
def t35_an_answering_lm_studio_never_gives_a_model():
    """T-35, D11: every listing LM Studio can answer with gives None, and the probe says
    LM Studio answered and that models are chosen in Settings. D4: it no longer says that
    the installer's next line reads "not reachable"."""
    for case, rows in LISTINGS.items():
        answered(*probe(serve(f"a-{case}", rows)), case)


def t35_unreachable_or_not_json_is_a_quiet_none():
    """A closed port (LM Studio down) or a body that is not JSON: None and nothing printed."""
    for url in (f"http://127.0.0.1:{_closed_port()}", serve("not-json", "{not json")):
        got, said = probe(url)
        assert got is None and said == "", (url, got, said)


def t35_the_message_goes_to_stderr_by_default():
    """With no `out`, the message reaches stderr, which the installer's terminal shows."""
    err, real = io.StringIO(), sys.stderr
    sys.stderr = err
    try:
        got = backends.probe_local(serve("stderr", LISTINGS["live"]))
    finally:
        sys.stderr = real
    answered(got, err.getvalue(), "stderr")


def t35_the_probe_has_no_accept_path_left():
    """D11 removed the accept path: no model-picking helper is left in backends."""
    for gone in ("probe_choice", "_key_of", "_probe_accepted"):
        assert not hasattr(backends, gone), gone


# ---- RT-18 ---------------------------------------------------------------------------------
def rt18_an_answering_lm_studio_gets_m_and_n_for_every_local_copy():
    """RT-18: against the live-shaped listing with LM Link rows, every --local-copy value
    gives exit 0 and the same one-engine file naming M and N; the line names what was
    written and never says "not reachable"."""
    url = lmstudio("live")
    texts = set()
    for copy in backends.LOCAL_COPY_VALUES:
        path = fresh(f"rt18-{copy}")
        code, line = backends.first_config(path, KEY, CTX, copy, url=url)
        assert code == backends.FIRST_CONFIG_ANSWERED == 0, (copy, code, line)
        texts.add(assert_config(path, url))
        assert_line(line, path)
        assert "LM Studio answered" in line, line
    assert len(texts) == 1, texts
    assert set(backends.LOCAL_COPY_VALUES) == {"yes", "no", "unknown"}


def rt18_the_line_states_the_local_copy_fact():
    """RT-18 / FR-13: the line repeats step 4's fact: "yes" says M is on this machine, "no"
    that it is not on this machine yet, "unknown" says neither."""
    url = lmstudio("live")
    said = {c: backends.first_config(fresh(f"fact-{c}"), KEY, CTX, c, url=url)[1]
            for c in backends.LOCAL_COPY_VALUES}
    assert "is on this machine" in said["yes"], said
    assert "not on this machine yet" in said["no"], said
    assert "on this machine" not in said["unknown"], said


def rt18_no_listing_row_ever_becomes_an_engine():
    """RT-18 / DEC-5 (and T-35's rule): whatever the listing holds (LM Link peers only, a
    device-prefixed id alone, duplicates, nothing, garbage), the file names M and N alone
    and exit is 0, because LM Studio answered with JSON."""
    for case in LISTINGS:
        url = lmstudio(case)
        path = fresh(f"rows-{case}")
        code, line = backends.first_config(path, KEY, CTX, "no", url=url)
        assert code == 0, (case, code, line)
        assert_config(path, url)
        assert_line(line, path)


def rt18_unreachable_gives_3_and_the_same_file():
    """RT-18: a closed port (and an answer that is not JSON) gives exit 3 and the same file;
    the line says IgorLM uses it once LM Studio runs."""
    answered_path = fresh("rt18-answered")
    backends.first_config(answered_path, KEY, CTX, "yes", url=lmstudio("live"))
    want = written(answered_path)[1]["local"]
    for url in (f"http://127.0.0.1:{_closed_port()}", lmstudio("not-json")):
        path = fresh("rt18-down")
        code, line = backends.first_config(path, KEY, CTX, "yes", url=url)
        assert code == backends.FIRST_CONFIG_UNREACHABLE == 3, (url, code, line)
        assert_config(path, url)
        got = written(path)[1]["local"]
        assert {**got, "url": None} == {**want, "url": None}, (got, want)
        assert_line(line, path)
        assert "once LM Studio runs" in line, line


def rt18_first_config_never_spawns_a_process():
    """first_config and probe_local never create a process (no `lms`), answered or not."""
    SPAWNED.clear()
    backends.first_config(fresh("spawn-a"), KEY, CTX, "yes", url=lmstudio("live"))
    backends.first_config(fresh("spawn-b"), KEY, CTX, "no",
                          url=f"http://127.0.0.1:{_closed_port()}")
    for case, rows in LISTINGS.items():
        probe(serve(f"spawn-{case}", rows))
    assert SPAWNED == [], SPAWNED


def rt18_errors_write_nothing():
    """Exit 1 and nothing written: an existing PATH (file, or a dangling link, never
    followed), a bad M, N, --local-copy or URL. An existing file keeps its bytes."""
    url = lmstudio("live")
    path = fresh("exists")
    with open(path, "w") as f:
        f.write("# the user's own\n")
    code, line = backends.first_config(path, KEY, CTX, "yes", url=url)
    assert code == backends.FIRST_CONFIG_ERROR == 1, (code, line)
    assert text_of(path) == "# the user's own\n"
    assert path in line and "\n" not in line.strip(), line

    link = fresh("dangling")
    target = os.path.join(SAFE, "nowhere", "backends.toml")
    os.symlink(target, link)
    assert backends.first_config(link, KEY, CTX, "yes", url=url)[0] == 1
    assert os.path.islink(link) and not os.path.exists(target)

    bad = [(KEY, 0, "yes", url), (KEY, -5, "yes", url), (KEY, "big", "yes", url),
           (KEY, True, "yes", url), ("", CTX, "yes", url), ("has space", CTX, "yes", url),
           ("back\\slash", CTX, "yes", url), ("quote'd", CTX, "yes", url),
           ("x\ny", CTX, "yes", url), (KEY, CTX, "maybe", url),
           (KEY, backends.CONTEXT_MAX + 1, "yes", url),
           (KEY, CTX, "yes", f"{url}/v1"), (KEY, CTX, "yes", "ftp://127.0.0.1:1")]
    for m, n, copy, u in bad:
        p = fresh("bad")
        code, line = backends.first_config(p, m, n, copy, url=u)
        assert code == 1, (m, n, copy, u, code, line)
        assert os.listdir(os.path.dirname(p)) == [], (m, n, copy, u)
        assert line and "\n" not in line.strip(), line


def rt18_a_path_with_a_newline_still_gives_one_line():
    """One line holds for any PATH: a control character in it is refused (exit 1) and the
    line shows the path escaped."""
    path = fresh("nl").replace("backends.toml", "back\nends.toml")
    code, line = backends.first_config(path, KEY, CTX, "yes", url=lmstudio("live"))
    assert code == 1 and "\n" not in line and repr(path) in line, (code, line)
    assert os.listdir(os.path.dirname(path)) == [], path


def rt18_a_file_where_the_folder_should_be_is_named():
    """A regular file where PATH's folder should be: exit 1, and the line says it is not a
    directory (not that PATH already exists)."""
    blocker = fresh("blocker")
    with open(blocker, "w") as f:
        f.write("")
    code, line = backends.first_config(os.path.join(blocker, "backends.toml"), KEY, CTX,
                                       "yes", url=lmstudio("live"))
    assert code == 1 and "is not a directory" in line and "already exists" not in line, line


# ---- RT-19 ---------------------------------------------------------------------------------
def cli(*args, flags=(), extra_env=None):
    """The real `python3 -m igorlm.backends first-config ...` from the checkout root, as
    install.sh runs it, in a temp HOME: (rc, stdout, stderr)."""
    home = tempfile.mkdtemp(dir=SAFE, prefix="home-")
    # Nothing of the caller's but PATH and, on Windows, the system's own variables: without
    # SystemRoot no process there can open a socket, and every probe would read "did not answer".
    env = {k: v for k, v in os.environ.items() if k.upper() in rif.WINDOWS_KEEP}
    env.update(rif.home_vars(home), PATH=os.environ.get("PATH", "/usr/bin:/bin"), **HERMETIC,
               **(extra_env or {}))
    p = subprocess.run([sys.executable, *flags, "-m", "igorlm.backends", *args], cwd=ROOT,
                       env=env, capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout, p.stderr


def one_line(out, err):
    assert out.count("\n") == 1 and out.endswith("\n"), (out, err)
    assert err == "", err
    return out.strip()


def rt19_the_cli_exit_codes_and_one_line():
    """RT-19: 0 when LM Studio answered, 3 on a closed port, 1 when PATH exists (its bytes
    kept); exactly one line on stdout each time, nothing on stderr. The first run uses -S
    (no site-packages): the CLI needs no third-party import."""
    url = lmstudio("live")
    path = fresh("cli-ok")
    rc, out, err = cli("first-config", path, "--chat-model", KEY, "--context", str(CTX),
                       "--local-copy", "yes", "--url", url, flags=("-S",))
    line = one_line(out, err)
    assert rc == 0, (rc, out, err)
    assert_config(path, url)
    assert_line(line, path)

    before = text_of(path)
    rc, out, err = cli("first-config", path, "--chat-model", "other", "--context", "4096",
                       "--local-copy", "no", "--url", url)
    assert rc == 1 and text_of(path) == before, (rc, out, err)
    one_line(out, err)

    down = f"http://127.0.0.1:{_closed_port()}"
    path = fresh("cli-down")
    rc, out, err = cli("first-config", path, "--chat-model", KEY, "--context", str(CTX),
                       "--local-copy", "unknown", "--url", down)
    line = one_line(out, err)
    assert rc == 3, (rc, out, err)
    assert_config(path, down)
    assert "once LM Studio runs" in line, line


def rt19_the_cli_refuses_bad_arguments_with_exit_1():
    """RT-19: a missing or bad flag, or an unknown command, is exit 1 (never argparse's 2)
    with one line and nothing written."""
    url = lmstudio("live")
    cases = [("--context", str(CTX), "--local-copy", "yes"),               # no --chat-model
             ("--chat-model", KEY, "--local-copy", "yes"),                 # no --context
             ("--chat-model", KEY, "--context", str(CTX)),                 # no --local-copy
             ("--chat-model", KEY, "--context", "0", "--local-copy", "yes"),
             ("--chat-model", KEY, "--context", "big", "--local-copy", "yes"),
             ("--chat-model", KEY, "--context", str(CTX), "--local-copy", "maybe"),
             ("--chat-model", KEY, "--context", str(CTX), "--local-copy", "yes",
              "--url", f"{url}/v1"),
             ("--chat-model", KEY, "--context", str(CTX), "--local-copy", "yes", "--bogus"),
             ("--chat-model", KEY, "--context", str(CTX), "--local-copy", "yes", "--help")]
    for extra in cases:
        path = fresh("cli-bad")
        rc, out, err = cli("first-config", path, *extra)
        assert rc == 1, (extra, rc, out, err)
        assert (out + err).strip().count("\n") == 0 and (out + err).strip(), (extra, out, err)
        assert os.listdir(os.path.dirname(path)) == [], extra
    for argv in (("no-such-command",), ()):
        rc, out, err = cli(*argv)
        assert rc == 1, (argv, rc, out, err)


def rt19_a_proxy_in_the_environment_is_never_used():
    """RT-19 (gate H1): LM Studio is on loopback, so http_proxy / HTTP_PROXY (here a closed
    port) must not turn an answer into exit 3; every other loopback call in IgorLM already
    bypasses proxies. A fresh process, because urlopen caches its proxy settings."""
    dead = f"http://127.0.0.1:{_closed_port()}"
    path = fresh("cli-proxy")
    rc, out, err = cli("first-config", path, "--chat-model", KEY, "--context", str(CTX),
                       "--local-copy", "yes", "--url", lmstudio("live"),
                       extra_env={"http_proxy": dead, "HTTP_PROXY": dead})
    assert rc == 0, (rc, out, err)
    assert "LM Studio answered" in one_line(out, err)


# ---- RT-20 ---------------------------------------------------------------------------------
def rt20_the_override_model_and_context_are_written_never_the_template():
    """RT-20 / EC-14: IGORLM_CHAT_MODEL=override-chat-x and IGORLM_CHAT_CTX=65536 (as
    install.sh passes them) are written; the template's literal model and context are not."""
    url = lmstudio("live")
    path = fresh("rt20-fn")
    code, _ = backends.first_config(path, "override-chat-x", 65536, "yes", url=url)
    assert code == 0
    text = assert_config(path, url, chat_model="override-chat-x", ctx=65536)
    assert KEY not in text and str(CTX) not in text, text

    path = fresh("rt20-cli")
    rc, out, err = cli("first-config", path, "--chat-model", "override-chat-x",
                       "--context", "65536", "--local-copy", "no", "--url", url)
    assert rc == 0, (rc, out, err)
    text = assert_config(path, url, chat_model="override-chat-x", ctx=65536)
    assert KEY not in text and str(CTX) not in text, text
    assert "override-chat-x" in one_line(out, err)


TESTS = [t35_an_answering_lm_studio_never_gives_a_model,
         t35_unreachable_or_not_json_is_a_quiet_none,
         t35_the_message_goes_to_stderr_by_default,
         t35_the_probe_has_no_accept_path_left,
         rt18_an_answering_lm_studio_gets_m_and_n_for_every_local_copy,
         rt18_the_line_states_the_local_copy_fact,
         rt18_no_listing_row_ever_becomes_an_engine,
         rt18_unreachable_gives_3_and_the_same_file,
         rt18_first_config_never_spawns_a_process,
         rt18_errors_write_nothing,
         rt18_a_path_with_a_newline_still_gives_one_line,
         rt18_a_file_where_the_folder_should_be_is_named,
         rt19_the_cli_exit_codes_and_one_line,
         rt19_the_cli_refuses_bad_arguments_with_exit_1,
         rt19_a_proxy_in_the_environment_is_never_used,
         rt20_the_override_model_and_context_are_written_never_the_template]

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
