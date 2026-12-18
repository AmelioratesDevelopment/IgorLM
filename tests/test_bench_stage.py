#!/usr/bin/env python3
"""Tests for igorlm/bench_stage.py: the one isolation site of a bench run
(feature_igorlm_bench Task 2.1, FR-7, NFR-1; T-9, Task 2.4).

The "real HOME" in every test is a throwaway tree (bench_fixture.fake_home) holding a ledger,
a raw output, clew state, a Claude Code dir and an LM Studio home; every live address in its
environment is a closed port. Nothing here reads or writes the user's own state.

  * T-9: stage() then importing the real server in a subprocess and calling _ledger(...)
    writes only under the throwaway directory; the fake real-HOME tree is byte-identical
    before and after; XDG_STATE_HOME and CLEW_STATE_HOME point inside;
  * the child's own check (isolation_problems, run by every bench worker after it imports
    the server) passes inside a stage and names server.LEDGER when HOME escapes it;
  * environment hygiene: an IGORLM_* knob naming an absolute path or a URL, CLEW_*, XDG_*,
    CLAUDE*, ANTHROPIC_* and DBUS_* never reach the child; plain knobs and the read-only
    allowlist do; LM Studio autostart is off;
  * the corpus is copied into the stage; LM Studio's home is linked in (the system under test),
    Claude Code's dir is not;
  * `live`: the real backends.toml, models.json and mode file are copied, the live balancer
    URL is the one read before HOME moved, vision reuses the daemon's port;
  * `staged`: a backends.toml naming only the local engine, a real balancer.py started on an
    ephemeral port and stopped at teardown; vision gets its own ephemeral port;
  * teardown always runs and removes the stage, also after an exception, and stops every
    process still carrying the stage's mark (a vision engine, a tool's own-session child),
    except one running exactly an LM Studio install executable (N4: its daemon or app, which
    would inherit the mark if started from a worker), never a whole folder: the stage's own
    llama-server from LM Studio's backends folder is swept (C1);
  * the server defaults the stage re-spells (live balancer, vision port, pidfile name,
    clew-mcp name) match the server's own;
  * T-C13 (FR-C18): a staged chat model (bench_stage.ChatModel) is written into the staged
    [engine.local] (model, context_budget, parallel) and the child's IGORLM_CHAT_MODEL /
    _CTX / _PARALLEL, over the user's own knobs, and the staged child's server resolves it as
    its chat model; without one the stage is today's (RT-C2); the live target refuses one.

Nothing is mocked: the server, balancer and git are real; ports are ephemeral.

  * bug_bench_host_ram_and_dead_session OD-5: the stage root is under the state directory of
    the environment handed over (disk, not /tmp); its folders go when empty; a stale stage a
    killed run left is swept.

Run: python3 tests/test_bench_stage.py (needs the venv: it imports igorlm/server.py)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from igorlm import bench_stage  # noqa: E402

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LEDGER_PROBE = """
import json, os, sys
from igorlm import server, briefing_log, clew_state
server._ledger("digest", 4096, {"prompt_tokens": 10, "completion_tokens": 5}, 40, 12)
print(json.dumps({"ledger": server.LEDGER, "state": briefing_log.state_dir(),
                  "clew": clew_state.state_home(), "home": os.path.expanduser("~")}))
"""
TWO_ENGINES = ('[engine.local]\nurl = "{local}"\nmodel = "local-model"\ncontext_budget = 32768\n'
               'parallel = 2\n\n[engine.peer]\nurl = "http://10.0.0.9:1234"\nmodel = "peer-model"\n'
               'context_budget = 16384\n')


def _child(st, code):
    """Run `code` in a fresh interpreter with the stage's environment (the worker's shape)."""
    return subprocess.run([sys.executable, "-c", code], env=st.env, cwd=fx.ROOT,
                          capture_output=True, text=True, timeout=120)


def _inside(path, root):
    return os.path.realpath(path).startswith(os.path.realpath(root) + os.sep)


# ---- T-9 ------------------------------------------------------------------------------------

def t9_a_ledger_write_in_the_staged_child_lands_in_the_stage():
    home = fx.fake_home()
    try:
        before = fx.listing(home)
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=fx.real_env(home)) as st:
            r = _child(st, LEDGER_PROBE)
            assert r.returncode == 0, r.stderr[-2000:]
            paths = json.loads(r.stdout.strip().splitlines()[-1])
            for name, p in paths.items():
                assert _inside(p, st.root), f"{name} escaped the stage: {p}"
            with open(paths["ledger"]) as f:
                (row,) = [json.loads(line) for line in f]
            assert row["tool"] == "digest", row
            assert row["est_claude_tokens_avoided"] == 4096 // 4 - 40 // 4, row
            assert _inside(st.env["XDG_STATE_HOME"], st.root)
            assert _inside(st.env["CLEW_STATE_HOME"], st.root)
            root = st.root
        assert fx.listing(home) == before, "the real HOME tree changed"
        assert not os.path.exists(root), "teardown removes the stage"
    finally:
        fx.rmtree(home)


def t9_the_childs_own_isolation_check_passes_and_catches_an_escape():
    home = fx.fake_home()
    try:
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=fx.real_env(home)) as st:
            check = "from igorlm import bench_stage; print(bench_stage.isolation_problems())"
            r = _child(st, check)
            assert r.returncode == 0 and r.stdout.strip() == "[]", (r.stdout, r.stderr[-1500:])
            st.env["HOME"] = home                       # a stage whose HOME escaped
            r = _child(st, check)
            assert "server.LEDGER" in r.stdout and home in r.stdout, r.stdout
    finally:
        fx.rmtree(home)


# ---- environment hygiene --------------------------------------------------------------------

def t_only_safe_variables_reach_the_child():
    home = fx.fake_home()
    try:
        env = fx.real_env(home, IGORLM_LEDGER=os.path.join(home, "ledger.jsonl"),
                          IGORLM_EFF_INDEX="~/.local/state/igorlm/eff.json",
                          IGORLM_SETTINGS_URL="http://127.0.0.1:1236/settings",
                          IGORLM_CHAT_MODEL="chat-x", IGORLM_VISION_MODEL="qwen/qwen3-vl",
                          CLEW_STATE_HOME=os.path.join(home, ".local/state/clew"),
                          XDG_STATE_HOME=os.path.join(home, ".local/state"),
                          XDG_RUNTIME_DIR="/run/user/1000", CLAUDECODE="1",
                          DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/1000/bus",
                          IGORLM_LMSTUDIO_AUTOSTART="1",
                          GIT_DIR=os.path.join(home, "repo.git"), GIT_WORK_TREE=home,
                          CLAUDE_CONFIG_DIR=os.path.join(home, ".claude"),
                          ANTHROPIC_API_KEY="sk-ant-dummy-not-a-key")
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=env) as st:
            e = st.env
            for gone in ("IGORLM_LEDGER", "IGORLM_EFF_INDEX", "IGORLM_SETTINGS_URL",
                         "XDG_RUNTIME_DIR", "CLAUDECODE", "CLAUDE_CONFIG_DIR",
                         "ANTHROPIC_API_KEY", "DBUS_SESSION_BUS_ADDRESS", "GIT_DIR",
                         "GIT_WORK_TREE"):
                assert gone not in e, f"{gone} reached the child"
            assert (e["IGORLM_CHAT_MODEL"], e["IGORLM_VISION_MODEL"]) == ("chat-x",
                                                                            "qwen/qwen3-vl")
            assert e["IGORLM_NVIDIA_SMI"] == env["IGORLM_NVIDIA_SMI"], "read-only allowlist"
            assert e["IGORLM_LMSTUDIO_AUTOSTART"] == "0", "a child never launches LM Studio"
            assert e["PYTHONPATH"] == bench_stage.REPO_ROOT
            assert _inside(e["CLEW_STATE_HOME"], st.root) and _inside(e["XDG_STATE_HOME"],
                                                                       st.root)
            assert e[bench_stage.STAGE_ENV] == st.root
            assert "IGORLM_LEDGER" in st.dropped and "ANTHROPIC_API_KEY" in st.dropped
            for knob in ("IGORLM_BACKENDS", "IGORLM_MODELS_FILE", "IGORLM_MODE_FILE"):
                assert _inside(e[knob], st.root), knob
            port = int(e["IGORLM_DAEMON_PORT"])
            assert port not in range(1234, 1238), "never a live port"
    finally:
        fx.rmtree(home)


# ---- corpus, LM Studio and Claude Code ------------------------------------------------------

def t_the_corpus_is_copied_and_lm_studio_is_linked_but_claude_is_not():
    home = fx.fake_home()
    try:
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=fx.real_env(home)) as st:
            assert _inside(st.corpus, st.root)
            assert fx.listing(st.corpus) == fx.listing(fx.FIXTURE), "a faithful copy"
            link = os.path.join(st.home, ".lmstudio")
            assert os.path.islink(link) and os.readlink(link) == os.path.join(home, ".lmstudio")
            assert not os.path.lexists(os.path.join(st.home, ".claude")), "never Claude Code"
            assert sorted(os.listdir(st.home)) == [".lmstudio"], os.listdir(st.home)
    finally:
        fx.rmtree(home)


# ---- live -----------------------------------------------------------------------------------

def t_live_copies_the_real_config_and_reuses_the_daemons_vision_port():
    home = fx.fake_home()
    try:
        cfg = os.path.join(home, ".config", "igorlm", "backends.toml")
        with open(cfg, "w") as f:
            f.write(TWO_ENGINES.format(local=fx.closed_url()))
        state = os.path.join(home, ".local", "state", "igorlm")
        with open(os.path.join(state, "models.json"), "w") as f:
            f.write('{"schema": 1}\n')
        with open(os.path.join(state, "mode"), "w") as f:
            f.write("local-only\n")
        env = fx.real_env(home)
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=env) as st:
            assert st.balancer_url == env["IGORLM_BALANCER"] == st.env["IGORLM_BALANCER"]
            assert open(st.env["IGORLM_BACKENDS"]).read() == open(cfg).read()
            assert open(st.env["IGORLM_MODELS_FILE"]).read() == '{"schema": 1}\n'
            assert open(st.env["IGORLM_MODE_FILE"]).read() == "local-only\n"
            assert st.vision_port == int(env["IGORLM_VISION_PORT"]) and st.vision_reuse
            assert st.env["IGORLM_VISION_PORT"] == env["IGORLM_VISION_PORT"]
            assert st.balancer_proc is None, "live never starts a balancer"
    finally:
        fx.rmtree(home)


# ---- staged ---------------------------------------------------------------------------------

def t_staged_starts_its_own_balancer_on_an_ephemeral_port_and_stops_it():
    home = fx.fake_home()
    try:
        local = fx.closed_url()
        with open(os.path.join(home, ".config", "igorlm", "backends.toml"), "w") as f:
            f.write(TWO_ENGINES.format(local=local))
        env = fx.real_env(home)
        with bench_stage.stage("staged", corpus_root=fx.FIXTURE, real_env=env) as st:
            toml = open(st.env["IGORLM_BACKENDS"]).read()
            assert "[engine.local]" in toml and local in toml and "peer" not in toml, toml
            assert 'model = "local-model"' in toml and "parallel = 2" in toml, toml
            base = st.balancer_url[:-len("/v1")]
            port = int(base.rsplit(":", 1)[1])
            assert port not in range(1234, 1238) and st.balancer_url != env["IGORLM_BALANCER"]
            with _OPENER.open(base + "/status", timeout=10) as r:
                status = json.load(r)
            assert status, "the staged balancer answers /status"
            assert st.vision_port != int(env["IGORLM_VISION_PORT"]) and not st.vision_reuse
            proc = st.balancer_proc
        assert proc.poll() is not None, "teardown stops the staged balancer"
        try:
            _OPENER.open(base + "/status", timeout=2)
        except OSError:
            pass
        else:
            raise AssertionError("the staged balancer still answers after teardown")
    finally:
        fx.rmtree(home)


def t_staged_without_a_local_engine_refuses():
    home = fx.fake_home()
    try:
        with open(os.path.join(home, ".config", "igorlm", "backends.toml"), "w") as f:
            f.write('[engine.peer]\nurl = "http://10.0.0.9:1234"\nmodel = "p"\n'
                    'context_budget = 8192\n')
        try:
            with bench_stage.stage("staged", corpus_root=fx.FIXTURE, real_env=fx.real_env(home)):
                pass
        except bench_stage.StageError as e:
            assert "local" in str(e), str(e)
        else:
            raise AssertionError("a staged run without a local LM Studio engine was staged")
    finally:
        fx.rmtree(home)


def t_the_respelled_layout_matches_its_owners():
    from igorlm import backends, briefing_log
    home = os.path.expanduser("~")
    assert os.path.join(home, bench_stage.CONFIG_REL) == backends.DEFAULT_PATH
    assert os.path.join(home, bench_stage.STATE_REL) == briefing_log.state_dir()


DEFAULTS_PROBE = """
import os
from igorlm import server
print(server.BALANCER, server.VISION_OWN_PORT, os.path.basename(server._OWN_PIDFILE),
      server.CLEW_MCP_NAME)
"""


def t_the_respelled_server_defaults_match_the_server():
    home = fx.fake_home()
    try:
        env = {k: v for k, v in fx.real_env(home).items()
               if k not in ("IGORLM_BALANCER", "IGORLM_VISION_PORT")}
        r = subprocess.run([sys.executable, "-c", DEFAULTS_PROBE], env=env, cwd=fx.ROOT,
                           capture_output=True, text=True, timeout=120)
        assert r.stdout.split() == [bench_stage.LIVE_BALANCER_DEFAULT,
                                    bench_stage.LIVE_VISION_PORT_DEFAULT,
                                    bench_stage.VISION_PIDFILE, bench_stage.CLEW_MCP_NAME], (
            r.stdout, r.stderr[-1500:])
    finally:
        fx.rmtree(home)


def t_teardown_stops_every_process_left_in_the_stage():
    home = fx.fake_home()
    try:
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=fx.real_env(home)) as st:
            stray = subprocess.Popen(["sleep", "120"], env=st.env, cwd=st.work,
                                     start_new_session=True)
        assert stray.wait(timeout=15) is not None, "a process of the stage outlived teardown"
    finally:
        fx.rmtree(home)


def _program_at(path):
    """A copy of sleep at `path`: a real process whose executable sits where a layout puts
    one (fixture placement; nothing is simulated)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copy2(shutil.which("sleep"), path)
    return path


def t_the_teardown_sweep_spares_only_lm_studios_exact_programs():
    home = fx.fake_home()
    try:
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=fx.real_env(home)) as st:
            assert st.protect == (), "no install location file in the fake LM Studio home"
            engine = _program_at(os.path.join(home, ".lmstudio", "extensions", "backends",
                                              "rt", "llama-server"))
            vision = subprocess.Popen([engine, "120", str(st.vision_port)], env=st.env,
                                      cwd=st.work, start_new_session=True)
            daemon = _program_at(os.path.join(tempfile.mkdtemp(prefix="bench-llmster-"),
                                              "llmster"))
            lmstudio = subprocess.Popen([daemon, "120"], env=st.env, cwd=st.work,
                                        start_new_session=True)
            st.protect = (os.path.realpath(daemon),)
        try:
            assert vision.wait(timeout=15) is not None, \
                "C1: the stage's llama-server from LM Studio's backends outlived teardown"
            assert lmstudio.poll() is None, "LM Studio's own program was stopped by the sweep"
        finally:
            lmstudio.kill()
            lmstudio.wait()
            fx.rmtree(os.path.dirname(daemon))
    finally:
        fx.rmtree(home)


# ---- teardown -------------------------------------------------------------------------------

def t_teardown_runs_after_an_exception_and_targets_are_checked():
    home = fx.fake_home()
    try:
        root = None
        try:
            with bench_stage.stage("live", corpus_root=fx.FIXTURE,
                                   real_env=fx.real_env(home)) as st:
                root = st.root
                raise KeyboardInterrupt
        except KeyboardInterrupt:
            pass
        assert root and not os.path.exists(root), "the stage is removed on Ctrl-C too"
        try:
            with bench_stage.stage("cloud", corpus_root=fx.FIXTURE, real_env=fx.real_env(home)):
                pass
        except bench_stage.StageError as e:
            assert "target" in str(e)
        else:
            raise AssertionError("an unknown target was staged")
    finally:
        fx.rmtree(home)


# ---- T-C13: the staged chat model (FR-C18, RT-C2) -----------------------------------------------
AUTOLOAD_PROBE = """
import json
from igorlm import server
print(json.dumps(server._autoload_engine()))
"""


def _write_two_engines(home, local):
    with open(os.path.join(home, ".config", "igorlm", "backends.toml"), "w") as f:
        f.write(TWO_ENGINES.format(local=local))


def tc13_a_staged_chat_model_is_written_in_one_place_and_wins_over_the_users_knobs():
    home = fx.fake_home()
    try:
        local = fx.closed_url()
        _write_two_engines(home, local)
        env = fx.real_env(home, IGORLM_CHAT_MODEL="users-own-model",
                          IGORLM_CHAT_CTX="999999", IGORLM_CHAT_PARALLEL="7")
        chat = bench_stage.ChatModel("box-entry-x", context=65536, parallel=1)
        with bench_stage.stage("staged", corpus_root=fx.FIXTURE, real_env=env,
                               chat_model=chat) as st:
            toml = open(st.env["IGORLM_BACKENDS"]).read()
            child_env = dict(st.env)
            r = _child(st, AUTOLOAD_PROBE)
    finally:
        fx.rmtree(home)
    assert 'model = "box-entry-x"' in toml and "local-model" not in toml, toml
    assert "context_budget = 65536" in toml and local in toml, toml
    assert (child_env["IGORLM_CHAT_MODEL"], child_env["IGORLM_CHAT_CTX"],
            child_env["IGORLM_CHAT_PARALLEL"]) == ("box-entry-x", "65536", "1"), child_env
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert (got["model"], got["ctx"], got["parallel"]) == ("box-entry-x", 65536, 1), got


def tc13_without_a_chat_model_the_stage_is_todays():
    home = fx.fake_home()
    try:
        local = fx.closed_url()
        _write_two_engines(home, local)
        env = fx.real_env(home, IGORLM_CHAT_MODEL="users-own-model")
        want = bench_stage.local_engine_toml(os.path.join(home, ".config", "igorlm",
                                                          "backends.toml"))
        with bench_stage.stage("staged", corpus_root=fx.FIXTURE, real_env=env) as st:
            toml = open(st.env["IGORLM_BACKENDS"]).read()
            child_env = dict(st.env)
    finally:
        fx.rmtree(home)
    assert toml == want, (toml, want)
    assert child_env["IGORLM_CHAT_MODEL"] == "users-own-model", "a plain knob still passes"
    assert "IGORLM_CHAT_CTX" not in child_env


def tc13_a_chat_model_is_staged_only_for_the_staged_target():
    home = fx.fake_home()
    try:
        try:
            with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=fx.real_env(home),
                                   chat_model=bench_stage.ChatModel("box-entry-x")):
                pass
        except bench_stage.StageError as e:
            assert "staged" in str(e), e
        else:
            raise AssertionError("a chat model was staged behind the live balancer")
    finally:
        fx.rmtree(home)


def t_probe_identifier_is_the_staged_local_engines_model():
    """bug_bench_profile_probe_identity (D4): a run without --profile measures the model the
    local engine names, the same table local_engine_toml() stages; no readable local engine
    is None (the probe then falls back to the single local LLM row), never an exception."""
    home = fx.fake_home()
    try:
        env = fx.real_env(home)
        assert bench_stage.configured_chat_model(env) is None, "no backends.toml"
        path = os.path.join(home, ".config", "igorlm", "backends.toml")
        _write_two_engines(home, fx.closed_url())
        assert bench_stage.configured_chat_model(env) == "local-model"
        alt = os.path.join(home, "alt.toml")
        with open(alt, "w") as f:
            f.write('[engine.box]\nurl = "http://127.0.0.1:1234/v1"\nmodel = "box-m"\n'
                    'context_budget = 8192\n')
        assert bench_stage.configured_chat_model(dict(env, IGORLM_BACKENDS=alt)) == "box-m"
        with open(path, "w") as f:
            f.write("not = [toml\n")
        assert bench_stage.configured_chat_model(env) is None, "a broken file"
        with open(path, "w") as f:
            f.write('engine = "x"\n')
        assert bench_stage.configured_chat_model(env) is None, "engine is not a table"
    finally:
        fx.rmtree(home)


SHARED_TABLE = ('\n[lmstudio]\nowner = "system:lmstudio.service"\n'
                'conflicting_units = ["system:lmstudio-health.timer"]\n'
                'external_hold_files = ["/run/lmstudio-hold"]\nkeeper = "auto"\n')


def t_l7_the_staged_config_carries_the_lmstudio_table():
    """Deferral L7 (feature_shared_lmstudio_keeper Phase 4): a staged run's backends.toml keeps
    the real config's [lmstudio] table, so the staged child knows another system owns LM
    Studio exactly as the daemon does; a --profile model drops the engine's model_key and
    gpu (they load the replaced model, not X). Without the table the staged text is as
    before (no [lmstudio] header)."""
    import tomllib
    home = fx.fake_home()
    try:
        path = os.path.join(home, ".config", "igorlm", "backends.toml")
        _write_two_engines(home, fx.closed_url())
        plain = bench_stage.local_engine_toml(path)
        assert "[lmstudio]" not in plain and plain.startswith("[engine.local]\n"), plain
        with open(path) as f:
            text = f.read()
        text = text.replace("parallel = 2\n", 'parallel = 2\nmodel_key = "the-key"\n'
                            'gpu = "max"\n', 1)
        with open(path, "w") as f:
            f.write(text + SHARED_TABLE)
        staged = tomllib.loads(bench_stage.local_engine_toml(path))
        with open(path, "rb") as f:
            real = tomllib.load(f)
        assert staged["lmstudio"] == real["lmstudio"], staged
        assert staged["engine"]["local"]["model_key"] == "the-key", staged
        assert staged["engine"]["local"]["gpu"] == "max", staged
        assert set(staged) == {"engine", "lmstudio"} and set(staged["engine"]) == {"local"}
        x = tomllib.loads(bench_stage.local_engine_toml(
            path, bench_stage.ChatModel("box-entry-x", context=65536, parallel=1)))
        assert x["engine"]["local"]["model"] == "box-entry-x", x
        assert "model_key" not in x["engine"]["local"] and "gpu" not in x["engine"]["local"], x
        assert x["lmstudio"] == real["lmstudio"], x
        with open(path, "w") as f:                 # an invalid table stages its fail-safe
            f.write(text + '\n[lmstudio]\nowner = "system:lmstudio.service"\nkeeper = 3\n')
        bad = tomllib.loads(bench_stage.local_engine_toml(path))
        assert bad["lmstudio"] == {"owner": "external"}, bad
    finally:
        fx.rmtree(home)


# ---- bug_bench_host_ram_and_dead_session Phase 2, OD-5: the stage is on disk ------------------
def od5_the_stage_lives_in_the_state_directory():
    """OD-5 (Task 2.5): the stage root is under <HOME>/.local/state/igorlm/bench/stage/ of the
    environment handed over (disk), not in /tmp (tmpfs, RAM the bench never sized). Teardown
    removes it, and the folders made for it when they are empty, so a run leaves the real
    HOME tree as it found it."""
    home = fx.fake_home()
    try:
        before = fx.listing(home)
        parent = os.path.join(home, ".local", "state", "igorlm", "bench", "stage")
        assert bench_stage.stage_parent({"HOME": home}) == parent
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=fx.real_env(home)) as st:
            assert os.path.dirname(st.root) == parent, st.root
            assert os.path.basename(st.root).startswith("igorlm-bench-"), st.root
            assert _inside(st.corpus, st.root) and _inside(st.home, st.root)
            root = st.root
        assert not os.path.exists(root), "teardown removes the stage"
        assert fx.listing(home) == before, sorted(set(fx.listing(home)) ^ set(before))
    finally:
        fx.rmtree(home)


def od5_a_stage_left_by_a_killed_run_is_swept():
    """OD-5: /tmp was cleared at boot and the state directory is not, so a stage a killed run
    left (older than a day, no process of it alive) is removed when the next stage is made;
    a recent one and anything not named like a stage are kept."""
    home = fx.fake_home()
    try:
        parent = bench_stage.stage_parent({"HOME": home})
        stale, fresh, other = (os.path.join(parent, n) for n in (
            "igorlm-bench-old1", "igorlm-bench-new1", "someone-elses"))
        for d in (stale, fresh, other):
            os.makedirs(os.path.join(d, "corpus"))
        old = time.time() - 2 * bench_stage.STALE_STAGE_S
        for d in (stale, other):
            os.utime(d, (old, old))
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=fx.real_env(home)):
            pass
        assert not os.path.exists(stale), "the stale stage is swept"
        assert os.path.isdir(fresh) and os.path.isdir(other), os.listdir(parent)
    finally:
        fx.rmtree(home)


if __name__ == "__main__":
    fx.run([t_l7_the_staged_config_carries_the_lmstudio_table,
            od5_the_stage_lives_in_the_state_directory,
            od5_a_stage_left_by_a_killed_run_is_swept,
            t_probe_identifier_is_the_staged_local_engines_model,
            t9_a_ledger_write_in_the_staged_child_lands_in_the_stage,
            t9_the_childs_own_isolation_check_passes_and_catches_an_escape,
            t_only_safe_variables_reach_the_child,
            t_the_corpus_is_copied_and_lm_studio_is_linked_but_claude_is_not,
            t_live_copies_the_real_config_and_reuses_the_daemons_vision_port,
            t_staged_starts_its_own_balancer_on_an_ephemeral_port_and_stops_it,
            t_staged_without_a_local_engine_refuses,
            t_the_respelled_layout_matches_its_owners,
            t_the_respelled_server_defaults_match_the_server,
            t_teardown_stops_every_process_left_in_the_stage,
            t_the_teardown_sweep_spares_only_lm_studios_exact_programs,
            t_teardown_runs_after_an_exception_and_targets_are_checked,
            tc13_a_staged_chat_model_is_written_in_one_place_and_wins_over_the_users_knobs,
            tc13_without_a_chat_model_the_stage_is_todays,
            tc13_a_chat_model_is_staged_only_for_the_staged_target])
