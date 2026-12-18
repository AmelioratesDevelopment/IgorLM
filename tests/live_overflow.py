#!/usr/bin/env python3
"""Manual integration checks for feature_fast_overflow_remote against the REAL engines.

Deliberately NOT named test_*.py: run-tests.sh stays deterministic and hermetic, and these
need LM Studio, LM Link and the remote machine's loaded model, take minutes and judge model
text.

SAFETY (the plan's NFR-3 and D-7):
  * Every request is a chat COMPLETION. Nothing here loads, unloads or configures a model,
    changes an LM Studio setting, or writes a file anywhere but a temp dir. The remote
    machine is reached only through LM Link, by model id, from this machine.
  * The engine ids come from YOUR backends.toml ([engine.local] / [engine.remote] model),
    read only; LIVE_LOCAL_ID / LIVE_REMOTE_ID override them.
  * Phase 1 (IT-01, IT-02, IT-03, IT-08) talks to LM Studio on :1234 directly.
  * IT-04 and IT-05 never touch the live balancer (:1235), the daemon (:1236) or
    ~/.config/igorlm/backends.toml. They start a PRIVATE balancer from THIS checkout on a
    free localhost port, with a temp copy of backends.toml plus the prefill keys on
    [engine.remote], and stop it afterwards. IT-05's two clients are separate processes
    running this checkout's server code, with the ledger and mode file in the temp dir and
    the stack healer's tools unreachable (no PATH, a missing lms, a missing systemd unit,
    a dead LM Studio URL), so not even a failed call can act on the live stack.

Run: .venv/bin/python tests/live_overflow.py [IT-01 IT-02 IT-03 IT-08 IT-04 IT-05]
     (default: the Phase 1 probes). Results print as JSON; --out FILE also saves them.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from igorlm import backends  # noqa: E402

LMSTUDIO = os.environ.get("LIVE_LMSTUDIO", "http://127.0.0.1:1234")
LIVE_CONFIG = os.path.expanduser("~/.config/igorlm/backends.toml")
LIVE_BALANCER = "http://127.0.0.1:1235"
PREFILL = "<think>\n\n</think>\n\n"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _engine_ids():
    """(local id, remote id): the env overrides, else the models your backends.toml names."""
    try:
        by = {e["name"]: e["model"] for e in backends.load(LIVE_CONFIG)}
    except backends.ConfigError:
        by = {}
    return (os.environ.get("LIVE_LOCAL_ID") or by.get("local"),
            os.environ.get("LIVE_REMOTE_ID") or by.get("remote"))


LOCAL_ID, REMOTE_ID = _engine_ids()


def post(base, body, timeout=900):
    """(status, reply dict, headers, seconds) for one POST to {base}/v1/chat/completions."""
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, json.load(r), dict(r.headers), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = {"raw": raw}
        return e.code, obj, dict(e.headers or {}), time.monotonic() - t0


def get_json(url, timeout=5):
    with _OPENER.open(url, timeout=timeout) as r:
        return json.load(r)


def facts(reply, secs):
    """What every probe records about one non-streamed reply."""
    choice = (reply.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = reply.get("usage") or {}
    return {"secs": round(secs, 2), "finish": choice.get("finish_reason"),
            "usage": usage,
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"),
            "reasoning_chars": len(reasoning), "message_keys": sorted(msg),
            "think_in_content": "<think>" in content or "</think>" in content,
            "tool_call_text_in_content": "<tool_call>" in content,
            "tool_calls": [[(tc.get("function") or {}).get("name"),
                            (tc.get("function") or {}).get("arguments")]
                           for tc in msg.get("tool_calls") or []],
            "content_head": content[:240]}


def with_prefill(messages):
    return messages + [{"role": "assistant", "content": PREFILL}]


def _server():
    from igorlm import server
    return server


# ---- IT-01: the prefill at ~100K prompt tokens, and the speed factor f -------------------
def it01(rounds=2):
    server = _server()
    paths = [os.path.join(REPO, "igorlm", "server.py"),
             os.path.join(REPO, "igorlm", "effectiveness.py")]
    content, _total, _note, _fed = server._gather(paths, True, budget=300_000,
                                                  model_key=None)   # Task 3.4: key required
    question = ("Where does the server decide which balancer policy id a call uses, and what "
                "happens when a reasoning call comes back with an empty answer?")
    out = {"prompt_chars": len(content), "rounds": []}
    for _ in range(rounds):
        nonce = f"[probe {os.urandom(4).hex()}]\n"          # no engine has this prefix cached
        msgs = [{"role": "system", "content": server.DIGEST_SYSTEM_NUMBERED},
                {"role": "user", "content": f"{nonce}{content}\n\nQUESTION: {question}"}]
        st_r, rep_r, _h, t_r = post(LMSTUDIO, {"model": REMOTE_ID, "messages": with_prefill(msgs),
                                               "max_tokens": 1500, "temperature": 0.2})
        st_l, rep_l, _h, t_l = post(LMSTUDIO, {"model": LOCAL_ID, "messages": msgs,
                                               "max_tokens": 1500, "temperature": 0.2,
                                               "reasoning_effort": "none"})
        out["rounds"].append({"remote_prefill": {"status": st_r, **facts(rep_r, t_r)},
                              "local_effort_none": {"status": st_l, **facts(rep_l, t_l)},
                              "f": round(t_r / t_l, 3) if t_l else None})
    return out


# ---- IT-02: tool calls after the prefill (decides D-2) -----------------------------------
def _explore_shapes():
    server = _server()
    tools = server._explore_tools(False)
    question = ("Who calls release() in the balancer, and what does acquire() return when no "
                "backend fits?")
    base = [{"role": "system", "content": server.EXPLORE_SYSTEM},
            {"role": "user", "content": f"REPO: {REPO}\nQUESTION: {question}"}]
    with open(os.path.join(REPO, "igorlm", "balancer.py")) as f:
        src = f.read().splitlines()
    start = next(i for i, line in enumerate(src) if line.startswith("def acquire("))
    end = next(i for i, line in enumerate(src) if line.startswith("def release("))
    result = json.dumps({"subject": "acquire", "kind": "function",
                         "file": "igorlm/balancer.py", "line_start": start + 1,
                         "line_end": end, "callers": [{"name": "Handler.do_POST"}],
                         "callees": [{"name": "_available"}],
                         "body": {"lines": src[start:end]}})
    echo = {"role": "assistant", "content": "", "tool_calls": [{
        "id": "call_probe_1", "type": "function",
        "function": {"name": "dossier", "arguments": json.dumps({"subject": "acquire"})}}]}
    turn2 = base + [echo, {"role": "tool", "tool_call_id": "call_probe_1", "content": result}]
    final = turn2 + [{"role": "user", "content": server.EXPLORE_FINAL.format(
        why="The step budget is used up.")}]
    return tools, base, turn2, final


def _clean(r):
    return (r["status"] == 200 and not r["tool_call_text_in_content"]
            and not r["think_in_content"] and not r["reasoning_tokens"])


def it02():
    tools, base, turn2, final = _explore_shapes()
    out = {}
    for name, msgs, offered in (("a_turn1", base, True), ("b_turn2", turn2, True),
                                ("c_forced_final", final, False)):
        body = {"model": REMOTE_ID, "messages": with_prefill(msgs), "max_tokens": 1500,
                "temperature": 0.2}
        if offered:
            body["tools"] = tools
        st, rep, _h, secs = post(LMSTUDIO, body)
        out[name] = {"status": st, **facts(rep, secs)}
    # Baseline: turn 1 WITHOUT the prefill, so a failure can be pinned on the prefill.
    st, rep, _h, secs = post(LMSTUDIO, {"model": REMOTE_ID, "messages": base, "tools": tools,
                                        "max_tokens": 1500, "temperature": 0.2})
    out["a_turn1_no_prefill_baseline"] = {"status": st, **facts(rep, secs)}
    turns = (out["a_turn1"], out["b_turn2"], out["c_forced_final"])
    answered = all(r["tool_calls"] or r["content_head"].strip() for r in turns)
    eligible = all(_clean(r) for r in turns) and answered and turns[2]["content_head"].strip()
    out["verdict"] = "eligible" if eligible else "excluded"
    return out


# ---- IT-03: where the reasoning-token count is, and streaming with the prefill -----------
def it03():
    msgs = [{"role": "user", "content": "In two sentences: why does a balancer queue requests?"}]
    out = {}
    for name, body in (
            ("remote_prefill", {"model": REMOTE_ID, "messages": with_prefill(msgs)}),
            ("remote_no_prefill_baseline", {"model": REMOTE_ID, "messages": msgs}),
            ("local_smart", {"model": LOCAL_ID, "messages": msgs}),
            ("local_effort_none", {"model": LOCAL_ID, "messages": msgs,
                                   "reasoning_effort": "none"})):
        st, rep, _h, secs = post(LMSTUDIO, dict(body, max_tokens=1500, temperature=0.2))
        out[name] = {"status": st, **facts(rep, secs)}
    out["remote_prefill_stream"] = _stream(dict(model=REMOTE_ID, messages=with_prefill(msgs),
                                                max_tokens=1500, temperature=0.2, stream=True))
    return out


def _stream(body):
    """Read an SSE completion; report which delta keys appeared and the joined content."""
    req = urllib.request.Request(f"{LMSTUDIO}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    keys, content, reasoning, chunks, usage, finish = set(), [], [], 0, None, None
    t0 = time.monotonic()
    with _OPENER.open(req, timeout=600) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunks += 1
            obj = json.loads(line[5:])
            usage = obj.get("usage") or usage
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                keys.update(k for k, v in delta.items() if v not in (None, ""))
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                finish = ch.get("finish_reason") or finish
    text = "".join(content)
    return {"secs": round(time.monotonic() - t0, 2), "chunks": chunks,
            "delta_keys": sorted(keys), "reasoning_chars": len("".join(reasoning)),
            "think_in_content": "<think>" in text or "</think>" in text, "finish": finish,
            "usage": usage, "content_head": text[:240]}


# ---- IT-08: the error an unavailable model id gets -----------------------------------------
def it08():
    """Ids that match NO downloaded model, so nothing can be loaded: one plain, one shaped
    like the remote's LM Link id (its prefix). What LM Studio answers is what Phase 6's
    classifier must recognise."""
    out = {}
    msgs = [{"role": "user", "content": "hi"}]
    prefix = (REMOTE_ID or "peer").split("-", 1)[0]
    for mid in ("igorlm-unavailable-probe-0000", f"{prefix}-igorlm-unavailable-probe"):
        st, rep, _h, secs = post(LMSTUDIO, {"model": mid, "messages": msgs, "max_tokens": 8},
                                 timeout=60)
        out[mid] = {"status": st, "secs": round(secs, 2), "body": rep}
    return out


# ---- IT-04 / IT-05: a PRIVATE balancer from this checkout -----------------------------------
class PrivateBalancer:
    """This checkout's balancer on a free localhost port, configured from a temp copy of your
    backends.toml with the prefill keys added to [engine.remote]. Never the live one."""

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="igorlm-live-overflow-")
        engines = backends.load(LIVE_CONFIG)
        remote = next(e for e in engines if e["name"] == "remote")
        remote.update(suppression=backends.PREFILL, suppression_prefill=PREFILL,
                      suppresses_reasoning=False)
        self.config = os.path.join(self.dir, "backends.toml")
        with open(self.config, "w") as f:
            f.write(backends.render_toml(engines))
        assert backends.load(self.config) == engines, "the temp config must round-trip"
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        assert self.port not in (1234, 1235, 1236)
        self.url = f"http://127.0.0.1:{self.port}"
        self.log = os.path.join(self.dir, "balancer.log")
        with open(self.log, "w") as log:
            self.proc = subprocess.Popen(
                [sys.executable, os.path.join(REPO, "igorlm", "balancer.py"),
                 "--port", str(self.port)],
                env=dict(os.environ, IGORLM_BACKENDS=self.config),
                stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                self.status()
                return
            except OSError:
                time.sleep(0.3)
        self.stop()
        raise RuntimeError(f"private balancer did not come up; see {self.log}")

    def status(self):
        return {b["name"]: b for b in get_json(f"{self.url}/status")["backends"]}

    def admits(self):
        with open(self.log) as f:
            return [line.strip() for line in f if line.startswith(("ADMIT", "COOLDOWN"))]

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(10)


def _served(headers):
    return headers.get("X-Balancer-Backend"), headers.get("X-Balancer-Suppression")


def _it04_prompts():
    """Three IgorLM-shaped prompts: a ~9 KB digest, a second digest and a search."""
    server = _server()
    out = []
    for rel, question in (("igorlm/routing_mode.py",
                           "What are the five routing modes and when is one unavailable?"),
                          ("igorlm/backends.py",
                           "What does fast_method return, and when may a prefill engine serve "
                           "a request?")):
        content, _t, _n, _f = server._gather([os.path.join(REPO, rel)], True,
                                             model_key="fast")      # Task 3.4: key required
        out.append((rel, [{"role": "system", "content": server.DIGEST_SYSTEM_NUMBERED},
                          {"role": "user", "content": f"{content}\n\nQUESTION: {question}"}]))
    fed = subprocess.run(["git", "-C", REPO, "grep", "-n", "suppress", "--", "igorlm/"],
                         capture_output=True, text=True).stdout[:20_000]
    out.append(("search:suppress", server._search_messages(
        "suppress", fed, "Where is reasoning suppression decided?", True)))
    return out


def it04():
    """FR-3 / FR-8 / SC-4: remote-fast and local-fast on the same three prompts, through the
    private balancer. Pass: the remote's answers came from `remote` under assistant-prefill,
    with 0 reasoning tokens, finish stop and no <think>; local's likewise under
    reasoning-effort. The answers are kept side by side for the parity read."""
    bal = PrivateBalancer()
    out = {"balancer": bal.url, "prompts": []}
    try:
        for name, msgs in _it04_prompts():
            row = {"prompt": name, "chars": sum(len(m["content"]) for m in msgs)}
            for pid in ("remote-fast", "local-fast"):
                st, rep, headers, secs = post(bal.url, {"model": pid, "messages": msgs,
                                                        "max_tokens": 1500, "temperature": 0.2})
                row[pid] = {"status": st, "served": _served(headers), **facts(rep, secs)}
            out["prompts"].append(row)
        out["admits"] = bal.admits()
    finally:
        bal.stop()
    ok = lambda r, eng, how: (r["status"] == 200 and r["served"] == (eng, how)  # noqa: E731
                              and r["reasoning_tokens"] == 0 and r["finish"] == "stop"
                              and not r["think_in_content"])
    out["pass"] = all(ok(p["remote-fast"], "remote", "assistant-prefill")
                      and ok(p["local-fast"], "local", "reasoning-effort")
                      for p in out["prompts"])
    shutil.rmtree(bal.dir, ignore_errors=True)
    return out


def _client_env(bal, ledger_dir):
    return dict(os.environ, PATH="", IGORLM_BACKENDS=bal.config,
                IGORLM_BALANCER=f"{bal.url}/v1", IGORLM_LMSTUDIO="http://127.0.0.1:9/v1",
                IGORLM_LMS=os.path.join(bal.dir, "no-lms"),
                IGORLM_BALANCER_UNIT="igorlm-live-overflow-no-such-unit.service",
                IGORLM_MODE_FILE=os.path.join(bal.dir, "mode"),
                IGORLM_EVIDENCE_HOLDOUT="0", LIVE_LEDGER_DIR=ledger_dir)


def client_main(spec_json):
    """One IT-05 client process: one `digest` through this checkout's server code."""
    spec = json.loads(spec_json)
    server = _server()
    server.LEDGER_DIR = os.environ["LIVE_LEDGER_DIR"]
    server.LEDGER = os.path.join(server.LEDGER_DIR, "ledger.jsonl")
    digest = getattr(server.digest, "fn", server.digest)
    t0 = time.time()
    out = digest(paths=spec["paths"], question=spec["question"], model=spec["model"])
    print(json.dumps({"name": spec["name"], "t0": t0, "t1": time.time(),
                      "footer": out.splitlines()[-1], "think": "<think>" in out,
                      "error": out.startswith("IGORLM ERROR"), "head": out[:300],
                      "healer": server._stack_state["state"]}))
    return 0


def _pair(bal, model):
    """Client A digests ~100 KB (it holds local); client B starts 2 s later with a short one."""
    root = tempfile.mkdtemp(dir=bal.dir, prefix=f"{model}-")
    specs = [{"name": "A", "model": model,
              "paths": [os.path.join(REPO, "igorlm", "effectiveness.py"),
                        os.path.join(REPO, "igorlm", "routing_mode.py")],
              "question": "How is the effectiveness scorecard graded, and what makes a "
                          "routing mode unavailable?"},
             {"name": "B", "model": model, "paths": [os.path.join(REPO, "igorlm",
                                                                  "backends.py")],
              "question": "What does fast_method return?"}]
    procs = []
    for spec in specs:
        ledger = os.path.join(root, spec["name"])
        os.makedirs(ledger)
        procs.append((spec, ledger, subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--client", json.dumps(spec)],
            env=_client_env(bal, ledger), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True)))
        if spec["name"] == "A":
            time.sleep(2)
    result = {}
    for spec, ledger, proc in procs:
        stdout, stderr = proc.communicate(timeout=900)
        line = (stdout.strip().splitlines() or ["{}"])[-1]
        with open(os.path.join(ledger, "ledger.jsonl")) as f:
            rows = [json.loads(x) for x in f if x.strip()]
        result[spec["name"]] = {"client": json.loads(line), "rows": rows,
                                "rc": proc.returncode, "stderr_tail": stderr[-400:]}
    return result


def _judge_pair(pair, model):
    a, b = (pair[k]["rows"][-1] for k in ("A", "B"))
    a_start, b_start = a["ts"] - a["ms"] / 1000, b["ts"] - b["ms"] / 1000
    checks = {"A_local": a.get("engine") == "local", "B_remote": b.get("engine") == "remote",
              "B_starts_inside_A": a_start <= b_start <= a["ts"],
              "both_ok": a["ok"] is True and b["ok"] is True,
              "no_think_no_error": not any(pair[k]["client"].get("think")
                                           or pair[k]["client"].get("error") for k in "AB"),
              "healer_never_ran": all(pair[k]["client"].get("healer") == "unknown" for k in "AB"),
              "model": a.get("model") == model and b.get("model") == model}
    if model == "fast":
        checks["reasoning_zero"] = a.get("reasoning_tokens") == 0 and b.get("reasoning_tokens") == 0
    summary = {k: {f: r.get(f) for f in ("engine", "reasoning_tokens", "model", "ms", "ok",
                                         "prompt_tokens", "completion_tokens", "call_id")}
               for k, r in (("A", a), ("B", b))}
    summary["B_start_after_A_s"] = round(b_start - a_start, 2)
    return {"checks": checks, "pass": all(checks.values()), "rows": summary}


def _live_idle(tries=5, wait=30):
    """The plan's precondition, read-only: the LIVE balancer shows no request in flight, so
    our local call is not queued behind live work. Retries, then proceeds and says so."""
    for _ in range(tries):
        try:
            if all(b["inflight"] == 0 for b in get_json(f"{LIVE_BALANCER}/status")["backends"]):
                return True
        except OSError:
            return None
        time.sleep(wait)
    return False


def it05():
    """FR-1 acceptance / SC-1: two concurrent digests from separate processes. The second is
    served by `remote` while the first still runs on `local`; then a smart pair."""
    out = {"live_idle_at_start": _live_idle()}
    bal = PrivateBalancer()
    try:
        out["status_at_start"] = {n: {k: b[k] for k in ("inflight", "healthy", "fast_method")}
                                  for n, b in bal.status().items()}
        for model in ("fast", "smart"):
            pair = _pair(bal, model)
            out[model] = _judge_pair(pair, model)
            out[model]["clients"] = {k: pair[k]["client"] for k in "AB"}
        out["admits"] = bal.admits()
    finally:
        bal.stop()
    out["pass"] = out["fast"]["pass"] and out["smart"]["pass"]
    shutil.rmtree(bal.dir, ignore_errors=True)
    return out


PROBES = {"IT-01": it01, "IT-02": it02, "IT-03": it03, "IT-08": it08, "IT-04": it04,
          "IT-05": it05}
PHASE1 = ("IT-01", "IT-02", "IT-03", "IT-08")


def main(argv):
    if argv[:1] == ["--client"]:
        return client_main(argv[1])
    out_path = None
    if "--out" in argv:
        i = argv.index("--out")
        out_path = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if not (LOCAL_ID and REMOTE_ID):
        print("no [engine.local] and [engine.remote] models found; set LIVE_LOCAL_ID and "
              "LIVE_REMOTE_ID", file=sys.stderr)
        return 2
    results = {}
    for name in argv or list(PHASE1):
        fn = PROBES.get(name)
        if fn is None:
            print(f"unknown check {name!r}; known: {', '.join(PROBES)}", file=sys.stderr)
            return 2
        print(f"── {name} …", file=sys.stderr, flush=True)
        results[name] = fn()
        print(json.dumps({name: results[name]}, indent=1), flush=True)
    if out_path:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
