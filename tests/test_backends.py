#!/usr/bin/env python3
"""Engine configuration is the whole generalization: engine identity lives here and
nowhere else, and the policy table follows from how many engines are configured."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import backends

LOCAL_ONLY = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "some-model"
context_budget = 172032
parallel = 1
suppresses_reasoning = true
"""

TWO = LOCAL_ONLY + """
[engine.remote]
url = "http://127.0.0.1:1238"
model = "other-model"
context_budget = 150016
parallel = 2
suppresses_reasoning = false
"""

# TWO, above, is deliberately the "remote reached through the LM Link mesh, which
# strips reasoning_effort" case: local suppresses, remote does not. The two variants
# below cover the other two suppression combinations policies_for() must react to.
TWO_BOTH_SUPPRESS = LOCAL_ONLY + """
[engine.remote]
url = "http://127.0.0.1:1238"
model = "other-model"
context_budget = 150016
parallel = 2
suppresses_reasoning = true
"""

TWO_NONE_SUPPRESS = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "some-model"
context_budget = 172032
parallel = 1
suppresses_reasoning = false

[engine.remote]
url = "http://127.0.0.1:1238"
model = "other-model"
context_budget = 150016
parallel = 2
suppresses_reasoning = false
"""


# feature_fast_overflow_remote: a remote reached through LM Link, which strips
# reasoning_effort, made fast-capable by Qwen3's empty think block sent as a trailing
# assistant message. The TOML basic string carries real newlines once parsed.
PREFILL = "<think>\n\n</think>\n\n"
TWO_PREFILL = LOCAL_ONLY + """
[engine.remote]
url = "http://127.0.0.1:1234"
model = "peer-model"
context_budget = 172032
parallel = 1
suppresses_reasoning = false
suppression = "assistant-prefill"
suppression_prefill = "<think>\\n\\n</think>\\n\\n"
"""

# The engine block of a prefill remote without its suppresses_reasoning line (EC-01) and
# a local engine, for the invalid-combination table (T-02).
REMOTE_HEAD = LOCAL_ONLY + """
[engine.remote]
url = "http://127.0.0.1:1234"
model = "peer-model"
context_budget = 172032
"""


def write(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
    f.write(text)
    f.close()
    return f.name


def by_name(engines, name):
    return next(e for e in engines if e["name"] == name)


PLAIN = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]}
TOOLS = dict(PLAIN, tools=[{"type": "function", "function": {"name": "search"}}])
AFTER_TOOL = {"messages": PLAIN["messages"] + [
    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
    {"role": "tool", "tool_call_id": "c1", "content": "result"}]}
LAST_ASSISTANT = {"messages": PLAIN["messages"] + [{"role": "assistant", "content": "Sure"}]}
NO_MESSAGES = {"model": "balanced-fast"}
EMPTY_MESSAGES = {"messages": []}


def load_maps_parallel_to_limit_and_orders_local_first():
    engines = backends.load(write(TWO))
    assert [e["name"] for e in engines] == ["local", "remote"], engines
    assert engines[0]["limit"] == 1 and engines[1]["limit"] == 2
    assert engines[1]["suppresses_reasoning"] is False
    assert set(engines[0]) == {"name", "url", "model", "context_budget", "limit",
                               "suppresses_reasoning"}, sorted(engines[0])


def defaults_are_applied():
    engines = backends.load(write("""
[engine.local]
url = "http://127.0.0.1:1234"
model = "m"
context_budget = 8192
"""))
    assert engines[0]["limit"] == 1, "parallel defaults to 1"
    assert engines[0]["suppresses_reasoning"] is True, "suppression defaults to True"


def missing_file_fails_loud_with_the_fix():
    try:
        backends.load(os.path.join(tempfile.mkdtemp(), "absent.toml"))
    except backends.ConfigError as e:
        assert "install.sh" in str(e), str(e)
    else:
        raise AssertionError("a missing config must raise ConfigError")


def invalid_configs_are_rejected():
    # feature_lmstudio_multi_engine Task 1.2 (BUILD_GATE, H2-3): "[engine.remote] alone" and
    # "[engine.gpu2]" used to be refused here ("local is required", "unknown name"); FR-1 now
    # accepts both (t1_n_engines_load_local_first_then_file_order), so they are replaced by a
    # reserved name and a bad character, which are still refused.
    for bad, why in [
        ("[engine.ordered]\nurl='u'\nmodel='m'\ncontext_budget=1\n", "reserved name"),
        (LOCAL_ONLY + "[engine.Gpu2]\nurl='u'\nmodel='m'\ncontext_budget=1\n", "bad character"),
        ("[engine.local]\nmodel='m'\ncontext_budget=1\n", "missing url"),
        ("[engine.local]\nurl='u'\nmodel='m'\ncontext_budget=0\n", "budget must be > 0"),
        ("[engine.local\nurl='u'\nmodel='m'\ncontext_budget=1\n", "syntactically invalid TOML"),
        ("[engine.local]\nurl='u'\nmodel='m'\ncontext_budget='big'\n", "context_budget must be numeric"),
        ("[engine.local]\nurl='u'\nmodel='m'\ncontext_budget=1\nparallel='two'\n", "parallel must be numeric"),
        ("[engine.local]\nurl='u'\nmodel='m'\ncontext_budget=1\nsuppresses_reasoning='false'\n",
         "suppresses_reasoning must be a real TOML bool, not a quoted string (A1.3: must not silently invert)"),
        ("[engine.local]\nurl='u'\nmodel='m'\ncontext_budget=1\nparallel=0\n", "parallel must be > 0"),
        ("[engine.local]\nurl='u'\nmodel='m'\ncontext_budget=1\nparallel=-1\n", "parallel must be > 0"),
    ]:
        try:
            backends.load(write(bad))
        except backends.ConfigError:
            continue
        raise AssertionError(f"should have been rejected: {why}")


def single_engine_offers_no_remote_policies():
    engines = backends.load(write(LOCAL_ONLY))
    pol = backends.policies_for(engines)
    assert set(pol) == {"local", "local-fast", "balanced", "balanced-fast"}, sorted(pol)
    assert pol["balanced"] == {"route": "least-busy", "reasoning": None,
                               "pin": None, "prefer": "local"}
    assert pol["local-fast"]["reasoning"] == "none" and pol["local-fast"]["pin"] == "local"
    # interface contract: policies_for reads "name" and "suppresses_reasoning", treating a
    # missing suppresses_reasoning as True (routing_mode.available() passes name-only dicts
    # like [{"name": "local"}]) — local here suppresses by default, so a name-only call must
    # produce the identical policy table.
    name_only = backends.policies_for([{"name": e["name"]} for e in engines])
    assert name_only == pol, "a name-only dict must default suppresses_reasoning to True"


def fast_twins_track_engine_suppression():
    # both engines suppress reasoning (today's default): all 10 ids, fast twins routing
    # identically to their smart twins — the original universal, still true in this case.
    engines = backends.load(write(TWO_BOTH_SUPPRESS))
    pol = backends.policies_for(engines)
    assert set(pol) == {"local", "local-fast", "remote", "remote-fast",
                        "balanced", "balanced-fast", "balanced-remote",
                        "balanced-remote-fast", "balanced-rr", "balanced-rr-fast"}, sorted(pol)
    for smart, fast in [("balanced", "balanced-fast"), ("balanced-remote", "balanced-remote-fast"),
                        ("balanced-rr", "balanced-rr-fast"), ("local", "local-fast"),
                        ("remote", "remote-fast")]:
        s, f = pol[smart], pol[fast]
        assert s["reasoning"] is None and f["reasoning"] == "none", (smart, fast)
        for k in ("route", "pin", "prefer"):
            assert s.get(k) == f.get(k), f"{fast} must route like {smart} ({k})"
    assert pol["balanced-remote"]["prefer"] == "remote"
    assert pol["balanced-rr"]["route"] == "round-robin"

    # remote reached through the LM Link mesh does not suppress reasoning: the pinned
    # remote-fast policy is unsatisfiable and must be omitted, but every unpinned fast
    # policy still has local to fall back to (balancer's need_suppression filter), so
    # balanced-fast, balanced-remote-fast and balanced-rr-fast all still exist. 9 ids.
    remote_no_suppress = backends.policies_for(backends.load(write(TWO)))
    assert "remote-fast" not in remote_no_suppress, sorted(remote_no_suppress)
    assert set(remote_no_suppress) == {"local", "local-fast", "remote",
                                        "balanced", "balanced-fast", "balanced-remote",
                                        "balanced-remote-fast", "balanced-rr",
                                        "balanced-rr-fast"}, sorted(remote_no_suppress)

    # neither engine suppresses reasoning: no fast policy — pinned or unpinned — is
    # satisfiable. Smart policies are unaffected; reasoning-on always works.
    none_suppress = backends.policies_for(backends.load(write(TWO_NONE_SUPPRESS)))
    assert not any(k.endswith("-fast") for k in none_suppress), sorted(none_suppress)
    assert set(none_suppress) == {"local", "remote", "balanced",
                                  "balanced-remote", "balanced-rr"}, sorted(none_suppress)

    # interface contract: a name-only dict (no suppresses_reasoning key at all) defaults
    # to True for each engine, so it reproduces the "both suppress" table above exactly —
    # this is what keeps routing_mode.available()'s name-only calls working.
    name_only = backends.policies_for([{"name": "local"}, {"name": "remote"}])
    assert name_only == pol, "a name-only dict must default suppresses_reasoning to True"


def render_toml_round_trips():
    engines = backends.load(write(TWO))
    again = backends.load(write(backends.render_toml(engines)))
    assert again == engines, (again, engines)


# ---- feature_fast_overflow_remote ----------------------------------------------------------
def t01_a_prefill_remote_loads_with_its_method():
    """T-01 / FR-2: the two keys load as given, and each engine reports its fast method."""
    engines = backends.load(write(TWO_PREFILL))
    local, remote = by_name(engines, "local"), by_name(engines, "remote")
    assert remote["suppression"] == "assistant-prefill", remote
    assert remote["suppression_prefill"] == PREFILL, repr(remote["suppression_prefill"])
    assert remote["suppresses_reasoning"] is False, remote
    assert backends.fast_method(remote) == "assistant-prefill"
    assert backends.fast_method(local) == "reasoning-effort"
    assert "suppression" not in local and "suppression_prefill" not in local, local


def ec01_the_method_alone_implies_no_reasoning_effort():
    """EC-01: `suppression` set and suppresses_reasoning absent loads as False."""
    engines = backends.load(write(REMOTE_HEAD + 'suppression = "assistant-prefill"\n'
                                                'suppression_prefill = "<think>\\n\\n</think>\\n\\n"\n'))
    remote = by_name(engines, "remote")
    assert remote["suppresses_reasoning"] is False, remote
    assert backends.fast_method(remote) == "assistant-prefill"


def t02_bad_combinations_name_the_offending_key():
    """T-02 / EC-02 / NFR-4: every bad combination is a ConfigError naming its key."""
    prefill = 'suppression_prefill = "<think>\\n\\n</think>\\n\\n"\n'
    for extra, key, why in [
        ('suppression = "chat-template"\n' + prefill, "suppression", "unknown method"),
        ("suppression = true\n" + prefill, "suppression", "method not a string"),
        ('suppression = "assistant-prefill"\n', "suppression_prefill", "method without prefill"),
        ('suppression = "assistant-prefill"\nsuppression_prefill = ""\n',
         "suppression_prefill", "empty prefill"),
        ('suppression = "assistant-prefill"\nsuppression_prefill = 3\n',
         "suppression_prefill", "non-string prefill"),
        (prefill, "suppression_prefill", "prefill without method"),
        ('suppresses_reasoning = true\nsuppression = "assistant-prefill"\n' + prefill,
         "suppresses_reasoning", "two methods"),
    ]:
        try:
            backends.load(write(REMOTE_HEAD + extra))
        except backends.ConfigError as e:
            assert key in str(e) and "[engine.remote]" in str(e), (why, str(e))
            if why == "two methods":
                assert "remove one" in str(e) and "suppression" in str(e), str(e)
            continue
        raise AssertionError(f"should have been rejected: {why}")


def t03_a_prefill_remote_derives_all_ten_policies():
    """T-03 / FR-5: with a prefill remote every fast twin exists and routes like its twin."""
    pol = backends.policies_for(backends.load(write(TWO_PREFILL)))
    assert set(pol) == {"local", "local-fast", "remote", "remote-fast",
                        "balanced", "balanced-fast", "balanced-remote",
                        "balanced-remote-fast", "balanced-rr", "balanced-rr-fast"}, sorted(pol)
    for smart in ("local", "remote", "balanced", "balanced-remote", "balanced-rr"):
        s, f = pol[smart], pol[f"{smart}-fast"]
        assert f["reasoning"] == "none" and s["reasoning"] is None, smart
        for k in ("route", "pin", "prefer"):
            assert s[k] == f[k], (smart, k)


def t04_render_toml_round_trips_the_prefill():
    """T-04 / FR-2: the prefill survives render_toml as real newlines. A `!r` rendering
    writes a TOML literal string, which reads its backslash-n back as two characters."""
    engines = backends.load(write(TWO_PREFILL))
    text = backends.render_toml(engines)
    again = backends.load(write(text))
    assert again == engines, (again, engines)
    assert by_name(again, "remote")["suppression_prefill"] == PREFILL
    legacy = backends.render_toml(backends.load(write(TWO)))
    assert "suppression" not in legacy.replace("suppresses_reasoning", ""), legacy


def ec16_any_prefill_round_trips_exactly():
    """EC-16: quotes, backslashes, tabs, control characters and non-ASCII all survive."""
    for prefill in ('say "hi"\\n', "back\\slash\t\ttab", "é ü 中文 \U0001F600", "\x7f\x01\r\n",
                    "'single' \"double\" \\\\  "):
        engines = backends.load(write(TWO_PREFILL))
        by_name(engines, "remote")["suppression_prefill"] = prefill
        again = backends.load(write(backends.render_toml(engines)))
        assert by_name(again, "remote")["suppression_prefill"] == prefill, repr(prefill)


def t05_can_suppress_truth_table():
    """T-05 / FR-4: a reasoning-effort engine suppresses every request; a prefill engine
    only one it can append to (D-2: IT-02 found tool calls parse after the prefill, so a
    tools request is eligible); an engine with no method suppresses nothing."""
    effort = by_name(backends.load(write(TWO_PREFILL)), "local")
    prefill = by_name(backends.load(write(TWO_PREFILL)), "remote")
    none = by_name(backends.load(write(TWO)), "remote")
    for req in (PLAIN, TOOLS, LAST_ASSISTANT, NO_MESSAGES, AFTER_TOOL):
        assert backends.can_suppress(effort, req) is True, req
        assert backends.can_suppress(none, req) is False, req
    assert backends.TOOLS_ON_PREFILL is True, "D-2 was decided by IT-02: eligible"
    for req, want in ((PLAIN, True), (AFTER_TOOL, True), (TOOLS, True),
                      (LAST_ASSISTANT, False), (NO_MESSAGES, False), (EMPTY_MESSAGES, False),
                      ({"messages": "not a list"}, False)):
        assert backends.can_suppress(prefill, req) is want, (req, want)
    # No request at all asks the engine-level question (the policy table's).
    assert backends.can_suppress(prefill) is True and backends.can_suppress(none) is False
    assert "assistant" in backends.suppress_refusal(prefill, LAST_ASSISTANT)
    assert backends.suppress_refusal(prefill, PLAIN) == ""


def rt07_every_suppress_refusal_text_is_pinned():
    """RT-07 (post-#19 cleanup, 2026-10-15): the exact reason suppress_refusal gives for each
    request shape, and which reason wins when several apply; the balancer's unsatisfiable 400
    quotes it. Pinned before the request-level checks moved into their own helper.
    TOOLS_ON_PREFILL = False is D-2's other decision, set here as configuration and restored
    in `finally`, to reach the one branch the shipped True leaves unreachable."""
    effort = by_name(backends.load(write(TWO_PREFILL)), "local")
    prefill = by_name(backends.load(write(TWO_PREFILL)), "remote")
    none = by_name(backends.load(write(TWO)), "remote")
    no_method = ("its runtime ignores reasoning_effort (suppresses_reasoning = false) and it "
                 "declares no suppression method")
    no_messages = "an assistant-prefill engine needs the request's messages to append to"
    assistant = ("the request already ends with an assistant message, and an "
                 "assistant-prefill engine cannot append its own")
    tools = "tools requests are not sent to an assistant-prefill engine (D-2)"
    not_a_turn = {"messages": PLAIN["messages"] + ["not a dict"]}
    # (request, the reason with TOOLS_ON_PREFILL True, the reason with it False)
    cases = ((None, "", ""), (PLAIN, "", ""), (AFTER_TOOL, "", ""), (TOOLS, "", tools),
             (dict(PLAIN, tools=[]), "", ""),
             (NO_MESSAGES, no_messages, no_messages), (EMPTY_MESSAGES, no_messages, no_messages),
             ({"messages": "not a list"}, no_messages, no_messages),
             (dict(NO_MESSAGES, tools=TOOLS["tools"]), no_messages, no_messages),
             (LAST_ASSISTANT, assistant, assistant), (not_a_turn, assistant, assistant),
             (dict(LAST_ASSISTANT, tools=TOOLS["tools"]), assistant, assistant))
    for req, _shipped, _alt in cases:
        assert backends.suppress_refusal(none, req) == no_method, req
        assert backends.suppress_refusal(effort, req) == "", req
    for req, shipped, _alt in cases:
        assert backends.suppress_refusal(prefill, req) == shipped, (req, shipped)
    saved = backends.TOOLS_ON_PREFILL
    backends.TOOLS_ON_PREFILL = False
    try:
        for req, _shipped, alt in cases:
            assert backends.suppress_refusal(prefill, req) == alt, (req, alt)
            assert backends.suppress_refusal(effort, req) == "", req
    finally:
        backends.TOOLS_ON_PREFILL = saved


def t06_suppressed_payload_appends_the_prefill_once():
    """T-06 / FR-3: a new dict with exactly one message appended, the original untouched;
    a reasoning-effort engine's payload is returned as it came."""
    engines = backends.load(write(TWO_PREFILL))
    payload = dict(PLAIN, model="m", max_tokens=9, temperature=0.2)
    before = repr(payload)
    out = backends.suppressed_payload(payload, by_name(engines, "remote"))
    assert repr(payload) == before, "the caller's payload must not change"
    assert out is not payload and out["messages"] is not payload["messages"]
    assert out["messages"] == PLAIN["messages"] + [{"role": "assistant", "content": PREFILL}]
    assert {k: v for k, v in out.items() if k != "messages"} == \
        {k: v for k, v in payload.items() if k != "messages"}
    assert backends.suppressed_payload(payload, by_name(engines, "local")) == payload


def rt02_a_one_engine_config_is_unchanged():
    """RT-02 / NFR-1: a remote machine's own IgorLM (only [engine.local], no new keys)."""
    from igorlm import routing_mode
    engines = backends.load(write(LOCAL_ONLY))
    assert set(engines[0]) == {"name", "url", "model", "context_budget", "limit",
                               "suppresses_reasoning"}, sorted(engines[0])
    pol = backends.policies_for(engines)
    assert set(pol) == {"local", "local-fast", "balanced", "balanced-fast"}, sorted(pol)
    assert backends.fast_method(engines[0]) == "reasoning-effort"
    for req in (PLAIN, TOOLS, LAST_ASSISTANT):
        assert backends.can_suppress(engines[0], req) is True, req
    assert routing_mode.available(engines) == {
        "local-first": True, "remote-first": False, "balanced": False,
        "local-only": True, "remote-only": False}


def t32_an_optional_label_names_an_engine():
    """T-32 (FR-18, D-5, feature_performance_report): an optional string `label` per engine
    is kept and round-trips; absent, the engine keeps exactly its old keys and is named by
    the default; any other type is refused loudly, naming the section."""
    engines = backends.load(write(REMOTE_HEAD + 'label = "Peer One"\n'))
    remote = by_name(engines, "remote")
    assert remote["label"] == "Peer One", remote
    assert backends.display_name(remote) == "Peer One"
    assert "label" not in by_name(engines, "local"), "only when configured (NFR-1)"
    assert backends.display_name(by_name(engines, "local")) == "local engine"
    plain = by_name(backends.load(write(REMOTE_HEAD)), "remote")
    assert "label" not in plain and backends.display_name(plain) == "remote engine"
    again = backends.load(write(backends.render_toml(engines)))
    assert by_name(again, "remote")["label"] == "Peer One", "render_toml keeps it"
    for bad in ("3", "true", '["a"]', '""'):
        try:
            backends.load(write(REMOTE_HEAD + f"label = {bad}\n"))
        except backends.ConfigError as e:
            assert "[engine.remote]" in str(e) and "label" in str(e), str(e)
        else:
            raise AssertionError(f"label = {bad} was accepted")


# ---- feature_lmstudio_multi_engine Phase 1 -------------------------------------------------
def engine(name, url="http://127.0.0.1:1234", model=None, budget=32768, parallel=1, extra=""):
    """One [engine.<name>] table; the model defaults to a name-derived unique identifier."""
    return (f"\n[engine.{name}]\nurl = {url!r}\nmodel = {model or name + '-model'!r}\n"
            f"context_budget = {budget}\nparallel = {parallel}\n{extra}")


def refused(text, *needles):
    """Assert load() refuses `text` with a ConfigError whose message holds every needle."""
    try:
        backends.load(write(text))
    except backends.ConfigError as e:
        for n in needles:
            assert n in str(e), (n, str(e))
        return str(e)
    raise AssertionError(f"should have been refused: {text!r}")


def t1_n_engines_load_local_first_then_file_order():
    """T-1 / FR-1: any valid name loads; `local` first, the others in TOML table order; a
    config with no `local` loads; context_budget is still required."""
    engines = backends.load(write(engine("box3") + engine("local") + engine("box2")))
    assert [e["name"] for e in engines] == ["local", "box3", "box2"], engines
    assert set(engines[1]) == {"name", "url", "model", "context_budget", "limit",
                               "suppresses_reasoning"}, sorted(engines[1])
    no_local = backends.load(write(engine("box2") + engine("box3")))
    assert [e["name"] for e in no_local] == ["box2", "box3"], no_local
    alone = backends.load(write(engine("remote")))
    assert [e["name"] for e in alone] == ["remote"], alone
    refused("[engine.box2]\nurl = 'u'\nmodel = 'm'\n", "[engine.box2]", "context_budget")
    assert backends.VALID_NAMES == ("local", "remote"), "the legacy-name tuple stays exported"


def t2_reserved_and_bad_names_and_too_many_are_refused():
    """T-2 / FR-1 / NFR-4: reserved names, bad characters and more than 16 engines are
    ConfigErrors naming the key. A duplicate (url, model) loads (D10, below)."""
    for name in ("ordered", "balanced", "balanced-x", "engine-foo", "engine-"):
        msg = refused(engine(name), f"[engine.{name}]")
        assert "reserved" in msg, msg
    for name in ("Box2", "box 2", "-box", "_box", "box.2", "bøx", "box\n2", "box\r", ""):
        # A quoted TOML key carries any of these through tomllib to load()'s own check.
        refused(f"[engine.{json.dumps(name)}]\nurl = 'u'\nmodel = 'm'\ncontext_budget = 1\n",
                "[engine.", "[a-z0-9]")
    refused("[engine]\n", "engine")                                      # zero engines
    seventeen = "".join(engine(f"box{i}") for i in range(17))
    refused(seventeen, "16")
    sixteen = "".join(engine(f"box{i}") for i in range(16))
    assert len(backends.load(write(sixteen))) == 16
    assert len(backends.load(write(sixteen + "\n[engine.spare]\n"))) == 16, "empty: skipped"
    # The same model on two URLs (e.g. a Path 2 tunnel) is not a duplicate.
    tunnel = engine("local", model="same") + engine("box2", url="http://h:1238", model="same")
    assert len(backends.load(write(tunnel))) == 2
    assert backends.duplicate_identities(backends.load(write(tunnel))) == []


def d10_a_duplicate_identity_still_loads_and_is_reported():
    """D10 (orchestrator, 2026-11-09; overrides Task 1.2's refusal): a backends.toml with
    two engines on the same (url, model) loads exactly as it did at d665c05 (nothing changes
    before the first save, NFR-1); duplicate_identities() names the pair for Phase 4's
    validate() to refuse on a models.json save and for doctor to warn."""
    text = engine("local", model="same") + engine("remote", model="same", parallel=2)
    engines = backends.load(write(text))
    assert engines == [
        {"name": "local", "url": "http://127.0.0.1:1234", "model": "same",
         "context_budget": 32768, "limit": 1, "suppresses_reasoning": True},
        {"name": "remote", "url": "http://127.0.0.1:1234", "model": "same",
         "context_budget": 32768, "limit": 2, "suppresses_reasoning": True}], engines
    assert backends.duplicate_identities(engines) == [
        ("local", "remote", "http://127.0.0.1:1234", "same")]
    three = backends.load(write(text + engine("box3", model="same")))
    assert backends.duplicate_identities(three) == [
        ("local", "remote", "http://127.0.0.1:1234", "same"),
        ("local", "box3", "http://127.0.0.1:1234", "same")]
    assert backends.duplicate_identities(backends.load(write(TWO))) == []


def t11_policies_for_is_the_one_routing_authority():
    """T-11 / FR-5: the migrated view (no selection) derives today's ids for local/remote
    configs and nothing more; other names get the FR-5 migrated rules; a selection derives
    `ordered` with the legacy unpinned ids aliasing it and pins only for enabled entries."""
    for text in (LOCAL_ONLY, TWO, TWO_PREFILL, TWO_NONE_SUPPRESS):
        pol = backends.policies_for(backends.load(write(text)))
        assert not any(k.startswith(("ordered", "engine-")) for k in pol), sorted(pol)

    # No `local`: balanced/balanced-fast are the migrate-mode order spec (H2-4).
    boxes = backends.load(write(engine("box2") + engine("box3")))
    pol = backends.policies_for(boxes)
    assert list(pol) == ["balanced", "balanced-fast"], list(pol)
    assert pol["balanced"] == {"route": "fill-first", "reasoning": None, "pin": None,
                               "prefer": None, "order": ["box2", "box3"],
                               "scope": ["box2", "box3"]}, pol["balanced"]
    assert pol["balanced-fast"] == dict(pol["balanced"], reasoning="none"), pol
    busy = backends.policies_for(backends.load(write(engine("box2", parallel=2)
                                                     + engine("box3"))))
    assert busy["balanced"]["route"] == "least-busy", busy

    # Three or more engines: engine-<name>[-fast] pins for each; local* and today's balanced.
    smart_only = engine("box3", extra="suppresses_reasoning = false\n")
    three = backends.load(write(engine("local") + engine("box2") + smart_only))
    pol = backends.policies_for(three)
    assert list(pol) == ["local", "local-fast", "balanced", "balanced-fast",
                         "engine-local", "engine-local-fast", "engine-box2", "engine-box2-fast",
                         "engine-box3"], list(pol)
    assert pol["balanced"] == {"route": "least-busy", "reasoning": None, "pin": None,
                               "prefer": "local"}, "today's spec when local exists"
    assert pol["engine-box2"] == {"route": "pin", "reasoning": None, "pin": "box2",
                                  "prefer": None}, pol["engine-box2"]
    four = backends.policies_for(backends.load(write(TWO + engine("box3", url="http://h:1"))))
    assert {"remote", "balanced-remote", "balanced-rr", "engine-box3"} <= set(four), sorted(four)



def t11_a_selection_derives_ordered_aliases_and_enabled_pins():
    """T-11 / FR-5 (saved view): `ordered`/`ordered-fast` over the enabled entries, the
    legacy unpinned ids aliasing them, pins only for enabled entries, engine-* with three or
    more entries, and no id at all for an empty (fail-closed) selection."""
    # A selection over [remote, local] with remote enabled and local disabled.
    two = backends.load(write(TWO_PREFILL))
    sel = backends.migrate_mode(two, "remote-only")
    pol = backends.policies_for(two, sel)
    ordered = {"route": "fill-first", "reasoning": None, "pin": None, "prefer": None,
               "order": ["remote"], "scope": ["remote"]}
    assert pol["ordered"] == ordered, pol["ordered"]
    assert pol["ordered-fast"] == dict(ordered, reasoning="none"), pol
    for alias in ("balanced", "balanced-remote", "balanced-rr"):
        assert pol[alias] == pol["ordered"], alias
        assert pol[f"{alias}-fast"] == pol["ordered-fast"], alias
    assert "remote" in pol and "remote-fast" in pol, sorted(pol)
    assert "local" not in pol and "local-fast" not in pol, "no pin for a disabled entry"
    assert backends.disabled_names(sel) == ["local"], backends.disabled_names(sel)
    assert backends.disabled_names(None) == []
    # The order follows the selection; every enabled entry is in scope.
    both = backends.policies_for(two, backends.migrate_mode(two, "remote-first"))
    assert both["ordered"]["order"] == ["remote", "local"], both["ordered"]
    assert both["ordered"]["scope"] == ["remote", "local"], both["ordered"]
    assert not any(k.startswith("engine-") for k in both), "engine-* needs three entries"
    # Fast twins: a scope with no fast-capable member has none.
    no_fast = backends.load(write(TWO_NONE_SUPPRESS))
    pol = backends.policies_for(no_fast, backends.migrate_mode(no_fast, "local-first"))
    assert "ordered" in pol and not any(k.endswith("-fast") for k in pol), sorted(pol)
    # Non-legacy names, saved, three entries: engine-* pins only for the enabled ones.
    eng3 = backends.load(write(engine("box1") + engine("box2") + engine("box3")))
    stored = {"schema": 1, "version": 3, "connection": {}, "spread": "least-busy",
              "vision": "auto", "entries": [
                  {"name": "box2", "enabled": True, "autoload": False, "location": "unknown"},
                  {"name": "box1", "enabled": False, "autoload": False, "location": "unknown"},
                  {"name": "box3", "enabled": True, "autoload": False, "location": "unknown"}]}
    sel = backends.resolve_selection(stored, eng3)
    pol = backends.policies_for(eng3, sel)
    assert pol["ordered"]["order"] == ["box2", "box3"] and pol["balanced"] == pol["ordered"]
    assert pol["ordered"]["route"] == "least-busy"
    assert {"engine-box2", "engine-box3"} <= set(pol) and "engine-box1" not in pol, sorted(pol)
    assert not {"local", "remote"} & set(pol), sorted(pol)
    # An empty (fail-closed, no local) selection derives no id at all.
    empty = dict(stored, entries=[])
    assert backends.policies_for(eng3, backends.resolve_selection(empty, eng3)) == {}


def t14_effective_budget_is_min_of_configured_and_live():
    """T-14 / FR-7: admission's min(configured, live) rule; no live reading -> configured.
    There is no "neither" case: context_budget is required (t1)."""
    assert backends.effective_budget(172032, 98304) == 98304
    assert backends.effective_budget(98304, 172032) == 98304
    assert backends.effective_budget(172032, None) == 172032
    assert backends.effective_budget(172032, 0) == 172032, "not loaded: configured"
    assert backends.effective_budget(172032, "98304") == 98304, "LM Studio's value, cast"


def rt1_legacy_policy_specs_are_unchanged():
    """RT-1 / NFR-1: for every config in this suite and test_lmstudio_balancer.py (and the
    name-only callers), policies_for(engines) with no selection equals the table captured at
    d665c05, before this feature: the same ids in the same order with the same specs."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures",
                           "rt1_legacy_policies.json")) as f:
        golden = json.load(f)
    assert len(golden["cases"]) >= 11, len(golden["cases"])
    for case in golden["cases"]:
        if "names" in case:
            engines = [{"name": n} for n in case["names"]]
        else:
            engines = backends.load(write(case["toml"]))
        got = [[k, v] for k, v in backends.policies_for(engines).items()]
        assert got == case["policies"], (case["source"], got)


# ---- feature_lmstudio_setup_assistant Phase 2b, T-S22: the enabled engines ------------------
def _models_file(doc):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(doc, f)
    f.close()
    return f.name


def _saved_view(toml_path, *entries):
    """effective(toml_path) over a temp models.json holding `entries` (the saved view):
    IGORLM_MODELS_FILE names the temp file for the call only."""
    doc = {"schema": 1, "version": 1, "connection": {}, "spread": "fill-first",
           "vision": "auto", "entries": list(entries)}
    before = os.environ.get("IGORLM_MODELS_FILE")
    os.environ["IGORLM_MODELS_FILE"] = _models_file(doc)
    try:
        return backends.effective(toml_path)
    finally:
        os.unlink(os.environ["IGORLM_MODELS_FILE"])
        if before is None:
            del os.environ["IGORLM_MODELS_FILE"]
        else:
            os.environ["IGORLM_MODELS_FILE"] = before


def _ref(name, enabled=True):
    return {"name": name, "enabled": enabled, "autoload": False, "location": "unknown"}


def t_s22_enabled_engines_are_the_enabled_resolved_entries_in_rank_order():
    three = write(engine("local") + engine("remote", "http://127.0.0.1:1238")
                  + engine("spare", "http://127.0.0.1:1239"))
    # Saved view: rank order kept, a disabled entry and a missing reference left out.
    eff = _saved_view(three, _ref("spare"), _ref("remote", enabled=False), _ref("gone"),
                      _ref("local"))
    assert eff.source == "saved", eff.source
    assert [e["name"] for e in eff.enabled_engines] == ["spare", "local"], eff.enabled_engines
    assert eff.enabled_engines == eff.engines, "the saved view: the engines the balancer admits"
    assert eff.enabled_engines[0]["url"] == "http://127.0.0.1:1239", eff.enabled_engines[0]
    nothing = _saved_view(three, _ref("local", enabled=False), _ref("gone"))
    assert nothing.enabled_engines == [], "every entry disabled or missing: no engine counts"
    # Migrated view (no saved list): only the engines the routing mode leaves enabled.
    two = write(engine("local") + engine("remote", "http://127.0.0.1:1238"))

    def names(mode):
        eff = backends.effective(two, mode=mode)
        assert eff.source == "migrated", eff.source
        return [e["name"] for e in eff.enabled_engines]

    assert names("local-first") == ["local", "remote"]
    assert names("remote-first") == ["remote", "local"], "rank order is the mode's"
    assert names("balanced") == ["local", "remote"]
    assert names("local-only") == ["local"]
    assert names("remote-only") == ["remote"]
    assert [e["name"] for e in backends.effective(two, mode="local-only").engines] == \
        ["local", "remote"], "`engines` is unchanged: load()'s list in the migrated view"
    # A copy each time: a caller that edits a row never edits the selection.
    eff = backends.effective(two, mode="local-first")
    eff.enabled_engines[0]["url"] = "changed"
    assert eff.enabled_engines[0]["url"] == "http://127.0.0.1:1234"


# ---- feature_shared_lmstudio_keeper Phase 2 (T-K10, T-K31) ------------------------------------
HANDED_OFF = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "srv-qwen3.6-35b-a3b"
context_budget = 172032
parallel = 1
model_key = "qwen3.6-35b-a3b"
gpu = "max"

[lmstudio]
owner = "system:lmstudio.service"
conflicting_units = ["system:lmstudio-health.timer"]
external_hold_files = ["/run/lmstudio-hold"]
"""


def t_k10_model_key_and_gpu_are_carried_and_a_bad_gpu_is_refused():
    e = by_name(backends.load(write(engine("local", extra='model_key = "qwen3.6-35b-a3b"\n'
                                                       "gpu = 0.50\n"))), "local")
    assert (e["model_key"], e["gpu"]) == ("qwen3.6-35b-a3b", "0.5"), e
    for gpu, shown in (('"max"', "max"), ('"off"', "off"), ("1", "1"), ("0", "0")):
        e = by_name(backends.load(write(engine("local", extra=f'model_key = "k"\ngpu = {gpu}\n'))),
                    "local")
        assert e["gpu"] == shown, (gpu, e)
    for bad in ('"half"', "1.5", "-0.1", "true", '["max"]'):
        refused(engine("local", extra=f'model_key = "k"\ngpu = {bad}\n'), "[engine.local]", "gpu")
    refused(engine("local", extra='gpu = "max"\n'), "gpu", "model_key")
    for bad in ('"--now"', '"a b"', "7", '""'):
        refused(engine("local", extra=f"model_key = {bad}\n"), "[engine.local]", "model_key")
    e = by_name(backends.load(write(engine("local"))), "local")
    assert "model_key" not in e and "gpu" not in e, "only when configured (NFR-K7)"


def t_k31_the_handed_off_file_loads_as_today_plus_the_two_keys():
    """NFR-K7: the post-hand-off file yields the engine today's code yields with those keys
    removed, plus model_key and gpu; the [lmstudio] table changes no engine."""
    new = backends.load(write(HANDED_OFF))
    stripped = "\n".join(line for line in HANDED_OFF.split("[lmstudio]")[0].splitlines()
                         if not line.startswith(("model_key", "gpu")))
    old = backends.load(write(stripped))
    assert len(new) == len(old) == 1
    extra = {k: v for k, v in new[0].items() if k not in old[0]}
    assert extra == {"model_key": "qwen3.6-35b-a3b", "gpu": "max"}, extra
    assert {k: v for k, v in new[0].items() if k in old[0]} == old[0]


TESTS = [load_maps_parallel_to_limit_and_orders_local_first, defaults_are_applied,
         t32_an_optional_label_names_an_engine,
         missing_file_fails_loud_with_the_fix, invalid_configs_are_rejected,
         single_engine_offers_no_remote_policies,
         fast_twins_track_engine_suppression, render_toml_round_trips,
         t01_a_prefill_remote_loads_with_its_method,
         ec01_the_method_alone_implies_no_reasoning_effort,
         t02_bad_combinations_name_the_offending_key,
         t03_a_prefill_remote_derives_all_ten_policies, t04_render_toml_round_trips_the_prefill,
         ec16_any_prefill_round_trips_exactly, t05_can_suppress_truth_table,
         rt07_every_suppress_refusal_text_is_pinned,
         t06_suppressed_payload_appends_the_prefill_once, rt02_a_one_engine_config_is_unchanged,
         t1_n_engines_load_local_first_then_file_order,
         t2_reserved_and_bad_names_and_too_many_are_refused,
         d10_a_duplicate_identity_still_loads_and_is_reported,
         t11_policies_for_is_the_one_routing_authority,
         t11_a_selection_derives_ordered_aliases_and_enabled_pins,
         t14_effective_budget_is_min_of_configured_and_live,
         rt1_legacy_policy_specs_are_unchanged,
         t_s22_enabled_engines_are_the_enabled_resolved_entries_in_rank_order,
         t_k10_model_key_and_gpu_are_carried_and_a_bad_gpu_is_refused,
         t_k31_the_handed_off_file_loads_as_today_plus_the_two_keys]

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
