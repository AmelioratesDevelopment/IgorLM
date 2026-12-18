#!/usr/bin/env python3
"""feature_lmstudio_management Phase 1: S12 three-tier, and S8/S10 as real read-only checks
(T-12, T-30, EC-1, EC-2, EC-4; Task 1.4 and Task 1.5).

S12 calls catalog.runtime_match() (D-M5): fail below runtime.min_version, warn "Custom
configuration: not approved" at or above it when the selected runtime is not exactly (name and
version) the runtime of one of the approved entry's pass records for this OS and GPU, ok when
it is, unknown when the selection is not known; and fail when the selected runtime's directory
is gone (EC-2). S8 reads facts["server_settings"]["local_network"] (ok off, warn on, unknown
otherwise); S10 is for information (ok on or off, with the JIT TTL), unknown when not known.
A fact dict with no "server_settings" key keeps today's "not checked" text (EC-4).

The fact builders are test_setup_check's own (imported, so the cases share one shape); this
file exists apart from it because other branches add checks (S15, S16) there at the same time.
Panel.facts()'s two new keys are checked over a real view-only Panel and a temp home.

bug_setup_runtime_and_link_rules (user decisions D-1 and D-2, 2026-11-23): RT-01 to RT-03 (a
newer or other-family runtime at or above the tested minimum warns in S12 and S16 alike and no
longer blocks "ready"; too old, not known and missing still block) and RT-15 (Panel.facts()
carries each enabled engine's location into the setup engine rows, over a hermetic
models.json; RT-15 writes backends.toml and models.json into the staged directory and removes
both again).

HERMETIC: test_setup_check's staging (temp HOME, closed ports, no lms). MOCKING: none.

Run: python3 tests/test_setup_check_lmmgmt.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_setup_check as base  # noqa: E402  (stages HOME and the env before any import)
from igorlm import catalog  # noqa: E402

sc = base.sc
CUDA12 = base.RUNTIME
CUDA13 = "llama.cpp-linux-x86_64-nvidia-cuda13-avx2"
TESTED = f"{CUDA12} 2.31.2"                  # the approved entry's one pass record (linux, cuda)


def _mach(name=CUDA12, version="2.31.2", kind="cuda"):
    return dict(base.machine(kind=kind), runtime={"name": name, "version": version})


def _server(local_network=None, jit=None, ttl=None, listen=(), source="", problem=None):
    return {"local_network": local_network, "jit": jit, "jit_ttl_s": ttl, "listen": list(listen),
            "source": source, "problem": problem}


def t12_s12_maps_the_tiers_to_fail_warn_ok_unknown():
    """T-12 (FR-7): too-old fail, not-approved warn with the "Custom configuration: not
    approved" wording, approved ok, unknown unknown (runtime_match's reason verbatim)."""
    cases = [(_mach(version="2.25.2"), "fail", "2.31.2 or later"),
             (_mach(version="2.73.0"), "warn", "Custom configuration: not approved"),
             (_mach(name=CUDA13, version="2.31.2"), "warn", TESTED),
             (_mach(), "ok", TESTED),
             (dict(base.machine(), runtime=None), "unknown", "not known")]
    for mach, status, text in cases:
        got = base.checks(base.ready(machine=mach))["S12"]
        assert got["status"] == status, (mach["runtime"], got)
        assert text in got["detail"], (text, got["detail"])
        m = catalog.runtime_match(base.chat(), catalog.pass_records(base.chat(), mach),
                                  mach["runtime"])
        assert got["detail"] == m.reason, (got["detail"], m.reason)
        if status == "ok":
            assert got["fix"] is None, got["fix"]
        else:
            assert got["fix"]["kind"] == "guide", got["fix"]
    warn = base.checks(base.ready(machine=_mach(version="2.73.0")))["S12"]["detail"]
    assert f"{CUDA12} 2.73.0" in warn and TESTED in warn, warn


def ec2_s12_fails_when_the_selected_runtime_is_not_installed():
    """EC-2: the selection names a directory that is gone: fail, "select an installed
    runtime". A summary that cannot say (no backends folder) changes nothing."""
    gone = {"selected": {"name": CUDA12, "version": "2.31.2"}, "selected_installed": False,
            "count": 23, "variants": 5, "problem": None}
    got = base.checks(base.ready(runtimes=gone))["S12"]
    assert got["status"] == "fail" and "select an installed runtime" in got["detail"], got
    unknown = dict(gone, selected_installed=None, problem="no backends folder")
    assert base.checks(base.ready(runtimes=unknown))["S12"]["status"] == "ok"


def ec1_s12_is_unknown_when_the_preferences_file_names_nothing():
    """EC-1: no selected runtime (missing or corrupt backend-preferences-v1.json)."""
    facts = base.ready(machine=dict(base.machine(), runtime=None),
                       runtimes={"selected": None, "selected_installed": None, "count": 24,
                                 "variants": 5, "problem": None})
    assert base.checks(facts)["S12"]["status"] == "unknown"


def t30_s8_ok_warn_unknown_and_s10_for_information():
    """T-30 (FR-19)."""
    def s(check, server):
        return base.checks(base.ready(server_settings=server))[check]
    off = s("S8", _server(local_network=False, listen=["127.0.0.1:1234"], source="listener"))
    assert off["status"] == "ok" and "127.0.0.1:1234" in off["detail"], off
    on = s("S8", _server(local_network=True, listen=["0.0.0.0:1234"], source="listener"))
    assert on["status"] == "warn" and "0.0.0.0:1234" in on["detail"], on
    assert "other devices" in on["detail"] and on["fix"]["kind"] == "guide", on
    assert "IgorLM reads this setting" in on["fix"]["text"], on["fix"]
    unk = s("S8", _server(problem="LM Studio's server is not listening on port 1234"))
    assert unk["status"] == "unknown" and "not listening" in unk["detail"], unk
    jit_on = s("S10", _server(jit=True, ttl=3600))
    assert jit_on["status"] == "ok" and "on" in jit_on["detail"], jit_on
    assert "3600" in jit_on["detail"] or "1 h" in jit_on["detail"], jit_on
    jit_off = s("S10", _server(jit=False))
    assert jit_off["status"] == "ok" and "off" in jit_off["detail"], jit_off
    jit_unk = s("S10", _server(ttl=3600, problem="the keys are not confirmed"))
    assert jit_unk["status"] == "unknown" and "not confirmed" in jit_unk["detail"], jit_unk
    assert "IgorLM reads this setting" in jit_unk["fix"]["text"], jit_unk["fix"]


def ec4_without_the_fact_s8_and_s10_stay_not_checked():
    """EC-4: a fact dict without "server_settings" (today's callers) reads as before."""
    by = base.checks(base.ready())
    assert by["S8"]["status"] == by["S10"]["status"] == "unknown"
    assert "not checked" in by["S8"]["detail"] and "not checked" in by["S10"]["detail"]


def t30b_view_only_hosts_keep_s8_and_s10_for_information():
    """A view-only host: S8's warn is shown for information only (n/a), as other local rows."""
    facts = base.ready(applies=False, server_settings=_server(local_network=True,
                                                              listen=["0.0.0.0:1234"]))
    assert base.checks(facts)["S8"]["status"] == "n/a"


def t29d_panel_facts_carry_server_settings_and_the_runtime_summary():
    """Panel.facts() gathers both new facts from LM Studio's home (a temp tree), so
    setup_check stays pure over the facts dict."""
    with tempfile.TemporaryDirectory() as d:
        home = os.path.join(d, "lms-home")
        os.makedirs(os.path.join(home, ".internal"))
        os.makedirs(os.path.join(home, "extensions", "backends", CUDA12 + "-2.73.0"))
        with open(os.path.join(home, ".internal", "backend-preferences-v1.json"), "w") as f:
            json.dump([{"model_format": "gguf", "name": CUDA12, "version": "2.72.0"}], f)
        with base.env(IGORLM_LMSTUDIO_HOME=home):
            facts = base.view_only_panel(os.path.join(d, "state")).facts()
        runtimes = facts["runtimes"]
        assert runtimes["selected"] == {"name": CUDA12, "version": "2.72.0"}, runtimes
        assert runtimes["selected_installed"] is False and runtimes["count"] == 1, runtimes
        server = facts["server_settings"]
        assert server["local_network"] in (None, True, False), server
        assert server["jit"] is None and "http-server-config.json" in server["problem"], server


def t30v2_s10_reads_the_laptops_jit_setting_through_panel_facts():
    """Phase 0 V-2: with the laptop's http-server-config.json in LM Studio's home, Panel.facts
    reads JIT on and S10 is ok "on", no longer "not known"."""
    with open(os.path.join(ROOT, "tests", "fixtures", "lmstudio_mgmt",
                           "server_facts.json")) as f:
        config = json.load(f)["http_server_config"]
    with tempfile.TemporaryDirectory() as d:
        home = os.path.join(d, "lms-home")
        os.makedirs(os.path.join(home, ".internal"))
        with open(os.path.join(home, ".internal", "http-server-config.json"), "w") as f:
            json.dump(config, f)
        with base.env(IGORLM_LMSTUDIO_HOME=home):
            facts = base.view_only_panel(os.path.join(d, "state")).facts()
        assert facts["server_settings"]["jit"] is True, facts["server_settings"]
    got = base.checks(base.ready(server_settings=facts["server_settings"]))["S10"]
    assert got["status"] == "ok" and "JIT model loading is on" in got["detail"], got


# ---- bug_setup_runtime_and_link_rules (D-1 and D-2, user decisions 2026-11-23) -------------
def _named_runtime(name, version):
    """ready()'s facts on a machine whose LM Studio selected runtime `name` `version`, with
    the profile rows Panel.facts builds for it, and the host S12 judges (_s12's own)."""
    mach = _mach(name=name, version=version)
    rows = [base.mp.resolve(base.chat(), mach["accelerator"], overrides=({}, []), env={},
                            host=dict(mach, selected_installed=None))]
    host = dict(mach, selected_installed=None, installed_runtimes=None)
    return base.ready(machine=mach, profiles=rows), host


def rt01_a_newer_untested_runtime_warns_and_setup_is_ready():
    """RT-01 (D-1, EC-4): the laptop's auto-updated runtime 2.81.0 warns in S12 and S16 and
    no longer blocks: ready, exit 2 (warnings remain)."""
    result = sc.evaluate(base._with_runtime("2.81.0"), "Linux")
    by = {c["id"]: c for c in result["checks"]}
    for check_id in ("S12", "S16"):
        assert by[check_id]["status"] == "warn", by[check_id]
        assert "2.81.0" in by[check_id]["detail"], by[check_id]
    assert by["S12"]["detail"].startswith("Custom configuration: not approved: "), by["S12"]
    assert result["ready"] is True, sc.render_text(result)
    assert sc.exit_code(result) == 2, sc.exit_code(result)
    assert sc.render_text(result).splitlines()[0].endswith(", ready"), sc.render_text(result)


def rt02_a_missing_unknown_or_older_runtime_still_blocks():
    """RT-02 (guard, FR-1/FR-2, EC-1 to EC-3): too old fails, not known is unknown, a missing
    runtime folder fails; each keeps "ready" False with its exit code."""
    cases = [(base._with_runtime("2.25.2"), "fail", 1),
             (base.ready(machine=base.machine(version=None)), "unknown", 2),
             (base._with_runtime("2.31.2", installed=False), "fail", 1)]
    for facts, status, code in cases:
        result = sc.evaluate(facts, "Linux")
        s12 = {c["id"]: c for c in result["checks"]}["S12"]
        assert s12["status"] == status, (status, s12)
        assert result["ready"] is False and sc.exit_code(result) == code, (status, code)


def rt03_s12_and_s16_agree_on_not_approved_and_setup_is_ready():
    """RT-03 (FR-3, Q-1 answered yes): a newer runtime of the tested family and another
    family at the tested minimum are both "not approved" in S12 and S16 alike, with S12's
    detail runtime_judgement()'s reason verbatim, and neither blocks."""
    for name, version in ((CUDA12, "2.81.0"), (CUDA13, "2.31.2")):
        facts, host = _named_runtime(name, version)
        result = sc.evaluate(facts, "Linux")
        by = {c["id"]: c for c in result["checks"]}
        judged = base.mp.runtime_judgement(base.chat(), host)
        assert by["S12"]["status"] == "warn", (name, by["S12"])
        assert by["S12"]["detail"] == judged["reason"], (by["S12"], judged)
        assert by["S16"]["status"] == "warn", (name, by["S16"])
        assert by["S16"]["detail"].startswith("Custom configuration: not approved"), by["S16"]
        assert f"{name} {version}" in by["S16"]["detail"], by["S16"]
        assert result["ready"] is True, (name, sc.render_text(result))


def rt15_panel_facts_carry_each_enabled_engines_location():
    """RT-15 (FR-4, NFR-2/NFR-4): a real view-only Panel (the gated runner: no `lms` runs)
    over a hermetic models.json whose enabled discovered entry is stored as `link:peer1`. Its
    setup engine row carries that location (the Settings location rule: no discovery row, so
    the stored one); the disabled LM Link entry has no row. Every URL is a closed loopback
    port, the laptop's own shape (its LM Link engine answered at 127.0.0.1:1234), so nothing
    is contacted."""
    st = base.st
    files = base.FILES
    local_url = st.closed_url()
    peer1 = dict(st.discovered("peer1", "peer1-qwen3.6-35b-a3b", local_url), label="Home box",
               location="link:peer1")
    spare = dict(st.discovered("spare", "spare-model", local_url, enabled=False),
                 location="link:box2")
    try:
        files.write_toml(st.toml_engine("local", local_url, "qwen3.6-35b-a3b"))
        files.write_models(st.selection(st.ref("local", location="local"), peer1, spare))
        with tempfile.TemporaryDirectory() as d:
            with base.env(IGORLM_LMSTUDIO_HOME=os.path.join(d, "no-lms-home")):
                facts = base.view_only_panel(os.path.join(d, "state")).facts()
    finally:
        files.remove_models()
        if os.path.exists(files.toml):
            os.unlink(files.toml)
    rows = {r["name"]: r for r in facts["setup"]["engines"]}
    assert list(rows) == ["local", "peer1"], rows
    assert rows["peer1"]["location"] == "link:peer1" and rows["peer1"]["label"] == "Home box", rows
    assert rows["local"]["location"] == "local", rows
    s9 = base.checks(dict(facts, approved_chat=base.chat()))["S9"]
    assert s9["link_engines"] == ["Home box"], s9


TESTS = [t12_s12_maps_the_tiers_to_fail_warn_ok_unknown,
         ec2_s12_fails_when_the_selected_runtime_is_not_installed,
         ec1_s12_is_unknown_when_the_preferences_file_names_nothing,
         t30_s8_ok_warn_unknown_and_s10_for_information,
         ec4_without_the_fact_s8_and_s10_stay_not_checked,
         t30b_view_only_hosts_keep_s8_and_s10_for_information,
         t29d_panel_facts_carry_server_settings_and_the_runtime_summary,
         t30v2_s10_reads_the_laptops_jit_setting_through_panel_facts,
         rt01_a_newer_untested_runtime_warns_and_setup_is_ready,
         rt02_a_missing_unknown_or_older_runtime_still_blocks,
         rt03_s12_and_s16_agree_on_not_approved_and_setup_is_ready,
         rt15_panel_facts_carry_each_enabled_engines_location]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
