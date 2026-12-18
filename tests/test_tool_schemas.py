#!/usr/bin/env python3
"""The MCP tool surface is frozen while the registration changes underneath it
(feature_igorlm_share_boost Phase C, C.1 and C.2; FR-22, FR-23).

Since Phase C every tool is registered through server._tool(): an async adapter runs the
unchanged sync tracked body on the SDK's worker pool and sends a progress heartbeat, and the
module-level function stays the plain sync callable the tests and the CLI use. Pinned:

  RT-C1  every tool's name, title, description, input schema, output schema, annotations,
         icons and meta are byte-identical to tests/fixtures/tool_schemas.json, and a
         failure names every differing tool and key, not only the first. The adapter's
         added Context parameter must not show in any schema. Golden history:
           e11ab54     first captured (Phase A), plain @server.tool().
           d62f46e     re-captured (39dcab8): Phase B deliberately changed clew_digest (a
                       subject list, `qualified`, `kind` and its description).
           ded10a7     locate re-captured (feature_offset_gaps_round2: `excerpt`).
           8a66c0f     clew_explore re-captured (default 1500 to 3000).
           39e4c03     re-captured after _tool() began serving inspect.cleandoc(__doc__)
                       (bug_tool_schemas_docstring_indent). Every earlier capture ran on
                       Python 3.13+, whose compiler strips docstring indentation, so
                       3.11/3.12 mismatched all 12 descriptions. Only digest and locate
                       changed, each losing one trailing newline. Captured on 3.12.3.
           f35bdec     re-captured for the 13th tool, clew_build (feature_clew_index_build
                       T-15), on integration/pilot after 39e4c03, in the same cleandoc form.
           (this fix)  digest and locate re-captured (bug_locate_directory_paths RT-09): their
                       descriptions say a directory reads every text file below it. The
                       previous golden is kept as tool_schemas.pre_gather_directories.json.
  RT-S2  every served description is already in inspect.cleandoc form, the one text every
         Python from 3.11 up produces from the same docstring.
  RT-S3  schema_mismatches() reports every differing tool (literal dicts, no doubles).
  RT-S4  with IGORLM_ALT_PYTHON (ideally 3.13+ with mcp==2.0.0) the snapshot taken under
         that interpreter equals this one. Reported as SKIP, never PASS, when it is unset.
  T-C3   every registered tool (13 of 13) is the heartbeat adapter, whose body is the
         module-level function of the same name.
  RT-C2  those module-level functions stay sync, tracked and directly callable.

  T-15   (feature_clew_index_build, 2026-11-16) the golden was deliberately re-captured for
         the 13th tool. It differs from the previous one, kept as
         tool_schemas.pre_clew_build.json (bug_tool_schemas_docstring_indent's 12-tool
         capture), in exactly three entries: `clew_build` is new, and the descriptions of
         clew_digest and clew_explore name it instead of saying that IgorLM never builds an
         index. Both files are in cleandoc form, so the indentation bridge (formerly T-15b)
         is gone; RT-C1 covers the live tools byte for byte. Since RT-09 the 13-tool side
         of that comparison is tool_schemas.pre_gather_directories.json.
  RT-09  (bug_locate_directory_paths, 2026-11-25) the golden differs from
         tool_schemas.pre_gather_directories.json in exactly the descriptions of digest and
         locate, and both now say that a directory reads the text files below it.

No mocking: the real server module and the SDK's own list_tools. Regenerating the golden is
deliberately not offered here: a schema change is a contract change and needs its own plan.
(--dump-snapshot exists only for RT-S4's subprocess; it prints, it never writes the golden.)

Run: .venv/bin/python tests/test_tool_schemas.py
"""
import asyncio
import inspect
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
GOLDEN = os.path.join(ROOT, "tests", "fixtures", "tool_schemas.json")
PRE_CLEW_BUILD = os.path.join(ROOT, "tests", "fixtures", "tool_schemas.pre_clew_build.json")
PRE_GATHER_DIRS = os.path.join(ROOT, "tests", "fixtures",
                               "tool_schemas.pre_gather_directories.json")

_CONFIG = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
_CONFIG.write('[engine.local]\nurl = "http://127.0.0.1:1234"\nmodel = "test-local-model"\n'
              "context_budget = 8192\n")
_CONFIG.close()
os.environ["IGORLM_BACKENDS"] = _CONFIG.name
from igorlm import heartbeat, server  # noqa: E402
from mcp.server.mcpserver.utilities.context_injection import find_context_parameter  # noqa

EXPECTED_TOOLS = 13
ALT_PYTHON_ENV = "IGORLM_ALT_PYTHON"
DUMP_FLAG = "--dump-snapshot"
ALT_TIMEOUT = 120


class Skip(Exception):
    """The test cannot run here; reported as SKIP, never as PASS."""


def live_snapshot():
    return {t.name: t.model_dump(mode="json", by_alias=True)
            for t in asyncio.run(server.server.list_tools())}


def schema_mismatches(live, golden):
    """{tool name: sorted differing keys} over every golden tool. A description that differs
    only in docstring indentation reads "description (whitespace only)"; a golden tool the
    live side lacks reads "<absent from live>"."""
    diffs = {}
    for name, want in golden.items():
        if name not in live:
            diffs[name] = ["<absent from live>"]
            continue
        got = live[name]
        keys = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
        if "description" in keys and isinstance(got.get("description"), str) \
                and isinstance(want.get("description"), str) \
                and inspect.cleandoc(got["description"]) == inspect.cleandoc(want["description"]):
            keys[keys.index("description")] = "description (whitespace only)"
        if keys:
            diffs[name] = keys
    return diffs


def registered():
    """{name: the SDK's Tool} for every registered tool."""
    return {name: server.server._tool_manager.get_tool(name) for name in live_snapshot()}


def rt_c1_every_schema_is_byte_identical_to_the_golden():
    """RT-C1: names, descriptions and schemas exactly as the golden (FR-23)."""
    with open(GOLDEN, encoding="utf-8") as f:
        golden = json.load(f)
    live = live_snapshot()
    assert sorted(live) == sorted(golden), (sorted(live), sorted(golden))
    diffs = schema_mismatches(live, golden)
    assert not diffs, f"{len(diffs)} tools differ from the golden: " + "; ".join(
        f"{name}: {', '.join(keys)}" for name, keys in sorted(diffs.items()))
    for name, tool in live.items():
        assert heartbeat.CTX_PARAM not in json.dumps(tool), f"{name} leaks the Context param"


def rt_s2_descriptions_are_in_cleandoc_form():
    """RT-S2: the served description does not depend on the compiler's docstring handling."""
    raw = [name for name, tool in live_snapshot().items()
           if tool["description"] != inspect.cleandoc(tool["description"])]
    assert not raw, f"{len(raw)} descriptions are not in cleandoc form: {sorted(raw)}"


def rt_s3_mismatches_name_every_differing_tool():
    """RT-S3: two differing tools are both reported, with the keys that differ."""
    golden = {"a": {"description": "x\ny", "inputSchema": {"n": 1}},
              "b": {"description": "same", "inputSchema": {"n": 1}},
              "c": {"description": "same", "inputSchema": {"n": 1}}}
    live = {"a": {"description": "x\n    y", "inputSchema": {"n": 1}},
            "b": {"description": "same", "inputSchema": {"n": 2}},
            "c": {"description": "same", "inputSchema": {"n": 1}}}
    assert schema_mismatches(live, golden) == {
        "a": ["description (whitespace only)"], "b": ["inputSchema"]}
    assert schema_mismatches(golden, golden) == {}
    assert schema_mismatches({}, {"a": {}}) == {"a": ["<absent from live>"]}


def rt_s4_alternate_interpreter_serves_the_same_schemas():
    """RT-S4: the snapshot under IGORLM_ALT_PYTHON equals the one taken here."""
    alt = os.environ.get(ALT_PYTHON_ENV)
    if not alt:
        raise Skip(f"no {ALT_PYTHON_ENV}")
    p = subprocess.run([alt, os.path.abspath(__file__), DUMP_FLAG], capture_output=True,
                       text=True, timeout=ALT_TIMEOUT)
    assert p.returncode == 0, f"{alt} could not dump the snapshot: {p.stderr[-600:]}"
    other, live = json.loads(p.stdout), live_snapshot()
    assert sorted(other) == sorted(live), (sorted(other), sorted(live))
    diffs = schema_mismatches(other, live)
    assert not diffs, f"{alt} serves {len(diffs)} different tools: {diffs}"


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def t15_the_golden_differs_from_the_previous_one_in_exactly_three_entries():
    """T-15 (feature_clew_index_build FR-14, F10): `clew_build` is new, and only the
    descriptions of clew_digest and clew_explore changed."""
    golden, old = _load(PRE_GATHER_DIRS), _load(PRE_CLEW_BUILD)    # the 13-tool capture
    assert len(old) == EXPECTED_TOOLS - 1 and len(golden) == EXPECTED_TOOLS, (len(old),
                                                                              len(golden))
    assert sorted(set(golden) - set(old)) == ["clew_build"], sorted(set(golden) ^ set(old))
    changed = {name: sorted(k for k in set(old[name]) | set(golden[name])
                            if old[name].get(k) != golden[name].get(k))
               for name in old if old[name] != golden[name]}
    assert changed == {"clew_digest": ["description"],
                       "clew_explore": ["description"]}, changed
    for name in changed:
        now, before = (" ".join(d[name]["description"].split()) for d in (golden, old))
        assert "clew_build" in now and "never builds" not in now, name
        assert "never builds an index" in before, name
    assert sorted(golden["clew_build"]["inputSchema"]["properties"]) == [
        "allow_large", "cancel", "force", "target", "wait_s"]
    assert golden["clew_build"]["inputSchema"]["required"] == ["target"]


def _changed(new, old):
    """{tool name: sorted differing keys} between two captures of the same tools."""
    assert sorted(new) == sorted(old), (sorted(new), sorted(old))
    return {name: sorted(k for k in set(old[name]) | set(new[name])
                         if old[name].get(k) != new[name].get(k))
            for name in old if old[name] != new[name]}


def rt_09_digest_and_locate_say_a_directory_is_read():
    """RT-09 (bug_locate_directory_paths): only the descriptions of digest and locate changed
    from the previous golden, and each now names directories."""
    golden, old = _load(GOLDEN), _load(PRE_GATHER_DIRS)
    changed = _changed(golden, old)
    assert changed == {"digest": ["description"], "locate": ["description"]}, changed
    for name in changed:
        now = " ".join(golden[name]["description"].split())
        assert "a directory reads every text file below it" in now, (name, now)


def t_c3_every_registered_tool_is_the_heartbeat_adapter():
    """T-C3: 13 of 13 tools go through _tool(): the registered function is the adapter
    (async, marked, the SDK sees its Context parameter) around the module's own function."""
    tools = registered()
    assert len(tools) == EXPECTED_TOOLS, sorted(tools)
    for name, tool in tools.items():
        fn = tool.fn
        assert getattr(fn, heartbeat.MARK, False), f"{name} is not registered through _tool()"
        assert inspect.iscoroutinefunction(fn) and tool.is_async, name
        assert tool.context_kwarg == heartbeat.CTX_PARAM == find_context_parameter(fn), name
        assert fn.__igorlm_body__ is getattr(server, name), f"{name}: body is not the module's"


def rt_c2_module_level_tools_stay_sync_and_tracked():
    """RT-C2: server.digest(...) and every other tool stay plain sync callables."""
    for name in registered():
        fn = getattr(server, name)
        assert callable(fn) and not inspect.iscoroutinefunction(fn), name
        assert getattr(fn, "__igorlm_tracked__", False), f"{name} lost _tracked"
    with tempfile.TemporaryDirectory() as d:
        server.LEDGER_DIR, server.LEDGER = d, os.path.join(d, "ledger.jsonl")
        text = server.digest(paths=[os.path.join(d, "absent.c")], question="q")
    assert isinstance(text, str) and "[ms:" in text, text[:200]


TESTS = [rt_c1_every_schema_is_byte_identical_to_the_golden,
         rt_s2_descriptions_are_in_cleandoc_form,
         rt_s3_mismatches_name_every_differing_tool,
         rt_s4_alternate_interpreter_serves_the_same_schemas,
         t15_the_golden_differs_from_the_previous_one_in_exactly_three_entries,
         rt_09_digest_and_locate_say_a_directory_is_read,
         t_c3_every_registered_tool_is_the_heartbeat_adapter,
         rt_c2_module_level_tools_stay_sync_and_tracked]


def run_tests():
    """Run TESTS; PASS, FAIL or SKIP each, and return the exit code."""
    failed = skipped = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Skip as e:
            skipped += 1
            print(f"SKIP {t.__name__} ({e})")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    passed = len(TESTS) - failed - skipped
    print(f"{passed}/{len(TESTS)} passed" + (f", {skipped} skipped" if skipped else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        if sys.argv[1:] == [DUMP_FLAG]:     # RT-S4's subprocess, under another interpreter
            print(json.dumps(live_snapshot(), sort_keys=True))
            code = 0
        else:
            code = run_tests()
    finally:
        os.unlink(_CONFIG.name)
    sys.exit(code)
