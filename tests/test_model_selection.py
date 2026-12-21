#!/usr/bin/env python3
"""feature_lmstudio_multi_engine Phase 1: the engine model, the user's ordered selection
(`models.json`) and its migration from today's backends.toml + routing mode, all pure.

Nothing here touches the user's real state: HOME, the models file, the mode file and the
engine config all point into a throwaway directory BEFORE any igorlm import (the modules
read some of these paths at import), and IGORLM_MODE is popped. No test double is used:
T-6 drives the real balancer's acquire() in-process, as test_lmstudio_balancer.py does.

Run: python3 tests/test_model_selection.py
"""
import ast
import contextlib
import hashlib
import inspect
import itertools
import json
import os
import re
import sys
import tempfile
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAFE = tempfile.mkdtemp(prefix="model-selection-")
HOME = os.path.join(SAFE, "home")
os.makedirs(HOME)
MODELS = os.path.join(SAFE, "state", "models.json")          # absent until a test writes it
MODE_FILE = os.path.join(SAFE, "state", "mode")
os.makedirs(os.path.dirname(MODELS))


def _write(text, suffix=".toml"):
    fd, path = tempfile.mkstemp(suffix=suffix, dir=SAFE)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return path


def engine(name, url="http://127.0.0.1:1234", model=None, budget=32768, parallel=1, extra=""):
    """One [engine.<name>] table; the model defaults to a name-derived unique identifier."""
    model = model or f"{name}-model"
    return (f'\n[engine.{name}]\nurl = "{url}"\nmodel = "{model}"\ncontext_budget = {budget}\n'
            f"parallel = {parallel}\n{extra}")


NO_EFFORT = "suppresses_reasoning = false\n"
PREFILL = ('suppresses_reasoning = false\nsuppression = "assistant-prefill"\n'
           'suppression_prefill = "<think>\\n\\n</think>\\n\\n"\n')
TWO = engine("local", budget=172032) + engine("remote", url="http://127.0.0.1:1238", budget=150016,
                                              parallel=2)
TWO_ALL1 = engine("local", budget=172032) + engine("remote", url="http://127.0.0.1:1238",
                                                   budget=150016)

import bench_fixture                 # noqa: E402  beside this file; it imports no igorlm module
# The home is named by HOME, and by USERPROFILE where the system has one (`~` reads that one
# on Windows): both point at the throwaway directory.
os.environ.update({**bench_fixture.home_vars(HOME), "IGORLM_MODELS_FILE": MODELS,
                   "IGORLM_MODE_FILE": MODE_FILE, "IGORLM_BACKENDS": _write(TWO_ALL1)})
os.environ.pop("IGORLM_MODE", None)
sys.path.insert(0, ROOT)
import file_trouble                  # noqa: E402  a file, a directory this user may not read
from igorlm import backends          # noqa: E402  (after the environment above)
from igorlm import balancer as bal   # noqa: E402
from igorlm import routing_mode      # noqa: E402
from igorlm import statefile         # noqa: E402
from igorlm.hostos import paths as hostpaths     # noqa: E402  two spellings of one path

assert routing_mode.STATE_FILE == MODE_FILE, "the mode file must be the throwaway one"


@contextlib.contextmanager
def env(**changes):
    """Set (str) or unset (None) environment variables for the block, then restore them."""
    saved = {k: os.environ.get(k) for k in changes}
    for k, v in changes.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def state(toml, models=None, raw=None, bak=None, mode=None, writes=False):
    """A fresh state directory: backends.toml, and optionally models.json (a dict, or `raw`
    bytes), its `.bak` (a dict) and the mode file. Yields the models.json path; on exit,
    unless the test itself `writes`, asserts that nothing in the directory was written,
    renamed or removed by the reads."""
    d = tempfile.mkdtemp(dir=SAFE)
    path = os.path.join(d, "models.json")
    if models is not None:
        raw = json.dumps(models).encode()
    if raw is not None:
        with open(path, "wb") as f:
            f.write(raw)
    if bak is not None:
        with open(path + ".bak", "w") as f:
            json.dump(bak, f)
    mode_file = os.path.join(d, "mode")
    if mode is not None:
        with open(mode_file, "w") as f:
            f.write(mode + "\n")
    toml_path = os.path.join(d, "backends.toml")
    with open(toml_path, "w") as f:
        f.write(toml)
    before = snapshot(d)
    saved_mode_file = routing_mode.STATE_FILE
    routing_mode.STATE_FILE = mode_file
    try:
        with env(IGORLM_MODELS_FILE=path, IGORLM_BACKENDS=toml_path):
            yield path
    finally:
        routing_mode.STATE_FILE = saved_mode_file
    if not writes:
        assert snapshot(d) == before, ("a read path wrote, renamed or removed a file",
                                       before, snapshot(d))


def snapshot(d):
    """{name: (size, mtime_ns)} for every file under `d`."""
    out = {}
    for name in sorted(os.listdir(d)):
        st = os.stat(os.path.join(d, name))
        out[name] = (st.st_size, st.st_mtime_ns)
    return out


def ref(name, enabled=True, autoload=False, location="unknown"):
    return {"name": name, "enabled": enabled, "autoload": autoload, "location": location}


def discovered(name, model, budget=65536, enabled=False, **extra):
    return dict({"name": name, "model": model, "enabled": enabled, "parallel": 1,
                 "context_budget": budget, "autoload": False, "location": "link:9f3a"}, **extra)


def selection(*entries, version=4, spread="least-busy", vision="auto", connection=None):
    return {"schema": 1, "version": version, "connection": connection or {}, "spread": spread,
            "vision": vision, "entries": list(entries)}


def names(entries):
    return [e["name"] for e in entries]


def stored(entries):
    """The stored form of resolved entries: everything but the resolved `engine`."""
    return [{k: v for k, v in e.items() if k != "engine"} for e in entries]


# ---- T-3 ------------------------------------------------------------------------------------
def t3_saved_wins_migrated_when_absent():
    """T-3 / FR-2: models.json wins (source `saved`, engines = the enabled entries in rank
    order); with no models.json the migrated view is load() + the mode's migration."""
    sel = selection(ref("remote"), ref("local", enabled=False, autoload=True, location="local"))
    with state(TWO, models=sel):
        eff = backends.effective()
        assert eff.source == "saved" and eff.note is None, eff
        assert names(eff.engines) == ["remote"], eff.engines
        assert names(eff.selection["entries"]) == ["remote", "local"]
        assert eff.selection["version"] == 4
        assert eff.routing_selection is eff.selection
        assert tuple(eff) == (eff.engines, eff.selection, "saved", None), "a plain 4-tuple"
    with state(TWO):
        eff = backends.effective()
        assert eff.source == "migrated" and eff.routing_selection is None, eff
        assert eff.engines == backends.load(), "the migrated engines ARE load()'s dicts"
        assert eff.selection == backends.migrate_mode(eff.engines, "local-first")
    with state(TWO, mode="remote-first"):
        eff = backends.effective()
        assert names(eff.engines) == ["local", "remote"], "load() order, never the mode's"
        assert names(eff.selection["entries"]) == ["remote", "local"], eff.selection


def t3_an_unusable_file_fails_closed_to_local_never_the_bak():
    """T-3 / FR-16 / NFR-4 / H2-5: corrupt JSON, a newer schema or failed validation give
    [engine.local] alone (enabled, autoload, fill-first), even when the .bak would enable
    `remote`; the note names the file and the .bak; the version is corrupt:<sha256>."""
    bak = selection(ref("remote"), ref("local", enabled=False))
    cases = [(b"{not json", "garbage"),
             (json.dumps(dict(selection(ref("remote")), schema=2)).encode(), "newer schema"),
             (json.dumps(selection(ref("Remote"))).encode(), "bad name"),
             (json.dumps(selection(ref("ordered"))).encode(), "reserved name"),
             (json.dumps(selection(ref("remote"), ref("remote"))).encode(), "duplicate name"),
             (json.dumps(selection(discovered("peer", "peer-m", budget=0))).encode(), "budget 0"),
             (json.dumps(selection(*[ref(f"e{i}") for i in range(17)])).encode(), "17 entries"),
             (json.dumps([1, 2]).encode(), "not an object")]
    for raw, why in cases:
        with state(TWO, raw=raw, bak=bak) as path:
            eff = assert_fail_closed(path, why, "corrupt:" + hashlib.sha256(raw).hexdigest())
            assert path + ".bak" in eff.note, (why, eff.note)
    with state(TWO, raw=b"{") as path:
        note = backends.effective().note
        assert path in note and "no .bak" in note, note


def assert_fail_closed(path, why, version):
    """effective() under the current state() is the fail-closed selection: [engine.local]
    alone (enabled, autoload, fill-first), `remote` nowhere, the note naming the file."""
    eff = backends.effective()
    sel = eff.selection
    assert eff.source == "saved", why
    assert sel.get("fail_closed") is True, why
    assert sel["entries"] == [dict(ref("local", autoload=True, location="local"),
                                   engine=backends.load()[0])], (why, sel["entries"])
    assert sel["spread"] == "fill-first" and sel["vision"] == "auto", why
    assert names(eff.engines) == ["local"], why
    assert "remote" not in json.dumps([sel, list(eff.engines)]), why
    assert sel["version"] == version, (why, sel["version"])
    assert path in eff.note, (why, eff.note)
    pol = backends.policies_for(eff.engines, eff.routing_selection)
    assert "remote" not in pol and "ordered" in pol and "ordered-fast" in pol, sorted(pol)
    return eff


def t3_a_clash_or_an_unreadable_file_fails_closed_too():
    """T-3 / FR-16 / H2-5: entries that resolve to the same (url, model), a file that cannot
    be read (version corrupt:unreadable) and a stat that fails for a reason other than
    absence (a closed directory: the source is `saved`) all give the fail-closed selection."""
    twin = discovered("twin", "remote-model", url="http://127.0.0.1:1238")
    raw = json.dumps(selection(ref("remote"), twin)).encode()
    with state(TWO, raw=raw) as path:
        assert_fail_closed(path, "identity clash", "corrupt:" + hashlib.sha256(raw).hexdigest())
    # D10: a backends.toml pair on one (url, model) loads; a selection referencing both
    # (the second disabled or not) is unusable, while referencing one of them is fine.
    pair = engine("local", model="same") + engine("remote", model="same")
    for second in (ref("remote"), ref("remote", enabled=False)):
        raw = json.dumps(selection(ref("local"), second)).encode()
        with state(pair, raw=raw) as path:
            version = "corrupt:" + hashlib.sha256(raw).hexdigest()
            eff = assert_fail_closed(path, "toml pair", version)
            assert "same url and model" in eff.note, eff.note
    with state(pair, models=selection(ref("local"))):
        assert backends.effective().selection.get("fail_closed") is None
    # A file, then its whole directory, that this user may not read (tests/file_trouble.py:
    # mode 000 on Linux, a deny entry on Windows).
    with state(TWO, raw=raw) as path:
        with file_trouble.unreadable(path) as refused:
            if not refused:
                print("  SKIPPED unreadable cases: root reads a file whatever its permissions")
                return
            eff = assert_fail_closed(path, "unreadable file", "corrupt:unreadable")
            assert "unreadable" in eff.note, eff.note
    with state(TWO, raw=raw) as path:
        toml = os.environ["IGORLM_BACKENDS"]
        moved = os.path.join(SAFE, "closed-dir.toml")
        os.replace(toml, moved)                 # the TOML must stay readable, outside the dir
        try:
            with file_trouble.unreadable(os.path.dirname(path)), env(IGORLM_BACKENDS=moved):
                assert backends.selection_source() == "saved"
                assert_fail_closed(path, "closed directory", "corrupt:unreadable")
        finally:
            os.replace(moved, toml)


# One invalid document per refusal rule of the models.json reader, with a word the refusal
# must name. Each starts from a valid selection with one local reference.
def _bad(**top):
    return dict(selection(ref("local")), **top)


def _bad_entry(**fields):
    return selection(dict(ref("local"), **fields))


def _bad_discovered(**fields):
    return selection(dict(discovered("peer", "peer-m"), **fields))


VALIDATOR_CASES = [
    (_bad(schema="1"), "schema"), (_bad(schema=0), "schema"), (_bad(schema=True), "schema"),
    (dict(_bad(), extra=1), "unknown"), ({k: v for k, v in _bad().items() if k != "vision"},
                                         "missing"),
    (_bad(version=-1), "version"), (_bad(version="3"), "version"), (_bad(version=1.5), "version"),
    (_bad(connection=[]), "connection"), (_bad(connection={"host": "h"}), "connection"),
    (_bad(spread="random"), "spread"), (_bad(vision=""), "vision"), (_bad(vision=3), "vision"),
    (_bad(vision="a\nb"), "vision"), (_bad(entries={}), "entries"),
    (selection(ref("local", autoload=True), ref("remote", autoload=True)), "autoload"),
    (selection("local"), "object"), (_bad_entry(extra=1), "unknown"),
    (_bad_entry(model_key="m"), "unknown"), (_bad_entry(enabled="yes"), "enabled"),
    (_bad_entry(autoload=1), "autoload"), (_bad_entry(location="here"), "location"),
    (_bad_entry(location="link:"), "location"), (_bad_entry(location="link:\x00\x1b[31m"),
                                                 "location"),
    (_bad_entry(label=""), "label"), (_bad_entry(label="x" * 65), "label"),
    (_bad_entry(label="a\tb"), "label"), (_bad_discovered(model=""), "model"),
    (_bad_discovered(model=7), "model"), (_bad_discovered(parallel="2"), "parallel"),
    (_bad_discovered(parallel=0), "parallel"), (_bad_discovered(context_budget="65536"),
                                                "context_budget"),
    (_bad_discovered(context_budget=1.9), "context_budget"),
    (_bad_discovered(context_budget=True), "context_budget"),
    (_bad_discovered(suppression="chat-template"), "suppression"),
    (_bad_discovered(url="http://127.0.0.1:1234/v1"), "url"),
]
for _url in ("http://user@h:1234", "http://h:1234/", "http://h:1234/v1", "http://h:1234?x=1",
             "http://h:1234#f", "http://h", "http://h:99999", "http://h:port", "ftp://h:21",
             "h:1234", "", 1234):
    VALIDATOR_CASES.append((_bad(connection={"url": _url}), "connection.url"))


def t3_the_reader_refuses_each_rule_by_name():
    """NFR-4: every refusal rule of the models.json reader names its key; a usable document
    and a bare connection URL pass; a duplicate JSON key fails closed (never last-one-wins)."""
    for doc, needle in VALIDATOR_CASES:
        problem = backends.selection_problem(doc)
        assert needle in problem, (needle, problem, doc)
    for url in ("http://127.0.0.1:1234", "https://peer.example:443", "http://[::1]:1234"):
        assert backends.url_problem(url) == "", url
        assert backends.selection_problem(_bad(connection={"url": url})) == "", url
    assert backends.selection_problem(_bad_discovered(url="http://127.0.0.1:1240")) == ""
    raw = b'{"schema": 1, "schema": 1, "version": 0, "connection": {}, "spread": "fill-first",' \
          b' "vision": "auto", "entries": []}'
    with state(TWO, raw=raw) as path:
        version = "corrupt:" + hashlib.sha256(raw).hexdigest()
        eff = assert_fail_closed(path, "duplicate key", version)
        assert "duplicate key" in eff.note, eff.note


def t3_fail_closed_without_local_or_fast_derives_less():
    """T-3: a fail-closed selection over a config with no `local` is empty and derives no
    policy id; a fail-closed `local` that cannot suppress yields no `ordered-fast`."""
    with state(engine("box2") + engine("box3"), raw=b"[]"):
        eff = backends.effective()
        assert eff.selection["entries"] == [] and list(eff.engines) == [], eff
        assert backends.policies_for(eff.engines, eff.routing_selection) == {}
    with state(engine("local", extra=NO_EFFORT), raw=b"[]"):
        eff = backends.effective()
        pol = backends.policies_for(eff.engines, eff.routing_selection)
        assert "ordered" in pol and "ordered-fast" not in pol, sorted(pol)


def t3_selection_source_is_one_stat_and_no_parse():
    """T-3 / H2-6: selection_source() answers from one os.stat of the models path: garbage
    and even an unreadable file are `saved`, an absent one `migrated`. Its body calls
    os.stat once and never opens or parses anything."""
    with state(TWO, raw=b"\x00garbage") as path:
        assert backends.selection_source() == "saved"
        os.chmod(path, 0)
        try:
            assert backends.selection_source() == "saved"
        finally:
            os.chmod(path, 0o600)
    with state(TWO):
        assert backends.selection_source() == "migrated"
    tree = ast.parse(textwrap.dedent(inspect.getsource(backends.selection_source)))
    calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert calls.count("os.stat") == 1, calls
    assert not [c for c in calls if re.search(r"open|json|load|read|parse|effective", c)], calls


def t3_explicit_backends_without_models_file_ignores_models_json():
    """T-3 / FR-2: IGORLM_BACKENDS set and IGORLM_MODELS_FILE unset -> the default
    models.json (here under the throwaway HOME) is ignored; with neither set it is read."""
    default = os.path.join(HOME, ".local", "state", "igorlm", "models.json")
    os.makedirs(os.path.dirname(default), exist_ok=True)
    toml = os.path.join(HOME, ".config", "igorlm", "backends.toml")
    os.makedirs(os.path.dirname(toml), exist_ok=True)
    with open(toml, "w") as f:
        f.write(TWO)
    with open(default, "w") as f:
        json.dump(selection(ref("remote")), f)
    assert hostpaths.same(backends.DEFAULT_PATH, toml), \
        "backends read the throwaway HOME at import"
    try:
        with env(IGORLM_MODELS_FILE=None, IGORLM_BACKENDS=toml):
            assert backends.models_path() is None
            assert backends.selection_source() == "migrated"
            assert backends.effective().source == "migrated"
        with env(IGORLM_MODELS_FILE=None, IGORLM_BACKENDS=None):
            # An explicit path argument to ANOTHER config turns the models file off the
            # same way; the default config, however it is spelled, never does (N1).
            other = _write(TWO)
            assert backends.models_path(other) is None
            assert backends.effective(other).source == "migrated"
            alias = os.path.join(HOME, ".config", "igorlm", "..", "igorlm", "backends.toml")
            for same in (toml, backends.DEFAULT_PATH, alias):
                assert hostpaths.same(backends.models_path(same), default), same
                eff = backends.effective(same)
                assert eff.source == "saved" and names(eff.engines) == ["remote"], (same, eff)
            link = os.path.join(SAFE, "link-to-default.toml")
            try:
                os.symlink(toml, link)
            except OSError as e:
                # Windows without the right to create symbolic links: no link to the default
                # config can exist for this user. "However it is spelled" is covered by the
                # alias above.
                print(f"  SKIPPED the symlink spelling: this user may not create one ({e})")
            else:
                try:
                    assert hostpaths.same(backends.models_path(link), default), \
                        "a symlink to the default"
                finally:
                    os.remove(link)
        with env(IGORLM_MODELS_FILE=None, IGORLM_BACKENDS=None):
            assert hostpaths.same(backends.models_path(), default)
            eff = backends.effective()
            assert eff.source == "saved" and names(eff.engines) == ["remote"], eff
    finally:
        os.remove(default)


# ---- T-4 ------------------------------------------------------------------------------------
def t4_models_json_round_trips_and_references_resolve_live():
    """T-4 / FR-2: a selection with both entry kinds round-trips through statefile's atomic
    write; a TOML reference takes url/model/budget/... from backends.toml at read time; a
    discovered entry's url defaults to the connection URL, else the first TOML engine's."""
    sel = selection(
        ref("local", autoload=True, location="local"),
        discovered("peer-qwen", "peer-qwen3.6-35b-a3b", enabled=True, label="Peer (LM Link)",
                   suppresses_reasoning=False, suppression="assistant-prefill",
                   suppression_prefill="<think>\n\n</think>\n\n"),
        discovered("tunnel", "tunnel-model", enabled=True, url="http://127.0.0.1:1240",
                   parallel=2),
        ref("remote", enabled=False), version=7, spread="round-robin", vision="peer-vl",
        connection={"url": "http://127.0.0.1:1234"})
    with state(TWO, writes=True) as path:
        statefile.save_state(path, sel)
        statefile.save_state(path, sel)                          # a second write keeps a .bak
        eff = backends.effective()
        got = eff.selection
        assert {k: got[k] for k in ("schema", "version", "connection", "spread", "vision")} == \
            {k: sel[k] for k in ("schema", "version", "connection", "spread", "vision")}, got
        assert stored(got["entries"]) == sel["entries"], got["entries"]
        assert names(eff.engines) == ["local", "peer-qwen", "tunnel"], eff.engines
        peer = eff.engines[1]
        assert peer == {"name": "peer-qwen", "url": "http://127.0.0.1:1234",
                        "model": "peer-qwen3.6-35b-a3b", "context_budget": 65536, "limit": 1,
                        "suppresses_reasoning": False, "suppression": "assistant-prefill",
                        "suppression_prefill": "<think>\n\n</think>\n\n",
                        "label": "Peer (LM Link)"}, peer
        assert backends.fast_method(peer) == "assistant-prefill"
        assert eff.engines[2]["url"] == "http://127.0.0.1:1240" and eff.engines[2]["limit"] == 2
        assert eff.engines[0] == backends.load()[0], "a reference IS its TOML engine"
        assert got["entries"][0]["engine"] is not eff.engines[0], "copies: the balancer " \
            "rewrites its BACKENDS' context_budget in place"
        # Edit the TOML: the reference follows without touching models.json.
        with open(os.environ["IGORLM_BACKENDS"], "w") as f:
            f.write(TWO.replace("172032", "98304"))
        assert backends.effective().engines[0]["context_budget"] == 98304


def t4_defaults_missing_references_and_required_budgets():
    """T-4 / Task 1.5: with no connection URL a discovered entry takes the first TOML
    engine's url; a reference whose TOML engine is gone is kept as missing and never
    admitted; a discovered entry with no context_budget makes the file unusable."""
    with state(TWO, models=selection(discovered("peer", "peer-m", enabled=True))):
        assert backends.effective().engines[0]["url"] == "http://127.0.0.1:1234"
    # A reference whose TOML engine is gone is kept (shown as missing), never admitted.
    with state(engine("local"), models=selection(ref("local"), ref("gone"))):
        eff = backends.effective()
        assert names(eff.selection["entries"]) == ["local", "gone"]
        assert eff.selection["entries"][1]["engine"] is None
        assert names(eff.engines) == ["local"] and "gone" in eff.note, eff
    # A discovered entry must carry its own context_budget (Task 1.5): none -> fail-closed.
    no_budget = discovered("peer", "peer-m")
    del no_budget["context_budget"]
    with state(TWO, models=selection(ref("local"), no_budget)):
        assert backends.effective().selection.get("fail_closed") is True


def t4_toml_config_error_while_saved_propagates():
    """Task 1.1: a backends.toml ConfigError in the saved view is today's ConfigError (the
    caller keeps its last good result); the enabled-name set needs no TOML at all."""
    with state("[engine.local\n", models=selection(ref("remote"), ref("local", enabled=False))):
        try:
            backends.effective()
        except backends.ConfigError as e:
            assert "not valid TOML" in str(e), str(e)
        else:
            raise AssertionError("a broken backends.toml must raise ConfigError")
        sel, note = backends.stored_selection()
        assert [e["name"] for e in sel["entries"] if e["enabled"]] == ["remote"], sel
    with state("[engine.local\n", raw=b"{"):
        sel, note = backends.stored_selection()
        assert [e["name"] for e in sel["entries"] if e["enabled"]] == ["local"], sel
        assert sel["fail_closed"] is True and "models.json" in note


# ---- T-5 ------------------------------------------------------------------------------------
# mode -> (rank order, enabled names, spread or None for the limit rule): the migration table.
MIGRATION_TABLE = {"local-first": (["local", "remote"], {"local", "remote"}, None),
                   "remote-first": (["remote", "local"], {"local", "remote"}, None),
                   "balanced": (["local", "remote"], {"local", "remote"}, "round-robin"),
                   "local-only": (["local", "remote"], {"local"}, None),
                   "remote-only": (["remote", "local"], {"remote"}, None)}


def t5_migrate_mode_implements_the_migration_table():
    """T-5 / FR-3: every row of the table, for limits all 1 (fill-first) and not
    (least-busy); an absent or unknown mode is local-first."""
    for text, default_spread in ((TWO_ALL1, "fill-first"), (TWO, "least-busy")):
        engines = backends.load(_write(text))
        for mode, row in MIGRATION_TABLE.items():
            assert_migrated_row(engines, mode, row, default_spread)
        for mode in (None, "", "garbage"):
            assert backends.migrate_mode(engines, mode) == \
                backends.migrate_mode(engines, "local-first"), mode
    assert backends.MIGRATION_DEFAULT_MODE == routing_mode.DEFAULT


def assert_migrated_row(engines, mode, row, default_spread):
    """migrate_mode(engines, mode) is `row` of the table: order, enabled set and spread;
    autoload and location `local` on local only; each engine a copy; the fixed fields."""
    order, enabled, spread = row
    sel = backends.migrate_mode(engines, mode)
    assert names(sel["entries"]) == order, (mode, sel)
    assert {e["name"] for e in sel["entries"] if e["enabled"]} == enabled, (mode, sel)
    assert sel["spread"] == (spread or default_spread), (mode, sel["spread"])
    by = {e["name"]: e for e in engines}
    for e in sel["entries"]:
        assert e["autoload"] is (e["name"] == "local"), (mode, e)
        assert e["location"] == ("local" if e["name"] == "local" else "unknown"), e
        assert e["engine"] == by[e["name"]] and e["engine"] is not by[e["name"]], e
    assert (sel["schema"], sel["version"], sel["connection"], sel["vision"]) == \
        (1, 0, {}, "auto"), sel


def t5_other_names_take_toml_order_everything_enabled():
    """T-5 / FR-3: a config with names other than local/remote ignores the mode: TOML order
    (local first), every engine enabled, autoload on local only, the limit rule's spread."""
    others = backends.load(_write(engine("box3") + engine("local") + engine("box2", parallel=2)))
    sel = backends.migrate_mode(others, "remote-only")
    assert names(sel["entries"]) == ["local", "box3", "box2"], sel
    assert all(e["enabled"] for e in sel["entries"]) and sel["spread"] == "least-busy", sel
    assert [e["autoload"] for e in sel["entries"]] == [True, False, False], sel
    no_local = backends.migrate_mode(backends.load(_write(engine("box2") + engine("box3"))), None)
    assert not any(e["autoload"] for e in no_local["entries"]), no_local
    assert no_local["spread"] == "fill-first", no_local
    one = backends.migrate_mode(backends.load(_write(engine("local"))), "local-first")
    assert names(one["entries"]) == ["local"], one


# ---- T-6 ------------------------------------------------------------------------------------
@contextlib.contextmanager
def swapped(engines):
    """bal.BACKENDS and its per-backend state rebound to `engines` (test_lmstudio_balancer's
    Swapped pattern), restored on exit."""
    saved = (bal.BACKENDS, bal._inflight, bal._inflight_tokens, bal._down_until,
             bal._CONFIGURED_BUDGET, bal._rr_cursor)
    bal.BACKENDS = engines
    bal._inflight = {b["name"]: 0 for b in engines}
    bal._inflight_tokens = {b["name"]: 0 for b in engines}
    bal._down_until = {b["name"]: 0.0 for b in engines}
    bal._CONFIGURED_BUDGET = {b["name"]: b["context_budget"] for b in engines}
    try:
        yield
    finally:
        (bal.BACKENDS, bal._inflight, bal._inflight_tokens, bal._down_until,
         bal._CONFIGURED_BUDGET, bal._rr_cursor) = saved


def acquire_ordered(spec, inflight, cursor):
    """The real acquire() on an `ordered` spec (its route, order and scope, Task 2.1), from a
    given in-flight state and round-robin cursor; never waits. Phase 2 (M3): this replaced
    the Phase 1 test oracle that re-implemented the rule, so T-6 now compares the balancer
    with itself across the two spec shapes."""
    bal._inflight = dict(inflight)
    bal._rr_cursor = cursor
    b = bal.acquire(spec["route"], timeout=0, need_tokens=0,
                    need_suppression=spec["reasoning"] is not None,
                    order=spec["order"], scope=spec["scope"])
    return (b["name"] if isinstance(b, dict) else b), bal._rr_cursor


def legacy_choice(spec, inflight, cursor):
    """The real acquire() for a legacy spec, as do_POST calls it, from a given in-flight
    state and round-robin cursor; never waits (timeout 0 -> None when nothing is free)."""
    bal._inflight = dict(inflight)
    bal._rr_cursor = cursor
    b = bal.acquire(spec["route"], timeout=0, need_tokens=0,
                    need_suppression=spec["reasoning"] is not None,
                    pin=spec.get("pin"), prefer=spec.get("prefer"))
    return (b["name"] if isinstance(b, dict) else b), bal._rr_cursor


def t6_each_mode_routes_the_same_through_its_ordered_spec():
    """T-6 / FR-3: for each of the five modes, the `ordered` spec derived from
    migrate_mode() chooses the same engine as the mode's legacy spec, both driven through
    the real acquire(), over a grid of in-flight states, limits and round-robin cursors, for
    both the smart and the fast policy."""
    checked = 0
    for limits in ((1, 1), (1, 2), (2, 1), (2, 2), (3, 1)):
        text = (engine("local", parallel=limits[0])
                + engine("remote", url="http://127.0.0.1:1238", parallel=limits[1]))
        engines = backends.load(_write(text))
        with swapped(engines):
            checked += _compare_modes(engines, limits)
    assert checked > 300, checked


def _compare_modes(engines, limits):
    """T-6 over one config: every mode x kind x in-flight state x cursor; the count."""
    legacy_table, checked = backends.policies_for(engines), 0
    kinds = (("smart", "ordered"), ("fast", "ordered-fast"))
    for (mode, pair), (kind, ordered_id) in itertools.product(routing_mode.MODES.items(), kinds):
        derived = backends.policies_for(engines, backends.migrate_mode(engines, mode))
        legacy, ordered = legacy_table[pair[kind]], derived[ordered_id]
        grid = itertools.product(range(limits[0] + 1), range(limits[1] + 1), (0, 1))
        for a, b, cursor in grid:
            inflight = {"local": a, "remote": b}
            want = legacy_choice(legacy, inflight, cursor)
            got = acquire_ordered(ordered, inflight, cursor)
            if legacy["route"] != "round-robin":
                want, got = want[0], got[0]                 # the cursor is rr-only
            assert got == want, (mode, kind, limits, inflight, cursor, got, want, ordered)
            checked += 1
    return checked


# ---- T-39 -----------------------------------------------------------------------------------
def t39_no_test_can_reach_the_users_selection_or_balancer():
    """T-39 / FR-2 / FR-8 drift test: the runner (run-tests.sh execs tests/run_all.py since
    bug_run_tests_venv_skip) gives every suite IGORLM_MODELS_FILE at a throwaway path, so
    every suite that sets IGORLM_BACKENDS runs under it (and a script run on its own is
    covered by the IGORLM_BACKENDS rule, t3_explicit_backends_*); no test names the real
    models.json; every test that saves sets IGORLM_BALANCER. The runner's behaviour is
    pinned by running it in tests/test_run_tests_runner.py (RT-09)."""
    with open(os.path.join(ROOT, "run-tests.sh")) as f:
        assert 'tests/run_all.py' in f.read(), "run-tests.sh must run tests/run_all.py"
    with open(os.path.join(ROOT, "tests", "run_all.py")) as f:
        runner = f.read()
    m = re.search(r'IGORLM_MODELS_FILE=os\.path\.join\((\w+), "absent", "models\.json"\)',
                  runner)
    assert m, "run_all.py must point IGORLM_MODELS_FILE at a throwaway path"
    assert f"with tempfile.TemporaryDirectory() as {m.group(1)}:" in runner, m.group(0)
    assert "subprocess.run([python, str(suite)], env=env)" in runner, \
        "every suite runs under that env"
    # A live_*.py script run by hand sets IGORLM_BACKENDS, which on its own turns the
    # models file off.
    with env(IGORLM_MODELS_FILE=None, IGORLM_BACKENDS=os.path.join(SAFE, "x.toml")):
        assert backends.models_path() is None
    real = re.compile(r"~/\.local/state/igorlm/" + r"models\.json|\.local['\"/, ]+state"
                      r"['\"/, ]+igorlm['\"/, ]+models\.json")
    tests_dir = os.path.join(ROOT, "tests")
    for name in sorted(os.listdir(tests_dir)):
        if not name.endswith(".py"):
            continue
        with open(os.path.join(tests_dir, name)) as f:
            src = f.read()
        if name != os.path.basename(__file__):
            assert not real.search(src), f"{name} names the user's real models.json"
        if re.search(r"model_select|\b_commit\(|\bmodels?\.save\(|igorlmctl[\"', ]+models\b",
                     src):
            assert re.search(r"IGORLM_BALANCER(_PORT)?\b", src), \
                f"{name} saves a selection without pointing IGORLM_BALANCER at a stub"


# ---- T-40, T-41 -----------------------------------------------------------------------------
K = 1024
ABC = (engine("a", budget=128 * K, extra=NO_EFFORT) + engine("b", budget=32 * K, extra=PREFILL)
       + engine("c", budget=64 * K))


def abc_selection(disabled=()):
    engines = backends.load(_write(ABC))
    stored_sel = selection(*[ref(n, enabled=n not in disabled) for n in ("a", "b", "c")])
    return backends.resolve_selection(stored_sel, engines), engines


def rows(engines, **overrides):
    """/status rows for `engines` (today's per-row fields), each healthy and admitting at its
    configured budget; overrides[name] updates that row; a None override drops it."""
    out = []
    for e in engines:
        row = {"name": e["name"], "model": e["model"], "limit": e["limit"],
               "context_budget": e["context_budget"], "healthy": True}
        if overrides.get(e["name"], {}) is None:
            continue
        row.update(overrides.get(e["name"], {}))
        out.append(row)
    return out


def t40_input_budget_sizes_fast_work_for_the_first_fast_capable_entry():
    """T-40 / FR-18 / D1a: [A smart-only 128K, B prefill 32K, C reasoning-effort 64K]."""
    sel, engines = abc_selection()
    live = rows(engines)
    assert backends.input_budget(sel, "smart", live) == 128 * K
    assert backends.input_budget(sel, "fast", live) == 32 * K, "B, the first fast-capable"
    assert backends.input_budget(sel, "fast", rows(engines, b={"healthy": False})) == 64 * K
    sel_no_a, _ = abc_selection(disabled=("a",))
    assert backends.input_budget(sel_no_a, "smart", live) == 32 * K


def t41_input_budget_availability_and_fallbacks():
    """T-41 / FR-18 / D1a: availability, the fallbacks and the migrated branch."""
    sel, engines = abc_selection()
    ib = backends.input_budget
    assert ib(sel, "smart", rows(engines, a={"healthy": False})) == 32 * K
    assert ib(sel, "smart", rows(engines, a=None)) == 32 * K, "no row: skipped"
    assert ib(sel, "smart", rows(engines, a={"limit": 0})) == 32 * K
    assert ib(sel, "commit", rows(engines)) == 32 * K, "any key but smart is fast work"
    assert ib(sel, "smart", rows(engines, a={"healthy": False}, b={"healthy": False},
                                 c={"healthy": False})) == 128 * K, "all cooling: D1's base"
    assert ib(sel, "fast", rows(engines, b={"healthy": False}, c={"healthy": False})) == 32 * K
    assert ib(sel, "smart", None) == 128 * K and ib(sel, "fast", None) == 32 * K
    assert ib(sel, "smart", rows(engines, a={"context_budget": 98304})) == 98304
    assert ib(sel, "smart", rows(engines, a={"context_budget": 200 * K})) == 128 * K
    assert ib(sel, "smart", rows(engines, a={"model_unavailable": True})) == 32 * K
    assert ib(sel, "smart", rows(engines, a={"model_unavailable": False})) == 128 * K
    # A row matches on (name, model): a stale row for another model is no row at all.
    assert ib(sel, "smart", rows(engines, a={"model": "other"})) == 32 * K
    # No candidate at all.
    empty = backends.resolve_selection(selection(), engines)
    assert ib(empty, "smart", rows(engines)) is None and ib(empty, "fast", None) is None
    smart_only = backends.load(_write(engine("a", extra=NO_EFFORT)))
    so_sel = backends.resolve_selection(selection(ref("a")), smart_only)
    assert ib(so_sel, "fast", rows(smart_only)) is None
    assert ib(so_sel, "smart", rows(smart_only)) == 32768
    # The migrated branch: today's min over rows with limit > 0, for both keys.
    live = rows(engines, a={"model_unavailable": True, "healthy": False}, c={"limit": 0})
    assert ib(None, "smart", live) == 32 * K and ib(None, "fast", live) == 32 * K
    assert ib(None, "fast", rows(engines)) == 32 * K
    assert ib(None, "smart", []) is None and ib(None, "smart", None) is None
    assert ib(None, "smart", rows(engines, a={"limit": 0}, b={"limit": 0},
                                  c={"limit": 0})) is None
    assert backends.work_kind("smart") == "smart"
    assert [backends.work_kind(k) for k in ("fast", "commit", None, "")] == ["fast"] * 4


# ---- NFR-2 ----------------------------------------------------------------------------------
def nfr2_backends_stays_stdlib_and_parses_as_3_11():
    """NFR-2: backends.py runs on any host's system python3 (3.11 among them) and imports
    only the stdlib and its own package (the gate-side rule of test_repo_layout.py)."""
    path = os.path.join(ROOT, "igorlm", "backends.py")
    with open(path) as f:
        tree = ast.parse(f.read(), feature_version=(3, 11))
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
            for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree)
             if isinstance(n, ast.ImportFrom) and n.module}
    foreign = sorted(m for m in mods if m != "igorlm" and m not in sys.stdlib_module_names)
    assert not foreign, foreign


TESTS = [t3_saved_wins_migrated_when_absent,
         t3_an_unusable_file_fails_closed_to_local_never_the_bak,
         t3_fail_closed_without_local_or_fast_derives_less,
         t3_a_clash_or_an_unreadable_file_fails_closed_too,
         t3_the_reader_refuses_each_rule_by_name,
         t3_selection_source_is_one_stat_and_no_parse,
         t3_explicit_backends_without_models_file_ignores_models_json,
         t4_models_json_round_trips_and_references_resolve_live,
         t4_defaults_missing_references_and_required_budgets,
         t4_toml_config_error_while_saved_propagates,
         t5_migrate_mode_implements_the_migration_table,
         t5_other_names_take_toml_order_everything_enabled,
         t6_each_mode_routes_the_same_through_its_ordered_spec,
         t39_no_test_can_reach_the_users_selection_or_balancer,
         t40_input_budget_sizes_fast_work_for_the_first_fast_capable_entry,
         t41_input_budget_availability_and_fallbacks,
         nfr2_backends_stays_stdlib_and_parses_as_3_11]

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
