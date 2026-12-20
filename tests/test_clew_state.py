#!/usr/bin/env python3
"""Tests for igorlm/clew_state.py — the ONE interpretation of clew's on-disk registry
and status/query replies, shared by the daemon, the bash gate and these tests.

Two defects motivated it (2026-10-07/09). Defect A: clew_digest on a never-indexed repo
made the spawned clew-mcp start a WHOLE-repository first build (clew's query tools build
an absent index on their own), so "is it indexed" must be answered from the registry
BEFORE anything is spawned. Defect B: a not-built index (stale:true, exists:false, no
staleness axis) was reported as "stale (0 source file(s) changed) and a refresh cannot
fix it (schema/code mismatch)" — wrong twice.

Every fixture here is real data: a temp CLEW_STATE_HOME holding its own targets.json
and empty clew.db files, plus reply shapes captured from the live clew 1.0.39 stack on
2026-10-09. The real registry is never read. Stdlib only — runs on system python3.

Since 2026-11-16 (feature_clew_index_build Phase 1) it also pins the build-eligibility rule
(`build_eligible`: T-02..T-09, EC-01..EC-04 of that plan, named `cb_*` here because this
file already has a t02..t09) and the reason texts that name `clew_build` (T-14). NO MOCKS:
every repo is a temp directory, `git init` runs for real inside it, HOME points at a temp
directory, and the registry is a temp CLEW_STATE_HOME. Nothing is indexed and clew is never
started; the only process those tests run is `git`.

The post-spike deltas and Phase 2 added the doxygen preflight (T-18..T-20, EC-16, EC-17),
index health and the `partial` state (T-21, T-22, EC-15), `build_args(force)` (T-23) and
the refresh-reply reader (T-24). ONE stand-in is used: TM-D1 runs the preflight on
"doxygen" programs written into a temp dir (stand-in B2, approved by the user on
2026-11-16: one that prints the tag, one that prints nothing, one that sleeps past a
shortened probe timeout; installed by tests/standin.py so that Linux and Windows both start
them by path, shell scripts while IgorLM was Linux-only), and EC-17c puts the first of them
in the current directory. T-19 runs /bin/echo and /bin/false for what they really do, EC-17
a link to the real /bin/echo (both SKIP where there is none), EC-16 files that are not
executable, and T-20 the machine's real `doxygen -g -`, which prints a config template and
builds nothing.

A test of a directory that lies in NO repository stages it with tests/unenclosed.py: the
system temp directory where no checkout encloses it, else a shared place outside the home
directory (a home directory that is itself a checkout holds its own temp directory on
Windows, and repo_root would answer every such test with the home directory).

Run: python3 tests/test_clew_state.py
"""
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import clew_state  # noqa: E402
from igorlm.hostos import paths as hostpaths  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clew_install import installed_clew, installed_clew_launcher  # noqa: E402
import standin  # noqa: E402  (stand-in programs both systems can start)
import unenclosed  # noqa: E402  (a temp directory that lies in no repository)

# ---- captured replies (clew 1.0.39, IgorLM repo, 2026-10-09), trimmed to the keys read
STATUS_CURRENT = {
    "repo_path": "/home/user/projects/IgorLM",
    "db_path": "/home/user/.local/state/clew/targets/IgorLM-277ad6/clew.db",
    "exists": True, "build_version": 7, "expected_build_version": 7,
    "source_changed_files": 0, "newest_changed_source": None, "stale": False,
    "age_days": 15.976,
    "code": {"package_version": "1.0.39", "process_fingerprint": "dd0b223c7b7d",
             "source_fingerprint": "dd0b223c7b7d", "matches_source": True},
    "active": True, "slug": "IgorLM-277ad6", "target_source": "--repo", "action": "status"}
DOSSIER_FOUND = json.dumps({
    "subject": "_repo_root", "subject_kind": "function", "name": "_repo_root",
    "signature": "igorlm.server._repo_root(path)", "file": "igorlm/server.py",
    "line_start": 1434, "line_end": 1448, "callers": [], "callees": []}, indent=2)
DOSSIER_NOT_FOUND = json.dumps({
    "kind": "dossier", "subject": "frobnicate_widget_qq", "found": False,
    "note": "No dossier for 'frobnicate_widget_qq' in this index."}, indent=2)
DOSSIERS_ONE_FOUND = json.dumps({
    "kind": "dossiers", "count": 2, "found": 1,
    "subject": ["_repo_root", "frobnicate_widget_qq"],
    "results": [{"subject": "_repo_root", "file": "igorlm/server.py"},
                {"name": "frobnicate_widget_qq", "found": False}]}, indent=2)
DOSSIERS_NONE_FOUND = json.dumps({
    "kind": "dossiers", "count": 2, "found": 0,
    "subject": ["frobnicate_widget_qq", "nope_zz_qq"],
    "results": [{"name": "frobnicate_widget_qq", "found": False},
                {"name": "nope_zz_qq", "found": False}]}, indent=2)
SEARCH_ONE = json.dumps({"kind": "matching symbols", "count": 1, "results": [
    {"name": "_repo_root", "kind": "function", "file": "igorlm/server.py"}]}, indent=2)
SEARCH_NONE = json.dumps({"kind": "matching symbols", "count": 0, "results": [],
                          "subject": "zzqqxx_nothing"}, indent=2)


class _Registry:
    """A throwaway CLEW_STATE_HOME: targets.json written from `entries`, plus a real
    (empty) clew.db for every entry whose db should exist. Restores the env on exit."""
    def __init__(self, entries=None, raw=None):
        self.entries, self.raw = entries or {}, raw
        self.saved = {}

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = os.path.join(self.tmp.name, "clew-state")
        os.makedirs(os.path.join(self.home, "targets"))
        table = {}
        for slug, (repo, built, extra) in self.entries.items():
            db = os.path.join(self.home, "targets", slug, "clew.db")
            os.makedirs(os.path.dirname(db), exist_ok=True)
            if built:
                open(db, "w").close()
            table[slug] = dict({"db_path": db, "repo_path": repo, "slug": slug}, **extra)
        if self.raw is not None or self.entries:
            with open(os.path.join(self.home, "targets.json"), "w") as f:
                f.write(self.raw if self.raw is not None else json.dumps(table))
        for k in ("CLEW_STATE_HOME", "XDG_STATE_HOME"):
            self.saved[k] = os.environ.get(k)
        os.environ["CLEW_STATE_HOME"] = self.home
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()


def _repo(parent, *parts):
    """A real directory to stand in for a repo root (realpath'd: /tmp may be a link)."""
    p = os.path.join(parent, *parts)
    os.makedirs(p, exist_ok=True)
    return os.path.realpath(p)


# ---- T-01..T-08, T-22: the registry rule ---------------------------------------------
def t01_registered_and_built_is_indexed():
    with tempfile.TemporaryDirectory() as d:
        root = _repo(d, "proj")
        with _Registry({"proj-abc123": (root, True, {})}):
            v = clew_state.lookup(root)
    assert v.indexed is True, v
    assert v.slug == "proj-abc123", v
    assert v.db_path.endswith("clew.db"), v


def t02_unregistered_root_is_not_indexed_and_says_how_to_build():
    with tempfile.TemporaryDirectory() as d:
        root, other = _repo(d, "proj"), _repo(d, "other")
        with _Registry({"other-1": (other, True, {})}):
            v = clew_state.lookup(root)
    assert v.indexed is False, v
    assert "not indexed" in v.reason, v.reason
    assert f"clew_build(target={root!r})" in v.reason, v.reason


def t03_split_first_party_without_db_is_not_indexed():
    # The esp-idf shape on this machine: registered, `name`/`derived`, no clew.db.
    with tempfile.TemporaryDirectory() as d:
        root = _repo(d, "esp-idf-5.5")
        extra = {"name": "first-party", "derived": ["first-party", "components-lwip-lwip"]}
        with _Registry({"esp-idf-5.5-4212aa.first-party": (root, False, extra)}):
            v = clew_state.lookup(root)
    assert v.indexed is False, v
    assert "no clew.db" in v.reason and "never finished" in v.reason, v.reason
    assert "clew_build(target=" in v.reason, v.reason


def t04_basename_collision_across_checkouts_is_not_indexed():
    with tempfile.TemporaryDirectory() as d:
        other = _repo(d, "x.2nd", "components", "lib_component")
        mine = _repo(d, "x", "components", "lib_component")
        with _Registry({"lib_component-97c997": (other, True, {})}):
            assert clew_state.lookup(other).indexed is True
            v = clew_state.lookup(mine)
    assert v.indexed is False, v


def t05_split_first_party_with_db_is_indexed_with_its_sub_index():
    with tempfile.TemporaryDirectory() as d:
        root = _repo(d, "tool_component")
        extra = {"name": "first-party", "derived": ["first-party", "subm-map_translator"]}
        with _Registry({"tool_component-382df1.first-party": (root, True, extra)}):
            v = clew_state.lookup(root)
    assert v.indexed is True, v
    assert v.built_sub_indexes == {"first-party"}, v.built_sub_indexes


def t06_bad_registry_fails_closed():
    with tempfile.TemporaryDirectory() as d:
        root = _repo(d, "proj")
        cases = [None,                                            # targets.json missing
                 "{not json",                                     # corrupt
                 json.dumps([{"repo_path": root}]),               # a list, not a dict
                 json.dumps({"a": {"slug": "a"}, "b": "str",      # entries lacking keys
                             "c": {"repo_path": root}, "d": {"db_path": 3, "repo_path": root}}),
                 # a path realpath() raises on (embedded NUL) must not make lookup raise
                 json.dumps({"e": {"db_path": "/x\u0000y", "repo_path": "/r\u0000oot"}})]
        for raw in cases:
            with _Registry(raw=raw) as reg:
                if raw is None:
                    assert not os.path.exists(os.path.join(reg.home, "targets.json"))
                v = clew_state.lookup(root)
            assert v.indexed is False, (raw, v)
            assert v.reason, (raw, v)


def t07_root_spellings_resolve_to_the_same_verdict():
    with tempfile.TemporaryDirectory() as d:
        root = _repo(d, "home", "proj")
        link = os.path.join(d, "link-to-proj")
        os.symlink(root, link)
        home = os.path.dirname(root)
        os.makedirs(os.path.join(root, "sub"))
        with _Registry({"proj-1": (root, True, {})}), _env(HOME=home, USERPROFILE=home):
            for spelling in (root + "/", "~/proj", os.path.join(root, "sub", ".."), link):
                v = clew_state.lookup(spelling)
                assert v.indexed is True and v.slug == "proj-1", (spelling, v)


def t08_state_home_resolution_order():
    saved = {k: os.environ.get(k) for k in ("CLEW_STATE_HOME", "XDG_STATE_HOME", "HOME",
                                            "USERPROFILE")}
    try:
        os.environ["HOME"] = os.environ["USERPROFILE"] = "/home/user"   # `~` on each system
        os.environ.pop("CLEW_STATE_HOME", None)
        os.environ.pop("XDG_STATE_HOME", None)
        assert clew_state.state_home() == os.path.join("/home/user", ".local", "state", "clew")
        os.environ["XDG_STATE_HOME"] = "/xdg/state"
        assert clew_state.state_home() == os.path.join("/xdg/state", "clew")
        os.environ["CLEW_STATE_HOME"] = "/explicit/clew"
        assert clew_state.state_home() == "/explicit/clew"
        os.environ["CLEW_STATE_HOME"] = ""                       # empty = unset, as clew
        assert clew_state.state_home() == os.path.join("/xdg/state", "clew")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def t22_built_count_counts_only_entries_with_a_db():
    with tempfile.TemporaryDirectory() as d:
        a, b, c = _repo(d, "a"), _repo(d, "b"), _repo(d, "c")
        with _Registry({"a-1": (a, True, {}), "b-1": (b, True, {}),
                        "c-1.first-party": (c, False, {"name": "first-party"})}):
            assert clew_state.built_count() == 2
        with _Registry(raw="{broken"):
            assert clew_state.built_count() == 0


# ---- T-09..T-16: freshness classification --------------------------------------------
def _st(**kw):
    s = dict(STATUS_CURRENT)
    s.update(kw)
    return s


def t09_captured_current_status_is_current():
    state, detail = clew_state.classify_status(STATUS_CURRENT)
    assert state == "current", (state, detail)


def t10_not_built_is_its_own_state():
    state, detail = clew_state.classify_status(
        _st(exists=False, stale=True, source_changed_files=0, build_version=None))
    assert state == "not_built", state
    low = detail.lower()
    assert "changed since build" not in low and "schema" not in low and "code" not in low, detail


def t11_data_axis():
    s = _st(stale=True, source_changed_files=3, newest_changed_source="a.c",
            staleness=[{"axis": "data", "message": "3 source files changed"}])
    state, detail = clew_state.classify_status(s)
    assert state == "data", state
    assert "3 source file(s) changed (newest a.c)" in detail, detail
    assert clew_state.refresh_args(state) == {"action": "refresh"}


def t12_index_older_than_server():
    state, detail = clew_state.classify_status(_st(stale=True, build_version=6,
                                                   expected_build_version=7))
    assert state == "schema_older", state
    assert "6" in detail and "7" in detail, detail
    assert clew_state.refresh_args(state) == {"action": "refresh", "force": True}


def t13_unfixable_states():
    state, _ = clew_state.classify_status(_st(stale=True, build_version=8,
                                              expected_build_version=7))
    assert state == "schema_newer", state
    assert clew_state.refresh_args(state) is None
    state, _ = clew_state.classify_status(_st(staleness=[{"axis": "code", "message": "x"}]))
    assert state == "code", state
    assert clew_state.refresh_args(state) is None


def t14_unknown_when_stale_names_no_cause_or_reply_is_unreadable():
    for s in (_st(stale=True), None, "status", [], {}, {"exists": True}):
        state, detail = clew_state.classify_status(s)
        assert state == "unknown", (s, state)
        assert clew_state.refresh_args(state) is None
        assert detail, s


def t15_precedence():
    data = [{"axis": "data", "message": "m"}]
    cases = [
        (_st(stale=True, build_version=6, source_changed_files=2, staleness=data
             + [{"axis": "schema", "message": "m"}]), "schema_older"),
        (_st(stale=True, build_version=8, source_changed_files=2, staleness=data
             + [{"axis": "schema", "message": "m"}]), "schema_newer"),
        (_st(stale=True, build_version=6, source_changed_files=2, staleness=data
             + [{"axis": "code", "message": "m"}]), "code"),
        (_st(stale=True, source_changed_files=2, staleness=data
             + [{"axis": "code", "message": "m"}]), "code"),
    ]
    for s, want in cases:
        state, _ = clew_state.classify_status(s)
        assert state == want, (want, state)
    assert clew_state.refresh_args("schema_older") is not None
    for s in ("schema_newer", "code", "not_built", "unknown", "current"):
        assert clew_state.refresh_args(s) is None, s


def t16_freshness_notes_are_accurate_per_state():
    states = ("current", "not_built", "data", "schema_older", "schema_newer", "code",
              "unknown")
    for state in states:
        for job in ("done", "failed", "running", "none"):
            note = clew_state.freshness_note(state, "DETAIL", job)
            if state == "current":
                assert note == "", (state, job, note)
                continue
            assert note.startswith("⚠") or note.startswith("(clew index"), (state, job, note)
            if state == "not_built":
                assert "refresh cannot fix" not in note, note
            if state in ("data", "schema_older"):
                assert "cannot fix" not in note, (state, job, note)
            if state in ("data", "schema_older") and job == "running":
                assert "STALE" in note, note
            if state in ("data", "schema_older") and job == "done":
                assert "refreshed" in note, note


# ---- T-17: found-evidence on real reply shapes ---------------------------------------
def t17_found_on_captured_shapes():
    f = clew_state.found
    cases = [("dossier", DOSSIER_NOT_FOUND, False),
             ("dossier", DOSSIERS_ONE_FOUND, True),
             ("dossier", DOSSIERS_NONE_FOUND, False),
             ("search", SEARCH_NONE, False),
             ("search", SEARCH_ONE, True),
             ("dossier", "clew: something went wrong", False),
             ("dossier", "", False),
             # The real single-subject hit carries NO `found` key at all.
             ("dossier", DOSSIER_FOUND, True),
             ("search", json.dumps({"results": [{"name": "x"}]}), True),
             ("index", json.dumps(STATUS_CURRENT), False)]
    for tool, text, want in cases:
        assert f(tool, text) is want, (tool, text[:60], want)


# ---- feature_igorlm_share_boost Phase B: reply and question helpers -----------------
# Recorded 2026-10-19 (clew-trace 1.0.39, this repository's index, read-only queries
# through IgorLM's _ClewSession), keyed by reply SHAPE; see tests/fixtures/clew_replies.json.
# Plain data, no doubles: these helpers are pure.
_FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures",
                         "clew_replies.json")
with open(_FIXTURES) as _f:
    SHAPES = json.load(_f)["shapes"]


def shape(name):
    """The recorded reply of one shape, as clew-mcp's text (JSON, indent 2)."""
    return json.dumps(SHAPES[name]["reply"], indent=2)


def tb1_normalize_subject_tries():
    """T-B1 / EC-B2 (FR-18): `()`, template arguments, pointer sigils and backticks are
    stripped; a qualified name also yields its last `::` / `.` / `->` component."""
    n = clew_state.normalize_subject
    cases = {"Class::method": ["Class::method", "method"],
             "mod.func": ["mod.func", "func"],
             "func()": ["func"],
             "foo(int a, char *b)": ["foo"],
             "std::vector<std::pair<int, int>>::push_back": ["std::vector::push_back",
                                                             "push_back"],
             "&*ptr": ["ptr"],
             "`spawn_child`": ["spawn_child"],
             "obj->field": ["obj->field", "field"],
             "  plain  ": ["plain"],
             "": [], "()": [], None: [], 42: []}
    for raw, want in cases.items():
        assert n(raw) == want, (raw, n(raw), want)


def tb2_rank_order_exact_case_suffix_contains_close():
    """T-B2 (FR-18): exact, then case-insensitive, then qualified-suffix, then contains,
    then a close spelling; ties keep clew's row order; a row is counted once."""
    rank = clew_state.rank_candidates
    got = rank(shape("search_rows_name"), "main")
    assert [(c.name, c.tier) for c in got[:2]] == [("main", "exact"),
                                                  ("_is_main_process", "contains")], got[:2]
    assert {c.tier for c in got[1:]} == {"contains"}, got
    assert [c.name for c in got].count("remaining") == 2, "fn and var are two identities"
    rows = json.dumps({"kind": "matching symbols", "count": 5, "results": [
        {"name": "spawn_childx", "kind": "function", "file": "a.c"},
        {"name": "Spawn_Child", "kind": "function", "file": "b.c"},
        {"name": "ns::spawn_child", "kind": "function", "file": "c.c"},
        {"name": "spawn_child", "kind": "function", "file": "d.c"},
        {"name": "spawn_chld", "kind": "function", "file": "e.c"}]})
    assert [(c.file, c.tier) for c in rank(rows, "spawn_child")] == [
        ("d.c", "exact"), ("b.c", "case"), ("c.c", "suffix"), ("a.c", "contains"),
        ("e.c", "close")]
    cls = rank(shape("search_rows_qualified_class"), "_ClewSession")
    assert (cls[0].name, cls[0].tier) == ("igorlm::server::_ClewSession", "suffix"), cls
    dotted = rank(shape("search_rows_call"), "_ClewSession.call")
    assert (dotted[0].name, dotted[0].tier) == ("call", "suffix"), dotted[:2]


def tb3_only_followable_kinds_count():
    """T-B3 (FR-18): file (and prose) rows are never candidates."""
    assert clew_state.rank_candidates(shape("search_files_only"), "clew") == []
    got = clew_state.rank_candidates(shape("search_rows_exact_and_files"), "clew_digest")
    assert all(c.kind in clew_state.FOLLOWABLE_KINDS for c in got), got
    assert got[0].name == "clew_digest" and got[0].tier == "exact", got[0]
    assert clew_state.file_rows(shape("search_files_only"), 2) == [
        "igorlm/clew_state.py", "tests/live_clew.py"]


def tb4_more_than_three_tied_is_a_tie():
    """T-B4 (FR-18): the best tier is dossiered when it holds at most 3; more than 3
    tied candidates come back as the tie, with nothing chosen."""
    pick = clew_state.pick_resolution
    chosen, tied = pick(clew_state.rank_candidates(shape("search_rows_name"), "main"))
    assert [c.name for c in chosen] == ["main"] and tied == [], (chosen, tied)
    chosen, tied = pick(clew_state.rank_candidates(shape("search_rows_name"), "mai"))
    assert chosen == [] and len(tied) == 9, (chosen, len(tied))
    two = clew_state.rank_candidates(shape("search_rows_qualified_class"), "ClewSession")
    chosen, tied = pick(two)
    assert [c.tier for c in chosen] == ["contains", "contains"] and tied == [], chosen


def tb5_no_candidate():
    """T-B5 (FR-18): a zero-hit or unreadable search gives no candidate."""
    kindless = json.dumps({"results": [{"name": "x"}, {"name": "x", "kind": None}]})
    for text in (shape("search_zero"), "clew: oops", "", json.dumps([1]), kindless):
        assert clew_state.rank_candidates(text, "x") == [], text[:40]
    assert clew_state.pick_resolution([]) == ([], [])
    assert clew_state.file_rows("not json") == []


def tb6_ambiguous_signatures_on_recorded_replies():
    """T-B6 (FR-19): the same-name identities of an ambiguous dossier, the one dossiered
    first, and the total clew says exists (its sample is capped at 8)."""
    amb = clew_state.ambiguous_signatures
    sigs, primary, total = amb(shape("dossier_ambiguous_two"))
    assert [s.qualified for s in sigs] == ["igorlm.server._ClewSession.call",
                                           "test_clew_explore.D2.call"], sigs
    assert (primary.qualified, total) == ("igorlm.server._ClewSession.call", 2), primary
    sigs, primary, total = amb(shape("dossier_ambiguous_many"))
    assert len(sigs) == 8 and total == 9 and primary.file == "igorlm/balancer.py", sigs
    for name in ("dossier_class_similar", "dossier_found_callees", "dossier_not_found",
                 "dossiers_partial"):
        assert amb(shape(name))[0] == [], name           # one identity, or not a dossier
    assert amb("garbage") == ([], None, 0)


def tb6b_narrow_by_question_uses_distinguishing_qualifiers():
    """FR-19: a question naming a candidate's module, class or file narrows the set; words
    every candidate shares (the package) narrow nothing. Since feature_offset_gaps_round2
    FR-3.2 the one helper is narrow_identities (it replaced narrow_by_question)."""
    sigs, _, _ = clew_state.ambiguous_signatures(shape("dossier_ambiguous_many"))
    nar = clew_state.narrow_identities
    got = nar(sigs, "what does main in effectiveness.py do?")
    assert [s.qualified for s in got] == ["igorlm.effectiveness.main"], got
    got = nar(sigs, "main of the cost report")
    assert [s.file for s in got] == ["igorlm/cost.py"], got
    assert nar(sigs, "what does main do?") == []
    two, _, _ = clew_state.ambiguous_signatures(shape("dossier_ambiguous_two"))
    got = nar(two, "_ClewSession.call")
    assert [s.qualified for s in got] == ["igorlm.server._ClewSession.call"], got
    assert not hasattr(clew_state, "narrow_by_question"), "one helper (FR-3.2)"


def tb7_distinct_words():
    """T-B7 (FR-20): up to 3 distinctive words — the rarest by clew's own per-token hit
    counts when it reported them, else the longest — never stopwords or short words."""
    text = "clew session spawn timeout widget"
    hits = clew_state.token_hits(shape("search_zero_multiword"))
    assert hits == {"clew": 66, "session": 29, "spawn": 9, "timeout": 22, "widget": 1}, hits
    assert clew_state.distinct_words(text, 3, hits) == ["widget", "spawn", "timeout"]
    assert clew_state.distinct_words(text) == ["session", "timeout", "widget"]
    assert clew_state.distinct_words("where is the session for a clew of it") == [
        "session", "clew"]
    assert clew_state.distinct_words("") == [] and clew_state.token_hits("x") == {}


def tb8_missing_subjects_of_a_list_dossier():
    """EC-B1 (FR-17): only the names a list dossier did not find."""
    assert clew_state.missing_subjects(shape("dossiers_partial")) == ["no_such_fn_xyz"]
    assert clew_state.missing_subjects(shape("dossiers_both_found")) == []
    assert clew_state.missing_subjects(shape("dossier_not_found")) == []


def tb9_spelling_query():
    """FR-18 (close tier): the search text for a misspelt name is the leading 3 letters of
    its two longest word parts, in written order."""
    sq = clew_state.spelling_query
    assert sq("clew_digset") == "cle dig" and sq("live_clew") == "liv cle"
    assert sq("no_such_fn_xyz") == "suc xyz" and sq("NoSuchFn") == "suc"
    assert sq("Class::getHTTPStatus()") == "htt sta" and sq("ab") == "" and sq(None) == ""


def td1_question_symbols():
    """D-8: identifiers the question names — snake_case, CamelCase, CONST_NAMES, `x()`,
    backticks; a qualified name gives its last component when that is code-like or was
    written as code; file names, plain words and the excluded names are skipped."""
    qs = clew_state.question_symbols
    assert qs("who calls _clew_call and what does clew_digest do with it?",
              exclude={"_clew_call"}) == ["clew_digest"]
    assert qs("Is CLEW_REFRESH_WAIT read by ClewSessionDead or by `spawn`?") == [
        "CLEW_REFRESH_WAIT", "ClewSessionDead", "spawn"]
    assert qs("does server.clew_digest call os.path.join or _ClewSession.call()?") == [
        "clew_digest", "call"]
    assert qs("what is in server.py and clew_state.py for the API and HTTP?") == []
    assert qs("a_b c_d e_f g_h i_j", n=2) == ["a_b", "c_d"]
    assert qs("") == [] and qs(None) == []


def td1b_file_names_and_paths_are_never_question_symbols():
    """M2 (quality gate, D-8): a file name or path in the question — backticked or not,
    any depth of directories, extension included — never becomes a co-dossier subject,
    and none of its directory parts leaks out as one."""
    qs = clew_state.question_symbols
    assert qs("what does `server.py` do with `_clew_target`?") == ["_clew_target"]
    assert qs("who calls x in `main.c`?") == []
    assert qs("explain `run-tests.sh` and `igorlm/clew_state.py`") == []
    assert qs("see `tests/fixtures/clew_replies.json` and README.md") == []
    assert qs("is power_mgr_tick in src/power_mgr.c or my_dir/other_mod.c?") == [
        "power_mgr_tick"]
    assert qs("does `clew_digest` read `docs/claude_instructions.md`?") == ["clew_digest"]
    # ... and a path written the Windows way, on either system
    assert qs("is power_mgr_tick in src\\power_mgr.c or C:\\proj\\my_dir\\other_mod.c?") == [
        "power_mgr_tick"]
    assert qs("does `clew_digest` read `docs\\claude_instructions.md`?") == ["clew_digest"]


def td2_wants_callees():
    """D-8: callee bodies help a "what does it do / how" question, not a callers-only or
    definition-only one."""
    w = clew_state.wants_callees
    for q in ("what does _clew_call do?", "how does the session close?",
              "who calls X and what does it call?", "explain _repo_root",
              "trace the flow from a to b", "what are the callees of x?"):
        assert w(q) is True, q
    for q in ("who calls _clew_call?", "where is _repo_root defined?", "list the callers of x",
              "where is X called from?"):
        assert w(q) is False, q


def td3_callee_names():
    """D-8: a found dossier's direct callees, once each, resolved ones first and then the
    external ones clew could not place, never the subject itself, at most n."""
    cn = clew_state.callee_names
    assert cn(shape("dossier_found_callees")) == ["_clew_call", "_clew_status"]
    assert cn(shape("dossier_ambiguous_two")) == ["_detach", "_flock_holders",
                                                  "_timeout_action", "close",
                                                  "ClewSessionDead", "ClewCallTimeout"]
    assert cn(shape("dossier_ambiguous_many")) == ["_refresh_budgets", "probe",
                                                   "ThreadingHTTPServer"]
    assert cn(shape("dossier_ambiguous_two"), n=2) == ["_detach", "_flock_holders"]
    assert cn(shape("dossier_not_found")) == [] and cn("nope") == []


# ---- feature_offset_gaps_round2 Phase 3 (FR-3.2, FR-3.3): pure, no doubles ---------------
C_SIGS = [clew_state.Signature("init", "src/ble/ble_adv.c", 10),
          clew_state.Signature("init", "src/ble/ble_scan.c", 5),
          clew_state.Signature("init", "src/wifi/wifi_sta.c", 7),
          clew_state.Signature("init", "src/ota/ota_core.c", 3)]


def _files(items):
    return [i.file for i in items]


def t33_narrow_identities_by_file_name_and_directory():
    """T-3.3 (FR-3.2): "the one in ble/ble_adv.c" narrows by its path and by its file name
    with the extension; a directory segment written as a word narrows to the identities
    under it; words every identity shares (`src`, the name itself) narrow nothing."""
    nar = clew_state.narrow_identities
    for q in ("what does init in ble/ble_adv.c do?", "the init in `ble_adv.c`",
              "init (src/ble/ble_adv.c)", "and ./ble/ble_adv.c."):
        assert _files(nar(C_SIGS, q)) == ["src/ble/ble_adv.c"], (q, nar(C_SIGS, q))
    assert _files(nar(C_SIGS, "init under the ble directory")) == [
        "src/ble/ble_adv.c", "src/ble/ble_scan.c"]
    assert _files(nar(C_SIGS, "the wifi/ one")) == ["src/wifi/wifi_sta.c"]
    for q in ("what does init do in src?", "init", "", None, "init.c in src/"):
        assert nar(C_SIGS, q) == [], q
    assert nar([], "ble_adv.c") == []


def rt33_a_longer_path_in_the_question_still_names_the_file():
    """RT (quality gate H1): a question writing the file as an absolute, `~/` or
    checkout-prefixed path (longer than clew's repo-relative `file`) names that file, so
    the directory words do not widen the pick to every identity under the directory."""
    nar = clew_state.narrow_identities
    sigs = C_SIGS + [clew_state.Signature("init", "src/ble/ble_conn.c", 4),
                     clew_state.Signature("init", "src/ble/ble_gatt.c", 8)]
    for q in ("what does init in /home/u/proj/src/ble/ble_adv.c do?",
              "init in ~/proj/src/ble/ble_adv.c", "proj/src/ble/ble_adv.c: init?",
              # the same file, written the Windows way (read the same on either system)
              "what does init in C:\\Users\\u\\proj\\src\\ble\\ble_adv.c do?",
              "init in ble\\ble_adv.c", "proj\\src/ble\\ble_adv.c: init?"):
        assert _files(nar(sigs, q)) == ["src/ble/ble_adv.c"], (q, nar(sigs, q))


def t33b_a_file_every_identity_shares_falls_through_to_words():
    """FR-3.2: naming a file EVERY identity lives in narrows nothing by file, so the words
    still decide (a class beside the shared file); words then narrow within a named file."""
    nar = clew_state.narrow_identities
    two, _, _ = clew_state.ambiguous_signatures(shape("dossier_ambiguous_two"))
    same = [clew_state.Signature(s.qualified, "igorlm/server.py", s.line) for s in two]
    assert nar(same, "what does call in server.py do?") == []
    got = nar(same, "the _ClewSession call in server.py")
    assert [s.qualified for s in got] == ["igorlm.server._ClewSession.call"], got
    many = C_SIGS + [clew_state.Signature("scanner.init", "src/ble/ble_scan.c", 90)]
    got = nar(many, "init in ble_scan.c, the scanner one")
    assert [s.qualified for s in got] == ["scanner.init"], got
    got = nar(many, "init in ble_scan.c")
    assert [s.line for s in got] == [5, 90], got


def t33c_tie_candidates_narrow_the_same_way():
    """FR-3.2 / register row 3.2: a tie's candidates are search rows that carry a file (the
    recorded `_budget` search), so the tie path narrows with the SAME helper: by file name,
    by file stem, by a candidate's own name; nothing named, nothing narrowed."""
    tied = clew_state.rank_candidates(shape("search_rows_tie_five"), "_budget")
    chosen, tied = clew_state.pick_resolution(tied)
    assert chosen == [] and len(tied) == 5 and all(c.file for c in tied), tied
    nar = clew_state.narrow_identities
    assert [c.name for c in nar(tied, "what does _budget in read_gate.py do?")] == [
        "_budget_chars"]
    assert [c.name for c in nar(tied, "the view_policy one")] == ["_fetch_budget"]
    assert [c.name for c in nar(tied, "is it _budget_left?")] == ["_budget_left"]
    assert [c.name for c in nar(tied, "the _budget in server.py")] == [
        "_budget_error", "_budget_left", "_explore_budget"]
    assert nar(tied, "what does _budget do?") == []


def t33d_neighbour_names():
    """FR-3.2 stage 2: a found single dossier's callers, callees and external callees, by
    their last component; nothing for anything else."""
    nn = clew_state.neighbour_names
    assert nn(shape("probe_fetch_budget")) == {"budget_tokens"}
    assert nn(shape("probe_explore_budget")) == {"__init__", "_env_int", "_explore_reserve",
                                                  "_max_input_chars"}
    assert "ThreadingHTTPServer" in nn(shape("dossier_ambiguous_many"))
    for text in (shape("dossier_not_found"), shape("dossiers_both_found"), "nope", ""):
        assert nn(text) == set(), text[:40]


def t36_repo_root_is_the_one_rule():
    """FR-3.3: the repo root of a path (moved here from server.py so the clew gate derives
    exactly the root clew_digest does): the nearest ancestor with `.git` (a directory, or a
    worktree's file) or `.clew.yaml`; a file's directory; else the path itself."""
    rr = clew_state.repo_root
    with unenclosed.tempdir() as d:
        d = os.path.realpath(d)
        a = os.path.join(d, "a")
        os.makedirs(os.path.join(a, ".git"))
        os.makedirs(os.path.join(a, "src", "x"))
        open(os.path.join(a, "src", "x", "f.c"), "w").close()
        assert rr(os.path.join(a, "src", "x")) == a
        assert rr(os.path.join(a, "src", "x", "f.c")) == a
        wt = os.path.join(d, "wt")
        os.makedirs(os.path.join(wt, "lib"))
        with open(os.path.join(wt, ".git"), "w") as f:
            f.write("gitdir: /elsewhere\n")
        assert rr(os.path.join(wt, "lib")) == wt
        cy = os.path.join(d, "cy")
        os.makedirs(os.path.join(cy, "k"))
        open(os.path.join(cy, ".clew.yaml"), "w").close()
        assert rr(os.path.join(cy, "k")) == cy
        loose = os.path.join(d, "loose")
        os.makedirs(loose)
        assert rr(loose) == loose, rr(loose)



# ---- feature_clew_index_build Phase 1: the build-eligibility rule ----------------------
_GIT_ID = ("-c", "user.name=igorlm-test", "-c", "user.email=test@example.invalid",
           "-c", "init.defaultBranch=main", "-c", "commit.gpgsign=false")


def _git(cwd, *args):
    """Real git inside a temp directory; the user's own git config is never read."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    subprocess.run(("git",) + _GIT_ID + args, cwd=cwd, env=env, check=True,
                   stdin=subprocess.DEVNULL, capture_output=True)


def _touch(*parts, text=""):
    path = os.path.join(*parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


@contextlib.contextmanager
def _env(**values):
    """Set (or, with None, unset) environment variables; restore them on exit."""
    saved = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def _sandbox(raw=None, home=("home",)):
    """A temp directory (realpath'd) that lies in no repository (tests/unenclosed.py), an
    empty temp clew registry and a temp HOME inside the directory, with the build switches
    unset. Yields (dir, registry)."""
    with unenclosed.tempdir() as tmp, _Registry(raw=raw) as reg:
        d = os.path.realpath(tmp)
        h = _repo(d, *home)
        with _env(HOME=h, USERPROFILE=h, IGORLM_CLEW_BUILD=None,
                  IGORLM_CLEW_BUILD_MAX_FILES=None):
            yield d, reg


def _register(reg, slug, repo, built):
    """Write one entry into the sandbox registry, with a real empty clew.db if built."""
    db = os.path.join(reg.home, "targets", slug, "clew.db")
    os.makedirs(os.path.dirname(db), exist_ok=True)
    if built:
        open(db, "w").close()
    with open(os.path.join(reg.home, "targets.json"), "w") as f:
        json.dump({slug: {"db_path": db, "repo_path": repo, "slug": slug}}, f)


def _git_repo(parent, name, files=("a.py",)):
    """A real git repository with `files` staged and committed."""
    root = _repo(parent, name)
    _git(root, "init", "-q")
    for rel in files:
        _touch(root, rel, text="x = 1\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "seed")
    return root


def cb_t02_relative_or_missing_target_is_not_eligible():
    """T-02 (FR-2)."""
    with _sandbox() as (d, _):
        rel = clew_state.build_eligible(os.path.join("some", "relative", "dir"))
        gone = clew_state.build_eligible(os.path.join(d, "nope", "missing"))
        rooted = clew_state.build_eligible(os.sep + "nope-zzqq")
        driveless = clew_state.build_eligible("C:nope-zzqq")
        odd = [clew_state.build_eligible(t) for t in (None, 7, "", "a\0b")]
        clew_state.lookup(os.path.join("some", "relative", "dir"))      # never raises
        clew_state.lookup(os.path.join(d, "nope", "missing"))
    assert rel.ok is False and rel.code == "relative", rel
    assert "absolute" in rel.reason, rel.reason
    # A path that starts at a separator names one place on Linux. On Windows it names a
    # place on whatever drive the daemon stands on: relative, like `C:nope` (no separator).
    assert rooted.code == ("missing" if hostpaths.absolute(os.sep + "nope-zzqq") else
                           "relative"), rooted
    assert driveless.code == "relative", driveless
    assert gone.ok is False and gone.code == "missing", gone
    assert "does not exist" in gone.reason, gone.reason
    assert all(e.ok is False and e.reason for e in odd), odd


def cb_t03_a_directory_without_a_marker_is_not_a_repository_root():
    """T-03 (FR-2)."""
    with _sandbox() as (d, _):
        e = clew_state.build_eligible(_repo(d, "plain"))
    assert e.ok is False and e.code == "not_repo", e
    assert "not a repository root" in e.reason, e.reason


def cb_t04_a_git_work_tree_and_a_clew_yaml_directory_are_eligible():
    """T-04 (FR-2, D-B4): both markers; the root is the marker's directory."""
    with _sandbox() as (d, _):
        repo = _git_repo(d, "gitrepo", files=("src/pkg/a.py",))
        yamlonly = _repo(d, "yamlrepo")
        _touch(yamlonly, ".clew.yaml", text="scope: {}\n")
        nested_yaml = _touch(yamlonly, "lib", "deep", "b.py")
        at_root = clew_state.build_eligible(repo)
        nested = clew_state.build_eligible(os.path.join(repo, "src", "pkg", "a.py"))
        y_root = clew_state.build_eligible(yamlonly)
        y_nested = clew_state.build_eligible(nested_yaml)
    for e, root in ((at_root, repo), (nested, repo), (y_root, yamlonly),
                    (y_nested, yamlonly)):
        assert e.ok is True and e.code == "ok", e
        assert e.root == root, (e.root, root)
        assert tuple(e)[:4] == (e.ok, e.root, e.reason, e.files), e    # FR-2's order


def cb_t05_the_home_directory_is_never_eligible():
    """T-05 (FR-2, D-B4): a dotfiles repo in ~ would index the whole home."""
    with _sandbox() as (d, _):
        home = os.path.join(d, "home")
        _git(home, "init", "-q")
        loose = _touch(home, "notes", "todo.txt")
        with _env(HOME="", USERPROFILE=""):
            no_home = clew_state.build_eligible(_git_repo(d, "proj"))
        at_home = clew_state.build_eligible(home)
        tilde = clew_state.build_eligible("~")
        inside = clew_state.build_eligible(loose)
    for e in (at_home, tilde, inside, no_home):
        assert e.ok is False and e.code == "protected", e
        assert "home directory" in e.reason, e.reason


def cb_t06_an_ancestor_of_home_and_the_filesystem_root_are_never_eligible():
    """T-06 (FR-2, D-B4)."""
    with _sandbox(home=("bigrepo", "users", "me")) as (d, _):
        big = os.path.join(d, "bigrepo")
        _git(big, "init", "-q")
        ancestor = clew_state.build_eligible(big)
        fsroot = clew_state.build_eligible(os.path.abspath(os.sep))
    assert ancestor.ok is False and ancestor.code == "protected", ancestor
    assert "home directory" in ancestor.reason, ancestor.reason
    assert fsroot.ok is False and fsroot.code == "protected", fsroot
    assert "filesystem root" in fsroot.reason, fsroot.reason


def cb_t07_an_indexed_root_is_not_eligible_and_is_not_an_error():
    """T-07 (FR-2): `code == "indexed"` is how a caller tells this from a refusal."""
    with _sandbox() as (d, reg):
        repo = _git_repo(d, "proj")
        _register(reg, "proj-abc123", repo, built=True)
        e = clew_state.build_eligible(repo)
    assert e.ok is False and e.code == "indexed", e
    assert "already indexed" in e.reason, e.reason
    assert e.root == repo, e


def cb_t08_files_counts_tracked_and_untracked_files_outside_dot_directories():
    """T-08 (FR-2, FR-4; revised by P1-E): clew's scope is the whole repo, untracked files
    included, minus ignored files and dot directories. 3 committed files, 1 ignored, 1
    untracked and not ignored, 1 committed under `.github/`, 1 untracked under `.cache/x/`;
    and a fresh `git init` holding only 2 untracked files."""
    with _sandbox() as (d, _):
        repo = _git_repo(d, "proj", files=("a.py", "pkg/b.py", "c.py",
                                           ".github/workflows/ci.py"))
        _touch(repo, ".git/info/exclude", text="*.log\n")
        _touch(repo, "build.log", text="noise\n")
        _touch(repo, "new.py", text="y = 2\n")
        _touch(repo, ".cache/x/tmp.py", text="z = 3\n")
        e = clew_state.build_eligible(repo)
        fresh = _repo(d, "fresh")
        _git(fresh, "init", "-q")
        _touch(fresh, "one.py", text="x = 1\n")
        _touch(fresh, "sub/two.py", text="x = 2\n")
        f = clew_state.build_eligible(fresh)
    assert e.ok is True and e.files == 4, e
    assert f.ok is True and f.files == 2, f


def cb_t09_an_unrunnable_git_means_uncountable_not_an_exception():
    """T-09 (FR-4): the git executable name passed in does not exist."""
    with _sandbox() as (d, _):
        repo = _git_repo(d, "proj")
        e = clew_state.build_eligible(repo, git="no-such-git-executable-zzqq")
        y = _repo(d, "yamlrepo")
        _touch(y, ".clew.yaml")
        not_git = clew_state.build_eligible(y)        # real git, but not a work tree
        nested = _repo(repo, "vendor", "big")           # untracked, inside a work tree
        _touch(nested, ".clew.yaml")
        empty = clew_state.build_eligible(nested, max_files=5)
        _touch(nested, "x.py")
        untracked = clew_state.build_eligible(nested, max_files=5)
        skipped = clew_state.build_eligible(repo, count=False)
    assert e.ok is True and e.files is None, e
    assert not_git.ok is True and not_git.files is None, not_git
    # Nothing countable (only a dot file) is still "large": it says nothing about size.
    assert empty.ok is False and empty.code == "large", empty
    assert empty.files is None and empty.root == nested, empty
    # P1-E (2026-11-16): untracked, not ignored files count, as they are in clew's scope.
    assert untracked.ok is True and untracked.files == 1, untracked
    assert untracked.root == nested, untracked
    assert skipped.ok is True and skipped.files is None, skipped


def cb_t09b_the_size_limit_applies_only_when_a_limit_is_passed():
    """FR-4, D-B3: over the limit, or uncountable, is 'large'; the reason states the
    count and names allow_large=True. No limit passed means the caller allowed large."""
    with _sandbox() as (d, _):
        repo = _git_repo(d, "proj", files=("a.py", "b.py", "c.py"))
        over = clew_state.build_eligible(repo, max_files=2)
        at = clew_state.build_eligible(repo, max_files=3)
        blind = clew_state.build_eligible(repo, max_files=5000,
                                          git="no-such-git-executable-zzqq")
        default = clew_state.build_max_files()
        with _env(IGORLM_CLEW_BUILD_MAX_FILES="7"):
            seven = clew_state.build_max_files()
        with _env(IGORLM_CLEW_BUILD_MAX_FILES="lots"):
            junk = clew_state.build_max_files()
        with _env(IGORLM_CLEW_BUILD_MAX_FILES="0"):
            zero = clew_state.build_max_files()
    assert over.ok is False and over.code == "large" and over.files == 3, over
    assert "3 files (tracked, plus untracked" in over.reason, over
    assert "allow_large=True" in over.reason, over
    assert at.ok is True and at.files == 3, at
    assert blind.ok is False and blind.code == "large" and blind.files is None, blind
    assert "cannot be counted" in blind.reason and "allow_large=True" in blind.reason, blind
    assert (default, seven, junk, zero) == (5000, 7, 5000, 5000), (default, seven, junk, zero)


def cb_t14_reason_texts_name_clew_build():
    """T-14 (FR-14), and FR-13: IGORLM_CLEW_BUILD=never restores today's wording."""
    with _sandbox() as (d, _):
        root = _repo(d, "proj")
        reason = clew_state.lookup(root).reason
        note = clew_state.freshness_note("not_built", "DETAIL", "none")
        modes = [clew_state.build_mode()]
        with _env(IGORLM_CLEW_BUILD="never"):
            old_reason = clew_state.lookup(root).reason
            old_note = clew_state.freshness_note("not_built", "DETAIL", "none")
            modes.append(clew_state.build_mode())
        with _env(IGORLM_CLEW_BUILD="sometimes"):
            modes.append(clew_state.build_mode())
    for text in (reason, note):
        assert "never builds" not in text and "clew_build" in text, text
    assert "not indexed" in reason and f"clew_build(target={root!r})" in reason, reason
    assert note.startswith("⚠ clew index is NOT BUILT (DETAIL)"), note
    for text in (old_reason, old_note):
        assert "clew_build" not in text and "index(action='refresh'" in text, text
    assert f"index(action='refresh', target={root!r})" in old_reason, old_reason
    assert modes == ["explicit", "never", "explicit"], modes


def cb_t23_build_args_is_the_refresh_call_forced_for_a_repair():
    """T-23 (FR-17, P1-D): the index() arguments of a first build and of a repair, a
    fresh dict per call."""
    args = clew_state.build_args()
    assert args == {"action": "refresh"}, args
    args["force"] = True
    assert clew_state.build_args() == {"action": "refresh"}
    assert clew_state.build_args(force=False) == {"action": "refresh"}
    forced = clew_state.build_args(force=True)
    assert forced == {"action": "refresh", "force": True}, forced
    assert clew_state.build_args(force=True) is not forced


def cb_ec01_symlinked_targets_are_judged_by_where_they_point():
    """EC-01."""
    with _sandbox() as (d, _):
        repo = _git_repo(d, "proj")
        link = os.path.join(d, "link-to-proj")
        os.symlink(repo, link)
        home = os.path.join(d, "home")
        _git(home, "init", "-q")
        loop = os.path.join(home, "me")
        os.symlink(home, loop)
        sub_link = os.path.join(d, "link-to-pkg")
        os.symlink(_repo(repo, "pkg"), sub_link)
        via_link = clew_state.build_eligible(link)
        via_sub = clew_state.build_eligible(sub_link)
        via_loop = clew_state.build_eligible(loop)
    assert via_link.ok is True and via_link.root == repo, via_link
    assert via_sub.ok is True and via_sub.root == repo, via_sub
    assert via_loop.ok is False and via_loop.code == "protected", via_loop
    assert "home directory" in via_loop.reason, via_loop.reason


def cb_ec02_a_git_worktree_is_a_repository_root():
    """EC-02: `.git` is a file (real `git worktree add`)."""
    with _sandbox() as (d, _):
        main = _git_repo(d, "main", files=("a.py", "b.py"))
        wt = os.path.join(d, "wt")
        _git(main, "worktree", "add", "-q", "-b", "side", wt)
        is_file = os.path.isfile(os.path.join(wt, ".git"))
        e = clew_state.build_eligible(os.path.join(wt, "a.py"))
    assert is_file, "the fixture is not a worktree"
    assert e.ok is True and e.root == wt and e.files == 2, e


def cb_ec03_registered_but_never_built_is_eligible_and_says_so():
    """EC-03."""
    with _sandbox() as (d, reg):
        repo = _git_repo(d, "proj")
        _register(reg, "proj-abc123", repo, built=False)
        e = clew_state.build_eligible(repo)
    assert e.ok is True and e.code == "ok", e
    assert "never finished" in e.reason, e.reason


def cb_ec04_a_corrupt_registry_still_decides():
    """EC-04: targets.json is not JSON, so the root is 'not indexed'; never raises."""
    with _sandbox(raw="{this is not json") as (d, _):
        repo = _git_repo(d, "proj")
        e = clew_state.build_eligible(repo)
        plain = clew_state.build_eligible(_repo(d, "plain"))
    assert e.ok is True and e.files == 1, e
    assert plain.ok is False and plain.code == "not_repo", plain

# ---- feature_clew_index_build, Phase 1 deltas after the spike (P1-A, P1-C) -------------
# The doxygen preflight (FR-15) and the index-health rule with its `partial` state (FR-16).
# Reply shapes are the ones the spike recorded on clew-trace 1.3.0 (plan F21): `coverage`,
# `diagnostics`, `scope` and `refresh` are top-level blocks of the status dict whose values
# are STRINGS, and a healthy index has no `staleness` key at all.
#
# Stand-in B2 (approved by the user 2026-11-16, second set of decisions): a "doxygen" shell
# script in the test's temp dir. TM-D1 is the only test here that uses it. T-19 runs
# /bin/echo and /bin/false for what they really do; T-20 runs the machine's real
# `doxygen -g -` (a config-template print, not a build) and SKIPs when there is none.
DOXYGEN_TAG = "GENERATE_SQLITE3"
HEALTHY_130 = dict(
    STATUS_CURRENT,
    code={"package_version": "1.3.0", "matches_source": True},
    scope={"files_in_scope": "131"},
    coverage={"indexed_files": "117"},
    refresh={"duration_ms": "5464"},
    diagnostics={"doxygen": "ran"},
    data_model={"version": "7"})
PARTIAL_AXIS = [{"axis": "partial"}]


def _script(directory, name, body, mode=0o755):
    """A real shell script in a temp directory. Only ever looked at, never started (EC-16:
    files that are no program); a stand-in that is started is a _doxygen()."""
    path = os.path.join(directory, name)
    with open(path, "w") as f:
        f.write("#!/bin/sh\n" + body)
    os.chmod(path, mode)
    return path


def _doxygen(directory, name, source):
    """Stand-in B2 (approved by the user 2026-11-16): a "doxygen" program, written in
    Python and installed by tests/standin.py so that both systems start it by path. It
    builds nothing."""
    return standin.program(directory, name, source)


# The slow stand-in: a child that sleeps, then its own pid and the child's written to the
# file named beside it, then it waits. Both must be gone after the probe's timeout.
SLOW_DOXYGEN = (
    "import os, subprocess, sys\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
    "with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pids'), 'w') as f:\n"
    "    f.write(f'{os.getpid()} {child.pid}')\n"
    "child.wait()\n"
    f"print({DOXYGEN_TAG!r})\n")


def _alive(pid):
    if not hostprocs.alive(pid):
        return False
    try:                                    # Linux: a zombie is not a running process
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):           # no /proc here, or reaped between the two looks
        return hostprocs.alive(pid)


def cb_t18_a_missing_doxygen_is_refused_with_the_whole_instruction():
    """T-18 (FR-15): nothing named doxygen on the given PATH, with and without the probe."""
    with tempfile.TemporaryDirectory() as empty:
        probed = clew_state.doxygen_ready(path=empty)
        unprobed = clew_state.doxygen_ready(path=empty, probe=False)
    for got in (probed, unprobed):
        assert got.ok is False and got.code == "missing" and got.exe == "", got
        for needed in ("sudo apt install doxygen", DOXYGEN_TAG,
                       "doxygen -g - | grep GENERATE_SQLITE3", "PATH", "restart"):
            assert needed in got.reason, (needed, got.reason)
    assert "ok" in clew_state.DOXYGEN_CODES and "missing" in clew_state.DOXYGEN_CODES


def cb_t19_a_doxygen_without_the_sqlite3_tag_is_not_ready():
    """T-19 (FR-15): /bin/echo prints its arguments, /bin/false prints nothing; neither
    prints the tag. Without the probe both only have to resolve."""
    for exe in ("/bin/echo", "/bin/false"):
        if not os.access(exe, os.X_OK):
            print(f"SKIP cb_t19: no {exe} on this machine")
            return
        probed = clew_state.doxygen_ready(doxygen=exe)
        assert probed.ok is False and probed.code == "no_sqlite3", probed
        assert probed.exe == exe and DOXYGEN_TAG in probed.reason, probed
        assert "sudo apt install doxygen" in probed.reason, probed
        resolved = clew_state.doxygen_ready(doxygen=exe, probe=False)
        assert resolved.ok is True and resolved.code == "ok", resolved
        assert resolved.exe == exe and resolved.reason == "", resolved


def cb_t20_the_machines_real_doxygen_is_ready():
    """T-20 (FR-15): the passing branch against a real doxygen, when there is one."""
    import shutil
    real = shutil.which("doxygen")
    if not real:
        print("SKIP cb_t20: no doxygen on this machine")
        return
    got = clew_state.doxygen_ready()
    assert got.ok is True and got.code == "ok" and got.reason == "", got
    assert hostpaths.same(got.exe, real), (got, real)    # which() says `doxygen.EXE`


def cb_ec16_a_directory_or_a_non_executable_file_is_missing():
    """EC-16."""
    with tempfile.TemporaryDirectory() as d:
        plain = _script(d, "doxygen-plain", "echo GENERATE_SQLITE3\n", mode=0o644)
        as_dir = clew_state.doxygen_ready(doxygen=d)
        as_file = clew_state.doxygen_ready(doxygen=plain)
        # ... and by name on a PATH whose only `doxygen` is not executable
        _script(d, "doxygen", "echo GENERATE_SQLITE3\n", mode=0o644)
        by_name = clew_state.doxygen_ready(path=d)
    for got in (as_dir, as_file, by_name):
        assert got.ok is False and got.code == "missing", got


def cb_ec17_empty_path_entries_never_mean_the_current_directory():
    """EC-17: an empty PATH entry means "the current directory" to a shell; a `doxygen`
    lying there must never be found. The one in the current directory here is a link to
    the real /bin/echo: found, it would resolve (and probe as `no_sqlite3`), not be
    `missing`."""
    if not os.access("/bin/echo", os.X_OK):
        print("SKIP cb_ec17: no /bin/echo on this machine")
        return
    with tempfile.TemporaryDirectory() as d:
        os.symlink("/bin/echo", os.path.join(d, "doxygen"))
        cwd = os.getcwd()
        os.chdir(d)
        try:
            found_here = clew_state.doxygen_ready(path=d, probe=False)
            results = [clew_state.doxygen_ready(path=p, probe=probe)
                       for p in (":/nonexistent:", "", "::") for probe in (True, False)]
        finally:
            os.chdir(cwd)
    assert found_here.ok is True, found_here        # the link itself does resolve by PATH
    for res in results:
        assert res.ok is False and res.code == "missing" and res.exe == "", res


def cb_ec17c_a_doxygen_in_the_current_directory_is_never_found_by_name():
    """EC-17 on both systems (stand-in B2): a working `doxygen` lies in the current
    directory. A shell takes an empty PATH entry for that directory, and Windows searches
    it before PATH unasked; neither may find it. Named by PATH, the same program is found."""
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as empty:
        d = os.path.realpath(tmp)
        here = _doxygen(d, "doxygen", "print('GENERATE_SQLITE3      = NO')\n")
        cwd = os.getcwd()
        os.chdir(d)
        try:
            named = clew_state.doxygen_ready(path=d)
            specs = (empty, os.pathsep + empty + os.pathsep, "", os.pathsep * 2)
            results = [clew_state.doxygen_ready(path=p, probe=probe)
                       for p in specs for probe in (True, False)]
        finally:
            os.chdir(cwd)
    assert named.ok is True and named.exe == here, named
    for res in results:
        assert res.ok is False and res.code == "missing" and res.exe == "", res


def cb_ec17b_doxygen_ready_never_raises_on_odd_arguments():
    for odd in (None, 7, "", "\0bad", b"doxygen"):
        got = clew_state.doxygen_ready(doxygen=odd)
        assert got.ok is False and got.code in ("missing", "unusable"), (odd, got)
    assert clew_state.doxygen_ready(path=7).ok is False


def cb_tmd1_the_preflight_on_a_stand_in_doxygen():
    """TM-D1 (FR-15; stand-in B2, approved 2026-11-16): the passing branch, the no-tag
    branch and the timeout branch, none of which needs a real doxygen."""
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.realpath(tmp)
        good = _doxygen(d, "doxygen", "print('GENERATE_SQLITE3      = NO')\n")
        silent = _doxygen(d, "doxygen-silent", "")
        pids = os.path.join(d, "pids")
        slow = _doxygen(d, "doxygen-slow", SLOW_DOXYGEN)
        passing = clew_state.doxygen_ready(doxygen=good)
        by_name = clew_state.doxygen_ready(path=d)
        no_tag = clew_state.doxygen_ready(doxygen=silent)
        saved = clew_state.DOXYGEN_PROBE_TIMEOUT
        clew_state.DOXYGEN_PROBE_TIMEOUT = 2    # long enough for two interpreters to start
        try:
            timed_out = clew_state.doxygen_ready(doxygen=slow)
        finally:
            clew_state.DOXYGEN_PROBE_TIMEOUT = saved
        with open(pids) as f:
            started = [int(x) for x in f.read().split()]
        deadline = time.monotonic() + 5
        while any(_alive(p) for p in started) and time.monotonic() < deadline:
            time.sleep(0.05)
        left = [p for p in started if _alive(p)]
    assert passing.ok is True and passing.exe == good and passing.code == "ok", passing
    assert by_name.ok is True and by_name.exe == good, by_name
    assert no_tag.ok is False and no_tag.code == "no_sqlite3", no_tag
    assert timed_out.ok is False and timed_out.code == "unusable", timed_out
    assert "sudo apt install doxygen" in timed_out.reason, timed_out
    assert len(started) == 2 and left == [], (started, left)


def cb_t21_classify_status_knows_an_empty_and_a_partial_index():
    """T-21 (FR-16): the eight literal statuses of the plan, (a)..(h)."""
    absent = {"exists": False, "stale": True, "build_version": None,
              "expected_build_version": 7, "source_changed_files": 0}
    cases = [
        ("a", absent, "not_built"),
        ("b", dict(HEALTHY_130, coverage={"indexed_files": "0"}), "partial"),
        ("c", dict(HEALTHY_130, coverage={"indexed_files": 0}), "partial"),
        ("d", dict(HEALTHY_130, diagnostics={"doxygen": "failed"}), "partial"),
        ("e", dict(HEALTHY_130, staleness=PARTIAL_AXIS), "partial"),
        ("f", dict(HEALTHY_130, stale=True, source_changed_files=2,
                   staleness=PARTIAL_AXIS + [{"axis": "data"}]), "partial"),
        ("g", dict(HEALTHY_130, stale=True, build_version=6, staleness=PARTIAL_AXIS),
         "schema_older"),
        ("h", HEALTHY_130, "current"),
    ]
    got = {name: clew_state.classify_status(status) for name, status, _ in cases}
    for name, _, want in cases:
        assert got[name][0] == want, (name, got[name])
    for name in ("b", "c", "d"):
        assert "empty" in got[name][1].lower(), (name, got[name])
    assert "doxygen" in got["d"][1], got["d"]
    assert "partial" in got["e"][1].lower() and "empty" not in got["e"][1].lower(), got["e"]
    # an index that does not exist is not_built, whatever else the reply carries
    assert clew_state.classify_status(
        dict(absent, coverage={"indexed_files": "0"}))[0] == "not_built"
    # the unfixable states still come first
    assert clew_state.classify_status(
        dict(HEALTHY_130, staleness=PARTIAL_AXIS + [{"axis": "code"}]))[0] == "code"
    assert clew_state.classify_status(
        dict(HEALTHY_130, build_version=8, staleness=PARTIAL_AXIS))[0] == "schema_newer"


def cb_t21b_index_health_is_the_one_rule():
    """FR-16: '' | 'partial' | 'empty', strings converted before they are compared."""
    health = clew_state._index_health
    assert health(HEALTHY_130) == ""
    assert health(STATUS_CURRENT) == ""                 # clew 1.0.39: no such blocks
    assert health(dict(HEALTHY_130, coverage={"indexed_files": "0"})) == "empty"
    assert health(dict(HEALTHY_130, coverage={"indexed_files": " 0 "})) == "empty"
    assert health(dict(HEALTHY_130, coverage={"indexed_files": 0})) == "empty"
    assert health(dict(HEALTHY_130, diagnostics={"doxygen": "failed"})) == "empty"
    assert health(dict(HEALTHY_130, staleness=PARTIAL_AXIS)) == "partial"
    assert health(dict(HEALTHY_130, staleness=[])) == ""
    assert health(dict(HEALTHY_130, staleness=[{"axis": "data"}])) == ""
    # empty wins over the axis: the spike's failed build carried all three signs
    assert health(dict(HEALTHY_130, coverage={"indexed_files": "0"},
                       diagnostics={"doxygen": "failed"}, staleness=PARTIAL_AXIS)) == "empty"


def cb_t22_a_partial_index_is_never_refreshed_and_its_note_names_the_repair():
    """T-22 (FR-16)."""
    assert "partial" in clew_state.STATES
    assert len(clew_state.STATES) == 8 and len(set(clew_state.STATES)) == 8
    assert clew_state.refresh_args("partial") is None
    with _env(IGORLM_CLEW_BUILD=None):
        note = clew_state.freshness_note("partial", "the index is EMPTY", "none")
        running = clew_state.freshness_note("partial", "the index is EMPTY", "running")
    with _env(IGORLM_CLEW_BUILD="never"):
        never = clew_state.freshness_note("partial", "the index is EMPTY", "none")
    assert note.startswith("⚠") and note.endswith(" "), note
    assert "the index is EMPTY" in note and "missing most or all" in note, note
    assert "clew_build(" in note and "force=True" in note, note
    assert running == note
    assert clew_state.repair_remedy("/r") == (
        "rebuild it with clew_build(target='/r', force=True)")
    assert "clew_build" not in never, never
    assert "index(action='refresh', force=True)" in never, never
    assert "missing most or all" in never, never


def cb_ec15_status_with_odd_shapes_counts_as_healthy():
    """EC-15: an unreadable health field must never turn a working index into a warning,
    and never raise."""
    odd = [
        dict(HEALTHY_130, coverage=["indexed_files", "0"]),
        dict(HEALTHY_130, coverage={"indexed_files": "many"}),
        dict(HEALTHY_130, coverage={"indexed_files": None}),
        dict(HEALTHY_130, coverage={"indexed_files": False}),
        dict(HEALTHY_130, coverage={"indexed_files": 0.0}),
        dict(HEALTHY_130, coverage={"indexed_files": "-0"}),
        dict(HEALTHY_130, coverage={"indexed_files": "\u00b2"}),      # isdigit, not an int
        dict(HEALTHY_130, coverage={"indexed_files": "0" * 5000}),
        dict(HEALTHY_130, coverage={}),
        dict(HEALTHY_130, coverage="0"),
        dict(HEALTHY_130, staleness=["partial", 3, None, ["axis", "partial"]]),
        dict(HEALTHY_130, staleness="partial"),
        dict(HEALTHY_130, staleness=7),
        dict(HEALTHY_130, staleness={"axis": "partial"}),
        dict(HEALTHY_130, diagnostics=None),
        dict(HEALTHY_130, diagnostics="failed"),
        dict(HEALTHY_130, diagnostics={"doxygen": ["failed"]}),
        {k: v for k, v in HEALTHY_130.items() if k != "diagnostics"},
    ]
    for status in odd:
        assert clew_state._index_health(status) == "", status
        assert clew_state.classify_status(status)[0] == "current", status
    for junk in (None, [], "status", 3):
        assert clew_state._index_health(junk) == ""
        assert clew_state.classify_status(junk)[0] == "unknown"
    # one unreadable field does not hide a readable one
    assert clew_state._index_health(
        dict(HEALTHY_130, coverage="?", diagnostics={"doxygen": "failed"})) == "empty"
    assert clew_state._index_health(
        dict(HEALTHY_130, coverage={"indexed_files": "many"},
             staleness=PARTIAL_AXIS)) == "partial"

# ---- feature_clew_index_build Phase 2: the ONE reader of a refresh reply (T-24) -------
def _reply(**kw):
    """A refresh reply in the shape clew-trace 1.3.0 really sends (plan, rerun 3):
    {ok, built, status{…}, tools, duration_ms, target, action}."""
    reply = {"ok": True, "built": True, "status": HEALTHY_130,
             "tools": ["index", "propose_declaration", "dossier", "search"],
             "duration_ms": 5512, "target": "/tmp/proj", "action": "refresh"}
    reply.update(kw)
    return json.dumps(reply)


def cb_t24_build_reply_reads_every_shape_and_never_raises():
    """T-24 (FR-12)."""
    read = clew_state.build_reply
    assert read("OK").verdict == "unreadable"
    assert read("").verdict == "unreadable"
    assert read("[1, 2]").verdict == "unreadable"
    assert read(json.dumps({"built": True, "status": HEALTHY_130})).verdict == "unreadable"
    assert read(_reply(ok="true")).verdict == "unreadable"
    for junk in (None, 7, b"{}", ["x"]):
        assert read(junk).verdict == "unreadable", junk

    long_error = "doxygen is required to build an index: " + "x" * 600
    failed = read(json.dumps({"ok": False, "error": long_error}))
    assert failed.verdict == "error" and failed.detail == long_error, failed
    bare = read(json.dumps({"ok": False}))
    assert bare.verdict == "error" and bare.detail, bare

    no_build = read(_reply(built=False))
    assert no_build.verdict == "no_build", no_build
    assert no_build.package_version == "1.3.0", no_build

    built = read(_reply())
    assert built.verdict == "built", built
    assert (built.package_version, built.files_in_scope, built.indexed_files,
            built.duration_ms) == ("1.3.0", 131, 117, 5464), built

    empty = read(_reply(status=dict(
        HEALTHY_130, coverage={"indexed_files": "0"}, diagnostics={"doxygen": "failed"},
        staleness=PARTIAL_AXIS)))
    assert empty.verdict == "empty" and empty.indexed_files == 0, empty
    assert "EMPTY" in empty.detail, empty
    partial = read(_reply(status=dict(HEALTHY_130, staleness=PARTIAL_AXIS)))
    assert partial.verdict == "partial" and partial.indexed_files == 117, partial

    assert read(json.dumps({"ok": True, "built": True})).verdict == "unreadable"
    assert read(_reply(status="fine")).verdict == "unreadable"
    assert read(_reply(built="yes")).verdict == "unreadable"
    assert set(clew_state.BUILD_VERDICTS) == {
        "unreadable", "error", "no_build", "built", "empty", "partial"}


def cb_t24b_build_reply_figures_are_converted_or_none():
    """T-24: every figure is an int converted from clew's string, or None; the duration
    falls back to the reply's own `duration_ms` when the status carries none."""
    read = clew_state.build_reply
    odd = read(_reply(status=dict(
        HEALTHY_130, scope={"files_in_scope": "lots"}, coverage={"indexed_files": 117},
        refresh={"duration_ms": None}, code={"package_version": 130})))
    assert odd.verdict == "built", odd
    assert (odd.files_in_scope, odd.indexed_files, odd.duration_ms,
            odd.package_version) == (None, 117, 5512, None), odd
    bare = read(json.dumps({"ok": True, "built": True, "status": {}}))
    assert bare.verdict == "built", bare
    assert (bare.files_in_scope, bare.indexed_files, bare.duration_ms,
            bare.package_version) == (None, None, None, None), bare


def cb_t24c_is_error_is_never_read_as_a_verdict_on_the_build():
    """FR-12: a protocol error is an unreadable reply, whatever its text says."""
    read = clew_state.build_reply
    assert read(_reply(), is_error=True).verdict == "unreadable"
    assert read("boom " * 200, is_error=True).verdict == "unreadable"
    assert len(read("boom " * 200, is_error=True).detail) <= 400
    assert read("[" * 200000).verdict == "unreadable"       # too deep to parse: no raise


# ---- feature_clew_index_build Phase 3: the texts and the size rule the tool reads ------
def cb_p3a_size_refusal_is_the_one_size_rule():
    """FR-4: the size question on its own, for a root `build_eligible` does not count (an
    indexed one, before a repair). The same sentence `build_eligible` gives."""
    with _sandbox() as (d, _):
        repo = _git_repo(d, "proj", files=("a.py", "b.py", "c.py"))
        over = clew_state.size_refusal(repo, 2)
        at = clew_state.size_refusal(repo, 3)
        blind = clew_state.size_refusal(repo, 5000, git="no-such-git-executable-zzqq")
        eligible = clew_state.build_eligible(repo, max_files=2)
        odd = clew_state.size_refusal(None, 2)
    assert over[0] == 3 and "3 files (tracked, plus untracked" in over[1], over
    assert "allow_large=True" in over[1] and "limit of 2" in over[1], over
    assert at == (3, ""), at
    assert blind[0] is None and "cannot be counted" in blind[1], blind
    assert eligible.reason == over[1], (eligible.reason, over[1])
    assert odd[0] is None and odd[1], odd                        # never raises


def cb_p3b_a_question_is_told_how_to_build_or_why_not():
    """FR-9, FR-15: the ONE text a question gets for an unindexed root. An eligible root
    names clew_build; an ineligible one gives the eligibility reason and no call that
    would refuse; a doxygen that does not resolve adds the instruction (PATH lookup only:
    the program named here resolves on every system, and is never run; it was /bin/false
    while IgorLM was Linux-only)."""
    with _sandbox() as (d, reg):
        repo = _git_repo(d, "proj")
        plain = _repo(d, "plain")
        empty_path = _repo(d, "nothing-here")
        ok = clew_state.query_refusal(repo, doxygen=sys.executable)
        bad = clew_state.query_refusal(plain, doxygen=sys.executable)
        no_dox = clew_state.query_refusal(repo, path=empty_path)
        with _env(IGORLM_CLEW_BUILD="never"):
            never = clew_state.query_refusal(repo, path=empty_path)
        _register(reg, "proj-abc123", repo, built=True)
        indexed = clew_state.query_refusal(repo)
        odd = clew_state.query_refusal(None)
    assert "not indexed" in ok and f"clew_build(target={repo!r})" in ok, ok
    assert "doxygen" not in ok, ok
    assert "not indexed" in bad and "not a repository root" in bad, bad
    assert "clew_build(target=" not in bad, bad
    assert f"clew_build(target={repo!r})" in no_dox, no_dox
    assert "sudo apt install doxygen" in no_dox and "GENERATE_SQLITE3" in no_dox, no_dox
    assert "clew_build" not in never and "never builds an index" in never, never
    assert "doxygen" not in never, never
    assert indexed == "", indexed
    assert isinstance(odd, str) and odd, odd


def _touch_bytes(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def cb_db13_the_doxygen_database_is_found_by_clews_own_slug_rule():
    """D-B13, live-run follow-up 3: a stopped build's doxygen sqlite sits at
    <state home>/targets/<basename>-<sha1(real root)[:6]>/clew.doxygen/sqlite3/
    doxygen_sqlite3.db, the directory clew-trace 1.3.0 derives itself (mcp_server/state.py
    target_for), and under `<slug>.<name>` for a sub-index. A killed build leaves no
    registry entry, so the path comes from the rule, not from targets.json. Real files in
    a temp state home; nothing is built and clew is never started."""
    import hashlib
    with _Registry() as reg, tempfile.TemporaryDirectory() as tmp:
        d = os.path.realpath(tmp)
        root = os.path.join(d, "proj")
        os.makedirs(root)
        link = os.path.join(d, "link")
        os.symlink(root, link)
        digest = hashlib.sha1(root.encode("utf-8")).hexdigest()[:6]
        tail = ("clew.doxygen", "sqlite3", "doxygen_sqlite3.db")
        targets = os.path.join(reg.home, "targets")
        want = os.path.join(targets, f"proj-{digest}", *tail)
        sub = os.path.join(targets, f"proj-{digest}.first-party", *tail)
        other = os.path.join(targets, "proj-" + ("000000" if digest != "000000" else "111111"),
                             *tail)                       # another checkout named proj
        lookalike = os.path.join(targets, f"proj-{digest}0", *tail)
        path, path_via_link = clew_state.doxygen_db_path(root), clew_state.doxygen_db_path(link)
        none_yet = clew_state.doxygen_db_paths(root)
        for p in (want, sub, other, lookalike):
            _touch_bytes(p)
        found = clew_state.doxygen_db_paths(root)
        found_via_link = clew_state.doxygen_db_paths(link)
        bad = ("relative/dir", "", None, 7, "/a\0b")           # never raises (gate L1)
        odd = [clew_state.doxygen_db_path(x) for x in bad]
        odd_found = [clew_state.doxygen_db_paths(x) for x in bad]
    assert path == want and path_via_link == want, (path, path_via_link, want)
    assert none_yet == [], none_yet
    assert found == [want, sub] and found_via_link == found, found
    assert odd == [""] * len(bad) and odd_found == [[]] * len(bad), (odd, odd_found)


# ---- bug_bench_unverified_citations: Defect B's clamp, the clew versions, D5 -------------
# RT-06's input is test data, not a mock (the user's decision D4): replies captured from
# clew-trace 2.1.0 on a temporary git-init copy of the bench corpus's relay repo, with the
# copy's absolute path scrubbed to {repo}. The files they name are the corpus's own.
_HERE = os.path.dirname(os.path.abspath(__file__))
RELAY = os.path.join(os.path.dirname(_HERE), "igorlm", "bench_corpus", "0.1", "repos", "relay")


def _captured(tool, subject):
    """The captured reply text of `tool` for `subject` (a dossier subject, a search text),
    read when a test asks, so a missing fixture fails those tests and not the suite."""
    with open(os.path.join(_HERE, "fixtures", "clew_2_1_0_relay.json"), encoding="utf-8") as f:
        replies = json.load(f)["replies"]
    key = "subject" if tool == "dossier" else "text"
    return next(r["text"] for r in replies if r["tool"] == tool and r["args"][key] == subject)


def _clew_text(obj):
    """JSON as clew writes it (indent 2, non-ASCII kept), so a re-serialised reply can be
    compared byte for byte."""
    return json.dumps(obj, indent=2, ensure_ascii=False)


def buc_rt06_a_past_eof_line_end_is_clamped_to_the_file():
    """RT-06 (Defect B): clew 2.1.0 gives checksum `line_end: 32` in the 31-line
    relay/store.py, and unpack_body 12 in the 11-line relay/codec.py. The normaliser clamps
    line_end to the file's line count, recomputes body.total_lines from the clamped end, and
    never touches line_start (2.1.0 sets it to the declaration line). Nothing else moves."""
    for subject, n, start in (("checksum", 31, 29), ("unpack_body", 11, 9)):
        raw = _captured("dossier", subject)
        before = json.loads(raw)
        assert before["line_end"] == n + 1, "the captured defect"
        out = clew_state.clamp_extents(raw, RELAY)
        after = json.loads(out)
        assert (after["line_start"], after["line_end"]) == (start, n), (subject, after)
        assert after["body"]["start_line"] == start and after["body"]["end_line"] == n
        assert after["body"]["total_lines"] == n - start + 1, after["body"]
        before["line_end"], before["body"]["total_lines"] = n, n - start + 1
        assert out == _clew_text(before), "only the extents changed, in clew's own layout"


def buc_rt06b_an_in_range_reply_comes_back_byte_identical():
    """RT-06 (Defect B): serve's dossier (5-12 of a 20-line file) and a search reply hold no
    extent past the end, so the very same text comes back."""
    for tool, subject in (("dossier", "serve"), ("search", "checksum")):
        raw = _captured(tool, subject)
        assert clew_state.clamp_extents(raw, RELAY) == raw, (tool, subject)


def buc_rt06c_nested_and_list_replies_are_clamped_too():
    """RT-06: every object with a string `file` is judged, at any depth, as a list dossier
    nests its results; a span that starts past the end is a stale index, not the off-by-one,
    and is left for the verifier to refuse."""
    doc = {"kind": "dossiers", "results": [
        {"file": "relay/store.py", "line_start": 29, "line_end": 32},
        {"file": "relay/codec.py", "line_start": 9, "line_end": 11},
        {"file": "relay/cli.py", "line_start": 40, "line_end": 45}]}
    out = json.loads(clew_state.clamp_extents(_clew_text(doc), RELAY))
    assert [r["line_end"] for r in out["results"]] == [31, 11, 45], out
    assert [r["line_start"] for r in out["results"]] == [29, 9, 40], out


def buc_rt06d_an_in_range_extent_never_reads_the_file_to_its_end():
    """Quality gate M2: an extent inside a long file is settled once its end line is seen,
    so a reply naming a large file is not read to EOF; the reply comes back unchanged."""
    with tempfile.TemporaryDirectory() as root:
        with open(os.path.join(root, "big.c"), "w") as f:
            f.write("x\n" * 2_000_000)                 # 4 MB, four read chunks
        count, exact = clew_state._count_lines(os.path.join(root, "big.c"), 12)
        assert 12 <= count < 2_000_000 and not exact, (count, exact)
        assert clew_state._count_lines(os.path.join(root, "big.c"), 10**9) == (2_000_000, True)
        text = _clew_text({"file": "big.c", "line_start": 5, "line_end": 12,
                           "body": {"file": "big.c", "start_line": 5, "end_line": 12,
                                    "total_lines": 8}})
        assert clew_state.clamp_extents(text, root) is text
        past = _clew_text({"file": "big.c", "line_start": 1_999_990, "line_end": 2_000_001})
        assert json.loads(clew_state.clamp_extents(past, root))["line_end"] == 2_000_000


def buc_rt08_anything_unexpected_is_left_untouched():
    """RT-08 (Defect B, fail soft): non-JSON text, an error text, an object without `file`,
    a path escaping the root (relative, absolute or through a symlink), a missing file, an
    odd value or root: the reply comes back unchanged, and nothing raises."""
    escaping = {"file": "../relay/store.py", "line_start": 1, "line_end": 999}
    absolute = {"file": "/etc/hostname", "line_start": 1, "line_end": 999}
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "root")
        os.makedirs(root)
        with open(os.path.join(d, "outside.py"), "w") as f:
            f.write("one\n")
        os.symlink(os.path.join(d, "outside.py"), os.path.join(root, "link.py"))
        linked = {"file": "link.py", "line_start": 1, "line_end": 9}
        texts = ["not json at all", "Error: no index for this repository", "",
                 _clew_text({"subject": "x", "line_start": 1, "line_end": 999}),
                 _clew_text(escaping), _clew_text(absolute), _clew_text(linked),
                 _clew_text({"file": "relay/gone.py", "line_start": 1, "line_end": 999}),
                 _clew_text({"file": "relay/store.py", "line_end": "32"}),
                 _clew_text({"file": "relay/store.py", "line_end": True}),
                 _clew_text({"file": 7, "line_end": 999}), "[1, 2, 3]", "null"]
        for text in texts:
            assert clew_state.clamp_extents(text, RELAY) == text, text[:80]
            assert clew_state.clamp_extents(text, root) == text, text[:80]
    for root in ("", None, "/nonexistent/root", 7):
        raw = _captured("dossier", "checksum")
        assert clew_state.clamp_extents(raw, root) == raw, root
    assert clew_state.clamp_extents(None, RELAY) is None


def buc_rt08b_the_clamp_runs_with_no_clew_anywhere():
    """RT-08 (clew stays optional): a fresh interpreter with an empty PATH and HOME imports
    clew_state and clamps the captured reply: the normaliser starts no process and needs no
    clew."""
    with tempfile.TemporaryDirectory() as d:
        code = ("import sys, json, shutil; sys.path.insert(0, sys.argv[1]); "
                "from igorlm import clew_state as c; "
                "assert shutil.which('clew-mcp') is None and shutil.which('clew') is None; "
                "print(json.loads(c.clamp_extents(sys.argv[2], sys.argv[3]))['line_end'])")
        r = subprocess.run([sys.executable, "-I", "-c", code, os.path.dirname(_HERE),
                            _captured("dossier", "checksum"), RELAY],
                           env={"PATH": d, "HOME": d}, capture_output=True, text=True,
                           timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "31", (r.stdout, r.stderr[-500:])


def buc_d2a_the_clew_version_is_read_beside_its_venv():
    """D2 (version reader): the dist-info next to clew-mcp's venv, found through the
    script's shebang, also through a pipx-style symlink in another bin directory; no
    process is started for it."""
    with tempfile.TemporaryDirectory() as d:
        exe = installed_clew(d, "1.3.0")
        assert clew_state.clew_version(exe) == "1.3.0"
        link_dir = os.path.join(d, "home", ".local", "bin")
        os.makedirs(link_dir)
        os.symlink(exe, os.path.join(link_dir, "clew-mcp"))
        assert clew_state.clew_version(os.path.join(link_dir, "clew-mcp")) == "1.3.0"
    with tempfile.TemporaryDirectory() as d:
        exe = installed_clew(d, "2.1.0", layout="Lib/site-packages")
        assert clew_state.clew_version(exe) == "2.1.0", "the Windows venv layout"


def buc_d2e_a_windows_launcher_names_its_python():
    """The version reader on a Windows install, as files (read the same on both systems): a
    console-script launcher `clew-mcp.exe` has no `#!` first line; pip appends the line
    `#!<the venv's python>` and a zip archive to the launcher, and the venv keeps its
    dist-info under Lib\\site-packages. pipx puts a COPY of the launcher in ~/.local/bin
    (no link on Windows), so only that line leads back to the venv. A path with a space is
    quoted on it. A program with no such line, or no archive, reads as no version."""
    with tempfile.TemporaryDirectory() as d:
        exe = installed_clew_launcher(os.path.join(d, "pipx venvs"), "2.1.0")
        assert clew_state.clew_version(exe) == "2.1.0", "found beside the launcher's venv"
        copy = os.path.join(d, "home", ".local", "bin", "clew-mcp.exe")
        os.makedirs(os.path.dirname(copy))
        shutil.copy2(exe, copy)
        assert clew_state.clew_version(copy) == "2.1.0", "found through the launcher's line"
        python = clew_state._shebang_python(copy)
        assert os.path.dirname(os.path.dirname(python)) == os.path.dirname(
            os.path.dirname(exe)), python
        plain = installed_clew_launcher(os.path.join(d, "plain"), "1.3.0")
        assert clew_state.clew_version(plain) == "1.3.0", "an unquoted line"
        for name, data in (("no-archive.exe", b"MZ" + b"\0" * 64 + b"#!C:\\x\\python.exe\n"),
                           ("empty.exe", b"")):
            odd = os.path.join(d, name)
            with open(odd, "wb") as f:
                f.write(data)
            assert clew_state._shebang_python(odd) == "", name
            assert clew_state.clew_version(odd) is None, name


def buc_d2f_a_real_console_script_launcher_names_its_python():
    """The same reader on a launcher pip really wrote, where this interpreter has one (a
    Windows install's Scripts folder): the line names a python by its full path."""
    import glob
    import sysconfig
    launchers = sorted(glob.glob(os.path.join(sysconfig.get_path("scripts"), "pip*.exe")))
    if not launchers:
        print("SKIP buc_d2f: this interpreter has no pip*.exe console-script launcher")
        return
    python = clew_state._shebang_python(launchers[0])
    assert os.path.isfile(python), (launchers[0], python)
    assert clew_state._PYTHON_NAME.fullmatch(os.path.basename(python)), python


def buc_d2a2_a_reinstall_is_read_again():
    """Quality gate L-d: the version is remembered per script, and a reinstall (the script
    rewritten, its stat changed) is read again."""
    with tempfile.TemporaryDirectory() as d:
        exe = installed_clew(d, "1.3.0")
        assert clew_state.clew_version(exe) == "1.3.0"
        venv = os.path.dirname(os.path.dirname(exe))
        site = os.path.join(venv, "lib", "python3.12", "site-packages")
        os.rename(os.path.join(site, "clew_trace-1.3.0.dist-info"),
                  os.path.join(site, "clew_trace-2.1.0.dist-info"))
        with open(os.path.join(site, "clew_trace-2.1.0.dist-info", "METADATA"), "w") as f:
            f.write("Name: clew-trace\nVersion: 2.1.0\n")
        with open(exe, "a") as f:
            f.write("# reinstalled\n")
        assert clew_state.clew_version(exe) == "2.1.0"


def buc_rt08c_a_failure_inside_the_clamp_says_one_line_and_never_raises():
    """Quality gate L-d: an error inside the normaliser leaves the reply untouched and
    names itself in one stderr line, even when stderr itself is closed."""
    import io
    text = _captured("dossier", "checksum")
    deep = "[" * 100_000 + '"line_end"' + "]" * 100_000       # json recursion error
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert clew_state.clamp_extents(deep, RELAY) == deep
    assert err.getvalue().count("\n") == 1 and "RecursionError" in err.getvalue(), err.getvalue()
    closed = io.StringIO()
    closed.close()
    with contextlib.redirect_stderr(closed):
        assert clew_state.clamp_extents(deep, RELAY) == deep
    assert clew_state.clamp_extents(text, RELAY) != text


def buc_d2b_an_unreadable_clew_version_is_none_never_an_error():
    """D2: no dist-info and an interpreter that is not there, a binary with no shebang, a
    missing path, odd arguments: None, and nothing raises. The fallback never runs an
    interpreter that is not a python (here /bin/sh)."""
    with tempfile.TemporaryDirectory() as d:
        assert clew_state.clew_version(installed_clew(d, None)) is None
        sh = os.path.join(d, "sh-clew")
        with open(sh, "w") as f:
            f.write("#!/bin/sh\nexit 0\n")
        assert clew_state.clew_version(sh) is None
    for odd in ("/bin/sh", "/nonexistent/clew-mcp", "", None, 7, "/"):
        assert clew_state.clew_version(odd) is None, odd


def buc_d2c_the_fallback_asks_the_venv_python():
    """D2 fallback: with no dist-info beside it, the shebang's python is asked with -I
    (importlib.metadata); this interpreter has no clew-trace, so the answer is None."""
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "clew-mcp")
        with open(exe, "w") as f:
            f.write(f"#!{sys.executable}\n")
        assert clew_state.clew_version(exe) is None


def buc_d2d_the_doxygen_version_or_none():
    """D2: `doxygen --version` of the machine's real doxygen (when it has one), None for a
    missing or failing doxygen, never an error."""
    with tempfile.TemporaryDirectory() as d:
        assert clew_state.doxygen_version("doxygen", path=d) is None
        assert clew_state.doxygen_version("/bin/false") is None
        assert clew_state.doxygen_version(None) is None
    real = clew_state.doxygen_ready("doxygen", probe=False)
    if real.ok:
        got = clew_state.doxygen_version("doxygen")
        assert got and got[0].isdigit() and "." in got and " " not in got, got


def buc_t_tested_an_older_clew_warns_and_is_never_refused():
    """CLEW_TESTED = 2.1.0 (the user's update of 2026-11-25): an older clew gets one warning
    naming the upgrade command; the tested one, a newer one, an unknown version and no clew
    get none. Nothing here refuses."""
    assert clew_state.CLEW_TESTED == "2.1.0"
    assert clew_state.CLEW_UPGRADE == "pipx install --force 'clew-trace==2.1.0'"
    for old in ("1.3.0", "1.0.39", "2.0.1", "0.9"):
        assert clew_state.clew_older(old), old
        warning = clew_state.version_warning(old)
        assert old in warning and clew_state.CLEW_UPGRADE in warning, warning
        assert "IGORLM ERROR" not in warning, warning
    for fine in ("2.1.0", "2.1.1", "2.10.0", "3.0", None, "", "garbage", 7):
        assert not clew_state.clew_older(fine), fine
        assert clew_state.version_warning(fine) == "", fine


def buc_t_upgrade_note_reads_the_installed_clew():
    """The one note doctor, the setup checklist and clew_build append: the warning for the
    clew at `clew_mcp`, '' for a tested clew and for no clew at all (behaves as today)."""
    with tempfile.TemporaryDirectory() as d:
        old = installed_clew(os.path.join(d, "old"), "1.3.0")
        new = installed_clew(os.path.join(d, "new"), "2.1.0")
        assert "1.3.0" in clew_state.upgrade_note(old)
        assert clew_state.upgrade_note(new) == ""
        assert clew_state.upgrade_note(os.path.join(d, "missing", "clew-mcp")) == ""
        assert clew_state.upgrade_note("") == "" and clew_state.upgrade_note(None) == ""


def buc_t_find_clew_mcp_is_the_one_detection_order():
    """The detection order moved here from server.py, unchanged: $IGORLM_CLEW_MCP as given,
    then ~/.local/bin/clew-mcp when executable, then PATH, else the default path. The
    program carries the name this system starts it by (`clew-mcp.exe` on Windows)."""
    name = hosttools.exe_name("clew-mcp")
    with tempfile.TemporaryDirectory() as d:
        home, bindir = os.path.join(d, "home"), os.path.join(d, "bin")
        default = os.path.join(home, ".local", "bin", name)
        assert clew_state.find_clew_mcp({"HOME": home, "PATH": bindir}) == default
        on_path = os.path.join(os.path.dirname(installed_clew(os.path.join(d, "p"), None)),
                               name)
        if not os.path.exists(on_path):
            shutil.copy2(os.path.join(os.path.dirname(on_path), "clew-mcp"), on_path)
        env = {"HOME": home, "PATH": os.path.dirname(on_path)}
        assert clew_state.find_clew_mcp(env) == on_path
        os.makedirs(os.path.dirname(default))
        os.symlink(on_path, default)
        assert clew_state.find_clew_mcp(env) == default
        env["IGORLM_CLEW_MCP"] = "/given/as/is"
        assert clew_state.find_clew_mcp(env) == "/given/as/is"


def buc_d5_which_functions_call_x_is_a_callers_question():
    """D5: "Which functions call checksum?" and its kin ask for callers only, so no callee
    co-dossiers are fetched; a question about what X calls or does still wants them."""
    w = clew_state.wants_callees
    for q in ("Which functions call checksum?", "What calls unpack_body?",
              "which function calls read_record", "What functions invoke store_record?",
              "Which methods call into the store?"):
        assert w(q) is False, q
    for q in ("What does serve call?", "Which functions does main call?",
              "What does checksum do?", "which callees does route_request have?",
              "which main calls report_data?"):
        assert w(q) is True, q


TESTS = [buc_rt06_a_past_eof_line_end_is_clamped_to_the_file,
         buc_rt06b_an_in_range_reply_comes_back_byte_identical,
         buc_rt06c_nested_and_list_replies_are_clamped_too,
         buc_rt06d_an_in_range_extent_never_reads_the_file_to_its_end,
         buc_rt08_anything_unexpected_is_left_untouched,
         buc_rt08b_the_clamp_runs_with_no_clew_anywhere,
         buc_d2a_the_clew_version_is_read_beside_its_venv,
         buc_d2e_a_windows_launcher_names_its_python,
         buc_d2f_a_real_console_script_launcher_names_its_python,
         buc_d2a2_a_reinstall_is_read_again,
         buc_rt08c_a_failure_inside_the_clamp_says_one_line_and_never_raises,
         buc_d2b_an_unreadable_clew_version_is_none_never_an_error,
         buc_d2c_the_fallback_asks_the_venv_python,
         buc_d2d_the_doxygen_version_or_none,
         buc_t_tested_an_older_clew_warns_and_is_never_refused,
         buc_t_upgrade_note_reads_the_installed_clew,
         buc_t_find_clew_mcp_is_the_one_detection_order,
         buc_d5_which_functions_call_x_is_a_callers_question,
         t01_registered_and_built_is_indexed,
         t02_unregistered_root_is_not_indexed_and_says_how_to_build,
         t03_split_first_party_without_db_is_not_indexed,
         t04_basename_collision_across_checkouts_is_not_indexed,
         t05_split_first_party_with_db_is_indexed_with_its_sub_index,
         t06_bad_registry_fails_closed,
         t07_root_spellings_resolve_to_the_same_verdict,
         t08_state_home_resolution_order,
         t22_built_count_counts_only_entries_with_a_db,
         t09_captured_current_status_is_current,
         t10_not_built_is_its_own_state,
         t11_data_axis,
         t12_index_older_than_server,
         t13_unfixable_states,
         t14_unknown_when_stale_names_no_cause_or_reply_is_unreadable,
         t15_precedence,
         t16_freshness_notes_are_accurate_per_state,
         t17_found_on_captured_shapes,
         tb1_normalize_subject_tries,
         tb2_rank_order_exact_case_suffix_contains_close,
         tb3_only_followable_kinds_count,
         tb4_more_than_three_tied_is_a_tie,
         tb5_no_candidate,
         tb6_ambiguous_signatures_on_recorded_replies,
         tb6b_narrow_by_question_uses_distinguishing_qualifiers,
         tb7_distinct_words,
         tb8_missing_subjects_of_a_list_dossier,
         tb9_spelling_query,
         td1_question_symbols,
         td1b_file_names_and_paths_are_never_question_symbols,
         td2_wants_callees,
         td3_callee_names,
         t33_narrow_identities_by_file_name_and_directory,
         rt33_a_longer_path_in_the_question_still_names_the_file,
         t33b_a_file_every_identity_shares_falls_through_to_words,
         t33c_tie_candidates_narrow_the_same_way,
         t33d_neighbour_names,
         t36_repo_root_is_the_one_rule,
         cb_t02_relative_or_missing_target_is_not_eligible,
         cb_t03_a_directory_without_a_marker_is_not_a_repository_root,
         cb_t04_a_git_work_tree_and_a_clew_yaml_directory_are_eligible,
         cb_t05_the_home_directory_is_never_eligible,
         cb_t06_an_ancestor_of_home_and_the_filesystem_root_are_never_eligible,
         cb_t07_an_indexed_root_is_not_eligible_and_is_not_an_error,
         cb_t08_files_counts_tracked_and_untracked_files_outside_dot_directories,
         cb_t09_an_unrunnable_git_means_uncountable_not_an_exception,
         cb_t09b_the_size_limit_applies_only_when_a_limit_is_passed,
         cb_t14_reason_texts_name_clew_build,
         cb_t23_build_args_is_the_refresh_call_forced_for_a_repair,
         cb_ec01_symlinked_targets_are_judged_by_where_they_point,
         cb_ec02_a_git_worktree_is_a_repository_root,
         cb_ec03_registered_but_never_built_is_eligible_and_says_so,
         cb_ec04_a_corrupt_registry_still_decides,
         cb_t18_a_missing_doxygen_is_refused_with_the_whole_instruction,
         cb_t19_a_doxygen_without_the_sqlite3_tag_is_not_ready,
         cb_t20_the_machines_real_doxygen_is_ready,
         cb_ec16_a_directory_or_a_non_executable_file_is_missing,
         cb_ec17_empty_path_entries_never_mean_the_current_directory,
         cb_ec17c_a_doxygen_in_the_current_directory_is_never_found_by_name,
         cb_ec17b_doxygen_ready_never_raises_on_odd_arguments,
         cb_tmd1_the_preflight_on_a_stand_in_doxygen,
         cb_t21_classify_status_knows_an_empty_and_a_partial_index,
         cb_t21b_index_health_is_the_one_rule,
         cb_t22_a_partial_index_is_never_refreshed_and_its_note_names_the_repair,
         cb_ec15_status_with_odd_shapes_counts_as_healthy,
         cb_t24_build_reply_reads_every_shape_and_never_raises,
         cb_t24b_build_reply_figures_are_converted_or_none,
         cb_t24c_is_error_is_never_read_as_a_verdict_on_the_build,
         cb_p3a_size_refusal_is_the_one_size_rule,
         cb_p3b_a_question_is_told_how_to_build_or_why_not,
         cb_db13_the_doxygen_database_is_found_by_clews_own_slug_rule]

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
