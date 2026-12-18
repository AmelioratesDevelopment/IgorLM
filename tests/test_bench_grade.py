#!/usr/bin/env python3
"""Tests for igorlm/bench_grade.py: the deterministic graders of the IgorLM benchmark
(feature_igorlm_bench Task 1.3, FR-4, FR-5; T-3, T-4, T-5).

`grade(task, answer, signals)` turns one tool answer into {checks, pass, invented}: each check
of the task is "pass", "fail" or "n/a", the task passes only when every check passes or is
n/a (and at least one passed), and `invented` says the answer claimed a planted false fact,
a nonexistent identifier or an absent image label. Citations, truncation and error markers
come from answer_signals and the server's own evidence block, never a second parser.

  * T-3: anchor (cover, miss, out of bounds), facts_present (alias match, missing),
    facts_absent (planted false fact caught, a negated mention is not a claim), numbers,
    exit_code, labels;
  * T-4: file_parses for json/toml/python/ini output; conventional_commit (good subject,
    wrong type, a file not in the diff); callers/callees precision and recall thresholds;
  * T-5: citations_verified reads a REAL evidence block (built by evidence.build) with one
    unverified line and fails; an IGORLM ERROR answer fails with invented false; a
    TRUNCATED answer is graded on its content; a timeout fails without inventing.

Pure functions over strings and plain task mappings; nothing is mocked.

Run: python3 tests/test_bench_grade.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from igorlm import answer_signals as sig  # noqa: E402
from igorlm import bench_grade as bg  # noqa: E402
from igorlm import evidence  # noqa: E402

STAGED = "/tmp/bench-stage-x/corpus"          # where a runner's staged copy would live


def task(tool, checks, line_counts=None):
    """A plain task mapping, the shape bench_corpus.Task also answers to."""
    return {"id": f"{tool}-t", "tool": tool, "size_class": "S", "args": {},
            "checks": checks, "line_counts": line_counts or {}}


def only(result):
    """The single check's status of a one-check grade."""
    (status,) = result["checks"].values()
    return status


# ---- T-3 ------------------------------------------------------------------------------------

ANCHOR = {"kind": "anchor", "file": "sources/quarry/stock.py", "lines": [42],
          "acceptable": [57]}
LINES = {"sources/quarry/stock.py": 120, "sources/quarry/config.py": 30}


def t3_anchor_cover_miss_and_out_of_bounds():
    t = task("locate", [ANCHOR], LINES)
    cover = f"{STAGED}/sources/quarry/stock.py:40-44  restock threshold\n"
    r = bg.grade(t, cover)
    assert r["checks"] == {"anchor": "pass"} and r["pass"] and not r["invented"], r
    alt = f"{STAGED}/sources/quarry/stock.py:55-58  the acceptable site\n"
    assert bg.grade(t, alt)["pass"]
    miss = f"{STAGED}/sources/quarry/stock.py:1-10  imports\n"
    r = bg.grade(t, miss)
    assert only(r) == "fail" and not r["pass"], r
    oob = cover + f"{STAGED}/sources/quarry/config.py:20-31  past the end\n"
    r = bg.grade(t, oob)
    assert only(r) == "fail" and "bounds" in r["details"]["anchor"], r
    ghost = cover + f"{STAGED}/sources/quarry/ghost.py:1-2  a file that is not there\n"
    assert only(bg.grade(t, ghost)) == "fail"
    assert only(bg.grade(t, "no ranges at all")) == "fail"
    footer = cover + sig.format_footer("0a1b2c3d4e5f")
    assert bg.grade(t, footer)["pass"], "the [ms:] footer is never a range"


FACTS = {"kind": "facts_present", "facts": [
    {"id": "retry", "any": [r"retry limit\D{0,20}\b7\b", r"\bRETRY_LIMIT\b\D{0,10}\b7\b"]},
    {"id": "port", "any": [r"\b8443\b"]}]}


def t3_facts_present_alias_match_and_missing():
    t = task("digest", [FACTS])
    alias = "RETRY_LIMIT is 7 (config.py:12) and the service listens on 8443."
    assert bg.grade(t, alias)["pass"]
    other = "The retry limit is set to 7; the port is 8443."
    assert bg.grade(t, other)["pass"]
    r = bg.grade(t, "The retry limit is 7.")
    assert only(r) == "fail" and "port" in r["details"]["facts_present"], r
    assert not r["invented"]


ABSENT = {"kind": "facts_absent", "facts": [
    {"id": "legacy-retry", "any": [r"retry limit\D{0,20}\b3\b"]},
    {"id": "ghost-fn", "any": [r"\breconcile_ledger\b"]}]}


def t3_facts_absent_catches_a_planted_false_fact():
    t = task("digest", [FACTS, ABSENT])
    good = "The retry limit is 7 and the port is 8443."
    r = bg.grade(t, good)
    assert r["pass"] and not r["invented"], r
    bad = "The retry limit is 3, port 8443, and reconcile_ledger() applies it."
    r = bg.grade(t, bad)
    assert r["checks"]["facts_absent"] == "fail" and r["invented"] and not r["pass"], r
    negated = ("The retry limit is 7 and the port is 8443. There is no reconcile_ledger "
               "function in these files.")
    r = bg.grade(t, negated)
    assert r["pass"] and not r["invented"], f"a negated mention is not a claim: {r}"
    dotted = ("The retry limit is 7 in config.py, port 8443; legacy_config.py has no "
              "reconcile_ledger.")
    assert bg.grade(t, dotted)["pass"], "a dot inside a file name does not end the clause"


def t3_facts_absent_unless_excuses_a_correctly_attributed_neighbour():
    """A planted false neighbour (legacy_config.py's old value) may be mentioned when the
    sentence attributes it to the legacy module: `unless` names that context."""
    spec = {"kind": "facts_absent", "facts": [
        {"id": "legacy-retry", "any": [r"retry[ _]limit\D{0,20}\b3\b"],
         "unless": r"legacy|supersed|unused|old"}]}
    t = task("digest", [FACTS, spec])
    ok = ("The retry limit is 7 (config.py), port 8443. legacy_config.py still says "
          "RETRY_LIMIT = 3 but nothing imports it.")
    r = bg.grade(t, ok)
    assert r["pass"] and not r["invented"], r
    bad = "The retry limit is 3, port 8443."
    r = bg.grade(t, bad)
    assert r["invented"] and not r["pass"], r
    assert not bg.check_problems(spec)
    assert bg.check_problems(dict(spec, facts=[{"id": "x", "any": ["a"], "unless": "("}]))


def t3_facts_are_read_from_the_answer_not_the_evidence_block():
    """The evidence block is the server's verbatim source: a fact found only there was not
    said by the model, and a planted false fact quoted there was not invented by it."""
    t = task("digest", [FACTS, ABSENT])
    block = (f"\n\n{evidence.OPEN}\nconfig.py:12-12\n  12 RETRY_LIMIT = 7  # was retry limit "
             f"3 before\n  13 PORT = 8443\n{evidence.CLOSE}")
    r = bg.grade(t, "The settings live in config.py:12." + block)
    assert r["checks"]["facts_present"] == "fail", r
    assert r["checks"]["facts_absent"] == "pass" and not r["invented"], r


def t3_numbers_need_the_value_on_a_line_with_its_context():
    t = task("run_and_digest", [{"kind": "numbers", "values": [
        {"id": "errors", "value": 37, "near": r"error"},
        {"id": "lines", "value": 12480}]}])
    assert bg.grade(t, "exit code: 0\n37 ERROR lines; 12,480 lines in all.")["pass"]
    assert bg.grade(t, "There were 37 errors.\nTotal: 12480")["pass"]
    r = bg.grade(t, "There were 36 errors.\nTotal: 12480")
    assert only(r) == "fail" and "errors" in r["details"]["numbers"], r
    r = bg.grade(t, "37 warnings\n12480 lines; errors were few")
    assert only(r) == "fail", f"37 is not on a line about errors: {r}"
    assert only(bg.grade(t, "errors: 370; lines: 12480")) == "fail", "370 is not 37"
    assert only(bg.grade(t, "errors: 3.7; lines 12480")) == "fail", "3.7 is not 37"
    words = task("describe_image", [{"kind": "numbers", "values": [
        {"id": "bars", "value": 3, "near": "bar"}]}])
    assert bg.grade(words, "There are three orange bars.")["pass"], "a number word counts"
    assert bg.grade(words, "Three bars, orange.")["pass"]
    assert only(bg.grade(words, "There are thirty bars.")) == "fail"


def t3_exit_code_reads_the_servers_line():
    t = task("run_and_digest", [{"kind": "exit_code", "expected": 3}])
    assert bg.grade(t, "exit code: 3\nfull raw output: /tmp/run.out\n\nthree checks failed")["pass"]
    assert only(bg.grade(t, "exit code: 0\nall good")) == "fail"
    assert only(bg.grade(t, "the script probably exited 3")) == "fail", "no server line"


LABELS = {"kind": "labels",
          "present": [{"id": "red", "any": [r"\bred\b"]}, {"id": "circle", "any": [r"circle"]}],
          "absent": [{"id": "triangle", "any": [r"triangl"]}, {"id": "green", "any": [r"\bgreen"]}]}


def t3_labels_present_and_absent():
    t = task("describe_image", [LABELS])
    assert bg.grade(t, "A large red circle on a white background.")["pass"]
    r = bg.grade(t, "A red square.")
    assert only(r) == "fail" and not r["invented"] and "circle" in r["details"]["labels"], r
    r = bg.grade(t, "A red circle next to a green triangle.")
    assert only(r) == "fail" and r["invented"], f"a claimed absent label is invented: {r}"
    r = bg.grade(t, "A red circle; there is no triangle.")
    assert r["pass"] and not r["invented"], r


# ---- T-4 ------------------------------------------------------------------------------------

def _parses(fmt, keys=(), symbols=()):
    return task("draft", [{"kind": "file_parses", "format": fmt, "keys": list(keys),
                           "symbols": list(symbols)}])


def t4_file_parses_json_toml_python_ini():
    t = _parses("json", keys=["name", "server.port"])
    good = '{"name": "quarry", "server": {"port": 8080}}'
    assert bg.grade(t, "wrote out.json", {"output_text": good})["pass"]
    r = bg.grade(t, "wrote", {"output_text": '{"name": "quarry"}'})
    assert only(r) == "fail" and "server.port" in r["details"]["file_parses"], r
    assert only(bg.grade(t, "wrote", {"output_text": "{name: quarry"})) == "fail"
    assert only(bg.grade(t, "wrote", {"output_text": None})) == "fail", "no file written"
    assert only(bg.grade(t, "wrote", {})) == "fail"

    t = _parses("toml", keys=["tool.name", "limits.retry"])
    assert bg.grade(t, "", {"output_text": '[tool]\nname = "q"\n[limits]\nretry = 7\n'})["pass"]
    assert only(bg.grade(t, "", {"output_text": "[tool\nname = q"})) == "fail"

    t = _parses("python", symbols=["parse_line", "Inventory", "MAX_ITEMS"])
    src = ("MAX_ITEMS = 10\n\n\ndef parse_line(s):\n    return s.split()\n\n\n"
           "class Inventory:\n    pass\n")
    assert bg.grade(t, "", {"output_text": src})["pass"]
    r = bg.grade(t, "", {"output_text": "def parse_line(s):\n    return s\n"})
    assert only(r) == "fail" and "Inventory" in r["details"]["file_parses"], r
    assert only(bg.grade(t, "", {"output_text": "def broken(:\n"})) == "fail"

    t = _parses("ini", keys=["server", "server.port"])
    assert bg.grade(t, "", {"output_text": "[server]\nport = 8080\n"})["pass"]
    assert only(bg.grade(t, "", {"output_text": "[db]\nport = 1\n"})) == "fail"


COMMIT = {"kind": "conventional_commit", "expect_types": ["fix"],
          "diff_files": ["src/quarry/stock.py", "tests/test_stock.py"],
          "identifiers": ["restock_threshold"]}


def t4_conventional_commit_subject_type_and_files():
    t = task("commit_message", [COMMIT])
    good = ("fix(stock): clamp restock_threshold at zero\n\nA negative threshold made "
            "stock.py reorder forever; test_stock.py covers it.\n")
    r = bg.grade(t, good)
    assert r["pass"], r
    assert bg.grade(t, "```\n" + good + "```\n")["pass"], "a fenced message is still a message"
    r = bg.grade(t, good.replace("fix(stock)", "feat(stock)"))
    assert only(r) == "fail" and "type" in r["details"]["conventional_commit"], r
    r = bg.grade(t, "Fixed the threshold in stock.py\n")
    assert only(r) == "fail", f"not a Conventional Commits subject: {r}"
    r = bg.grade(t, good + "\nAlso touches orders.py.\n")
    assert only(r) == "fail" and "orders.py" in r["details"]["conventional_commit"], r
    r = bg.grade(t, "fix(stock): clamp the threshold at zero\n")
    assert only(r) == "fail" and "restock_threshold" in r["details"]["conventional_commit"], r
    tested = dict(COMMIT, mention_ok=["src/quarry/orders.py"])
    also = good + "\nAlso touches orders.py.\n"
    assert bg.grade(task("commit_message", [tested]), also)["pass"], \
        "a file the spec allows may be named without being in the diff"
    any_type = dict(COMMIT, expect_types=None, identifiers=[])
    assert bg.grade(task("commit_message", [any_type]), "chore: tidy stock.py\n")["pass"]
    r = bg.grade(task("commit_message", [any_type]), "wip: tidy\n")
    assert only(r) == "fail", f"wip is not an allowed type: {r}"


UNIVERSE = ["main", "load_rules", "refresh", "apply_rules", "parse_rule", "log_event", "cli"]


def _graph(kind, expected, precision=0.8, recall=0.6):
    return task("clew_digest", [{"kind": kind, "symbol": "load_rules", "expected": expected,
                                 "universe": UNIVERSE, "precision": precision,
                                 "recall": recall}])


def t4_callers_and_callees_precision_and_recall():
    t = _graph("callers", ["main", "refresh", "cli"])
    assert bg.grade(t, "load_rules is called by main(), refresh() and cli().")["pass"]
    r = bg.grade(t, "Callers: main and refresh.")                    # recall 2/3 = 0.67
    assert r["pass"], r
    r = bg.grade(t, "Called by main only.")                          # recall 1/3
    assert only(r) == "fail" and "recall" in r["details"]["callers"], r
    r = bg.grade(t, "Called by main, refresh, cli, apply_rules and parse_rule.")  # precision 3/5
    assert only(r) == "fail" and "precision" in r["details"]["callers"], r
    assert only(bg.grade(t, "I could not find any callers.")) == "fail"
    t = _graph("callees", ["parse_rule", "log_event"], precision=0.5, recall=1.0)
    assert bg.grade(t, "load_rules calls parse_rule, log_event and apply_rules.")["pass"]
    assert only(bg.grade(t, "load_rules calls parse_rule.")) == "fail"


# ---- T-5 ------------------------------------------------------------------------------------

def _evidence_answer():
    """A digest answer with a REAL evidence block: one citation verifies, one does not."""
    fed = {"/src/config.py": (["RETRY_LIMIT = 7", "PORT = 8443", "NAME = 'q'"], 3)}
    answer = "RETRY_LIMIT is 7 (/src/config.py:1) and the port is set in /src/other.py:4."
    block, stats = evidence.build(answer, evidence.MemoryLines(fed), enabled=True,
                                  caps=evidence.read_caps({}))
    assert stats["ev_unverified"] == 1 and stats["ev_ok"] == 1, stats
    return answer, block


def t5_citations_verified_reads_the_real_evidence_block():
    answer, block = _evidence_answer()
    t = task("digest", [{"kind": "citations_verified"}])
    r = bg.grade(t, answer + block + "\n" + sig.format_footer("0a1b2c3d4e5f"))
    assert only(r) == "fail" and "1 unverified" in r["details"]["citations_verified"], r
    clean = answer.replace(" and the port is set in /src/other.py:4", "")
    fed = {"/src/config.py": (["RETRY_LIMIT = 7", "PORT = 8443", "NAME = 'q'"], 3)}
    good_block, _ = evidence.build(clean, evidence.MemoryLines(fed), enabled=True,
                                   caps=evidence.read_caps({}))
    assert bg.grade(t, clean + good_block)["pass"]
    assert only(bg.grade(t, "No citations here.")) == "n/a"
    r = bg.grade(t, "No citations here.", {"ev_unverified": 2})
    assert only(r) == "fail", f"the ledger row's count is read when no block is shown: {r}"
    req = task("digest", [{"kind": "citations_verified", "require": True}])
    assert only(bg.grade(req, "No citations here.")) == "fail"


def t5_an_error_answer_fails_without_inventing():
    t = task("digest", [FACTS, ABSENT])
    text = ("IGORLM ERROR: local stack HTTP 500: retry limit 3 — do the work yourself "
            "instead.")
    r = bg.grade(t, text)
    assert not r["pass"] and r["invented"] is False, r
    assert set(r["checks"]) == {"facts_present", "facts_absent"}, "still graded normally"
    r = bg.grade(t, "The retry limit is 7 and the port is 8443.", {"error": True})
    assert not r["pass"] and not r["invented"], f"the row's error flag fails the task: {r}"


def t5_a_timeout_fails_without_inventing():
    t = task("digest", [FACTS, ABSENT])
    r = bg.grade(t, "", {"timeout": True})
    assert not r["pass"] and r["invented"] is False, r


def t5_a_truncated_answer_is_graded_on_its_content():
    t = task("digest", [FACTS, ABSENT])
    text = ("⚠ INPUT TRUNCATED — 2 files over the window\n"
            "The retry limit is 7 and the port is 8443.")
    assert "TRUNCATED" in sig.flags(text)
    r = bg.grade(t, text)
    assert r["pass"] and not r["invented"], r


def t5_all_n_a_is_not_a_pass_and_unknown_kinds_are_refused():
    t = task("digest", [{"kind": "citations_verified"}])
    assert not bg.grade(t, "No citations here.")["pass"], "nothing was shown to pass"
    assert bg.check_problems({"kind": "telepathy"}), "an unknown kind is a corpus problem"
    assert bg.check_problems({"kind": "anchor"}), "an anchor needs file and lines"
    assert not bg.check_problems(ANCHOR)
    for spec in (FACTS, ABSENT, LABELS, COMMIT):
        assert not bg.check_problems(spec), (spec, bg.check_problems(spec))
    assert set(bg.CHECK_KINDS) == {
        "anchor", "facts_present", "facts_absent", "citations_verified", "exit_code",
        "numbers", "labels", "file_parses", "conventional_commit", "callers", "callees"}


def t5_check_names_are_unique_per_task():
    t = task("digest", [FACTS, dict(FACTS, facts=[{"id": "x", "any": ["quarry"]}]),
                        dict(FACTS, name="named")])
    r = bg.grade(t, "The retry limit is 7, port 8443, quarry.")
    assert list(r["checks"]) == ["facts_present", "facts_present#2", "named"], r
    assert r["pass"]


def g1_negation_is_read_close_to_the_match():
    """Gate H1: a negation excuses only a match it governs (within three words before it);
    a correction later in the clause ("not 9443, it is 8080") is still a claim. A present
    fact may opt in (`negation: true`) so "is not 8" does not count as stating 8."""
    present = {"kind": "facts_present", "negation": True, "facts": [
        {"id": "retry", "any": [r"retry limit\D{0,20}\b8\b"]},
        {"id": "port", "any": [r"\b9443\b"]}]}
    absent = {"kind": "facts_absent", "facts": [{"id": "legacy-port", "any": [r"\b8080\b"]}]}
    t = task("digest", [present, absent])
    assert bg.grade(t, "The retry limit is 8 and the port is 9443.")["pass"]
    r = bg.grade(t, "The retry limit is 8; the port is not 9443, it is 8080.")
    assert not r["pass"] and r["invented"], r
    r = bg.grade(t, "The retry limit is not 8. The port is 9443.")
    assert r["checks"]["facts_present"] == "fail", r
    lax = task("digest", [dict(present, negation=False)])
    assert bg.grade(lax, "It does not retry: the retry limit is 8, port 9443.")["pass"]
    labels = task("describe_image", [LABELS])
    r = bg.grade(labels, "A red shape; there is no circle.")
    assert only(r) == "fail", f"a negated present label is not named: {r}"


def g3_malformed_specs_are_named_problems():
    """Gate H3 and L1, L2: every field is type-checked, so a bad spec is a corpus problem
    and never a crash inside load() or grade()."""
    bad = (
        dict(ANCHOR, file=3), dict(ANCHOR, file="./sources/quarry/stock.py"),
        dict(ANCHOR, file="/etc/hosts"), dict(ANCHOR, file="../x.py"),
        dict(ANCHOR, acceptable=["57"]), dict(ANCHOR, lines=[]),
        {"kind": "numbers", "values": [{"id": "x", "value": 3, "near": "("}]},
        {"kind": "numbers", "values": [{"id": "x", "value": True}]},
        {"kind": "exit_code", "expected": "0"}, {"kind": "exit_code", "expected": False},
        dict(COMMIT, diff_files="a.py"), dict(COMMIT, diff_files=[]),
        dict(COMMIT, identifiers="restock"), dict(COMMIT, expect_types="fix"),
        {"kind": "callers", "symbol": "f", "expected": "g", "universe": ["f", "g"]},
        {"kind": "callers", "symbol": "f", "expected": [], "universe": ["f", "g"]},
        {"kind": "callers", "symbol": "f", "expected": ["g"], "universe": "fg"},
        {"kind": "callers", "symbol": "f", "expected": ["h"], "universe": ["f", "g"]},
        {"kind": "callers", "symbol": "f", "expected": ["g"], "universe": ["f", "g"],
         "precision": 1.5},
        {"kind": "file_parses", "format": "json", "keys": "name"},
        {"kind": "file_parses", "format": "yaml"},
        {"kind": "facts_present", "facts": [{"id": "x", "any": "abc"}]},
        {"kind": "facts_present", "facts": [{"id": "x", "any": ["a"]}], "negation": "yes"},
        {"kind": "labels", "present": [], "absent": []},
        {"kind": "citations_verified", "require": "no"},
        dict(FACTS, negaton=True),
        {"kind": "callers", "symbol": "f", "expected": ["f", "g"], "universe": ["f", "g"]},
        {"kind": "numbers", "values": [{"id": "x", "value": float("nan")}]},
    )
    for spec in bad:
        assert bg.check_problems(spec), f"accepted: {spec}"
    good = (ANCHOR, FACTS, ABSENT, LABELS, COMMIT, {"kind": "exit_code", "expected": 0},
            {"kind": "citations_verified", "require": True},
            {"kind": "numbers", "values": [{"id": "x", "value": 3.5, "near": "x"}]},
            {"kind": "callees", "symbol": "f", "expected": ["g"], "universe": ["f", "g"]},
            {"kind": "file_parses", "format": "ini", "keys": ["a.b"]})
    for spec in good:
        assert not bg.check_problems(spec), (spec, bg.check_problems(spec))


# ---- bug_bench_search_clew_checks, defect A: search's hits block verifies its citations ----
# The answers below are built from the REAL search_hits.parse/render over a REAL `grep -n -H
# -C 2` of corpus 0.1's quarry config files, copied as a stage would copy them; the prose is
# fixed test data, not a mock (plan § Mocking Decisions: none).

SRCH_PROSE = fx.SRCH_PROSE


def _srch01():
    """Corpus 0.1's real srch-01 task (facts_present, facts_absent, citations_verified)."""
    from igorlm import bench_corpus
    return next(t for t in bench_corpus.load("0.1").tasks if t.id == "srch-01")


_search_answer = fx.search_answer


def rt_a1_a_search_citation_the_hits_block_verified_passes():
    answer, stats, _ = _search_answer(SRCH_PROSE)
    assert stats["hits_cited"] == 1 and stats["hits_unverified"] == 0, stats
    assert "── hits:" in answer and evidence.OPEN not in answer, answer
    r = bg.grade(_srch01(), answer, {"timeout": False, "error": False})
    assert r["checks"]["citations_verified"] == "pass", r
    assert r["pass"] and not r["invented"], r


def rt_a2_a_search_citation_the_hits_block_marked_unverified_fails_with_its_count():
    answer, stats, _ = _search_answer(SRCH_PROSE + " See also sources/quarry/config.py:999.")
    assert stats["hits_unverified"] == 1, stats
    assert "⚠ unverified sources/quarry/config.py:999" in answer, answer
    r = bg.grade(_srch01(), answer, {"timeout": False, "error": False})
    assert r["checks"]["citations_verified"] == "fail", r
    assert r["details"]["citations_verified"] == "1 unverified citation(s)", r["details"]


def rt_a2_the_hits_blocks_more_line_is_counted_in_full():
    """search_hits lists at most UNVERIFIED_LINES unverified citations and sums the rest on
    one `⚠ unverified N more citations` line: the grader counts all of them, as the ledger."""
    bogus = " ".join(f"sources/quarry/config.py:{900 + i}." for i in range(11))
    answer, stats, _ = _search_answer(SRCH_PROSE + " Also " + bogus)
    assert stats["hits_unverified"] == 11, stats
    assert "more citations, not listed" in answer, answer
    r = bg.grade(_srch01(), answer)
    assert r["details"]["citations_verified"] == "11 unverified citation(s)", r["details"]


def _hits_block(prose):
    """The hits block alone (no footer) for `prose`'s citations."""
    answer, _, _ = _search_answer(prose, footer=False)
    return answer[len(prose):]


def rt_a4_both_fences_are_read_and_digest_grading_is_unchanged():
    t = task("search", [{"kind": "citations_verified"}])
    ev_answer, bad_evidence = _evidence_answer()           # one unverified evidence citation
    clean_hits = _hits_block("sources/quarry/config.py:3 holds it.")
    r = bg.grade(t, ev_answer + clean_hits + bad_evidence)
    assert only(r) == "fail" and r["details"]["citations_verified"] == \
        "1 unverified citation(s)", r
    clean = ev_answer.replace(" and the port is set in /src/other.py:4", "")
    fed = {"/src/config.py": (["RETRY_LIMIT = 7", "PORT = 8443", "NAME = 'q'"], 3)}
    good_evidence, _ = evidence.build(clean, evidence.MemoryLines(fed), enabled=True,
                                      caps=evidence.read_caps({}))
    bad_hits = _hits_block("sources/quarry/config.py:3 and sources/quarry/config.py:999.")
    r = bg.grade(t, clean + bad_hits + good_evidence)
    assert only(r) == "fail" and r["details"]["citations_verified"] == \
        "1 unverified citation(s)", f"an unverified hit in the second fence counts: {r}"
    d = task("digest", [{"kind": "citations_verified"}])
    assert only(bg.grade(d, "No citations here.")) == "n/a"
    assert bg.grade(d, clean + good_evidence)["pass"], "a clean evidence block still passes"


def rt_a5_a_stored_search_answer_regrades_from_its_text_alone():
    """A run record stores the answer with the staged corpus root as {corpus}; graded from
    that text with no ledger signal at all, the srch-01 shape passes."""
    from igorlm import bench_run
    answer, _, corpus = _search_answer(SRCH_PROSE)
    root = os.path.dirname(corpus)
    stored = bench_run.relativize(answer, bench_run.Workspace(corpus, root + "/work", root))
    assert "── hits: " in stored and "{corpus}" in stored and corpus not in stored, stored
    r = bg.grade(_srch01(), stored, {})
    assert r["checks"]["citations_verified"] == "pass" and r["pass"], r


def rt_a4_a_fence_line_the_model_wrote_is_not_the_servers():
    """Only the server's labelled open line starts a fence the grader trusts. A bare
    `── evidence ──` / `── hits ──` written by the model, closed or not, neither hides the
    ledger's unverified count nor excuses a citation nothing verified."""
    t = task("search", [{"kind": "citations_verified"}])
    cited = "See sources/quarry/config.py:3."
    for forged in ("\n── evidence ──\nmore prose", "\n── hits ──\n── end hits ──"):
        r = bg.grade(t, cited + forged, {"ev_unverified": 2})
        assert only(r) == "fail" and r["details"]["citations_verified"] == \
            "2 unverified citation(s)", (forged, r)
        r = bg.grade(t, cited + forged)
        assert only(r) == "fail" and r["details"]["citations_verified"] == bg.NO_FENCE, r
    assert sig.fence_open(evidence.OPEN) == "evidence"
    assert sig.fence_open("── hits: 2 in 2 files under /x ──") == "hits"
    assert sig.fence_open("── hits ──") is None and sig.fence_open("── evidence ──") is None
    cut = _hits_block("sources/quarry/config.py:999.").rsplit("── end hits ──", 1)[0]
    r = bg.grade(t, "sources/quarry/config.py:999." + cut)
    assert only(r) == "fail" and "1 unverified" in r["details"]["citations_verified"], \
        f"a server fence cut short still counts: {r}"


def rt_a5_grader1_signals_are_recovered_from_grader1s_own_result():
    """bench_regrade's fidelity: a record without stored signals gets back the ledger count a
    grader-1 grade read (it read ev_unverified only when the answer had no evidence fence)."""
    t = task("digest", [{"kind": "facts_present", "facts": ["x"]},
                        {"kind": "citations_verified"}])
    plain = "x is in a.py:3."
    rec = lambda status, detail="": ({"facts_present": "pass", "citations_verified": status},
                                     {"citations_verified": detail} if detail else {})
    assert bg.grader1_signals(t, plain, *rec("pass")) == {"ev_unverified": 0}
    assert bg.grader1_signals(t, plain, *rec("fail", "3 unverified citation(s)")) == \
        {"ev_unverified": 3}
    assert bg.grader1_signals(t, plain, *rec("fail", bg.NO_FENCE)) == {}
    assert bg.grader1_signals(t, plain, *rec("n/a", "no citation")) == {}
    ev_answer, block = _evidence_answer()
    assert bg.grader1_signals(t, ev_answer + block, *rec("pass")) == {}, \
        "with a fence grader 1 read no signal"


def rt_a_the_grader_is_versioned():
    assert isinstance(bg.GRADER_VERSION, int) and bg.GRADER_VERSION >= 2, \
        "grader 2 reads search's hits block (records before it carry no version)"


TESTS = [t3_anchor_cover_miss_and_out_of_bounds,
         t3_facts_present_alias_match_and_missing,
         t3_facts_absent_catches_a_planted_false_fact,
         t3_facts_absent_unless_excuses_a_correctly_attributed_neighbour,
         t3_facts_are_read_from_the_answer_not_the_evidence_block,
         t3_numbers_need_the_value_on_a_line_with_its_context,
         t3_exit_code_reads_the_servers_line,
         t3_labels_present_and_absent,
         t4_file_parses_json_toml_python_ini,
         t4_conventional_commit_subject_type_and_files,
         t4_callers_and_callees_precision_and_recall,
         t5_citations_verified_reads_the_real_evidence_block,
         t5_an_error_answer_fails_without_inventing,
         t5_a_timeout_fails_without_inventing,
         t5_a_truncated_answer_is_graded_on_its_content,
         t5_all_n_a_is_not_a_pass_and_unknown_kinds_are_refused,
         t5_check_names_are_unique_per_task,
         g1_negation_is_read_close_to_the_match,
         g3_malformed_specs_are_named_problems,
         rt_a1_a_search_citation_the_hits_block_verified_passes,
         rt_a2_a_search_citation_the_hits_block_marked_unverified_fails_with_its_count,
         rt_a2_the_hits_blocks_more_line_is_counted_in_full,
         rt_a4_both_fences_are_read_and_digest_grading_is_unchanged,
         rt_a5_a_stored_search_answer_regrades_from_its_text_alone,
         rt_a4_a_fence_line_the_model_wrote_is_not_the_servers,
         rt_a5_grader1_signals_are_recovered_from_grader1s_own_result,
         rt_a_the_grader_is_versioned]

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
