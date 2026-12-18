#!/usr/bin/env python3
"""Tests for `igorlmctl bench tiers`, the VRAM tier comparison (feature_vram_tiers Task 5.1;
FR-10, FR-14, NFR-4; T-17, T-18, EC-11).

  * T-17: over stored fixture runs shaped like the 2026-11-26/27 screens (16R at 172K as the
    reference, then 12, 8 and 4 GB tier runs), the report has one row per run in the order
    given, each with its cap block, the relative offset (offset over the reference's, both
    from bench compare's scores), the window and S/M/L coverage from the run's own context
    (vram_tiers.coverage), the feature matrix, and the best-case caveat on every speed figure
    of a capped run (none on a real-card run). Host memory is shown when the run file has it
    and reads "not recorded" when it does not.
  * EC-11, FR-14: clew not installed: the clew rows read "not run" in every column, and the
    offsets are bench compare's over the other tools. Clew run in some runs only: "not run"
    where it did not run, "not compared" where it did.
  * Invalid runs (bench_validity) are refused, never shown as a tier result.
  * T-18: `bench tiers --json` round-trips (the text rendered from the parsed JSON is the
    CLI's text); runs of different commits are refused unless `--allow commit` (bench
    compare's rule, inherited).

Run files are built through the real writer (bench_run.new_run, RunStore.save/load, as
tests/test_tier_approval.py does) in a throwaway HOME's state directory. Nothing is mocked.
Plan deviation: T-17 and T-18 live here, not in test_bench_cli.py / test_bench_compare.py, so
the suite stays apart from the bench files other branches change.

Run: python3 tests/test_tier_report.py
"""
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import compare_fixture as cf  # noqa: E402
from igorlm import bench_compare  # noqa: E402
from igorlm import bench_run  # noqa: E402
from igorlm import vram_tiers as vt  # noqa: E402

COMMIT = "e" * 40
GPU = "NVIDIA Test Laptop GPU"
CORE = ("locate", "digest", "search", "run_and_digest", "draft")
CLEW = ("clew_digest", "clew_explore")
NO_CLEW = {"clew_digest": "clew is not installed", "clew_explore": "clew is not installed"}
MARK = "†"
HOST = {"engine_rss_peak_mib": 10_850, "engine_rss_at_start_mib": 10_400,
        "vision_rss_peak_mib": 3_300, "system_ram_peak_delta_mib": 12_100,
        "swap_free_min_mib": 2_000, "psi_full_avg10_max": 0.4}

# (label, entry, tier, footprint MiB, context tokens, passed of 20 per tool, ms, tokens out)
SHAPES = {
    "16R": ("qwen3.6-35b-a3b-ud-iq3xxs-172k", 16, 14_886, 172_032, 18, 1_400, 300),
    "12B": ("qwen3.5-9b-q8_0-64k", 12, 9_812, 65_536, 19, 2_500, 200),
    "8A": ("qwen3.5-9b-q4km-64k", 8, 6_100, 65_536, 17, 2_200, 180),
    "4A": ("qwen3.5-4b-ud-q3kxl-32k", 4, 2_700, 32_768, 14, 1_800, 160),
}


def tasks_for(passed, ms, completion, tools=CORE, n=20):
    out = []
    for tool in tools:
        out += [cf.task(f"{tool[:3]}-{i:03}", tool, i < passed, ms=ms + 10 * i,
                        completion=completion) for i in range(n)]
    return out


def facts(entry, context, commit=COMMIT, gpu_class="cuda-16gb", model_sha=None):
    f = cf.facts(gpu=GPU, gpu_class=gpu_class, commit=commit,
                 model=model_sha or hashlib.sha256(entry.encode()).hexdigest(),
                 model_file=f"{entry}.gguf")
    f["model"]["entry_id"] = entry
    f["profile"] = {"id": entry, "status": "candidate",
                    "settings": {"context_length": context}, "settings_sha256": None}
    return f


class Campaign:
    """Tier runs stored through the real writer in a throwaway HOME's state directory."""

    def __init__(self):
        self.home = tempfile.mkdtemp(prefix="tier-report-home-")
        self.state = os.path.join(self.home, ".local", "state", "igorlm")
        self.store = bench_run.RunStore(self.state)

    def save(self, label, *, commit=COMMIT, clew=False, host=None, tier="shape",
             gpu_class="cuda-16gb", extra=None, context="shape"):
        entry, s_tier, footprint, s_ctx, passed, ms, completion = SHAPES[label]
        tier = s_tier if tier == "shape" else tier
        ctx = s_ctx if context == "shape" else context
        tools = CORE + CLEW if clew else CORE
        run = bench_run.new_run(self.store, mode="full", target="staged", corpus=cf.corpus(),
                                facts=facts(entry, ctx, commit, gpu_class), tier=tier)
        sampler = {"baseline": {"vram_mib": 1000, "ram_mib": 4000},
                   "peak": {"vram_mib": 1000 + footprint, "ram_mib": 6000}, "samples_n": 10}
        if host is not None:
            sampler["host"] = dict(host)
        run.update(tasks=tasks_for(passed, ms, completion, tools),
                   not_run={} if clew else dict(NO_CLEW), sampler=sampler,
                   contention={"sampled": True, "contended_calls": 0},
                   started_at="2026-11-27T13:00:00Z", finished_at="2026-11-27T13:30:00Z",
                   session={"id": "sess", "swapped": True, "restore": {"ok": True, "diffs": []}})
        if tier is not None:
            run["cap"] = vt.verdict(footprint, tier)
        run.update(extra or {})
        self.store.save(run)
        return self.store.load(run["run_id"])

    def four(self, **kw):
        return [self.save(label, **kw) for label in ("16R", "12B", "8A", "4A")]

    def cleanup(self):
        fx.rmtree(self.home)


CAMPAIGN = Campaign()


def tier_report():
    from igorlm import tier_report as tr
    return tr


def report(runs, **options):
    tr = tier_report()
    return tr.report(runs, (), bench_compare.Options(**options))


def rows_by_id(doc):
    return {r["run_id"]: r for r in doc["rows"]}


def text_rows(text, label):
    """The text table rows whose label starts with `label`."""
    return [line for line in text.splitlines() if line.startswith(label)]


def cells(line, width_label, width_cell, n):
    body = line[width_label:]
    return [body[i * width_cell:(i + 1) * width_cell].strip() for i in range(n)]


# ---- T-17: rows, cap, relative offset, coverage, features, caveat ---------------------------
def t17_one_row_per_run_in_order_with_its_tier_and_cap():
    runs = CAMPAIGN.four()
    doc = report(runs)
    assert doc["refusals"] == [], doc["refusals"]
    assert [r["run_id"] for r in doc["rows"]] == [r["run_id"] for r in runs]
    assert [r["tier_gb"] for r in doc["rows"]] == [16, 12, 8, 4]
    assert doc["reference"] == runs[0]["run_id"]
    assert doc["rows"][0]["reference"] is True and not any(r["reference"]
                                                            for r in doc["rows"][1:])
    for run, row in zip(runs, doc["rows"]):
        assert row["cap"] == run["cap"], (row["cap"], run["cap"])
        assert row["entry_id"] == run["model"]["entry_id"]
        assert row["memory_line"] == vt.verdict_line(run["cap"])
        assert row["tier_label"] == vt.tier_label(run["cap"]["tier_gb"])
    assert doc["rows"][0]["cap"]["verdict"] == "over"          # 16R at 172K: over by 346
    assert doc["rows"][0]["cap"]["headroom_mib"] == -346
    assert doc["rows"][1]["cap"]["headroom_mib"] == 837        # 12B: within, 837 headroom


def t17_relative_offset_is_the_offset_over_the_reference_offset_from_compare():
    runs = CAMPAIGN.four()
    doc = report(runs)
    scores = doc["compare"]["scores"]
    ref = scores[runs[0]["run_id"]]["offset"]
    for row in doc["rows"]:
        offset = scores[row["run_id"]]["offset"]
        assert row["quality"]["offset"] == offset
        assert row["quality"]["relative"] == round(offset / ref, 3), row["quality"]
    assert doc["rows"][0]["quality"]["relative"] == 1.0
    comps = {c["run"]: c for c in doc["compare"]["comparisons"]}
    for row in doc["rows"][1:]:
        assert row["quality"]["delta"] == comps[row["run_id"]]["overall"]["delta"]
        assert row["quality"]["ci"] == comps[row["run_id"]]["overall"]["ci"]
        assert row["quality"]["verdict"] == comps[row["run_id"]]["overall"]["verdict"]
        digest = comps[row["run_id"]]["tools"]["digest"]
        assert row["tools"]["digest"]["rate"] == digest["rate"]["run"]
        assert row["tools"]["digest"]["ci"] == digest["ci"]


def t17_window_and_size_coverage_come_from_the_runs_own_context():
    runs = CAMPAIGN.four()
    doc = report(runs)
    for run, row in zip(runs, doc["rows"]):
        ctx = run["profile"]["settings"]["context_length"]
        assert row["context_tokens"] == ctx
        assert row["coverage"] == vt.coverage(ctx), row["coverage"]
    cov = [{c: v["coverage"] for c, v in r["coverage"]["classes"].items()} for r in doc["rows"]]
    assert cov[0] == {"S": "full", "M": "full", "L": "full"}           # 172K: ~502 KB
    assert cov[1] == {"S": "full", "M": "full", "L": "partial"}        # 64K: ~159 KB
    assert cov[3] == {"S": "full", "M": "partial", "L": "partial"}     # 32K: ~61 KB
    assert [r["coverage"]["window_kb"] for r in doc["rows"]] == [502, 159, 159, 61]


def t17_a_run_without_a_recorded_context_says_so():
    ref = CAMPAIGN.save("16R")
    run = CAMPAIGN.save("12B", context=None)
    doc = report([ref, run])
    row = doc["rows"][1]
    assert row["context_tokens"] is None and row["coverage"] is None
    assert set(row["features"].values()) >= {"window not recorded"}, row["features"]
    assert "not recorded" in text_rows(tier_report().text(doc), "Context")[0]


def t17_feature_matrix_follows_the_window_and_clew():
    runs = CAMPAIGN.four()
    doc = report(runs)
    ref, r12, _r8, r4 = (r["features"] for r in doc["rows"])
    assert ref["locate"] == "full 200 KB cap", ref
    assert "~159 KB" in r12["locate"] and "~61 KB" in r4["locate"], (r12, r4)
    assert "~502 KB" in ref["digest / search / run_and_digest"]
    assert "~61 KB" in r4["digest / search / run_and_digest"]
    assert "PARTIAL" in r4["digest / search / run_and_digest"]
    assert "~61 KB" in r4["commit_message"] and "refused" in r4["commit_message"]
    for row in doc["rows"]:
        assert row["features"]["clew_digest / clew_explore"] == "not run"
    text = tier_report().text(doc)
    assert "Feature" in text and "full 200 KB cap" in text


def t17_every_speed_figure_of_a_capped_run_carries_the_caveat():
    runs = CAMPAIGN.four()
    tr = tier_report()
    doc = report(runs)
    ref, *capped = doc["rows"]
    assert ref["measured_on"]["real_card"] is True and ref["speed"]["caveat"] is None
    for row in capped:
        assert row["measured_on"]["real_card"] is False
        want = vt.caveat(row["tier_gb"], "cuda-16gb")
        assert want and row["speed"]["caveat"] == want, row["speed"]
        assert row["speed"]["best_case"] is True
        assert row["speed"]["p50_ms"] is not None and row["speed"]["tasks_per_hour"]
    text = tr.text(doc)
    speed_rows = [line for line in text.splitlines() if line.startswith(tr.SPEED_LABELS)]
    assert len(speed_rows) >= 3 + len(CORE), speed_rows
    for line in speed_rows:
        got = cells(line, tr.LABEL_W, tr.CELL_W, 4)
        assert not got[0].endswith(MARK), (line, got)             # the real-card reference
        for cell in got[1:]:
            assert cell.endswith(MARK), (line, got)               # every capped speed figure
    for tier in (12, 8, 4):
        assert vt.caveat(tier, "cuda-16gb") in text, tier
    # Quality and memory are shown without it (NFR-4)
    labels = ("Offset", "Relative offset", "Pass rate", "Invented", "Footprint", "Budget",
              "Headroom", "Memory verdict", "RAM peak", "Host RAM") + CORE
    for label in labels:
        lines = text_rows(text, label + " ") if label in CORE else text_rows(text, label)
        assert lines, label
        for line in lines:
            if not line.startswith(tr.SPEED_LABELS):
                assert MARK not in line, line


def t17_no_speed_figure_lives_outside_the_speed_block():
    runs = CAMPAIGN.four()
    doc = report(runs)
    for row in doc["rows"]:
        for tool, t in row["tools"].items():
            assert set(t) <= {"status", "rate", "delta", "ci", "verdict", "reason"}, (tool, t)
        assert set(row["speed"]["tools_p50_ms"]) == set(CORE), row["speed"]
    other = CAMPAIGN.save("12B", gpu_class="cuda-12gb")
    doc = report([runs[0], other], allow=("hardware",))
    assert doc["rows"][1]["speed"]["tools_p50_ms"] is None, doc["rows"][1]["speed"]


def t17_a_capped_reference_carries_the_caveat_on_its_speed():
    ref = CAMPAIGN.save("16R", gpu_class="cuda-24gb")
    run = CAMPAIGN.save("12B", gpu_class="cuda-24gb")
    tr = tier_report()
    doc = report([ref, run])
    assert doc["rows"][0]["speed"]["caveat"] == vt.caveat(16, "cuda-24gb"), doc["rows"][0]
    text = tr.text(doc)
    line = text_rows(text, "p50 latency")[0]
    assert all(c.endswith(MARK) for c in cells(line, tr.LABEL_W, tr.CELL_W, 2)), line
    assert "24 GB card, capped" in text_rows(text, "Measured on")[0]


def t17_columns_never_run_together_with_the_4_gb_run_in_the_middle():
    ref, r4, r8 = (CAMPAIGN.save(label, host={"swap_free_min_mib": 1})
                   for label in ("16R", "4A", "8A"))
    tr = tier_report()
    text = tr.text(report([ref, r4, r8]))
    line = text_rows(text, "S / M / L inputs")[0]
    assert cells(line, tr.LABEL_W, tr.CELL_W, 3) == [
        "full/full/full", "full/partial/partial", "full/full/partial"], line
    host = text_rows(text, "Host RAM")[0]
    assert cells(host, tr.LABEL_W, tr.CELL_W, 3) == ["see --json"] * 3, host
    for row in text.splitlines():
        assert "partialfull" not in row and "jsonsee" not in row, row


def t17_host_memory_is_shown_when_recorded_and_not_recorded_otherwise():
    ref = CAMPAIGN.save("16R")
    with_host = CAMPAIGN.save("12B", host=HOST)
    doc = report([ref, with_host])
    assert doc["rows"][0]["host_memory"] is None
    assert doc["rows"][1]["host_memory"] == HOST
    line = text_rows(tier_report().text(doc), "Host RAM")[0]
    got = cells(line, tier_report().LABEL_W, tier_report().CELL_W, 2)
    assert got[0] == "not recorded", got
    assert "10,850 MiB" in got[1], got


def t17_text_has_the_header_reference_and_compare_caveats():
    runs = CAMPAIGN.four()
    doc = report(runs)
    text = tier_report().text(doc)
    assert text.startswith("bench tiers"), text[:80]
    assert runs[0]["run_id"] in text and "reference" in text
    for c in doc["compare"]["caveats"]:
        assert c["message"] in text, c


def t17_a_reference_that_is_not_a_16_gb_run_is_named():
    a = CAMPAIGN.save("12B")
    b = CAMPAIGN.save("8A")
    doc = report([a, b])
    assert any("16 GB" in n for n in doc["notes"]), doc["notes"]


def t17_a_run_without_a_tier_reads_no_tier_and_no_caveat():
    ref = CAMPAIGN.save("16R")
    plain = CAMPAIGN.save("12B", tier=None)
    doc = report([ref, plain])
    row = doc["rows"][1]
    assert row["tier_gb"] is None and row["cap"] is None
    assert row["speed"]["caveat"] is None
    assert "no tier" in row["memory_line"]


# ---- EC-11, FR-14: clew --------------------------------------------------------------------
def ec11_clew_not_installed_reads_not_run_and_the_offsets_are_compares():
    runs = CAMPAIGN.four()
    tr = tier_report()
    doc = report(runs)
    for row in doc["rows"]:
        for tool in CLEW:
            assert row["tools"][tool]["status"] == "not run", row["tools"][tool]
    plain = bench_compare.compare(runs, ())
    for row in doc["rows"]:
        assert row["quality"]["offset"] == plain["scores"][row["run_id"]]["offset"]
    text = tr.text(doc)
    for tool in CLEW:
        line = text_rows(text, tool)[0]
        assert cells(line, tr.LABEL_W, tr.CELL_W, 4) == ["not run"] * 4, line


def ec11_clew_in_some_runs_only_is_not_run_there_and_not_compared_elsewhere():
    ref = CAMPAIGN.save("16R", clew=True)
    run = CAMPAIGN.save("12B")
    doc = report([ref, run])
    assert doc["rows"][0]["tools"]["clew_digest"]["status"] == "not compared"
    assert doc["rows"][1]["tools"]["clew_digest"]["status"] == "not run"
    assert doc["rows"][0]["features"]["clew_digest / clew_explore"] == "measured"


def ec11_clew_in_every_run_is_compared_like_any_tool():
    ref = CAMPAIGN.save("16R", clew=True)
    run = CAMPAIGN.save("12B", clew=True)
    doc = report([ref, run])
    tool = doc["rows"][1]["tools"]["clew_digest"]
    assert tool["status"] == "compared" and tool["rate"] is not None, tool


# ---- invalid runs --------------------------------------------------------------------------
def invalid_run_is_refused_and_never_shown_as_a_tier_result():
    ref = CAMPAIGN.save("16R")
    dead = CAMPAIGN.save("12B", extra={"aborted": {"reason": "the chat stack went down",
                                                   "at_task": "dig-003"}})
    doc = report([ref, dead])
    assert doc["rows"] == [], doc["rows"]
    assert any(dead["run_id"] in r["message"] and "invalid run" in r["message"]
               for r in doc["refusals"]), doc["refusals"]
    text = tier_report().text(doc)
    assert "Refused" in text and "invalid run" in text
    assert not text_rows(text, "Footprint") and not text_rows(text, "Offset"), text


# ---- the CLI --------------------------------------------------------------------------------
def cli(*args):
    env = fx.real_env(CAMPAIGN.home)
    return subprocess.run([sys.executable, "-m", "igorlm.bench_cli", "tiers", *args],
                          cwd=fx.ROOT, env=env, capture_output=True, text=True, timeout=120)


def t17_cli_prints_the_comparison():
    runs = CAMPAIGN.four()
    r = cli(*[x["run_id"] for x in runs])
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert r.stdout.startswith("bench tiers"), r.stdout[:200]
    assert "12 GB" in r.stdout and "4 GB" in r.stdout and MARK in r.stdout


def t18_json_round_trips():
    runs = CAMPAIGN.four()
    ids = [x["run_id"] for x in runs]
    j = cli(*ids, "--json")
    t = cli(*ids)
    assert j.returncode == 0 and t.returncode == 0, (j.stderr, t.stderr)
    doc = json.loads(j.stdout)
    assert doc["schema"] == tier_report().SCHEMA
    assert [r["run_id"] for r in doc["rows"]] == ids
    assert tier_report().text(doc) + "\n" == t.stdout
    again = json.loads(json.dumps(doc))
    assert again == doc


def t18_different_commits_are_refused_unless_allow_commit():
    ref = CAMPAIGN.save("16R")
    other = CAMPAIGN.save("12B", commit="f" * 40)
    r = cli(ref["run_id"], other["run_id"])
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    assert "--allow commit" in r.stderr and "commit differs" in r.stderr, r.stderr
    assert not text_rows(r.stdout, "Footprint"), r.stdout
    ok = cli(ref["run_id"], other["run_id"], "--allow", "commit", "--json")
    assert ok.returncode == 0, (ok.stdout, ok.stderr)
    doc = json.loads(ok.stdout)
    assert len(doc["rows"]) == 2
    assert any(c["key"] == "commit" for c in doc["compare"]["caveats"]), doc["compare"]


def rt_c1_tiers_emits_one_prefixed_line_per_refusal():
    """RT-C1 (bug_cli_help_keeper_tick_lows FR-12), the tiers half: stderr is exactly one
    `igorlmctl bench tiers: <message>` line per refusal of the --json document, in order,
    exit 2; an accepted report writes nothing to stderr, exit 0 (the shared _emit path)."""
    ref = CAMPAIGN.save("16R")
    other = CAMPAIGN.save("12B", commit="f" * 40)
    r = cli(ref["run_id"], other["run_id"], "--json")
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    doc = json.loads(r.stdout)
    want = "".join(f"igorlmctl bench tiers: {x['message']}\n" for x in doc["refusals"])
    assert doc["refusals"] and r.stderr == want, (r.stderr, want)
    ok = cli(*[x["run_id"] for x in CAMPAIGN.four()])
    assert ok.returncode == 0 and ok.stderr == "", (ok.returncode, ok.stderr)


def t18_invalid_run_refused_by_the_cli():
    ref = CAMPAIGN.save("16R")
    dead = CAMPAIGN.save("12B", extra={"aborted": {"reason": "engine exited",
                                                   "at_task": "loc-001"}})
    r = cli(ref["run_id"], dead["run_id"], "--allow", "commit")
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    assert "invalid run" in r.stderr, r.stderr


def t18_one_run_is_refused():
    ref = CAMPAIGN.save("16R")
    r = cli(ref["run_id"])
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    assert "two runs" in r.stderr, r.stderr


def t18_speed_across_machines_is_left_out_with_allow_hardware():
    ref = CAMPAIGN.save("16R")
    other = CAMPAIGN.save("12B", gpu_class="cuda-12gb")
    doc = report([ref, other], allow=("hardware",))
    row = doc["rows"][1]
    assert row["speed"]["omitted"], row["speed"]
    assert row["speed"]["p50_ms"] is None and row["speed"]["tasks_per_hour"] is None
    assert row["measured_on"]["real_card"] is True and row["speed"]["caveat"] is None
    assert doc["rows"][0]["speed"]["p50_ms"] is not None
    text = tier_report().text(doc)
    assert "left out" in text


def t18_the_report_is_pure():
    runs = CAMPAIGN.four()
    before = copy.deepcopy(runs)
    a, b = report(runs), report(runs)
    assert a == b and runs == before


TESTS = [
    t17_one_row_per_run_in_order_with_its_tier_and_cap,
    t17_relative_offset_is_the_offset_over_the_reference_offset_from_compare,
    t17_window_and_size_coverage_come_from_the_runs_own_context,
    t17_a_run_without_a_recorded_context_says_so,
    t17_feature_matrix_follows_the_window_and_clew,
    t17_every_speed_figure_of_a_capped_run_carries_the_caveat,
    t17_host_memory_is_shown_when_recorded_and_not_recorded_otherwise,
    t17_no_speed_figure_lives_outside_the_speed_block,
    t17_a_capped_reference_carries_the_caveat_on_its_speed,
    t17_columns_never_run_together_with_the_4_gb_run_in_the_middle,
    t17_text_has_the_header_reference_and_compare_caveats,
    t17_a_reference_that_is_not_a_16_gb_run_is_named,
    t17_a_run_without_a_tier_reads_no_tier_and_no_caveat,
    ec11_clew_not_installed_reads_not_run_and_the_offsets_are_compares,
    ec11_clew_in_some_runs_only_is_not_run_there_and_not_compared_elsewhere,
    ec11_clew_in_every_run_is_compared_like_any_tool,
    invalid_run_is_refused_and_never_shown_as_a_tier_result,
    t17_cli_prints_the_comparison,
    t18_json_round_trips,
    t18_different_commits_are_refused_unless_allow_commit,
    rt_c1_tiers_emits_one_prefixed_line_per_refusal,
    t18_invalid_run_refused_by_the_cli,
    t18_one_run_is_refused,
    t18_speed_across_machines_is_left_out_with_allow_hardware,
    t18_the_report_is_pure,
]

if __name__ == "__main__":
    fx.run(TESTS, cleanup=[CAMPAIGN.cleanup])
