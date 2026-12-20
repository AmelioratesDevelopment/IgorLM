#!/usr/bin/env python3
"""Tests for igorlm/cost.py — measured Claude spend vs measured IgorLM offset.

This feature reports money, so its failure mode is not a crash but a comfortable lie.
The cases below pin the honesty properties the design committed to:

  * cache-aware arithmetic (a cache READ is ~a tenth of fresh input; a 1h WRITE is double
    — on this workstation cache traffic was 90% of the bill, so getting these multipliers
    wrong is the whole answer wrong),
  * an unpriced model is REPORTED, never silently counted as free,
  * both sides measured over the SAME window (the ledger and the transcripts cover
    different spans, which is what made the first hand-computed comparison flattering),
  * the re-read amplification is MEASURED from this host's own transcripts, never assumed,
  * on a subscription the figures are labelled API-equivalent value, never "saved",
  * no transcripts at all degrades to a stated caveat rather than a zero.

Run: python3 tests/test_cost.py
"""
import atexit
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Hermetic: point cost.py at a temp Claude settings file BEFORE importing it (the path is
# read at import), so no test ever reads the real ~/.claude/settings.json.
SETTINGS = os.path.join(tempfile.mkdtemp(prefix="igorlm-test-"), "settings.json")
with open(SETTINGS, "w") as _f:
    json.dump({"cleanupPeriodDays": 30}, _f)
os.environ["IGORLM_CLAUDE_SETTINGS"] = SETTINGS
# Nothing this suite runs may open a real browser (the one opener obeys this).
os.environ["IGORLM_NO_OPEN"] = "1"
atexit.register(shutil.rmtree, os.path.dirname(SETTINGS), True)
from igorlm import cost


def write_transcript(root, name, rows):
    os.makedirs(root, exist_ok=True)
    p = os.path.join(root, name)
    with open(p, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return p


def msg(model, ts, inp=0, out=0, think=0, cread=0, c1h=0, c5m=0):
    return {"timestamp": ts, "message": {"model": model, "usage": {
        "input_tokens": inp, "output_tokens": out,
        "output_tokens_details": {"thinking_tokens": think},
        "cache_read_input_tokens": cread,
        "cache_creation": {"ephemeral_1h_input_tokens": c1h,
                           "ephemeral_5m_input_tokens": c5m}}}}


def iso(days_ago=0):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - days_ago * 86400))


def ledger_row(ts, avoided=0, ms=0, ok=True, tool="digest"):
    return {"ts": ts, "tool": tool, "source_bytes": 0, "prompt_tokens": 0,
            "completion_tokens": 0, "returned_chars": 0,
            "est_claude_tokens_avoided": avoided, "ms": ms, "note": "", "ok": ok}


def write_ledger(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ---- pricing config --------------------------------------------------------------

def pricing_defaults_are_dated_and_complete():
    with tempfile.TemporaryDirectory() as d:
        p = cost.load_pricing(os.path.join(d, "absent.toml"))
    assert p["billing"] in ("subscription", "api")
    assert p["rates_asof"], "defaults must carry the date the rates were captured"
    for m in ("claude-opus-5", "claude-fable-5-1", "claude-sonnet-5"):
        assert p["rates"][m]["input"] > 0 and p["rates"][m]["output"] > 0, m
    assert p["cache"]["read"] == 0.10 and p["cache"]["write_5m"] == 1.25 \
        and p["cache"]["write_1h"] == 2.00, p["cache"]
    assert p["local"]["gpu_watts"] > 0 and p["local"]["usd_per_kwh"] > 0


def pricing_file_overrides_defaults_and_bad_values_are_refused():
    with tempfile.TemporaryDirectory() as d:
        good = os.path.join(d, "p.toml")
        with open(good, "w") as f:
            f.write('billing = "api"\nrates_asof = "2026-01-01"\n'
                    '[rates.claude-opus-5]\ninput = 9.0\noutput = 45.0\n'
                    '[local]\ngpu_watts = 200\nusd_per_kwh = 0.30\n')
        p = cost.load_pricing(good)
        assert p["billing"] == "api" and p["rates"]["claude-opus-5"]["input"] == 9.0
        assert p["local"]["gpu_watts"] == 200
        assert p["rates"]["claude-sonnet-5"]["input"] > 0, "unlisted models keep defaults"

        for body, why in [('billing = "vibes"\n', "unknown billing mode"),
                          ('[rates.claude-opus-5]\ninput = -1\noutput = 5\n', "negative rate"),
                          ('[cache]\nread = -0.5\n', "negative cache multiplier")]:
            bad = os.path.join(d, "bad.toml")
            open(bad, "w").write(body)
            try:
                cost.load_pricing(bad)
            except cost.PricingError:
                continue
            raise AssertionError(f"should have been refused: {why}")


# ---- the arithmetic --------------------------------------------------------------

def cache_aware_pricing_matches_hand_computed_totals():
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [
            msg("claude-opus-5", iso(0), inp=1_000_000, out=1_000_000,
                cread=10_000_000, c1h=1_000_000, c5m=1_000_000)])
        u = cost.scan_claude_usage(roots=[os.path.join(d, "projects")],
                                   index_path=os.path.join(d, "idx.json"))
        p = cost.load_pricing(os.path.join(d, "absent.toml"))
        priced = cost.price_claude(u, p)
        # opus-5 at $5 in / $25 out: 1M input = 5; 1M output = 25; 10M cache read at
        # 0.10x = 5; 1M 1h write at 2.0x = 10; 1M 5m write at 1.25x = 6.25  => 51.25
        assert abs(priced["total"] - 51.25) < 1e-6, priced
        assert not priced["unpriced"], priced["unpriced"]


def unknown_model_is_reported_not_silently_free():
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [msg("claude-mystery-9", iso(0), inp=500_000)])
        u = cost.scan_claude_usage(roots=[os.path.join(d, "projects")],
                                   index_path=os.path.join(d, "idx.json"))
        priced = cost.price_claude(u, cost.load_pricing(os.path.join(d, "absent.toml")))
        assert "claude-mystery-9" in priced["unpriced"], priced
        assert priced["unpriced"]["claude-mystery-9"] > 0, "must report the token volume it could not price"


def reread_factor_is_measured_from_the_hosts_own_transcripts():
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [
            msg("claude-opus-5", iso(0), cread=1_000_000, c1h=100_000)])
        u = cost.scan_claude_usage(roots=[os.path.join(d, "projects")],
                                   index_path=os.path.join(d, "idx.json"))
        assert abs(cost.reread_factor(u) - 10.0) < 1e-9, cost.reread_factor(u)


# ---- incremental index -----------------------------------------------------------

def scan_is_incremental_and_picks_up_appended_rows():
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        idx = os.path.join(d, "idx.json")
        write_transcript(root, "s.jsonl", [msg("claude-opus-5", iso(0), out=100)])
        first = cost.scan_claude_usage(roots=[os.path.join(d, "projects")], index_path=idx)
        assert first["models"]["claude-opus-5"]["output"] == 100
        assert os.path.exists(idx), "the index must be persisted"
        write_transcript(root, "s.jsonl", [msg("claude-opus-5", iso(0), out=40)])
        second = cost.scan_claude_usage(roots=[os.path.join(d, "projects")], index_path=idx)
        assert second["models"]["claude-opus-5"]["output"] == 140, second["models"]
        saved = json.load(open(idx))
        entry = next(iter(saved["files"].values()))
        assert entry["offset"] == os.path.getsize(os.path.join(root, "s.jsonl")), \
            "the index must remember how far it read, so a rescan only reads new bytes"


# ---- windows ---------------------------------------------------------------------

def a_window_applies_to_both_sources_alike():
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [msg("claude-opus-5", iso(0), out=10),
                                           msg("claude-opus-5", iso(9), out=1000)])
        led = os.path.join(d, "ledger.jsonl")
        write_ledger(led, [ledger_row(time.time(), avoided=7),
                           ledger_row(time.time() - 9 * 86400, avoided=9999)])
        u = cost.scan_claude_usage(roots=[os.path.join(d, "projects")],
                                   index_path=os.path.join(d, "idx.json"), days=1)
        l = cost.ledger_totals(path=led, days=1)
        assert u["models"]["claude-opus-5"]["output"] == 10, u["models"]
        assert l["avoided"] == 7, l
        u_all = cost.scan_claude_usage(roots=[os.path.join(d, "projects")],
                                       index_path=os.path.join(d, "idx.json"))
        assert u_all["models"]["claude-opus-5"]["output"] == 1010, u_all["models"]


# ---- the report -----------------------------------------------------------------

def subscription_mode_never_claims_dollars_were_saved():
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [msg("claude-opus-5", iso(0), cread=1_000_000, c1h=100_000)])
        led = os.path.join(d, "ledger.jsonl")
        write_ledger(led, [ledger_row(time.time(), avoided=500_000, ms=60_000)])
        pfile = os.path.join(d, "p.toml")
        open(pfile, "w").write('billing = "subscription"\n')
        out = cost.report(days=30, roots=[os.path.join(d, "projects")],
                          index_path=os.path.join(d, "idx.json"),
                          ledger_path=led, pricing_path=pfile)
        assert "API-equivalent" in out, out
        assert "saved" not in out.lower(), f"subscription mode must not claim savings:\n{out}"
        assert "rates as of" in out.lower(), "the report must date its rates"
        assert "30-day" in out or "30 day" in out or "last 30" in out.lower(), out


def api_mode_reports_real_dollars_and_the_net():
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [msg("claude-opus-5", iso(0), cread=1_000_000, c1h=100_000)])
        led = os.path.join(d, "ledger.jsonl")
        write_ledger(led, [ledger_row(time.time(), avoided=500_000, ms=3_600_000)])
        pfile = os.path.join(d, "p.toml")
        open(pfile, "w").write('billing = "api"\n')
        data = cost.report_data(days=30, roots=[os.path.join(d, "projects")],
                                index_path=os.path.join(d, "idx.json"),
                                ledger_path=led, pricing_path=pfile)
        assert data["claude_usd"] > 0 and data["offset_usd"] > 0
        # one GPU-hour at the default 140 W and $0.15/kWh = 0.021
        assert abs(data["igorlm_usd"] - 0.021) < 1e-6, data["igorlm_usd"]
        assert abs(data["net_usd"] - (data["offset_usd"] - data["igorlm_usd"])) < 1e-9
        assert data["reread_factor"] > 1


def no_transcripts_degrades_to_ledger_only_and_says_so():
    with tempfile.TemporaryDirectory() as d:
        led = os.path.join(d, "ledger.jsonl")
        write_ledger(led, [ledger_row(time.time(), avoided=1000, ms=1000)])
        out = cost.report(days=30, roots=[os.path.join(d, "does-not-exist")],
                          index_path=os.path.join(d, "idx.json"),
                          ledger_path=led, pricing_path=os.path.join(d, "absent.toml"))
        assert "no Claude transcripts" in out or "transcripts" in out.lower(), out
        low = out.lower()
        assert "cannot" in low or "unknown" in low or "no claude" in low, \
            f"must state the caveat rather than implying zero spend:\n{out}"


def all_time_is_labelled_not_none():
    """`--all` passes days=None; the report must say so in words, not print "last None
    days" / "None-day window" (seen on the first real run)."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [msg("claude-opus-5", iso(0), cread=1_000, c1h=100)])
        led = os.path.join(d, "ledger.jsonl")
        write_ledger(led, [ledger_row(time.time(), avoided=10, ms=10)])
        out = cost.report(days=None, roots=[os.path.join(d, "projects")],
                          index_path=os.path.join(d, "idx.json"), ledger_path=led,
                          pricing_path=os.path.join(d, "absent.toml"))
        assert "None" not in out, f"'None' must never reach the reader:\n{out}"
        assert "all time" in out.lower(), out


def an_unpriced_model_with_no_tokens_is_not_warned_about():
    """Claude Code writes <synthetic> rows whose usage block is all zeros. Warning that
    0 tokens could not be priced is noise that undermines the warnings that matter."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [msg("<synthetic>", iso(0)),
                                           msg("claude-opus-5", iso(0), out=10)])
        u = cost.scan_claude_usage(roots=[os.path.join(d, "projects")],
                                   index_path=os.path.join(d, "idx.json"))
        priced = cost.price_claude(u, cost.load_pricing(os.path.join(d, "absent.toml")))
        assert "<synthetic>" not in priced["unpriced"], priced["unpriced"]
        out = cost.report(days=None, roots=[os.path.join(d, "projects")],
                          index_path=os.path.join(d, "idx.json"),
                          ledger_path=os.path.join(d, "nonexistent.jsonl"),
                          pricing_path=os.path.join(d, "absent.toml"))
        assert "<synthetic>" not in out, out


# ---- pricing correctness (bug_cost_accounting Phase 1) --------------------------------

def write_text(path, body):
    with open(path, "w") as f:
        f.write(body)


def counters(inp=0, out=0, cread=0, c1h=0, c5m=0, **extra):
    """A per-model counter block shaped like scan_claude_usage's `models` values."""
    c = {"msgs": 1, "input": inp, "output": out, "thinking": 0, "cache_read": cread,
         "cache_1h": c1h, "cache_5m": c5m}
    c.update(extra)
    return c


def absent_pricing():
    with tempfile.TemporaryDirectory() as d:
        return cost.load_pricing(os.path.join(d, "absent.toml"))


def each_model_reads_cache_at_its_own_multiplier():
    """RT-05 (D4): one flat 0.10 cache-read multiplier mispriced fable-5-1 (0.025) and
    opus-5-5 (0.05). The same token mix must price differently per model."""
    same = counters(inp=1_000_000, out=1_000_000, cread=10_000_000, c1h=1_000_000,
                    c5m=1_000_000)
    usage = {"models": {m: dict(same) for m in
                        ("claude-fable-5-1", "claude-opus-5-5", "claude-opus-5")}}
    priced = cost.price_claude(usage, absent_pricing())
    # fable-5-1 $10/$50: 10 + 50 + 10M read x 10 x 0.025 = 2.5 + 1h 20 + 5m 12.5 = 95.00
    # opus-5-5   $4/$20:  4 + 20 + 10M read x 4 x 0.05  = 2.0 + 1h  8 + 5m  5.0 = 39.00
    # opus-5     $5/$25:  5 + 25 + 10M read x 5 x 0.10  = 5.0 + 1h 10 + 5m 6.25 = 51.25
    want = {"claude-fable-5-1": 95.0, "claude-opus-5-5": 39.0, "claude-opus-5": 51.25}
    for m, usd in want.items():
        assert abs(priced["per_model"][m] - usd) < 1e-6, (m, priced["per_model"])
    assert abs(priced["total"] - 185.25) < 1e-6, priced["total"]


def opus_5_5_is_in_the_default_rate_table():
    """RT-06 (D1a): opus-5-5 was 85% of October's true spend and had no rate, so it was
    dropped from the total. It must be in DEFAULTS at $4/$20 and price, not go unpriced."""
    p = absent_pricing()
    assert p["rates"]["claude-opus-5-5"]["input"] == 4.0, p["rates"].get("claude-opus-5-5")
    assert p["rates"]["claude-opus-5-5"]["output"] == 20.0
    assert p["rates_asof"] == "2026-10-06", p["rates_asof"]
    for m, (i, o) in {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}.items():
        assert (p["rates"][m]["input"], p["rates"][m]["output"]) == (i, o), m
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [msg("claude-opus-5-5", iso(0), inp=1_000_000,
                                               out=1_000_000)])
        u = cost.scan_claude_usage(roots=[os.path.join(d, "projects")],
                                   index_path=os.path.join(d, "idx.json"))
    priced = cost.price_claude(u, p)
    assert not priced["unpriced"], priced["unpriced"]
    assert abs(priced["total"] - 24.0) < 1e-6, priced


def a_dated_model_id_prices_at_its_undated_rate():
    """RT-07 (D6a): `claude-haiku-4-5-20251001` is the haiku-4-5 rate with a date suffix.
    Exact-match lookup left it unpriced; it must price, and report under the canonical id."""
    usage = {"models": {"claude-haiku-4-5-20251001": counters(inp=1_000_000, out=1_000_000)}}
    priced = cost.price_claude(usage, absent_pricing())
    assert "claude-haiku-4-5-20251001" not in priced["unpriced"], priced["unpriced"]
    assert set(priced["per_model"]) == {"claude-haiku-4-5"}, priced["per_model"]
    assert abs(priced["total"] - 6.0) < 1e-6, priced["total"]       # $1 in + $5 out
    nothing = cost.price_claude({"models": {"claude-nope-1-20991231": counters(inp=5)}},
                                absent_pricing())
    assert "claude-nope-1-20991231" in nothing["unpriced"], nothing   # EC-11: raw id kept


def amplification_uses_the_offset_models_own_read_rate():
    """RT-10 (D7): amplification = write_1h + factor x read_mult(offset model). The global
    0.10 overstated an opus-5-5 window by (0.10 - 0.05) x factor. report_data and monthly
    must agree, because they share one helper."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [
            msg("claude-opus-5-5", iso(0), cread=1_000_000, c1h=100_000)])   # factor 10
        led = os.path.join(d, "ledger.jsonl")
        write_ledger(led, [ledger_row(time.time(), avoided=500_000)])
        kw = {"roots": [os.path.join(d, "projects")], "index_path": os.path.join(d, "idx.json"),
              "ledger_path": led, "pricing_path": os.path.join(d, "absent.toml")}
        data = cost.report_data(days=30, **kw)
        months = cost.monthly(**kw)
    assert data["offset_model"] == "claude-opus-5-5", data["offset_model"]
    assert abs(data["amplification"] - (2.0 + 10.0 * 0.05)) < 1e-9, data["amplification"]
    want = 500_000 * 4.0 * 2.5 / 1e6
    assert abs(data["offset_usd"] - want) < 1e-9, (data["offset_usd"], want)
    this_month = [m for m in months if m["month"] == time.strftime("%Y-%m")]
    assert this_month and abs(this_month[0]["offset_usd"] - want) < 1e-9, months


def fast_speed_doubles_every_token_class():
    """RT-11 (pricing half, FR-3): a response served at speed "fast" costs speed.fast (2.0)
    x the model's base rates, cache classes included. Identical tokens at standard speed
    are the control."""
    tok = {"msgs": 1, "input": 100_000, "output": 50_000, "thinking": 0,
           "cache_read": 1_000_000, "cache_1h": 10_000, "cache_5m": 20_000}
    base = {"model": "claude-opus-5-5", "kind": "main", "project": "p", "session": "s",
            "workflow": "", "tier": "standard", "geo": ""}
    usage = {"models": {"claude-opus-5-5": {k: 2 * v for k, v in tok.items()}},
             "groups": [dict(base, speed="standard", **tok), dict(base, speed="fast", **tok)]}
    priced = cost.price_claude(usage, absent_pricing())
    one = (100_000 * 4 + 50_000 * 20 + 1_000_000 * 4 * 0.05 + 10_000 * 4 * 2.0
           + 20_000 * 4 * 1.25) / 1e6
    assert abs(priced["total"] - 3 * one) < 1e-9, (priced["total"], one)
    assert abs(priced["per_kind"]["main"] - 3 * one) < 1e-9, priced["per_kind"]


def an_unpriced_dominant_model_caveats_the_offset():
    """RT-15 (D1d, data half): when most usage is on a model with no rate, the offset was
    priced at whatever small model DID have a rate, with nothing said. It must carry a
    caveat naming that model, and the unpriced share must be reported."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [
            msg("claude-mystery-9", iso(0), inp=9_000_000, cread=50_000_000, c1h=1_000_000),
            msg("claude-opus-5", iso(0), out=1_000)])
        led = os.path.join(d, "ledger.jsonl")
        write_ledger(led, [ledger_row(time.time(), avoided=100_000)])
        data = cost.report_data(days=30, roots=[os.path.join(d, "projects")],
                                index_path=os.path.join(d, "idx.json"), ledger_path=led,
                                pricing_path=os.path.join(d, "absent.toml"))
    assert data["offset_model"] == "claude-opus-5", data["offset_model"]
    assert data["offset_basis"] == "dominant", data["offset_basis"]
    cav = data["offset_caveat"] or ""
    assert "claude-opus-5" in cav and "understated" in cav, cav
    assert data["unpriced_share"] > 0.99, data["unpriced_share"]


def a_window_with_no_spend_prices_the_offset_at_a_named_fallback():
    """EC-23: ledger calls but no Claude usage -> the offset uses FALLBACK_OFFSET_MODEL and
    says so (offset_basis "fallback"), rather than an unnamed hardcoded rate."""
    with tempfile.TemporaryDirectory() as d:
        led = os.path.join(d, "ledger.jsonl")
        write_ledger(led, [ledger_row(time.time(), avoided=1_000_000)])
        data = cost.report_data(days=30, roots=[os.path.join(d, "none")],
                                index_path=os.path.join(d, "idx.json"), ledger_path=led,
                                pricing_path=os.path.join(d, "absent.toml"))
    assert data["offset_basis"] == "fallback", data.get("offset_basis")
    assert data["offset_model"] == cost.FALLBACK_OFFSET_MODEL == "claude-opus-5-5"
    assert abs(data["offset_usd"] - 4.0) < 1e-9, data["offset_usd"]   # 1M x $4 x amp 1.0


def a_rate_table_missing_output_is_refused_by_name():
    """RT-22 (D11): `input` without `output` used to load, then KeyError deep in pricing."""
    with tempfile.TemporaryDirectory() as d:
        bad = os.path.join(d, "p.toml")
        write_text(bad, '[rates.claude-new]\ninput = 1\n')
        try:
            cost.load_pricing(bad)
        except cost.PricingError as e:
            assert "rates.claude-new.output" in str(e), str(e)
            return
    raise AssertionError("a partial rate table must raise PricingError, not load")


def pricing_file_sets_cache_read_and_speed_and_old_files_still_load():
    """T-09 (FR-1/2/20, EC-19): per-model cache_read and [speed] fast override; a file in
    the old format (no cache_read, no [speed]) loads with the new defaults filled in; a
    negative cache_read or speed.fast is refused by name."""
    with tempfile.TemporaryDirectory() as d:
        new = os.path.join(d, "new.toml")
        write_text(new, '[rates.claude-opus-5]\ninput = 5\noutput = 25\ncache_read = 0.07\n'
                             '[speed]\nfast = 3.0\n')
        p = cost.load_pricing(new)
        assert p["rates"]["claude-opus-5"]["cache_read"] == 0.07, p["rates"]["claude-opus-5"]
        assert p["speed"]["fast"] == 3.0, p["speed"]
        old = os.path.join(d, "old.toml")
        write_text(old, 'billing = "api"\n[rates.claude-opus-5]\ninput = 5.0\n'
                             'output = 25.0\n[cache]\nread = 0.10\n')
        q = cost.load_pricing(old)
        assert q["speed"]["fast"] == 2.0, q["speed"]
        assert q["rates"]["claude-opus-5-5"]["cache_read"] == 0.05, q["rates"]["claude-opus-5-5"]
        assert q["rates"]["claude-fable-5-1"]["cache_read"] == 0.025
        assert "cache_read" not in q["rates"]["claude-opus-5"], "falls back to [cache] read"
        for body, key in [('[rates.claude-opus-5]\ninput = 5\noutput = 25\ncache_read = -1\n',
                           "rates.claude-opus-5.cache_read"),
                          ('[speed]\nfast = -2\n', "speed.fast")]:
            bad = os.path.join(d, "bad.toml")
            write_text(bad, body)
            try:
                cost.load_pricing(bad)
            except cost.PricingError as e:
                assert key in str(e), (key, str(e))
                continue
            raise AssertionError(f"should have been refused: {key}")


def unpriced_web_searches_are_counted_not_free():
    """T-13 (price level, FR-19): server-side web searches bill per request, which the
    token table cannot price. They are reported as an unpriced count, never as $0."""
    usage = {"models": {"claude-opus-5-5": counters(out=10, web_search=3, web_fetch=2)}}
    priced = cost.price_claude(usage, absent_pricing())
    assert priced["unpriced_web_searches"] == 3, priced


# ---- report data and views (bug_cost_accounting Phase 4) -------------------------------

def report_data_and_monthly_keep_old_keys_and_add_new_ones():
    """T-07 (FR-14): consumers (server.py's cost_report, `--json` users) read these keys;
    none may disappear, the new ones must exist, and all of it must be JSON as-is."""
    old_rd = {"window_days", "billing", "rates_asof", "transcripts_found", "claude_usd",
              "per_model", "unpriced", "usage", "reread_factor", "amplification",
              "offset_model", "offset_usd", "igorlm_usd", "net_usd", "offset_pct", "ledger",
              "gpu_hours"}
    new_rd = {"per_kind", "per_project", "unpriced_share", "offset_basis", "offset_caveat",
              "scan_stats", "caveats", "warnings"}
    old_m = {"month", "claude_usd", "per_model", "offset_usd", "igorlm_usd", "net_usd",
             "calls", "avoided", "reread_factor", "share_pct"}
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [msg("claude-opus-5-5", iso(0), out=10, c1h=10)])
        led = os.path.join(d, "ledger.jsonl")
        write_ledger(led, [ledger_row(time.time(), avoided=10)])
        kw = {"roots": [os.path.join(d, "projects")], "index_path": os.path.join(d, "idx.json"),
              "ledger_path": led, "pricing_path": os.path.join(d, "absent.toml")}
        data = cost.report_data(days=30, **kw)
        months = cost.monthly(**kw)
        usage = cost.scan_claude_usage(roots=kw["roots"], index_path=kw["index_path"])
    assert old_rd | new_rd <= set(data), sorted((old_rd | new_rd) - set(data))
    assert months and all(old_m | {"per_kind", "unpriced", "offset_model"} <= set(m)
                          for m in months), months
    assert {"models", "files", "days", "transcripts_found", "window_days", "groups",
            "by_kind", "by_project", "stats"} <= set(usage), sorted(usage)
    json.dumps(data)            # no default=: every value must already be JSON
    json.dumps(months)


def unpriced_web_searches_get_a_terminal_line():
    """T-13 (terminal, FR-19)."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        row = msg("claude-opus-5-5", iso(0), out=10)
        row["message"]["usage"]["server_tool_use"] = {"web_search_requests": 4,
                                                      "web_fetch_requests": 0}
        write_transcript(root, "s.jsonl", [row])
        kw = {"roots": [os.path.join(d, "projects")], "index_path": os.path.join(d, "idx.json"),
              "ledger_path": os.path.join(d, "none.jsonl"),
              "pricing_path": os.path.join(d, "absent.toml")}
        data = cost.report_data(days=30, **kw)
        out = cost.report(days=30, color=False, **kw)
    assert data["unpriced_web_searches"] == 4, data["unpriced_web_searches"]
    line = [l for l in out.splitlines() if "web search" in l]
    assert line and "4" in line[0] and "not priced" in line[0], out


def the_unpriced_offset_caveat_shows_in_both_views():
    """RT-15 (views): the offset must never be presented as complete while most usage is
    unpriced — both the terminal and the HTML carry the caveat and name the model used."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        write_transcript(root, "s.jsonl", [
            msg("claude-mystery-9", iso(0), inp=9_000_000, cread=50_000_000, c1h=1_000_000),
            msg("claude-opus-5", iso(0), out=1_000)])
        led = os.path.join(d, "ledger.jsonl")
        write_ledger(led, [ledger_row(time.time(), avoided=100_000)])
        kw = {"roots": [os.path.join(d, "projects")], "index_path": os.path.join(d, "idx.json"),
              "ledger_path": led, "pricing_path": os.path.join(d, "absent.toml")}
        text = " ".join(cost.report(days=30, color=False, **kw).split())
        html = cost.render_html(days=30, **kw)
    for view, body in (("terminal", text), ("html", html)):
        assert "understated" in body and "priced at claude-opus-5" in body, (view, body)
        assert "claude-mystery-9" in body, (view, body)


TESTS = [pricing_defaults_are_dated_and_complete,
         pricing_file_overrides_defaults_and_bad_values_are_refused,
         cache_aware_pricing_matches_hand_computed_totals,
         unknown_model_is_reported_not_silently_free,
         reread_factor_is_measured_from_the_hosts_own_transcripts,
         scan_is_incremental_and_picks_up_appended_rows,
         a_window_applies_to_both_sources_alike,
         subscription_mode_never_claims_dollars_were_saved,
         api_mode_reports_real_dollars_and_the_net,
         no_transcripts_degrades_to_ledger_only_and_says_so,
         all_time_is_labelled_not_none,
         an_unpriced_model_with_no_tokens_is_not_warned_about,
         each_model_reads_cache_at_its_own_multiplier,
         opus_5_5_is_in_the_default_rate_table,
         a_dated_model_id_prices_at_its_undated_rate,
         amplification_uses_the_offset_models_own_read_rate,
         fast_speed_doubles_every_token_class,
         an_unpriced_dominant_model_caveats_the_offset,
         a_window_with_no_spend_prices_the_offset_at_a_named_fallback,
         a_rate_table_missing_output_is_refused_by_name,
         pricing_file_sets_cache_read_and_speed_and_old_files_still_load,
         unpriced_web_searches_are_counted_not_free,
         report_data_and_monthly_keep_old_keys_and_add_new_ones,
         unpriced_web_searches_get_a_terminal_line,
         the_unpriced_offset_caveat_shows_in_both_views]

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
