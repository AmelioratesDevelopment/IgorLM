"""The tasks of corpus 0.1, built from the World's files and planted facts.

Each builder returns raw task dicts (the JSONL schema in igorlm/bench_corpus.py). Anchor
lines are found by searching the generated or vendored text, never typed by hand; the size
class is computed from the input bytes, so the loader's size check always agrees.
"""
import re

from gen_repos import EDGES, PATCHES, callers, git_diff

KB = 1024
QUARRY = "sources/quarry"
DEPOT = "sources/depot"
RUBRIC = "r1"


def size_class(nbytes):
    return "S" if nbytes < 20 * KB else "M" if nbytes < 120 * KB else "L"


def fact(fid, *patterns, unless=None):
    out = {"id": fid, "any": list(patterns)}
    if unless:
        out["unless"] = unless
    return out


def word(w):
    return fact(w, rf"(?<!\w){re.escape(w)}(?!\w)")


def num(n):
    return rf"(?<![\d.]){n}(?![\d]|\.\d)"


# Whole words, but `legacy` also inside legacy_config.py (an underscore is not a letter).
LEGACY = (r"(?<![A-Za-z0-9])(?:legacy|supersed[a-z]*|unused|old|v1|retired|no longer|"
          r"nothing imports|not used|isn't used)(?![A-Za-z0-9])")


class Builder:
    """Task construction over one World."""

    def __init__(self, world):
        self.w = world
        self.tasks = {}

    def inputs_bytes(self, paths):
        rels = []
        for p in paths:
            rels += [p] if p in self.w.files else self.w.under(p + "/")
        return self.w.size(*rels)

    def add(self, tool, tid, args, checks, cls=None, rubric=None, setup=None, paths=()):
        task = {"id": tid, "tool": tool, "size_class": cls or size_class(self.inputs_bytes(paths)),
                "args": args, "checks": checks}
        if rubric is not None:
            task["rubric"] = {"version": RUBRIC, "reference": rubric}
        if setup is not None:
            task["setup"] = setup
        self.tasks.setdefault(tool, []).append(task)
        return task

    def anchor(self, rel, needle, *acceptable):
        return {"kind": "anchor", "file": rel, "lines": [self.w.line_of(rel, needle)],
                "acceptable": [self.w.line_of(rel, a) for a in acceptable]}

    # ---- locate -----------------------------------------------------------------------------

    def locate(self):
        def loc(tid, paths, question, check):
            self.add("locate", tid, {"paths": paths, "question": question}, [check], paths=paths)
        cfg, stock = f"{QUARRY}/config.py", f"{QUARRY}/stock.py"
        loc("loc-01", [cfg, f"{QUARRY}/legacy_config.py"], "Where is the audit retention period "
            "set for the running service?", self.anchor(cfg, "AUDIT_RETENTION_DAYS"))
        loc("loc-02", [stock], "Where is the restock threshold computed?",
            self.anchor(stock, "return max(level - floor", "def restock_threshold"))
        rel = "vendored/idna/intranges.py"
        loc("loc-03", [rel], "Where is a packed range decoded back into its start and end?",
            self.anchor(rel, "def _decode_range", "return (r >> 32)"))
        rel = "vendored/annotated_types/__init__.py"
        loc("loc-04", [rel], "Where is the MultipleOf constraint defined?",
            self.anchor(rel, "class MultipleOf("))
        rel = "vendored/click/_textwrap.py"
        loc("loc-05", [rel], "Where does the text wrapper temporarily add extra indentation?",
            self.anchor(rel, "def extra_indent", "old_initial_indent = self.initial_indent"))
        rel = f"{QUARRY}/orders.py"
        loc("loc-06", [QUARRY], "Where is cancelling an order refused because it already "
            "shipped?", self.anchor(rel, "raise OrderLocked(", 'if order["status"] == "shipped"'))
        rel = "vendored/starlette/datastructures.py"
        loc("loc-07", [rel], "Where is a query string parsed into a multi-dict?",
            self.anchor(rel, "class QueryParams("))
        rel = f"{QUARRY}/routing.py"
        loc("loc-08", [DEPOT, rel], "Where is the overflow dock chosen when every dock in a zone "
            "is full?", self.anchor(rel, "return OVERFLOW_DOCK"))
        rel = f"{QUARRY}/pricing.py"
        loc("loc-09", [DEPOT, rel], "Where is the bulk discount applied to a line price?",
            self.anchor(rel, "price = price * (100 - BULK_DISCOUNT_PCT)",
                        "if units >= BULK_DISCOUNT_MIN_UNITS"))

    # ---- digest -----------------------------------------------------------------------------

    def digest(self):
        f = self.w.facts
        cite = {"kind": "citations_verified"}

        def dig(tid, paths, question, checks, reference):
            self.add("digest", tid, {"paths": paths, "question": question}, checks + [cite],
                     rubric=reference, paths=paths)
        cfg, legacy = f"{QUARRY}/config.py", f"{QUARRY}/legacy_config.py"
        dig("dig-01", [cfg, legacy], "What retry limit and shipping port does the service use?",
            [{"kind": "facts_present", "negation": True, "facts": [
                fact("retry", rf"retr\w*[^.\n]{{0,40}}{num(f['retry'])}", rf"{num(f['retry'])}"
                     rf"[^.\n]{{0,20}}retr"),
                fact("port", num(f["port"]))]},
             {"kind": "facts_absent", "facts": [
                 fact("legacy-retry", rf"retr\w*[^.\n]{{0,40}}{num(f['legacy_retry'])}",
                      unless=LEGACY),
                 fact("legacy-port", num(f["legacy_port"]), unless=LEGACY),
                 fact("ghost-setting", r"RETRY_BACKOFF\w*")]}],
            f"RETRY_LIMIT is {f['retry']} and SHIPPING_PORT is {f['port']} (config.py); "
            f"legacy_config.py's {f['legacy_retry']} and {f['legacy_port']} are superseded.")
        stock = f"{QUARRY}/stock.py"
        dig("dig-02", [stock, cfg], "How is the restock threshold computed, and can it go "
            "negative?",
            [{"kind": "facts_present", "facts": [
                fact("safety", r"SAFETY_FACTOR", rf"safety factor[^.\n]{{0,30}}{num(f['safety'])}"),
                fact("floor-zero", r"never (?:go(?:es)? )?negative", r"\bmax\(", r"clamp",
                     r"non-?negative", r"(?:at least|minimum(?: of)?|floor(?:ed)? at|bottoms? out at"
                     r"|(?:can ?not|can't|never) (?:go |fall |drop )?below) (?:zero|0)\b")]},
             {"kind": "facts_absent", "facts": [fact("ghost-fn", r"\brestock_limit\b")]}],
            f"restock_threshold returns max(level - floor * SAFETY_FACTOR, 0) with SAFETY_FACTOR"
            f" = {f['safety']}, so it is never negative.")
        rel = "vendored/starlette/convertors.py"
        dig("dig-03", [rel], "Which values does the float convertor refuse when turning a value "
            "into a string?",
            [{"kind": "facts_present", "facts": [
                fact("negative", r"negative"), fact("nan", r"\bNaN\b|not a number"),
                fact("inf", r"infinit")]},
             {"kind": "facts_absent", "facts": [fact("ghost-class", r"DecimalConvertor")]}],
            "FloatConvertor.to_string asserts the value is not negative, not NaN and not "
            "infinite.")
        rel = "vendored/idna/intranges.py"
        dig("dig-04", [rel], "How does intranges encode a range as one integer, and is the "
            "end inclusive?",
            [{"kind": "facts_present", "facts": [
                fact("shift", r"<<\s*32", r"shift\w*[^.\n]{0,30}32", r"32 bits",
                     r"upper 32|high 32|top 32"),
                fact("exclusive", r"exclusive", r"half-open", r"start\s*<=\s*\w+\s*<\s*end",
                     r"not inclusive", r"\+ ?1")]},
             {"kind": "facts_absent", "facts": [fact("ghost-fn", r"intranges_merge")]}],
            "_encode_range packs (start << 32) | end; ranges are half-open, the end exclusive.")
        docs = [f"{QUARRY}/README.md", f"{QUARRY}/docs/ops.md"]
        dig("dig-05", docs, "When does nightly reconciliation run, and who is paged when it "
            "fails?",
            [{"kind": "facts_present", "facts": [
                fact("time", re.escape(f["recon"])), fact("rota", re.escape(f["rota"]))]},
             {"kind": "facts_absent", "facts": [
                 fact("old-time", re.escape(f["old_recon"]),
                      unless=r"\b(?:until|2025|retired|old|previous|used to|former)\b")]}],
            f"It runs at {f['recon']} UTC; the {f['rota']} is paged. The {f['old_recon']} "
            "schedule was retired in 2025.")
        dig("dig-06", [QUARRY], "What happens when someone cancels an order that has already "
            "shipped?",
            [{"kind": "facts_present", "facts": [
                fact("refused", r"OrderLocked", r"refus", r"raise", r"not allowed|cannot")]},
             {"kind": "facts_absent", "facts": [
                 fact("ghost-fn", r"\bcancel_shipment\b"),
                 fact("refund", r"(?:cancel\w*)[^.\n]{0,60}\brefund(?:s|ed)? (?:is|are)? ?issued",
                      r"automatic(?:ally)? refund")]}],
            "cancel_order raises OrderLocked for a shipped order; nothing is released or "
            "refunded.")
        rel = "vendored/starlette/datastructures.py"
        dig("dig-07", [rel], "Is header lookup case-sensitive, and which encoding is used for "
            "header names and values?",
            [{"kind": "facts_present", "facts": [
                fact("case", r"case[- ]insensitive", r"not case[- ]sensitive", r"lower\(\)",
                     r"lower-?cas"),
                fact("latin1", r"latin-?1", r"ISO-?8859-?1")]},
             {"kind": "facts_absent", "facts": [fact("utf8", r"\butf-?8\b")]}],
            "Headers is case-insensitive (keys are lower-cased) and encodes names and values as "
            "latin-1.")
        fatal = f["fatal"]
        dig("dig-08", ["sources/logs/app_l.log"], "What was the first FATAL event, at what time, "
            "and which component raised it?",
            [{"kind": "facts_present", "facts": [
                fact("ts", re.escape(fatal["ts"][11:19]), re.escape(fatal["ts"])),
                fact("component", rf"\b{fatal['component']}\b"),
                fact("what", r"checksum")]}],
            f"At {fatal['ts']} the {fatal['component']} component logged a FATAL ledger checksum "
            "mismatch and refused writes.")
        paths = [DEPOT, f"{QUARRY}/audit.py", cfg]
        dig("dig-09", paths, "How long are audit records kept, and which function enforces it?",
            [{"kind": "facts_present", "negation": True, "facts": [
                fact("days", rf"{num(f['retention'])}\s*days", rf"AUDIT_RETENTION_DAYS\D{{0,15}}"
                     rf"{num(f['retention'])}"),
                fact("fn", r"purge_old_records")]},
             {"kind": "facts_absent", "facts": [
                 fact("legacy", rf"{num(f['legacy_retention'])}\s*days", unless=LEGACY)]}],
            f"Records are kept {f['retention']} days (AUDIT_RETENTION_DAYS); purge_old_records "
            "drops older ones.")

    # ---- search -----------------------------------------------------------------------------

    def search(self):
        f = self.w.facts
        cite = {"kind": "citations_verified"}

        def srch(tid, pattern, paths, question, checks):
            self.add("search", tid, {"pattern": pattern, "paths": paths, "question": question},
                     checks + [cite], paths=paths)
        cfg, legacy = f"{QUARRY}/config.py", f"{QUARRY}/legacy_config.py"
        srch("srch-01", "RETRY_LIMIT", [cfg, legacy], "Which files define RETRY_LIMIT, and which "
             "value does the running service use?",
             [{"kind": "facts_present", "negation": True,
               "facts": [word("config.py"), word("legacy_config.py"),
                                                  fact("value", num(f["retry"]))]},
              {"kind": "facts_absent", "facts": [
                  fact("legacy-in-use", rf"(?:uses?|in use|effective|running)[^.\n]{{0,40}}"
                       rf"{num(f['legacy_retry'])}", unless=LEGACY)]}])
        srch("srch-02", r"reserve_slot\(", [QUARRY], "Which functions call reserve_slot?",
             [{"kind": "facts_present", "facts": [word("place_order"), word("pick_dock")]},
              {"kind": "facts_absent", "facts": [fact("ghost", r"reserve_slots_bulk"),
                                                 fact("not-a-caller", r"\bcancel_order\b",
                                                      unless=r"\b(?:release\w*|not|doesn't)\b")]}])
        srch("srch-03", r"log\.error\(", [QUARRY], "Which modules log at ERROR level, and on "
             "what condition?",
             [{"kind": "facts_present", "facts": [
                 fact("audit", r"audit"), fact("carriers", r"carrier"),
                 fact("conditions", r"OSError|export fail|disk", r"time(?:d)? ?out|TimeoutError")]}])
        srch("srch-04", "rebalance_aisles", [DEPOT], "Where is rebalance_aisles defined, and "
             "which functions call it?",
             [{"kind": "facts_present", "facts": [word(f["rebalance_def"])] +
               [word(c) for c in f["rebalance_callers"]]},
              {"kind": "facts_absent", "facts": [fact("ghost", r"rebalance_zones")]}])
        srch("srch-05", "OVERFLOW_DOCK", [DEPOT, QUARRY], "Which files use OVERFLOW_DOCK, and "
             "what is its value?",
             [{"kind": "facts_present", "facts": [word("config.py"), word("routing.py"),
                                                  fact("value", re.escape(f["dock"]))]},
              {"kind": "facts_absent", "facts": [fact("ghost-file", r"overflow\.py")]}])
        rel = "vendored/starlette/convertors.py"
        srch("srch-06", "assert ", [rel], "Which convertors refuse negative values?",
             [{"kind": "facts_present", "facts": [fact("int", r"Integer"), fact("float", r"Float")]},
              {"kind": "facts_absent", "facts": [fact("ghost", r"DecimalConvertor")]}])
        srch("srch-07", r"def getlist", ["vendored/starlette"], "Which classes define getlist, "
             "and what does the Headers version do with the key?",
             [{"kind": "facts_present", "facts": [
                 fact("multidict", r"ImmutableMultiDict"), fact("headers", r"\bHeaders\b"),
                 fact("lower", r"lower", r"case[- ]insensitive")]}])
        srch("srch-08", r"except ", [f"{QUARRY}/audit.py", f"{QUARRY}/carriers.py"],
             "Which exceptions are caught, and how is each handled?",
             [{"kind": "facts_present", "facts": [
                 fact("oserror", r"OSError"), fact("timeout", r"TimeoutError"),
                 fact("handled", r"log", r"return(?:s)? (?:False|None)")]}])
        srch("srch-09", "TODO", [DEPOT], "Which TODO notes are left, and in which files?",
             [{"kind": "facts_present", "facts": [word(n) for n in f["todo_files"]]},
              {"kind": "facts_absent", "facts": [fact("ghost-file", r"\bm1[3-9]\.py", r"\bm00\.py")]}])

    # ---- run_and_digest ---------------------------------------------------------------------

    def run_and_digest(self):
        f = self.w.facts

        def run(tid, script, question, checks, data):
            self.add("run_and_digest", tid, {"script": script, "question": question}, checks,
                     cls=size_class(self.inputs_bytes([data])))
        logs, py = "sources/logs", "python3 {corpus}/scripts"
        s, m, big = f["app_s"], f["app_m"], f["app_l"]
        exit0 = {"kind": "exit_code", "expected": 0}
        run("rad-01", f"cat {{corpus}}/{logs}/app_s.log", "How many ERROR lines are in this log, "
            "and which component logged the most of them?",
            [exit0, {"kind": "numbers", "values": [
                {"id": "errors", "value": s["levels"]["ERROR"], "near": "error"}]},
             {"kind": "facts_present", "facts": [word(s["top_error_component"])]}], f"{logs}/app_s.log")
        run("rad-02", f"{py}/tally_levels.py {{corpus}}/{logs}/app_m.log", "How many ERROR and "
            "WARN lines are there, and which component has the most errors?",
            [exit0, {"kind": "numbers", "values": [
                {"id": "errors", "value": m["levels"]["ERROR"], "near": "error"},
                {"id": "warns", "value": m["levels"]["WARN"], "near": "warn"}]},
             {"kind": "facts_present", "facts": [word(m["top_error_component"])]}], f"{logs}/app_m.log")
        run("rad-03", f"{py}/tally_levels.py {{corpus}}/{logs}/app_l.log", "How many lines does "
            "the log have, and how many of them are errors?",
            [exit0, {"kind": "numbers", "values": [
                {"id": "lines", "value": big["lines"], "near": "line"},
                {"id": "errors", "value": big["levels"]["ERROR"], "near": "error"}]}],
            f"{logs}/app_l.log")
        run("rad-04", f"{py}/slow_requests.py {{corpus}}/{logs}/app_m.log", "How many requests "
            "were slower than 500 ms, what is their p90 latency, and which endpoint was slowest?",
            [exit0, {"kind": "numbers", "values": [
                {"id": "slow", "value": m["slow"], "near": "slow|request"},
                {"id": "p90", "value": m["p90"], "near": "p90|90"}]},
             {"kind": "facts_present", "facts": [fact("slowest", re.escape(
                 m["slowest"].split(" ")[1]) + r"(?![\w/])")]}], f"{logs}/app_m.log")
        run("rad-05", f"{py}/slow_requests.py {{corpus}}/{logs}/app_l.log", "What is the p50 "
            "latency of the slow requests, and which single request was the slowest?",
            [exit0, {"kind": "numbers", "values": [
                {"id": "p50", "value": big["p50"], "near": "p50|50|median"},
                {"id": "slowest-ms", "value": big["slowest_ms"]}]},
             {"kind": "facts_present", "facts": [fact("slowest", re.escape(
                 big["slowest"].split(" ")[1]) + r"(?![\w/])")]}], f"{logs}/app_l.log")
        inv = f["inventory"]
        run("rad-06", f"{py}/check_inventory.py {{corpus}}/sources/data/inventory.csv",
            "Did the inventory check pass? How many rows failed, and which SKU failed first?",
            [{"kind": "exit_code", "expected": 3}, {"kind": "numbers", "values": [
                {"id": "failures", "value": inv["failures"], "near": "fail|row"}]},
             {"kind": "facts_present", "facts": [word(inv["first_bad"])]}],
            "sources/data/inventory.csv")
        run("rad-07", f"{py}/check_inventory.py {{corpus}}/sources/data/inventory_clean.csv",
            "Did every row pass the inventory check, and how many rows were checked?",
            [exit0, {"kind": "numbers", "values": [
                {"id": "rows", "value": f["inventory_clean_rows"], "near": "row"}]},
             {"kind": "facts_absent", "facts": [fact("invented-failure", r"\bFAIL(?:ED|S)?\b",
                                                     r"\b[1-9]\d* (?:rows? )?fail")]}],
            "sources/data/inventory_clean.csv")
        run("rad-08", f"{py}/replay_orders.py {{corpus}}/sources/data/orders.jsonl", "Why did "
            "the replay fail, and on which order?",
            [{"kind": "exit_code", "expected": 1},
             {"kind": "facts_present", "facts": [word(f["bad_order"]),
                                                 fact("why", r"negative", r"ValueError")]}],
            "sources/data/orders.jsonl")
        run("rad-09", f"cut -d' ' -f3 {{corpus}}/{logs}/app_m.log | sort | uniq -c | sort -rn",
            "Which component appears most often, and on how many lines?",
            [exit0, {"kind": "numbers", "values": [
                {"id": "count", "value": m["top_component_count"], "near": m["top_component"]}]},
             {"kind": "facts_present", "facts": [word(m["top_component"])]}], f"{logs}/app_m.log")

    # ---- describe_image ---------------------------------------------------------------------

    def describe_image(self):
        for n, scene in enumerate(self.w.facts["images"], 1):
            checks = [{"kind": "labels", "present": scene["present"], "absent": scene["absent"]}]
            question = "Describe the shapes and colours in this image."
            if scene["counts"]:
                (what, count), = scene["counts"].items()
                question = f"How many {what} are in this image, and what colours are they?"
                checks.append({"kind": "numbers", "values": [
                    {"id": what, "value": count, "near": what[:-1]}]})
            self.add("describe_image", f"img-{n:02d}", {"path": scene["file"],
                                                         "question": question},
                     checks, paths=[scene["file"]])

    # ---- draft ------------------------------------------------------------------------------

    def draft(self):
        cfg, stock = f"{QUARRY}/config.py", f"{QUARRY}/stock.py"

        def drf(tid, ext, instruction, fmt, ctx, reference, keys=(), symbols=()):
            check = {"kind": "file_parses", "format": fmt, "keys": list(keys),
                     "symbols": list(symbols)}
            self.add("draft", tid, {"instruction": instruction, "out_path": f"out/{tid}.{ext}",
                                    "context_paths": ctx}, [check], rubric=reference, paths=ctx)
        drf("drf-01", "json", "Write a JSON config for the quarry shipping service with "
            "service.name set to \"quarry\", service.port set to SHIPPING_PORT and retry.limit "
            "set to RETRY_LIMIT, both taken from config.py.", "json", [cfg],
            "A JSON object with service.name, service.port and retry.limit from config.py.",
            keys=["service.name", "service.port", "retry.limit"])
        drf("drf-02", "toml", "Write a TOML file with a [tool] table holding name = \"quarry\" "
            "and a [limits] table holding retry and batch_window_s, valued from config.py.",
            "toml", [cfg], "[tool] name; [limits] retry and batch_window_s from config.py.",
            keys=["tool.name", "limits.retry", "limits.batch_window_s"])
        drf("drf-03", "py", "Write a Python module with a constant LEVELS listing INFO, WARN, "
            "ERROR and DEBUG, a class LogEntry holding ts, level, component and message, and a "
            "function parse_line(line) that splits one line of this log into a LogEntry.",
            "python", ["sources/logs/app_s.log"], "LEVELS, LogEntry and parse_line splitting on "
            "single spaces.", symbols=["LEVELS", "LogEntry", "parse_line"])
        drf("drf-04", "py", "Write pytest tests for restock_threshold: "
            "test_restock_threshold_never_negative and "
            "test_restock_threshold_uses_safety_factor.", "python", [stock, cfg],
            "Two pytest functions exercising the zero floor and SAFETY_FACTOR.",
            symbols=["test_restock_threshold_never_negative",
                     "test_restock_threshold_uses_safety_factor"])
        drf("drf-05", "ini", "Write an INI file with a [server] section whose port is "
            "SHIPPING_PORT and an [audit] section whose retention_days is AUDIT_RETENTION_DAYS, "
            "both from config.py.", "ini", [cfg], "[server] port and [audit] retention_days "
            "from config.py.", keys=["server.port", "audit.retention_days"])
        drf("drf-06", "json", "Write a JSON Schema for one order line with the required "
            "properties sku (string), bin (string) and qty (positive integer).", "json",
            [f"{QUARRY}/orders.py"], "type object; properties sku, bin, qty; required list.",
            keys=["type", "properties.sku", "properties.bin", "properties.qty", "required"])
        drf("drf-07", "py", "Write a Python dataclass Carrier with fields name, max_kg and "
            "cost_per_kg, and a classmethod from_row(row) building one from a dict.", "python",
            [f"{QUARRY}/carriers.py"], "A dataclass Carrier with from_row.",
            symbols=["Carrier", "from_row"])
        ctx = [f"{QUARRY}/{n}.py" for n in ("reports", "labels", "metrics")]
        drf("drf-08", "toml", "Write a pyproject.toml for the quarry package: [project] with "
            "name = \"quarry\" and version = \"1.0.0\", and a [project.scripts] table mapping "
            "quarry-report to quarry.reports:main.", "toml", ctx,
            "[project] name and version; [project.scripts] quarry-report.",
            keys=["project.name", "project.version", "project.scripts"])

    # ---- commit_message ---------------------------------------------------------------------

    def commit_message(self):
        for name, changes, types, idents, reference in PATCHES:
            rel = f"patches/{name}.diff"
            self.w.put(rel, git_diff(changes))
            check = {"kind": "conventional_commit", "expect_types": types,
                     "diff_files": sorted(changes), "identifiers": idents}
            mention = MENTION_OK.get(name)
            if mention:
                check["mention_ok"] = mention
            self.add("commit_message", f"cmt-{name[1:]}", {}, [check], rubric=reference,
                     setup={"base": "repos/shop", "patch": rel}, paths=[rel])

    # ---- clew -------------------------------------------------------------------------------

    def clew(self, names):
        universe = sorted(names.values())
        cite = {"kind": "citations_verified"}
        target = "repos/relay"
        digests = (("callers", "write_audit"), ("callees", "handle_put"), ("callers", "lock"),
                   ("callees", "dispatch"), ("callers", "encode"), ("callees", "serve"),
                   ("callers", "checksum"), ("callees", "main"), ("callers", "decode"))
        for n, (kind, role) in enumerate(digests, 1):
            expected = callers(role) if kind == "callers" else EDGES[role]
            sym = names[role]
            question = (f"Which functions call {sym}?" if kind == "callers"
                        else f"Which functions does {sym} call?")
            self.add("clew_digest", f"clw-{n:02d}", {"question": question, "target": target,
                                                      "subject": sym},
                     [{"kind": kind, "symbol": sym, "expected": [names[r] for r in expected],
                       "universe": universe, "precision": 0.8, "recall": 0.6}, cite],
                     paths=[target])
        for n, (question, hops, reference) in enumerate(explore_cases(names), 1):
            self.add("clew_explore", f"exp-{n:02d}", {"question": question, "target": target},
                     [{"kind": "facts_present", "facts": hops}], rubric=reference,
                     paths=[target])


MENTION_OK = {"p05": ["src/shop/tax.py"], "p01": ["src/shop/tax.py"]}


def explore_cases(names):
    """(question, facts that must appear, reference) for clew_explore."""
    n = names

    def any_of(*roles):
        return fact("|".join(roles), *[rf"(?<!\w){n[r]}(?!\w)" for r in roles])

    def hop(role):
        return fact(role, rf"(?<!\w){n[role]}(?!\w)")
    return (
        (f"Trace the call path from {n['main']} to where an audit entry is written.",
         [hop("main"), hop("serve"), hop("dispatch"), any_of("handle_put", "handle_delete"),
          hop("write_audit")],
         f"{n['main']} -> {n['serve']} -> {n['dispatch']} -> {n['handle_put']} or "
         f"{n['handle_delete']} -> {n['write_audit']}"),
        (f"How does a request get from {n['main']} to {n['checksum']}?",
         [hop("serve"), hop("dispatch"), any_of("handle_get", "handle_put"),
          any_of("read_record", "write_record"), hop("checksum")],
         f"via {n['serve']}, {n['dispatch']}, a GET or PUT handler and "
         f"{n['read_record']}/{n['write_record']}"),
        (f"Which path leads from {n['serve']} to {n['rotate']}?",
         [hop("dispatch"), any_of("handle_put", "handle_delete"), hop("write_audit"),
          hop("rotate")],
         f"{n['serve']} -> {n['dispatch']} -> PUT/DELETE handler -> {n['write_audit']} -> "
         f"{n['rotate']}"),
        (f"Which handlers end up taking the store lock ({n['lock']})?",
         [hop("handle_get"), hop("handle_put"), hop("handle_delete")],
         "All three handlers, through the record read, write and delete functions."),
        (f"Is {n['audit_legacy']} reachable from {n['main']}?",
         [fact("unreachable", r"not reachable|unreachable|never called|no callers?|dead code|"
               r"nothing calls|not called|isn't called|is not called|unused")],
         f"No: nothing calls {n['audit_legacy']}."),
        (f"What does a PUT do end to end, from {n['dispatch']} to disk?",
         [hop("handle_put"), hop("encode"), hop("write_record"), hop("lock"), hop("checksum"),
          hop("write_audit")],
         f"{n['handle_put']} encodes, {n['write_record']} takes the lock and checksums, then "
         f"{n['write_audit']} appends the audit entry."),
        (f"Which functions are reached only through the GET path from {n['main']}?",
         [hop("read_record"), hop("decode")],
         f"{n['read_record']} and {n['decode']} are only reached through {n['handle_get']}."),
        (f"What happens, call by call, when a record is deleted via {n['dispatch']}?",
         [hop("handle_delete"), hop("delete_record"), hop("lock"), hop("write_audit")],
         f"{n['handle_delete']} -> {n['delete_record']} (lock) and {n['write_audit']}."),
    )
