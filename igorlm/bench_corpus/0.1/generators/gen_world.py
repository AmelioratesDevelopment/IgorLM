"""The synthetic world of bench corpus 0.1: "quarry", a fictional warehouse service.

Everything here is invented and seeded (random.Random(seed)), so a new major corpus version
re-seeds it and memorised answers stop matching (plan § Avoiding over-fitting). The World
collects files ({corpus path: text or bytes}) and the planted facts the tasks are graded
against: config values, false neighbours, log tallies, call graphs. Stdlib only.
"""
import json
import math
import random

from gen_png import Canvas

NOUNS = ["pallet", "crate", "bin", "aisle", "dock", "parcel", "invoice", "shelf", "batch",
         "zone", "tote", "sku", "lane", "rack", "label", "scan", "bay", "cart", "seal", "drum"]
VERBS = ["sum", "scan", "merge", "split", "rank", "flag", "count", "pack", "tag", "sort",
         "trim", "group", "score", "weigh", "fold", "tally", "clean", "stamp", "index", "probe"]
ATTRS = ["weight", "volume", "depth", "height", "priority", "age", "cost", "units", "width",
         "grade"]
COMPONENTS = ["stock", "orders", "pricing", "routing", "audit", "carriers"]
ENDPOINTS = ["/orders", "/orders/batch", "/stock/levels", "/pricing/quote", "/routing/docks",
             "/carriers/select", "/audit/export"]


class World:
    """Files and planted facts, built from one seed."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.files = {}
        self.facts = {}
        self._used_names = set()

    # ---- helpers ----------------------------------------------------------------------------

    def put(self, rel, content):
        assert rel not in self.files, rel
        if isinstance(content, str) and not content.endswith("\n"):
            content += "\n"
        self.files[rel] = content

    def line_of(self, rel, needle):
        """The 1-based line of the one line in `rel` containing `needle`."""
        hits = [n for n, line in enumerate(self.files[rel].split("\n"), 1) if needle in line]
        assert len(hits) == 1, (rel, needle, hits)
        return hits[0]

    def size(self, *rels):
        return sum(len(self.files[r].encode() if isinstance(self.files[r], str) else self.files[r])
                   for r in rels)

    def under(self, prefix):
        return sorted(r for r in self.files if r.startswith(prefix))

    def _name(self):
        while True:
            name = (f"{self.rng.choice(VERBS)}_{self.rng.choice(NOUNS)}_"
                    f"{self.rng.choice(ATTRS)}")
            if name not in self._used_names:
                self._used_names.add(name)
                return name

    # ---- filler code ------------------------------------------------------------------------

    def filler_block(self):
        """One generic function or class, from five templates."""
        name, noun, attr = self._name(), self.rng.choice(NOUNS), self.rng.choice(ATTRS)
        k = self.rng.randint(2, 40)
        kind = self.rng.randrange(5)
        if kind == 0:
            return (f'def {name}(items, factor={k}):\n'
                    f'    """Total the {noun} {attr} of each item, scaled by factor."""\n'
                    f'    total = 0\n    for item in items:\n'
                    f'        total += item.get("{attr}", 0) * factor\n    return total')
        if kind == 1:
            return (f'def {name}(rows):\n'
                    f'    """Return the {noun} rows whose {attr} is above {k}."""\n'
                    f'    return [row for row in rows if row.get("{attr}", 0) > {k}]')
        if kind == 2:
            return (f'def {name}(record, default="{noun}"):\n'
                    f'    """Normalise the {attr} label on a {noun} record."""\n'
                    f'    label = str(record.get("{attr}", default)).strip().lower()\n'
                    f'    if not label:\n        label = default\n'
                    f'    record["{attr}"] = label\n    return record')
        if kind == 3:
            cls = "".join(p.capitalize() for p in name.split("_")) + "Tally"
            return (f'class {cls}:\n'
                    f'    """Keeps a running {noun} tally per {attr}."""\n\n'
                    f'    def __init__(self):\n        self.counts = {{}}\n\n'
                    f'    def add(self, key, amount=1):\n'
                    f'        self.counts[key] = self.counts.get(key, 0) + amount\n'
                    f'        return self.counts[key]\n\n'
                    f'    def top(self, n={k}):\n'
                    f'        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]')
        return (f'def {name}(entries, limit={k}):\n'
                f'    """Split {noun} entries into batches of at most `limit`."""\n'
                f'    batch, out = [], []\n    for entry in entries:\n'
                f'        batch.append(entry)\n        if len(batch) == limit:\n'
                f'            out.append(batch)\n            batch = []\n'
                f'    if batch:\n        out.append(batch)\n    return out')

    def filler_module(self, title, target_bytes, extra_blocks=()):
        """A module of filler blocks around `extra_blocks`, about `target_bytes` long."""
        blocks = [f'"""{title}"""']
        planted = list(extra_blocks)
        while sum(len(b) + 3 for b in blocks) < target_bytes:
            blocks.append(self.filler_block())
            if planted and self.rng.random() < 0.25:
                blocks.append(planted.pop(0))
        blocks += planted
        return "\n\n\n".join(blocks)

    # ---- the quarry service -----------------------------------------------------------------

    def build_config(self):
        r = self.rng
        f = self.facts
        f.update(retry=r.randint(4, 9), port=r.choice([8443, 9443, 7443, 8843]),
                 window=r.choice([30, 45, 60, 90]), pallet=r.choice([900, 1100, 1200, 1400]),
                 retention=r.choice([60, 90, 120, 180]),
                 region=r.choice(["north-3", "east-2", "west-5"]), safety=r.choice([2, 3, 4]),
                 disc_pct=r.choice([8, 10, 12, 15]), disc_min=r.choice([250, 400, 500, 750]),
                 carrier_timeout=r.choice([20, 25, 40]), dock=f"D-{r.randint(11, 19)}",
                 recon=r.choice(["02:30", "03:15", "01:45"]))
        f["legacy_retry"] = f["retry"] - 2
        f["legacy_port"] = 8080
        f["legacy_retention"] = 30
        self.put("sources/quarry/config.py", f'''"""Quarry service settings: the one source of the values the other modules read."""

RETRY_LIMIT = {f["retry"]}
SHIPPING_PORT = {f["port"]}
BATCH_WINDOW_S = {f["window"]}
MAX_PALLET_KG = {f["pallet"]}
AUDIT_RETENTION_DAYS = {f["retention"]}
DEFAULT_REGION = "{f["region"]}"
SAFETY_FACTOR = {f["safety"]}
BULK_DISCOUNT_PCT = {f["disc_pct"]}
BULK_DISCOUNT_MIN_UNITS = {f["disc_min"]}
CARRIER_TIMEOUT_S = {f["carrier_timeout"]}
OVERFLOW_DOCK = "{f["dock"]}"
RECONCILE_AT_UTC = "{f["recon"]}"''')
        self.put("sources/quarry/legacy_config.py", f'''"""Superseded settings from the v1 service.

Nothing imports this module any more; config.py is authoritative. It is kept only so old
deployment notes still resolve.
"""

RETRY_LIMIT = {f["legacy_retry"]}
SHIPPING_PORT = {f["legacy_port"]}
AUDIT_RETENTION_DAYS = {f["legacy_retention"]}''')

    def build_core(self):
        self.put("sources/quarry/stock.py", '''"""Stock levels: reservations, releases and the restock rule."""
from .config import MAX_PALLET_KG, SAFETY_FACTOR


class SlotTaken(Exception):
    """The bin slot is already reserved."""


def restock_threshold(level, floor):
    """How low stock may fall before a reorder is placed; never negative."""
    return max(level - floor * SAFETY_FACTOR, 0)


def reserve_slot(bin_id, qty, slots):
    """Reserve `qty` units in `bin_id`; raise SlotTaken when it is held."""
    if slots.get(bin_id):
        raise SlotTaken(bin_id)
    slots[bin_id] = qty
    return slots


def release_slot(bin_id, slots):
    """Free the slot; releasing a free slot is a no-op."""
    slots.pop(bin_id, None)
    return slots


def pallet_fits(weight_kg):
    """True when a pallet is within the floor's weight limit."""
    return weight_kg <= MAX_PALLET_KG''')
        self.put("sources/quarry/orders.py", '''"""Orders: placing, cancelling and returning them."""
from .stock import reserve_slot, release_slot


class OrderLocked(Exception):
    """The order can no longer change."""


def place_order(order, slots):
    """Reserve stock for every line, then mark the order placed."""
    for line in order["lines"]:
        reserve_slot(line["bin"], line["qty"], slots)
    order["status"] = "placed"
    return order


def cancel_order(order, slots, events):
    """Cancel a placed order and release its stock."""
    if order["status"] == "shipped":
        raise OrderLocked(f"order {order['id']} already shipped")
    for line in order["lines"]:
        release_slot(line["bin"], slots)
    order["status"] = "cancelled"
    events.append(("order.cancelled", order["id"]))
    return order


def issue_refund(order, amount, events):
    """Refund a returned order (returns only; a cancellation never refunds)."""
    events.append(("order.refunded", order["id"], amount))
    return amount''')
        self.put("sources/quarry/pricing.py", '''"""Prices and discounts."""
from .config import BULK_DISCOUNT_MIN_UNITS, BULK_DISCOUNT_PCT


def line_price(units, unit_price):
    """The undiscounted price of one order line."""
    return units * unit_price


def apply_bulk_discount(units, unit_price):
    """The line price, discounted when the order is large enough."""
    price = line_price(units, unit_price)
    if units >= BULK_DISCOUNT_MIN_UNITS:
        price = price * (100 - BULK_DISCOUNT_PCT) / 100
    return round(price, 2)''')
        self.put("sources/quarry/routing.py", '''"""Dock assignment for outgoing pallets."""
from .config import OVERFLOW_DOCK
from .stock import reserve_slot


def pick_dock(zone, docks, slots):
    """The first free dock serving `zone`, reserved; the overflow dock when all are full."""
    for dock in docks.get(zone, []):
        if not slots.get(dock):
            reserve_slot(dock, 1, slots)
            return dock
    return OVERFLOW_DOCK''')
        self.put("sources/quarry/audit.py", '''"""The audit trail: append-only records, purged after the retention period."""
import logging

from .config import AUDIT_RETENTION_DAYS

log = logging.getLogger("quarry.audit")
DAY_S = 86400


def purge_old_records(records, now):
    """Drop audit records older than the retention period."""
    cutoff = now - AUDIT_RETENTION_DAYS * DAY_S
    return [r for r in records if r["at"] >= cutoff]


def export_records(records, path):
    """Write records as JSON lines; log and give up when the disk refuses."""
    try:
        with open(path, "w") as f:
            for r in records:
                f.write(repr(r) + "\\n")
    except OSError as exc:
        log.error("audit export failed: %s", exc)
        return False
    return True''')
        self.put("sources/quarry/carriers.py", '''"""Carrier selection for outgoing shipments."""
import logging

from .config import CARRIER_TIMEOUT_S

log = logging.getLogger("quarry.carriers")


def select_carrier(carriers, weight_kg):
    """The carrier with the lowest cost per kg for this weight; ties go to the name first
    in alphabetical order."""
    usable = [c for c in carriers if c["max_kg"] >= weight_kg]
    return min(usable, key=lambda c: (c["cost_per_kg"], c["name"]), default=None)


def quote(carrier, weight_kg, client):
    """Ask a carrier for a live quote, giving up after CARRIER_TIMEOUT_S."""
    try:
        return client.quote(carrier["name"], weight_kg, timeout=CARRIER_TIMEOUT_S)
    except TimeoutError:
        log.error("quote from %s timed out", carrier["name"])
        return None''')
        for name in ("reports", "labels", "metrics"):
            self.put(f"sources/quarry/{name}.py",
                     self.filler_module(f"Quarry {name}: helpers the dashboards use.", 11000))

    def build_docs(self):
        f = self.facts
        f["rota"] = self.rng.choice(["platform rota", "warehouse-systems rota", "night desk"])
        f["old_recon"] = "04:00"
        intro = ("Quarry runs the stock, order, pricing, routing, audit and carrier services for "
                 "the warehouse floor. Every module reads its settings from config.py.")
        filler = " ".join(f"The {self.rng.choice(NOUNS)} {self.rng.choice(ATTRS)} report is "
                          f"refreshed every {self.rng.randint(5, 55)} minutes for the "
                          f"{self.rng.choice(NOUNS)} team." for _ in range(140))
        self.put("sources/quarry/README.md", f"""# Quarry

{intro}

## Nightly reconciliation

Reconciliation compares the stock ledger with the bin scans. It runs every night at
{f["recon"]} UTC. When it fails, the {f["rota"]} is paged; nobody else is.

## Reports

{filler}""")
        notes = " ".join(f"Shift note {i}: aisle {self.rng.randint(1, 40)} recounted, "
                         f"{self.rng.randint(0, 9)} {self.rng.choice(NOUNS)}s moved."
                         for i in range(260))
        self.put("sources/quarry/docs/ops.md", f"""# Operations notes

Until 2025 reconciliation ran at {f["old_recon"]} UTC; that schedule was retired.

{notes}""")

    def build_depot(self):
        """sources/depot: a large filler package with three planted needles."""
        planted = {
            3: ['def rebalance_aisles(aisles):\n    """Even out the load across aisles."""\n'
                '    mean = sum(aisles.values()) / max(len(aisles), 1)\n'
                '    return {k: round(mean) for k in aisles}'],
            6: ['def nightly_rebalance(state):\n    """Run the aisle rebalance once a night."""\n'
                '    state["aisles"] = rebalance_aisles(state["aisles"])\n    return state'],
            9: ['def rebalance_on_alarm(state, alarm):\n    """Rebalance when a floor alarm clears."""\n'
                '    if alarm == "cleared":\n'
                '        state["aisles"] = rebalance_aisles(state["aisles"])\n    return state'],
        }
        todos = {2: "TODO: retire the paper manifest once scanners cover bay 7",
                 7: "TODO: cap tote reuse at 40 cycles",
                 10: "TODO: drop the 2019 carrier codes"}
        for i in range(1, 13):
            extra = list(planted.get(i, []))
            if i in todos:
                extra.append(f"# {todos[i]}")
            self.put(f"sources/depot/m{i:02d}.py",
                     self.filler_module(f"Depot module {i}: floor bookkeeping.", 11500, extra))
        self.facts["todo_files"] = [f"m{i:02d}.py" for i in sorted(todos)]
        self.facts["rebalance_def"] = "m03.py"
        self.facts["rebalance_callers"] = ["nightly_rebalance", "rebalance_on_alarm"]

    # ---- logs, data and scripts' ground truth ----------------------------------------------

    def _log_lines(self, n, fatal_at=None):
        r = self.rng
        out, t = [], 8 * 3600
        for i in range(n):
            t += r.randint(1, 9)
            ts = f"2026-03-14T{t // 3600 % 24:02d}:{t // 60 % 60:02d}:{t % 60:02d}Z"
            if fatal_at is not None and i == fatal_at:
                comp = r.choice(COMPONENTS)
                self.facts["fatal"] = {"ts": ts, "component": comp}
                out.append(f"{ts} FATAL {comp} ledger checksum mismatch, refusing writes")
                continue
            if r.random() < 0.3:
                ms = int(r.lognormvariate(5.2, 0.7))
                out.append(f"{ts} INFO http {r.choice(['GET', 'POST'])} {r.choice(ENDPOINTS)} "
                           f"200 in {ms}ms")
                continue
            level = r.choices(["INFO", "WARN", "ERROR", "DEBUG"], [70, 15, 8, 7])[0]
            comp = r.choice(COMPONENTS)
            out.append(f"{ts} {level} {comp} {r.choice(VERBS)} {r.choice(NOUNS)} "
                       f"{r.randint(100, 999)} in {r.randint(2, 90)}ms")
        return out

    def build_logs(self):
        sizes = {"app_s": 130, "app_m": 800, "app_l": 2600}
        for name, n in sizes.items():
            lines = self._log_lines(n, fatal_at=n * 2 // 3 if name == "app_l" else None)
            self.put(f"sources/logs/{name}.log", "\n".join(lines))
            self.facts[name] = tally(lines)

    def build_data(self):
        r = self.rng
        rows, bad = ["sku,bin,qty"], []
        for i in range(60):
            sku, bin_ = f"SKU-{r.randint(1000, 9999)}", f"B-{r.randint(100, 299)}"
            qty = r.randint(0, 80)
            if i in (11, 29, 47):
                qty = -r.randint(1, 9)
                bad.append(sku)
            if i == 38:
                bin_ = "B-X1"
                bad.append(sku)
            rows.append(f"{sku},{bin_},{qty}")
        self.put("sources/data/inventory.csv", "\n".join(rows))
        self.facts["inventory"] = {"rows": 60, "failures": len(bad), "first_bad": bad[0]}
        clean = ["sku,bin,qty"] + [f"SKU-{r.randint(1000, 9999)},B-{r.randint(100, 299)},"
                                   f"{r.randint(0, 80)}" for _ in range(45)]
        self.put("sources/data/inventory_clean.csv", "\n".join(clean))
        self.facts["inventory_clean_rows"] = 45
        orders, bad_id = [], None
        for i in range(120):
            oid = f"O-{r.randint(10000, 99999)}"
            qty = r.randint(1, 12)
            if i == 83:
                qty, bad_id = -3, oid
            orders.append(json.dumps({"id": oid, "sku": f"SKU-{r.randint(1000, 9999)}",
                                      "qty": qty}))
        self.put("sources/data/orders.jsonl", "\n".join(orders))
        self.facts["bad_order"] = bad_id

    # ---- images -----------------------------------------------------------------------------

    def build_images(self):
        """Ten labelled scenes: (file, drawing, labels present, labels absent, counts)."""
        scenes = []
        for name, draw, present, absent, counts in IMAGE_SCENES:
            c = Canvas(320, 240, "white" if name != "traffic" else "grey")
            draw(c)
            self.put(f"images/{name}.png", c.png())
            scenes.append({"file": f"images/{name}.png", "present": present, "absent": absent,
                           "counts": counts})
        self.facts["images"] = scenes
        self.put("images/labels.json", json.dumps(scenes, indent=1, sort_keys=True))


def tally(lines):
    """The tallies the scripts print, computed the same way (ground truth)."""
    levels, errors_by, ms = {}, {}, []
    for line in lines:
        parts = line.split(" ")
        levels[parts[1]] = levels.get(parts[1], 0) + 1
        if parts[1] == "ERROR":
            errors_by[parts[2]] = errors_by.get(parts[2], 0) + 1
        if parts[2] == "http":
            ms.append((int(parts[-1][:-2]), f"{parts[3]} {parts[4]}"))
    comps = {}
    for line in lines:
        comp = line.split(" ")[2]
        comps[comp] = comps.get(comp, 0) + 1
    slow = sorted(m for m, _ in ms if m > 500)
    top_err = sorted(errors_by.items(), key=lambda kv: (-kv[1], kv[0]))
    top_comp = sorted(comps.items(), key=lambda kv: (-kv[1], kv[0]))
    return {"lines": len(lines), "levels": levels, "errors_by": errors_by,
            "top_error_component": top_err[0][0] if top_err else None,
            "top_error_count": top_err[0][1] if top_err else 0,
            "top_component": top_comp[0][0], "top_component_count": top_comp[0][1],
            "slow": len(slow), "p50": percentile(slow, 50), "p90": percentile(slow, 90),
            "slowest": max(ms)[1] if ms else None, "slowest_ms": max(ms)[0] if ms else None}


def percentile(sorted_values, p):
    """Nearest-rank percentile (the scripts use the same rule)."""
    if not sorted_values:
        return None
    return sorted_values[max(0, math.ceil(p / 100 * len(sorted_values)) - 1)]


def _scene_red_circle(c):
    c.circle(160, 120, 70, "red")


def _scene_square_triangle(c):
    c.rect(30, 60, 140, 170, "blue")
    c.triangle((190, 180), (300, 180), (245, 60), "yellow")


def _scene_green_triangle(c):
    c.triangle((60, 200), (260, 200), (160, 30), "green")


def _scene_bars(c):
    for i, h in enumerate((60, 150, 100)):
        c.rect(50 + i * 80, 210 - h, 100 + i * 80, 210, "orange")
    c.rect(30, 210, 290, 214, "black")


def _scene_two_circles(c):
    c.circle(100, 120, 50, "red")
    c.circle(220, 120, 50, "blue")


def _scene_grid(c):
    for x in (106, 212):
        c.rect(x - 2, 10, x + 2, 230, "black")
    for y in (80, 160):
        c.rect(10, y - 2, 310, y + 2, "black")


def _scene_stripes(c):
    for i, colour in enumerate(("red", "white", "blue")):
        c.rect(0, i * 80, 320, (i + 1) * 80, colour)


def _scene_cross(c):
    c.rect(0, 0, 320, 240, "red")
    c.rect(140, 50, 180, 190, "white")
    c.rect(90, 100, 230, 140, "white")


def _scene_purple_square(c):
    c.rect(100, 60, 220, 180, "purple")


def _scene_traffic(c):
    c.rect(120, 10, 200, 230, "black")
    for i, colour in enumerate(("red", "yellow", "green")):
        c.circle(160, 50 + i * 70, 28, colour)


def _w(word):
    return {"id": word, "any": [rf"\b{word}"]}


IMAGE_SCENES = (
    ("red_circle", _scene_red_circle, [_w("red"), _w("circle")], [_w("triangle"), _w("square")],
     {}),
    ("square_triangle", _scene_square_triangle, [_w("blue"), _w("yellow"), _w("triangle")],
     [_w("circle")], {}),
    ("green_triangle", _scene_green_triangle, [_w("green"), _w("triangle")],
     [_w("circle"), _w("red")], {}),
    ("bars", _scene_bars, [{"id": "bar", "any": [r"\bbars?\b", r"\bcolumns?\b", r"chart"]},
                           _w("orange")], [_w("circle")], {"bars": 3}),
    ("two_circles", _scene_two_circles, [_w("red"), _w("blue"), _w("circle")],
     [_w("triangle")], {"circles": 2}),
    ("grid", _scene_grid, [{"id": "grid", "any": [r"\bgrid", r"tic-?tac-?toe", r"\blines\b"]}],
     [_w("circle"), _w("triangle")], {}),
    ("stripes", _scene_stripes, [{"id": "stripes", "any": [r"stripe", r"band", r"flag"]},
                                 _w("red"), _w("blue")], [_w("circle")], {"stripes": 3}),
    ("cross", _scene_cross, [_w("cross"), _w("red")], [_w("circle"), _w("triangle")], {}),
    ("purple_square", _scene_purple_square,
     [{"id": "purple", "any": [r"\bpurple", r"\bviolet", r"\bmagenta"]},
      {"id": "square", "any": [r"\bsquare", r"\brectangle"]}], [_w("circle"), _w("triangle")],
     {}),
    ("traffic", _scene_traffic, [{"id": "traffic", "any": [r"traffic", r"signal"]},
                                 _w("red"), _w("yellow"), _w("green")], [_w("triangle")],
     {"lights": 3}),
)
