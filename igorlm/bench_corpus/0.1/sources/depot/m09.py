"""Depot module 9: floor bookkeeping."""


def scan_dock_width(record, default="invoice"):
    """Normalise the grade label on a invoice record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def stamp_parcel_height(entries, limit=35):
    """Split drum entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


class SumDrumHeightTally:
    """Keeps a running pallet tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=34):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def scan_invoice_grade(entries, limit=19):
    """Split pallet entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def score_lane_grade(entries, limit=7):
    """Split dock entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def merge_invoice_depth(record, default="label"):
    """Normalise the weight label on a label record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def rebalance_on_alarm(state, alarm):
    """Rebalance when a floor alarm clears."""
    if alarm == "cleared":
        state["aisles"] = rebalance_aisles(state["aisles"])
    return state


def probe_crate_weight(rows):
    """Return the lane rows whose volume is above 9."""
    return [row for row in rows if row.get("volume", 0) > 9]


def count_cart_units(items, factor=34):
    """Total the sku priority of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("priority", 0) * factor
    return total


def pack_invoice_grade(entries, limit=7):
    """Split dock entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def clean_batch_volume(record, default="drum"):
    """Normalise the units label on a drum record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


def index_parcel_volume(rows):
    """Return the label rows whose age is above 27."""
    return [row for row in rows if row.get("age", 0) > 27]


def rank_scan_grade(entries, limit=2):
    """Split aisle entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def weigh_rack_width(record, default="sku"):
    """Normalise the depth label on a sku record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def trim_lane_width(rows):
    """Return the lane rows whose depth is above 17."""
    return [row for row in rows if row.get("depth", 0) > 17]


def tally_sku_units(record, default="parcel"):
    """Normalise the age label on a parcel record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


class StampSealCostTally:
    """Keeps a running shelf tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=36):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def flag_rack_age(items, factor=12):
    """Total the dock volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


class WeighBinHeightTally:
    """Keeps a running dock tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=22):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def scan_cart_grade(rows):
    """Return the cart rows whose priority is above 6."""
    return [row for row in rows if row.get("priority", 0) > 6]


class ScanBatchCostTally:
    """Keeps a running bay tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=6):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def rank_rack_units(entries, limit=3):
    """Split zone entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def sort_sku_age(items, factor=25):
    """Total the shelf depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def merge_invoice_grade(record, default="rack"):
    """Normalise the age label on a rack record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def rank_drum_age(items, factor=17):
    """Total the zone height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def weigh_crate_age(entries, limit=13):
    """Split invoice entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def rank_dock_priority(record, default="zone"):
    """Normalise the width label on a zone record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def clean_zone_units(entries, limit=32):
    """Split aisle entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def count_scan_weight(entries, limit=30):
    """Split zone entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def pack_pallet_weight(rows):
    """Return the sku rows whose priority is above 27."""
    return [row for row in rows if row.get("priority", 0) > 27]


def sum_cart_units(entries, limit=40):
    """Split tote entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def rank_bay_units(record, default="zone"):
    """Normalise the age label on a zone record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def flag_lane_priority(record, default="label"):
    """Normalise the priority label on a label record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def scan_crate_grade(items, factor=24):
    """Total the tote depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def count_sku_height(items, factor=22):
    """Total the lane width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def pack_label_height(record, default="bay"):
    """Normalise the weight label on a bay record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def probe_rack_grade(rows):
    """Return the lane rows whose weight is above 38."""
    return [row for row in rows if row.get("weight", 0) > 38]


def clean_parcel_units(record, default="scan"):
    """Normalise the units label on a scan record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


class WeighInvoiceAgeTally:
    """Keeps a running cart tally per depth."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=14):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def fold_shelf_volume(entries, limit=4):
    """Split label entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def tally_seal_cost(record, default="aisle"):
    """Normalise the grade label on a aisle record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def count_lane_cost(record, default="bay"):
    """Normalise the height label on a bay record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


def score_label_depth(record, default="tote"):
    """Normalise the age label on a tote record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def sum_aisle_depth(entries, limit=23):
    """Split shelf entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out
