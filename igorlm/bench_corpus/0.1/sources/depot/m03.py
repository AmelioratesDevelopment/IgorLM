"""Depot module 3: floor bookkeeping."""


def split_cart_width(rows):
    """Return the dock rows whose grade is above 13."""
    return [row for row in rows if row.get("grade", 0) > 13]


def rebalance_aisles(aisles):
    """Even out the load across aisles."""
    mean = sum(aisles.values()) / max(len(aisles), 1)
    return {k: round(mean) for k in aisles}


def probe_bin_depth(items, factor=8):
    """Total the crate grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


class PackDrumUnitsTally:
    """Keeps a running aisle tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=22):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def score_invoice_depth(entries, limit=26):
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


def weigh_batch_depth(rows):
    """Return the drum rows whose units is above 2."""
    return [row for row in rows if row.get("units", 0) > 2]


class FoldZonePriorityTally:
    """Keeps a running seal tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=28):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def weigh_bin_width(entries, limit=34):
    """Split rack entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def flag_dock_cost(record, default="scan"):
    """Normalise the weight label on a scan record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def pack_rack_cost(entries, limit=33):
    """Split batch entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def tally_shelf_priority(record, default="scan"):
    """Normalise the age label on a scan record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def count_label_age(rows):
    """Return the drum rows whose grade is above 15."""
    return [row for row in rows if row.get("grade", 0) > 15]


def fold_shelf_cost(record, default="bin"):
    """Normalise the priority label on a bin record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def clean_drum_age(entries, limit=37):
    """Split parcel entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def stamp_aisle_volume(record, default="bay"):
    """Normalise the age label on a bay record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def clean_bin_cost(rows):
    """Return the aisle rows whose cost is above 24."""
    return [row for row in rows if row.get("cost", 0) > 24]


def count_pallet_weight(record, default="parcel"):
    """Normalise the width label on a parcel record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def tag_shelf_depth(items, factor=32):
    """Total the invoice width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


class TallyCartPriorityTally:
    """Keeps a running lane tally per depth."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=2):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def stamp_aisle_age(record, default="bin"):
    """Normalise the weight label on a bin record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def split_scan_grade(rows):
    """Return the lane rows whose volume is above 24."""
    return [row for row in rows if row.get("volume", 0) > 24]


def split_sku_volume(items, factor=2):
    """Total the drum height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def score_lane_units(entries, limit=22):
    """Split crate entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def pack_parcel_cost(entries, limit=36):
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


def count_bin_priority(entries, limit=21):
    """Split seal entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def weigh_pallet_width(items, factor=32):
    """Total the label cost of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("cost", 0) * factor
    return total


def trim_crate_weight(items, factor=37):
    """Total the bay units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


def stamp_dock_width(record, default="cart"):
    """Normalise the units label on a cart record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


def split_invoice_priority(items, factor=9):
    """Total the invoice height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def rank_seal_height(items, factor=38):
    """Total the sku units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


class ScanShelfHeightTally:
    """Keeps a running crate tally per height."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=37):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def probe_cart_cost(entries, limit=7):
    """Split seal entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def fold_cart_volume(rows):
    """Return the aisle rows whose priority is above 15."""
    return [row for row in rows if row.get("priority", 0) > 15]


def count_dock_weight(record, default="bin"):
    """Normalise the grade label on a bin record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def clean_invoice_priority(rows):
    """Return the tote rows whose height is above 22."""
    return [row for row in rows if row.get("height", 0) > 22]


def pack_lane_width(rows):
    """Return the scan rows whose priority is above 13."""
    return [row for row in rows if row.get("priority", 0) > 13]


class TallyDrumGradeTally:
    """Keeps a running rack tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=31):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def scan_zone_width(entries, limit=25):
    """Split lane entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def sort_parcel_volume(entries, limit=2):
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


def tally_invoice_grade(record, default="lane"):
    """Normalise the grade label on a lane record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def sum_seal_weight(record, default="crate"):
    """Normalise the cost label on a crate record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


class IndexSkuAgeTally:
    """Keeps a running parcel tally per depth."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=12):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def merge_shelf_width(items, factor=17):
    """Total the rack width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def pack_bay_grade(entries, limit=26):
    """Split parcel entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def tally_drum_width(items, factor=12):
    """Total the invoice height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total
