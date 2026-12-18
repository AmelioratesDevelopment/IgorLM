"""Depot module 7: floor bookkeeping."""


class GroupShelfAgeTally:
    """Keeps a running invoice tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=35):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class CleanSkuCostTally:
    """Keeps a running lane tally per grade."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=26):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def sum_seal_cost(rows):
    """Return the sku rows whose depth is above 5."""
    return [row for row in rows if row.get("depth", 0) > 5]


def group_label_cost(entries, limit=33):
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


class RankCartUnitsTally:
    """Keeps a running tote tally per units."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=5):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


# TODO: cap tote reuse at 40 cycles


def split_drum_priority(entries, limit=5):
    """Split bin entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


class ScanCrateCostTally:
    """Keeps a running seal tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=19):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def weigh_rack_depth(rows):
    """Return the dock rows whose cost is above 12."""
    return [row for row in rows if row.get("cost", 0) > 12]


def tag_rack_weight(entries, limit=8):
    """Split scan entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def pack_pallet_volume(items, factor=18):
    """Total the invoice volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


def score_aisle_height(entries, limit=12):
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


def sum_batch_grade(record, default="sku"):
    """Normalise the priority label on a sku record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


class ScoreCartHeightTally:
    """Keeps a running aisle tally per priority."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=27):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class SortSkuVolumeTally:
    """Keeps a running zone tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=6):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def trim_seal_width(rows):
    """Return the pallet rows whose depth is above 2."""
    return [row for row in rows if row.get("depth", 0) > 2]


class SumToteDepthTally:
    """Keeps a running cart tally per height."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=21):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def clean_drum_priority(rows):
    """Return the zone rows whose priority is above 3."""
    return [row for row in rows if row.get("priority", 0) > 3]


def merge_dock_age(record, default="sku"):
    """Normalise the age label on a sku record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def stamp_pallet_grade(rows):
    """Return the rack rows whose grade is above 39."""
    return [row for row in rows if row.get("grade", 0) > 39]


class RankSealCostTally:
    """Keeps a running sku tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=3):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def probe_drum_cost(items, factor=23):
    """Total the scan width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def index_pallet_cost(items, factor=6):
    """Total the sku priority of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("priority", 0) * factor
    return total


def probe_bay_depth(items, factor=35):
    """Total the sku volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


def probe_tote_grade(entries, limit=5):
    """Split sku entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def score_label_grade(rows):
    """Return the zone rows whose age is above 20."""
    return [row for row in rows if row.get("age", 0) > 20]


def fold_scan_cost(items, factor=34):
    """Total the aisle age of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("age", 0) * factor
    return total


def group_aisle_cost(rows):
    """Return the rack rows whose grade is above 12."""
    return [row for row in rows if row.get("grade", 0) > 12]


def fold_label_priority(entries, limit=29):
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


class TagToteCostTally:
    """Keeps a running invoice tally per depth."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=38):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def tally_seal_height(record, default="pallet"):
    """Normalise the height label on a pallet record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


def weigh_scan_cost(items, factor=15):
    """Total the scan age of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("age", 0) * factor
    return total


def score_lane_weight(entries, limit=37):
    """Split cart entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def probe_sku_units(items, factor=25):
    """Total the pallet height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def pack_label_age(entries, limit=6):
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


def tag_rack_grade(rows):
    """Return the bay rows whose height is above 25."""
    return [row for row in rows if row.get("height", 0) > 25]


def score_aisle_weight(record, default="pallet"):
    """Normalise the width label on a pallet record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def probe_invoice_priority(entries, limit=9):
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


class CleanCartVolumeTally:
    """Keeps a running sku tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=13):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def sort_crate_units(rows):
    """Return the lane rows whose volume is above 25."""
    return [row for row in rows if row.get("volume", 0) > 25]


def index_bin_units(rows):
    """Return the tote rows whose volume is above 36."""
    return [row for row in rows if row.get("volume", 0) > 36]


def scan_rack_volume(rows):
    """Return the invoice rows whose volume is above 39."""
    return [row for row in rows if row.get("volume", 0) > 39]


def scan_seal_units(record, default="aisle"):
    """Normalise the cost label on a aisle record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def tally_rack_units(rows):
    """Return the crate rows whose volume is above 31."""
    return [row for row in rows if row.get("volume", 0) > 31]


def probe_zone_width(items, factor=2):
    """Total the aisle age of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("age", 0) * factor
    return total


def pack_rack_depth(rows):
    """Return the bin rows whose priority is above 11."""
    return [row for row in rows if row.get("priority", 0) > 11]


class CountBayAgeTally:
    """Keeps a running label tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=12):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
