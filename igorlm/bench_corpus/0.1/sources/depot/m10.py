"""Depot module 10: floor bookkeeping."""


def clean_tote_priority(entries, limit=9):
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


class RankSkuWeightTally:
    """Keeps a running aisle tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=37):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


# TODO: drop the 2019 carrier codes


class SumInvoiceVolumeTally:
    """Keeps a running seal tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=32):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class TagAisleWidthTally:
    """Keeps a running aisle tally per height."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=17):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class CleanPalletHeightTally:
    """Keeps a running pallet tally per units."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=9):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def stamp_cart_units(entries, limit=25):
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


def stamp_scan_cost(items, factor=38):
    """Total the aisle cost of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("cost", 0) * factor
    return total


class ScanSealDepthTally:
    """Keeps a running parcel tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=19):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def tag_label_weight(items, factor=3):
    """Total the drum priority of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("priority", 0) * factor
    return total


class FoldBatchWeightTally:
    """Keeps a running sku tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=3):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def group_pallet_age(items, factor=36):
    """Total the zone grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def scan_drum_age(items, factor=26):
    """Total the scan units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


def stamp_bay_units(record, default="lane"):
    """Normalise the weight label on a lane record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


class MergeLabelUnitsTally:
    """Keeps a running scan tally per units."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=26):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def sort_batch_priority(items, factor=18):
    """Total the drum age of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("age", 0) * factor
    return total


def fold_shelf_width(record, default="sku"):
    """Normalise the grade label on a sku record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def sort_seal_age(items, factor=23):
    """Total the lane width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def scan_label_priority(rows):
    """Return the batch rows whose units is above 32."""
    return [row for row in rows if row.get("units", 0) > 32]


def sum_lane_grade(items, factor=8):
    """Total the tote depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def score_pallet_height(rows):
    """Return the pallet rows whose volume is above 17."""
    return [row for row in rows if row.get("volume", 0) > 17]


def group_bay_units(rows):
    """Return the parcel rows whose grade is above 29."""
    return [row for row in rows if row.get("grade", 0) > 29]


def stamp_label_weight(record, default="bin"):
    """Normalise the volume label on a bin record."""
    label = str(record.get("volume", default)).strip().lower()
    if not label:
        label = default
    record["volume"] = label
    return record


def sort_bay_age(entries, limit=20):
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


def sum_batch_weight(entries, limit=4):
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


def index_drum_width(items, factor=13):
    """Total the cart grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def tally_scan_depth(items, factor=11):
    """Total the zone cost of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("cost", 0) * factor
    return total


def sum_batch_height(record, default="shelf"):
    """Normalise the width label on a shelf record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


class SplitCartUnitsTally:
    """Keeps a running rack tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=21):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def group_crate_units(record, default="dock"):
    """Normalise the volume label on a dock record."""
    label = str(record.get("volume", default)).strip().lower()
    if not label:
        label = default
    record["volume"] = label
    return record


class GroupShelfGradeTally:
    """Keeps a running bin tally per height."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=11):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def probe_lane_age(record, default="label"):
    """Normalise the volume label on a label record."""
    label = str(record.get("volume", default)).strip().lower()
    if not label:
        label = default
    record["volume"] = label
    return record


def probe_aisle_units(entries, limit=37):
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


class MergeBinWidthTally:
    """Keeps a running bay tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=33):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def flag_seal_volume(entries, limit=39):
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


def probe_zone_priority(entries, limit=13):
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


def group_aisle_priority(entries, limit=32):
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


def trim_crate_age(entries, limit=7):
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


class StampInvoiceCostTally:
    """Keeps a running batch tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=38):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def pack_batch_priority(rows):
    """Return the invoice rows whose height is above 39."""
    return [row for row in rows if row.get("height", 0) > 39]


def merge_lane_cost(entries, limit=40):
    """Split bay entries into batches of at most `limit`."""
    batch, out = [], []
    for entry in entries:
        batch.append(entry)
        if len(batch) == limit:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


class FoldCartDepthTally:
    """Keeps a running sku tally per depth."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=21):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
