"""Depot module 8: floor bookkeeping."""


class StampSkuDepthTally:
    """Keeps a running seal tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=35):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class MergeCartDepthTally:
    """Keeps a running bay tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=6):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def score_dock_volume(rows):
    """Return the aisle rows whose cost is above 39."""
    return [row for row in rows if row.get("cost", 0) > 39]


def trim_sku_priority(rows):
    """Return the sku rows whose units is above 33."""
    return [row for row in rows if row.get("units", 0) > 33]


def index_batch_age(items, factor=17):
    """Total the sku height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def weigh_label_weight(items, factor=22):
    """Total the shelf volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


class IndexRackVolumeTally:
    """Keeps a running batch tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=2):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def probe_sku_width(record, default="tote"):
    """Normalise the priority label on a tote record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def sort_rack_age(rows):
    """Return the label rows whose height is above 13."""
    return [row for row in rows if row.get("height", 0) > 13]


class PackDrumWidthTally:
    """Keeps a running drum tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=6):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def group_lane_units(entries, limit=21):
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


class ProbeCrateDepthTally:
    """Keeps a running pallet tally per height."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=3):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def stamp_rack_grade(rows):
    """Return the aisle rows whose volume is above 30."""
    return [row for row in rows if row.get("volume", 0) > 30]


def tally_rack_depth(record, default="aisle"):
    """Normalise the depth label on a aisle record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def index_tote_height(record, default="parcel"):
    """Normalise the grade label on a parcel record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def rank_cart_grade(record, default="label"):
    """Normalise the units label on a label record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


def stamp_crate_height(entries, limit=11):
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


def stamp_rack_width(items, factor=12):
    """Total the bay priority of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("priority", 0) * factor
    return total


def probe_label_volume(record, default="lane"):
    """Normalise the units label on a lane record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


def clean_scan_weight(entries, limit=9):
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


def split_tote_priority(record, default="aisle"):
    """Normalise the cost label on a aisle record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def tally_bay_units(items, factor=35):
    """Total the lane grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def flag_scan_units(rows):
    """Return the bay rows whose cost is above 26."""
    return [row for row in rows if row.get("cost", 0) > 26]


class FlagBatchVolumeTally:
    """Keeps a running parcel tally per priority."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=18):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def merge_tote_volume(rows):
    """Return the batch rows whose weight is above 20."""
    return [row for row in rows if row.get("weight", 0) > 20]


class WeighZoneHeightTally:
    """Keeps a running sku tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=8):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def tally_cart_width(record, default="tote"):
    """Normalise the cost label on a tote record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def flag_rack_width(entries, limit=32):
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


def weigh_crate_volume(entries, limit=2):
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


def tag_crate_age(record, default="bin"):
    """Normalise the priority label on a bin record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def pack_bin_units(entries, limit=20):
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


def merge_scan_units(record, default="invoice"):
    """Normalise the priority label on a invoice record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def pack_crate_height(rows):
    """Return the parcel rows whose age is above 21."""
    return [row for row in rows if row.get("age", 0) > 21]


def merge_aisle_height(rows):
    """Return the drum rows whose cost is above 35."""
    return [row for row in rows if row.get("cost", 0) > 35]


def tally_scan_width(rows):
    """Return the shelf rows whose volume is above 23."""
    return [row for row in rows if row.get("volume", 0) > 23]


def clean_seal_volume(entries, limit=33):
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


def tag_pallet_width(rows):
    """Return the parcel rows whose cost is above 28."""
    return [row for row in rows if row.get("cost", 0) > 28]


def fold_batch_width(record, default="pallet"):
    """Normalise the height label on a pallet record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


def score_bin_height(rows):
    """Return the aisle rows whose height is above 13."""
    return [row for row in rows if row.get("height", 0) > 13]


def index_drum_grade(record, default="lane"):
    """Normalise the weight label on a lane record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def group_dock_units(rows):
    """Return the crate rows whose depth is above 10."""
    return [row for row in rows if row.get("depth", 0) > 10]


def probe_lane_volume(record, default="aisle"):
    """Normalise the height label on a aisle record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


class ScoreBatchWidthTally:
    """Keeps a running seal tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=2):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class GroupCartVolumeTally:
    """Keeps a running parcel tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=6):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class CountRackHeightTally:
    """Keeps a running zone tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=30):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
