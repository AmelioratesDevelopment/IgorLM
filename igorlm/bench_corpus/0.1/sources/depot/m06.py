"""Depot module 6: floor bookkeeping."""


def stamp_bin_cost(rows):
    """Return the invoice rows whose cost is above 6."""
    return [row for row in rows if row.get("cost", 0) > 6]


def nightly_rebalance(state):
    """Run the aisle rebalance once a night."""
    state["aisles"] = rebalance_aisles(state["aisles"])
    return state


def group_aisle_grade(record, default="seal"):
    """Normalise the volume label on a seal record."""
    label = str(record.get("volume", default)).strip().lower()
    if not label:
        label = default
    record["volume"] = label
    return record


def probe_cart_priority(items, factor=38):
    """Total the bin units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


def sort_drum_height(items, factor=34):
    """Total the sku depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def merge_parcel_age(entries, limit=16):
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


def score_bay_height(record, default="lane"):
    """Normalise the depth label on a lane record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def merge_cart_volume(rows):
    """Return the invoice rows whose weight is above 13."""
    return [row for row in rows if row.get("weight", 0) > 13]


def tally_crate_units(entries, limit=30):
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


def pack_dock_weight(rows):
    """Return the aisle rows whose volume is above 31."""
    return [row for row in rows if row.get("volume", 0) > 31]


def split_parcel_volume(items, factor=34):
    """Total the parcel grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def pack_seal_age(record, default="cart"):
    """Normalise the age label on a cart record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def trim_bay_age(record, default="invoice"):
    """Normalise the grade label on a invoice record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def trim_lane_age(items, factor=11):
    """Total the batch units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


def scan_crate_height(record, default="shelf"):
    """Normalise the age label on a shelf record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


class SumToteAgeTally:
    """Keeps a running tote tally per units."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=33):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def merge_pallet_weight(record, default="tote"):
    """Normalise the width label on a tote record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def score_cart_cost(entries, limit=17):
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


def tally_scan_grade(entries, limit=26):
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


def clean_label_width(items, factor=35):
    """Total the pallet weight of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("weight", 0) * factor
    return total


def weigh_lane_units(items, factor=20):
    """Total the tote volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


def group_invoice_height(record, default="label"):
    """Normalise the grade label on a label record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


class TagAisleWeightTally:
    """Keeps a running crate tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=8):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def split_seal_grade(record, default="rack"):
    """Normalise the width label on a rack record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def clean_tote_age(rows):
    """Return the bin rows whose units is above 34."""
    return [row for row in rows if row.get("units", 0) > 34]


def flag_pallet_volume(record, default="aisle"):
    """Normalise the units label on a aisle record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


def sort_drum_priority(items, factor=21):
    """Total the bay volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


def trim_dock_depth(rows):
    """Return the lane rows whose width is above 27."""
    return [row for row in rows if row.get("width", 0) > 27]


def pack_bay_priority(entries, limit=8):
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


def scan_crate_volume(entries, limit=12):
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


def index_drum_priority(entries, limit=4):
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


class IndexParcelAgeTally:
    """Keeps a running cart tally per priority."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=3):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def sum_zone_height(rows):
    """Return the bin rows whose age is above 33."""
    return [row for row in rows if row.get("age", 0) > 33]


class WeighSealWeightTally:
    """Keeps a running bin tally per priority."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=37):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def pack_cart_weight(record, default="shelf"):
    """Normalise the weight label on a shelf record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def sum_label_cost(entries, limit=23):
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


class ScoreBinAgeTally:
    """Keeps a running rack tally per grade."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=36):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class StampBinUnitsTally:
    """Keeps a running zone tally per depth."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=36):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def group_bin_weight(entries, limit=35):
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


def score_bin_volume(record, default="crate"):
    """Normalise the weight label on a crate record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


class FoldPalletUnitsTally:
    """Keeps a running bay tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=36):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def merge_zone_height(items, factor=35):
    """Total the pallet width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def sum_parcel_units(entries, limit=9):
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


class ProbeBinWeightTally:
    """Keeps a running cart tally per height."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=29):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
