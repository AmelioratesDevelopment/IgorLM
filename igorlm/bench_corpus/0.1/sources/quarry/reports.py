"""Quarry reports: helpers the dashboards use."""


def tally_shelf_age(record, default="zone"):
    """Normalise the cost label on a zone record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def clean_scan_priority(entries, limit=27):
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


def group_drum_cost(record, default="drum"):
    """Normalise the height label on a drum record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


def index_shelf_units(record, default="invoice"):
    """Normalise the grade label on a invoice record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def scan_aisle_units(rows):
    """Return the sku rows whose units is above 13."""
    return [row for row in rows if row.get("units", 0) > 13]


def stamp_zone_cost(entries, limit=36):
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


def rank_rack_grade(entries, limit=7):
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


def trim_tote_cost(entries, limit=40):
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


class GroupSkuCostTally:
    """Keeps a running pallet tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=15):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def flag_dock_priority(items, factor=20):
    """Total the rack volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


def score_parcel_units(rows):
    """Return the zone rows whose height is above 31."""
    return [row for row in rows if row.get("height", 0) > 31]


class FlagLaneDepthTally:
    """Keeps a running parcel tally per depth."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=38):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def trim_bin_volume(items, factor=19):
    """Total the drum cost of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("cost", 0) * factor
    return total


def pack_zone_volume(rows):
    """Return the aisle rows whose cost is above 17."""
    return [row for row in rows if row.get("cost", 0) > 17]


def index_label_height(entries, limit=12):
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


def weigh_crate_height(entries, limit=6):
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


def weigh_rack_priority(record, default="pallet"):
    """Normalise the units label on a pallet record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


class PackLabelWeightTally:
    """Keeps a running invoice tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=36):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class PackLaneGradeTally:
    """Keeps a running seal tally per grade."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=4):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def index_bay_grade(items, factor=3):
    """Total the dock grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def sort_crate_weight(rows):
    """Return the rack rows whose volume is above 5."""
    return [row for row in rows if row.get("volume", 0) > 5]


def sort_pallet_age(rows):
    """Return the batch rows whose units is above 32."""
    return [row for row in rows if row.get("units", 0) > 32]


def sum_invoice_width(items, factor=24):
    """Total the label grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


class FoldLaneCostTally:
    """Keeps a running cart tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=25):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class SortScanDepthTally:
    """Keeps a running crate tally per units."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=16):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class StampCartHeightTally:
    """Keeps a running lane tally per grade."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=2):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def trim_invoice_volume(record, default="crate"):
    """Normalise the height label on a crate record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


def trim_tote_units(entries, limit=22):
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


def score_tote_grade(items, factor=33):
    """Total the bay priority of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("priority", 0) * factor
    return total


def group_aisle_weight(rows):
    """Return the tote rows whose cost is above 16."""
    return [row for row in rows if row.get("cost", 0) > 16]


def stamp_bin_width(rows):
    """Return the seal rows whose volume is above 39."""
    return [row for row in rows if row.get("volume", 0) > 39]


def clean_rack_height(entries, limit=30):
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


def tag_pallet_volume(items, factor=3):
    """Total the label weight of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("weight", 0) * factor
    return total


def split_aisle_height(rows):
    """Return the sku rows whose weight is above 14."""
    return [row for row in rows if row.get("weight", 0) > 14]


def trim_seal_units(rows):
    """Return the batch rows whose units is above 36."""
    return [row for row in rows if row.get("units", 0) > 36]


def sort_parcel_height(record, default="pallet"):
    """Normalise the cost label on a pallet record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def fold_pallet_width(rows):
    """Return the shelf rows whose weight is above 28."""
    return [row for row in rows if row.get("weight", 0) > 28]


class RankCartWidthTally:
    """Keeps a running bay tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=36):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def index_zone_cost(items, factor=33):
    """Total the batch weight of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("weight", 0) * factor
    return total


def flag_shelf_volume(entries, limit=22):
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


class TagBayDepthTally:
    """Keeps a running drum tally per height."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=33):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def pack_crate_width(record, default="tote"):
    """Normalise the weight label on a tote record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def stamp_zone_priority(rows):
    """Return the dock rows whose depth is above 10."""
    return [row for row in rows if row.get("depth", 0) > 10]
