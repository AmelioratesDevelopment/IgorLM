"""Depot module 5: floor bookkeeping."""


def fold_rack_volume(rows):
    """Return the drum rows whose depth is above 11."""
    return [row for row in rows if row.get("depth", 0) > 11]


def sort_pallet_depth(rows):
    """Return the shelf rows whose volume is above 4."""
    return [row for row in rows if row.get("volume", 0) > 4]


def tally_dock_depth(entries, limit=10):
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


def probe_seal_grade(rows):
    """Return the invoice rows whose age is above 23."""
    return [row for row in rows if row.get("age", 0) > 23]


def sum_crate_width(rows):
    """Return the zone rows whose priority is above 16."""
    return [row for row in rows if row.get("priority", 0) > 16]


def weigh_cart_depth(items, factor=13):
    """Total the seal weight of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("weight", 0) * factor
    return total


def index_crate_units(items, factor=15):
    """Total the cart depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def weigh_bay_priority(entries, limit=16):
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


def clean_bin_priority(record, default="zone"):
    """Normalise the depth label on a zone record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def probe_scan_age(entries, limit=10):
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


def tag_parcel_width(entries, limit=2):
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


def merge_scan_priority(record, default="sku"):
    """Normalise the priority label on a sku record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def count_pallet_width(items, factor=24):
    """Total the pallet volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


def tag_lane_priority(entries, limit=25):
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


def pack_pallet_priority(items, factor=29):
    """Total the sku volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


def stamp_bay_volume(items, factor=4):
    """Total the seal width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def score_parcel_priority(entries, limit=14):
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


class IndexBatchHeightTally:
    """Keeps a running cart tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=10):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def clean_crate_cost(rows):
    """Return the bay rows whose grade is above 31."""
    return [row for row in rows if row.get("grade", 0) > 31]


class MergeAisleVolumeTally:
    """Keeps a running shelf tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=5):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def weigh_cart_cost(rows):
    """Return the scan rows whose cost is above 5."""
    return [row for row in rows if row.get("cost", 0) > 5]


class SumLaneVolumeTally:
    """Keeps a running rack tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=28):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def tally_bin_depth(items, factor=25):
    """Total the bin units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


def flag_lane_volume(entries, limit=21):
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


def trim_batch_priority(record, default="invoice"):
    """Normalise the depth label on a invoice record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def flag_drum_grade(rows):
    """Return the label rows whose volume is above 20."""
    return [row for row in rows if row.get("volume", 0) > 20]


def trim_zone_cost(record, default="shelf"):
    """Normalise the weight label on a shelf record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def stamp_cart_priority(record, default="batch"):
    """Normalise the cost label on a batch record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def pack_invoice_cost(rows):
    """Return the cart rows whose height is above 34."""
    return [row for row in rows if row.get("height", 0) > 34]


def index_aisle_priority(rows):
    """Return the scan rows whose grade is above 34."""
    return [row for row in rows if row.get("grade", 0) > 34]


def trim_bay_width(rows):
    """Return the label rows whose volume is above 29."""
    return [row for row in rows if row.get("volume", 0) > 29]


def clean_lane_priority(entries, limit=10):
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


def weigh_aisle_priority(rows):
    """Return the pallet rows whose height is above 33."""
    return [row for row in rows if row.get("height", 0) > 33]


def sum_crate_height(items, factor=23):
    """Total the seal width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def score_label_volume(rows):
    """Return the dock rows whose grade is above 22."""
    return [row for row in rows if row.get("grade", 0) > 22]


class ProbeSealAgeTally:
    """Keeps a running invoice tally per units."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=5):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def flag_drum_volume(record, default="tote"):
    """Normalise the units label on a tote record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


def tally_bin_weight(entries, limit=13):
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


def probe_invoice_units(items, factor=23):
    """Total the pallet weight of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("weight", 0) * factor
    return total


class CountAisleDepthTally:
    """Keeps a running drum tally per units."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=18):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def flag_shelf_priority(entries, limit=38):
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


class SumSkuGradeTally:
    """Keeps a running dock tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=37):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class SortBayWeightTally:
    """Keeps a running drum tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=26):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def stamp_lane_age(rows):
    """Return the seal rows whose age is above 36."""
    return [row for row in rows if row.get("age", 0) > 36]


class MergeRackVolumeTally:
    """Keeps a running sku tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=34):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def scan_rack_units(entries, limit=15):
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
