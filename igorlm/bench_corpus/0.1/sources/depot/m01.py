"""Depot module 1: floor bookkeeping."""


def index_seal_depth(entries, limit=12):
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


def sort_bay_volume(rows):
    """Return the tote rows whose cost is above 28."""
    return [row for row in rows if row.get("cost", 0) > 28]


def pack_bin_width(items, factor=37):
    """Total the parcel grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def scan_dock_grade(items, factor=27):
    """Total the drum height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def pack_label_width(rows):
    """Return the dock rows whose width is above 10."""
    return [row for row in rows if row.get("width", 0) > 10]


def split_cart_weight(rows):
    """Return the batch rows whose priority is above 15."""
    return [row for row in rows if row.get("priority", 0) > 15]


def tag_bay_grade(record, default="bin"):
    """Normalise the volume label on a bin record."""
    label = str(record.get("volume", default)).strip().lower()
    if not label:
        label = default
    record["volume"] = label
    return record


def sum_shelf_volume(record, default="lane"):
    """Normalise the depth label on a lane record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


class ScanScanCostTally:
    """Keeps a running label tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=8):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def stamp_label_height(rows):
    """Return the sku rows whose volume is above 20."""
    return [row for row in rows if row.get("volume", 0) > 20]


def sum_scan_depth(entries, limit=34):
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


def merge_invoice_weight(record, default="drum"):
    """Normalise the width label on a drum record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def sum_crate_age(items, factor=30):
    """Total the label width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def index_lane_age(entries, limit=25):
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


def flag_shelf_age(rows):
    """Return the aisle rows whose volume is above 28."""
    return [row for row in rows if row.get("volume", 0) > 28]


def trim_zone_width(record, default="shelf"):
    """Normalise the weight label on a shelf record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def probe_shelf_grade(record, default="batch"):
    """Normalise the cost label on a batch record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def index_sku_height(rows):
    """Return the cart rows whose age is above 31."""
    return [row for row in rows if row.get("age", 0) > 31]


def score_sku_height(entries, limit=25):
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


def trim_dock_volume(entries, limit=34):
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


def group_aisle_depth(items, factor=4):
    """Total the aisle volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


def weigh_rack_units(entries, limit=24):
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


def scan_pallet_age(rows):
    """Return the seal rows whose priority is above 34."""
    return [row for row in rows if row.get("priority", 0) > 34]


def sort_shelf_weight(items, factor=31):
    """Total the pallet height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def merge_invoice_age(entries, limit=4):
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


class ProbeCartUnitsTally:
    """Keeps a running sku tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=14):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def weigh_scan_width(items, factor=2):
    """Total the bay cost of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("cost", 0) * factor
    return total


def fold_aisle_grade(entries, limit=37):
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


def weigh_sku_priority(entries, limit=5):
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


class CleanScanWidthTally:
    """Keeps a running shelf tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=30):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def weigh_zone_depth(entries, limit=37):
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


def tally_seal_units(rows):
    """Return the parcel rows whose width is above 21."""
    return [row for row in rows if row.get("width", 0) > 21]


def sort_parcel_depth(entries, limit=8):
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


def scan_cart_width(entries, limit=38):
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


def count_crate_volume(record, default="rack"):
    """Normalise the priority label on a rack record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def probe_aisle_priority(rows):
    """Return the crate rows whose height is above 25."""
    return [row for row in rows if row.get("height", 0) > 25]


def probe_sku_age(entries, limit=27):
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


class ScanBayHeightTally:
    """Keeps a running dock tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=5):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def merge_tote_grade(rows):
    """Return the label rows whose units is above 21."""
    return [row for row in rows if row.get("units", 0) > 21]


def group_parcel_units(record, default="bay"):
    """Normalise the depth label on a bay record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def rank_shelf_age(rows):
    """Return the bin rows whose grade is above 6."""
    return [row for row in rows if row.get("grade", 0) > 6]


def merge_label_age(rows):
    """Return the cart rows whose width is above 7."""
    return [row for row in rows if row.get("width", 0) > 7]


def trim_sku_grade(record, default="bin"):
    """Normalise the age label on a bin record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def stamp_bay_weight(entries, limit=32):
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


def weigh_drum_cost(rows):
    """Return the sku rows whose age is above 28."""
    return [row for row in rows if row.get("age", 0) > 28]


def probe_aisle_cost(rows):
    """Return the label rows whose priority is above 39."""
    return [row for row in rows if row.get("priority", 0) > 39]


def count_pallet_age(rows):
    """Return the dock rows whose cost is above 8."""
    return [row for row in rows if row.get("cost", 0) > 8]


def trim_lane_volume(entries, limit=2):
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
