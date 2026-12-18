"""Depot module 11: floor bookkeeping."""


def score_aisle_age(rows):
    """Return the bay rows whose weight is above 10."""
    return [row for row in rows if row.get("weight", 0) > 10]


def fold_label_volume(entries, limit=27):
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


def stamp_crate_width(rows):
    """Return the tote rows whose units is above 40."""
    return [row for row in rows if row.get("units", 0) > 40]


def flag_rack_units(rows):
    """Return the dock rows whose cost is above 29."""
    return [row for row in rows if row.get("cost", 0) > 29]


def index_dock_volume(record, default="bay"):
    """Normalise the grade label on a bay record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def pack_zone_cost(items, factor=10):
    """Total the bay age of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("age", 0) * factor
    return total


def weigh_tote_width(record, default="zone"):
    """Normalise the depth label on a zone record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def tag_zone_units(items, factor=21):
    """Total the invoice depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def sum_pallet_grade(record, default="aisle"):
    """Normalise the depth label on a aisle record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def count_shelf_width(items, factor=4):
    """Total the scan grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def stamp_parcel_depth(items, factor=16):
    """Total the bay grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def weigh_batch_volume(rows):
    """Return the shelf rows whose cost is above 34."""
    return [row for row in rows if row.get("cost", 0) > 34]


def rank_lane_volume(record, default="rack"):
    """Normalise the volume label on a rack record."""
    label = str(record.get("volume", default)).strip().lower()
    if not label:
        label = default
    record["volume"] = label
    return record


def rank_pallet_depth(entries, limit=14):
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


def index_pallet_height(items, factor=19):
    """Total the shelf width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def fold_cart_cost(entries, limit=28):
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


def split_label_units(rows):
    """Return the label rows whose width is above 29."""
    return [row for row in rows if row.get("width", 0) > 29]


def probe_label_cost(entries, limit=35):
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


def trim_aisle_volume(record, default="shelf"):
    """Normalise the priority label on a shelf record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def split_dock_depth(items, factor=2):
    """Total the scan width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def trim_invoice_width(record, default="dock"):
    """Normalise the depth label on a dock record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def stamp_aisle_height(items, factor=4):
    """Total the sku priority of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("priority", 0) * factor
    return total


def tally_cart_weight(entries, limit=39):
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


def weigh_bay_volume(rows):
    """Return the batch rows whose cost is above 18."""
    return [row for row in rows if row.get("cost", 0) > 18]


def merge_parcel_weight(items, factor=19):
    """Total the cart width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def rank_lane_age(rows):
    """Return the invoice rows whose grade is above 27."""
    return [row for row in rows if row.get("grade", 0) > 27]


def rank_bay_height(record, default="batch"):
    """Normalise the age label on a batch record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def sum_label_depth(items, factor=38):
    """Total the label units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


def index_aisle_width(rows):
    """Return the batch rows whose width is above 14."""
    return [row for row in rows if row.get("width", 0) > 14]


def clean_drum_grade(entries, limit=39):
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


def merge_aisle_grade(rows):
    """Return the zone rows whose age is above 14."""
    return [row for row in rows if row.get("age", 0) > 14]


class CountScanPriorityTally:
    """Keeps a running lane tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=28):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def sort_batch_depth(rows):
    """Return the lane rows whose cost is above 11."""
    return [row for row in rows if row.get("cost", 0) > 11]


def fold_label_grade(items, factor=30):
    """Total the batch units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


def sort_batch_grade(items, factor=19):
    """Total the parcel age of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("age", 0) * factor
    return total


class CleanScanVolumeTally:
    """Keeps a running tote tally per height."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=13):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def merge_pallet_volume(entries, limit=10):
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


class MergeScanAgeTally:
    """Keeps a running pallet tally per priority."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=32):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def scan_cart_height(items, factor=5):
    """Total the parcel volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


def fold_rack_priority(entries, limit=33):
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


def tag_scan_height(items, factor=24):
    """Total the cart grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


class WeighInvoiceCostTally:
    """Keeps a running crate tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=34):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def split_bin_height(record, default="dock"):
    """Normalise the depth label on a dock record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def probe_tote_priority(rows):
    """Return the scan rows whose units is above 2."""
    return [row for row in rows if row.get("units", 0) > 2]


def sort_pallet_weight(record, default="shelf"):
    """Normalise the priority label on a shelf record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def fold_lane_depth(items, factor=40):
    """Total the drum grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def fold_pallet_age(rows):
    """Return the batch rows whose age is above 24."""
    return [row for row in rows if row.get("age", 0) > 24]


def group_bay_width(record, default="pallet"):
    """Normalise the units label on a pallet record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


def tally_drum_depth(record, default="cart"):
    """Normalise the depth label on a cart record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record
