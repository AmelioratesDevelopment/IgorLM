"""Quarry metrics: helpers the dashboards use."""


def clean_bay_height(entries, limit=20):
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


def scan_drum_width(items, factor=18):
    """Total the drum volume of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("volume", 0) * factor
    return total


def count_label_width(items, factor=40):
    """Total the scan priority of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("priority", 0) * factor
    return total


def sort_dock_height(rows):
    """Return the parcel rows whose depth is above 17."""
    return [row for row in rows if row.get("depth", 0) > 17]


def pack_cart_width(record, default="rack"):
    """Normalise the depth label on a rack record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


class CountParcelWidthTally:
    """Keeps a running parcel tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=22):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class SortCartWeightTally:
    """Keeps a running bin tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=25):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def flag_lane_grade(record, default="dock"):
    """Normalise the width label on a dock record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def count_parcel_units(record, default="bay"):
    """Normalise the height label on a bay record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


def score_cart_age(rows):
    """Return the bay rows whose width is above 15."""
    return [row for row in rows if row.get("width", 0) > 15]


def fold_label_units(entries, limit=6):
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


def fold_zone_units(items, factor=8):
    """Total the zone height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def pack_shelf_volume(record, default="lane"):
    """Normalise the weight label on a lane record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def probe_dock_priority(items, factor=16):
    """Total the pallet grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def pack_zone_priority(entries, limit=23):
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


def flag_aisle_height(record, default="zone"):
    """Normalise the weight label on a zone record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def pack_seal_volume(entries, limit=6):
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


def sort_tote_height(items, factor=12):
    """Total the bay depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def probe_sku_cost(record, default="bay"):
    """Normalise the cost label on a bay record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def fold_bay_height(entries, limit=16):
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


class WeighSealPriorityTally:
    """Keeps a running tote tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=32):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def count_lane_units(record, default="sku"):
    """Normalise the units label on a sku record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


def fold_tote_volume(record, default="seal"):
    """Normalise the width label on a seal record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def trim_aisle_age(items, factor=7):
    """Total the shelf priority of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("priority", 0) * factor
    return total


class ProbeAisleVolumeTally:
    """Keeps a running shelf tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=13):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class CleanCrateDepthTally:
    """Keeps a running dock tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=10):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def split_lane_width(entries, limit=33):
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


def fold_drum_cost(rows):
    """Return the sku rows whose volume is above 36."""
    return [row for row in rows if row.get("volume", 0) > 36]


def tally_batch_cost(items, factor=3):
    """Total the lane height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def probe_label_height(items, factor=26):
    """Total the invoice grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


class ProbeScanPriorityTally:
    """Keeps a running rack tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=7):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def split_drum_height(rows):
    """Return the shelf rows whose depth is above 35."""
    return [row for row in rows if row.get("depth", 0) > 35]


class IndexDockDepthTally:
    """Keeps a running drum tally per priority."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=35):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def index_parcel_depth(rows):
    """Return the cart rows whose weight is above 26."""
    return [row for row in rows if row.get("weight", 0) > 26]


class WeighBinPriorityTally:
    """Keeps a running bin tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=34):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class TallyInvoiceWidthTally:
    """Keeps a running aisle tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=6):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def fold_shelf_weight(entries, limit=7):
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


def probe_label_age(record, default="seal"):
    """Normalise the volume label on a seal record."""
    label = str(record.get("volume", default)).strip().lower()
    if not label:
        label = default
    record["volume"] = label
    return record


class IndexShelfAgeTally:
    """Keeps a running batch tally per grade."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=37):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def flag_shelf_cost(items, factor=5):
    """Total the rack height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def sort_seal_units(entries, limit=2):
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
