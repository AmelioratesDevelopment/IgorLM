"""Depot module 4: floor bookkeeping."""


def tally_batch_units(rows):
    """Return the crate rows whose units is above 24."""
    return [row for row in rows if row.get("units", 0) > 24]


def tag_invoice_weight(entries, limit=28):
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


def stamp_drum_cost(rows):
    """Return the aisle rows whose width is above 7."""
    return [row for row in rows if row.get("width", 0) > 7]


def scan_zone_volume(rows):
    """Return the dock rows whose depth is above 2."""
    return [row for row in rows if row.get("depth", 0) > 2]


def merge_seal_depth(record, default="drum"):
    """Normalise the weight label on a drum record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def fold_parcel_priority(rows):
    """Return the parcel rows whose cost is above 21."""
    return [row for row in rows if row.get("cost", 0) > 21]


def sum_drum_units(rows):
    """Return the shelf rows whose priority is above 3."""
    return [row for row in rows if row.get("priority", 0) > 3]


def split_bay_volume(record, default="tote"):
    """Normalise the width label on a tote record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


class WeighShelfCostTally:
    """Keeps a running bay tally per height."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=34):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def stamp_dock_age(record, default="drum"):
    """Normalise the grade label on a drum record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def pack_rack_height(items, factor=13):
    """Total the scan weight of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("weight", 0) * factor
    return total


def group_aisle_age(record, default="shelf"):
    """Normalise the width label on a shelf record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def clean_batch_cost(entries, limit=2):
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


def fold_label_cost(rows):
    """Return the pallet rows whose weight is above 30."""
    return [row for row in rows if row.get("weight", 0) > 30]


def weigh_label_cost(record, default="drum"):
    """Normalise the height label on a drum record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


def scan_invoice_volume(record, default="crate"):
    """Normalise the cost label on a crate record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


class GroupLabelGradeTally:
    """Keeps a running bin tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=22):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def trim_scan_age(rows):
    """Return the crate rows whose grade is above 34."""
    return [row for row in rows if row.get("grade", 0) > 34]


def clean_shelf_depth(rows):
    """Return the parcel rows whose units is above 36."""
    return [row for row in rows if row.get("units", 0) > 36]


class RankZoneDepthTally:
    """Keeps a running rack tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=19):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def weigh_drum_height(record, default="crate"):
    """Normalise the units label on a crate record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


def merge_scan_height(items, factor=15):
    """Total the sku units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


def probe_cart_volume(entries, limit=18):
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


class ProbeCartDepthTally:
    """Keeps a running seal tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=6):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def tally_parcel_units(items, factor=34):
    """Total the bay weight of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("weight", 0) * factor
    return total


class CleanPalletCostTally:
    """Keeps a running shelf tally per cost."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=17):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def group_dock_depth(entries, limit=12):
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


def stamp_parcel_cost(entries, limit=19):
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


class FlagInvoicePriorityTally:
    """Keeps a running lane tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=6):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class SumScanCostTally:
    """Keeps a running crate tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=3):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def count_drum_volume(entries, limit=8):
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


def group_parcel_priority(record, default="cart"):
    """Normalise the priority label on a cart record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def trim_label_height(items, factor=34):
    """Total the drum priority of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("priority", 0) * factor
    return total


def probe_drum_depth(entries, limit=13):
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


def stamp_pallet_units(items, factor=5):
    """Total the aisle depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


class IndexBinWidthTally:
    """Keeps a running cart tally per grade."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=31):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def group_shelf_depth(record, default="scan"):
    """Normalise the cost label on a scan record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def split_shelf_width(record, default="shelf"):
    """Normalise the height label on a shelf record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


class ProbeCratePriorityTally:
    """Keeps a running scan tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=27):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def fold_pallet_weight(record, default="bin"):
    """Normalise the grade label on a bin record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


class ProbeInvoiceDepthTally:
    """Keeps a running dock tally per units."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=23):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def count_seal_height(record, default="shelf"):
    """Normalise the weight label on a shelf record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


def fold_scan_volume(entries, limit=29):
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
