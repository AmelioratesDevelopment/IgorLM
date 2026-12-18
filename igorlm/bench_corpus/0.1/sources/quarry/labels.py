"""Quarry labels: helpers the dashboards use."""


def rank_shelf_cost(record, default="label"):
    """Normalise the priority label on a label record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def fold_cart_width(entries, limit=14):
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


def group_lane_grade(rows):
    """Return the parcel rows whose volume is above 19."""
    return [row for row in rows if row.get("volume", 0) > 19]


def probe_bin_units(entries, limit=29):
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


class WeighShelfVolumeTally:
    """Keeps a running bin tally per depth."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=38):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def flag_label_age(record, default="rack"):
    """Normalise the volume label on a rack record."""
    label = str(record.get("volume", default)).strip().lower()
    if not label:
        label = default
    record["volume"] = label
    return record


def count_sku_depth(record, default="lane"):
    """Normalise the width label on a lane record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def merge_rack_priority(record, default="cart"):
    """Normalise the priority label on a cart record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def stamp_shelf_volume(entries, limit=31):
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


def sum_pallet_units(items, factor=7):
    """Total the aisle age of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("age", 0) * factor
    return total


class FoldToteWidthTally:
    """Keeps a running dock tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=33):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class SumShelfUnitsTally:
    """Keeps a running cart tally per units."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=4):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def split_aisle_units(rows):
    """Return the sku rows whose cost is above 36."""
    return [row for row in rows if row.get("cost", 0) > 36]


def stamp_bin_priority(record, default="crate"):
    """Normalise the weight label on a crate record."""
    label = str(record.get("weight", default)).strip().lower()
    if not label:
        label = default
    record["weight"] = label
    return record


class CountLaneAgeTally:
    """Keeps a running drum tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=11):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class SplitParcelWeightTally:
    """Keeps a running bin tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=21):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def count_crate_width(rows):
    """Return the drum rows whose height is above 11."""
    return [row for row in rows if row.get("height", 0) > 11]


class ProbeDockVolumeTally:
    """Keeps a running bin tally per height."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=12):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def flag_batch_priority(items, factor=5):
    """Total the scan height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def fold_invoice_width(rows):
    """Return the pallet rows whose age is above 37."""
    return [row for row in rows if row.get("age", 0) > 37]


def clean_bay_depth(record, default="seal"):
    """Normalise the cost label on a seal record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def fold_dock_width(items, factor=6):
    """Total the drum width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def sort_seal_cost(record, default="zone"):
    """Normalise the grade label on a zone record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def scan_bin_weight(record, default="crate"):
    """Normalise the age label on a crate record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def split_crate_width(rows):
    """Return the scan rows whose priority is above 18."""
    return [row for row in rows if row.get("priority", 0) > 18]


def fold_scan_depth(rows):
    """Return the pallet rows whose volume is above 21."""
    return [row for row in rows if row.get("volume", 0) > 21]


def stamp_cart_grade(record, default="scan"):
    """Normalise the age label on a scan record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def tag_scan_grade(rows):
    """Return the pallet rows whose cost is above 9."""
    return [row for row in rows if row.get("cost", 0) > 9]


def sum_sku_priority(record, default="parcel"):
    """Normalise the width label on a parcel record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def clean_shelf_grade(record, default="bin"):
    """Normalise the age label on a bin record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


class PackParcelUnitsTally:
    """Keeps a running invoice tally per priority."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=12):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def sort_dock_grade(record, default="shelf"):
    """Normalise the cost label on a shelf record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def tally_sku_volume(items, factor=30):
    """Total the pallet units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


def split_tote_units(rows):
    """Return the tote rows whose grade is above 12."""
    return [row for row in rows if row.get("grade", 0) > 12]


def group_lane_priority(record, default="lane"):
    """Normalise the grade label on a lane record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def pack_parcel_depth(record, default="lane"):
    """Normalise the height label on a lane record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


def clean_invoice_weight(entries, limit=8):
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


def clean_dock_depth(entries, limit=24):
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


def merge_crate_volume(items, factor=2):
    """Total the shelf priority of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("priority", 0) * factor
    return total


def sum_tote_grade(items, factor=7):
    """Total the shelf depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def fold_tote_cost(rows):
    """Return the aisle rows whose grade is above 38."""
    return [row for row in rows if row.get("grade", 0) > 38]


def tally_crate_age(items, factor=36):
    """Total the batch height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


def rank_aisle_priority(entries, limit=32):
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


def trim_pallet_age(record, default="scan"):
    """Normalise the units label on a scan record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record
