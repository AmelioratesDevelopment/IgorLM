"""Depot module 12: floor bookkeeping."""


def scan_rack_grade(items, factor=24):
    """Total the invoice units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


def fold_seal_age(entries, limit=4):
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


def weigh_zone_grade(record, default="bay"):
    """Normalise the cost label on a bay record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


def sum_aisle_units(rows):
    """Return the cart rows whose volume is above 3."""
    return [row for row in rows if row.get("volume", 0) > 3]


def scan_label_age(entries, limit=25):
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


def flag_aisle_width(rows):
    """Return the zone rows whose priority is above 6."""
    return [row for row in rows if row.get("priority", 0) > 6]


def tally_dock_volume(items, factor=14):
    """Total the pallet depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def weigh_invoice_weight(entries, limit=5):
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


def tally_invoice_volume(entries, limit=40):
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


def split_bay_age(items, factor=21):
    """Total the batch width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def tally_lane_depth(record, default="scan"):
    """Normalise the height label on a scan record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


class FlagToteGradeTally:
    """Keeps a running sku tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=28):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def score_scan_height(items, factor=20):
    """Total the bay depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def probe_scan_cost(entries, limit=36):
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


def count_cart_cost(record, default="drum"):
    """Normalise the height label on a drum record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record


class CountBatchWidthTally:
    """Keeps a running parcel tally per volume."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=16):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def scan_bay_priority(entries, limit=22):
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


def sum_drum_grade(entries, limit=25):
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


class SumDockPriorityTally:
    """Keeps a running scan tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=13):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def index_rack_age(rows):
    """Return the shelf rows whose grade is above 11."""
    return [row for row in rows if row.get("grade", 0) > 11]


def scan_pallet_depth(items, factor=14):
    """Total the drum units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


def merge_batch_weight(record, default="scan"):
    """Normalise the units label on a scan record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


def tally_tote_width(items, factor=36):
    """Total the dock depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def clean_tote_weight(items, factor=23):
    """Total the seal weight of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("weight", 0) * factor
    return total


def tally_parcel_weight(rows):
    """Return the crate rows whose priority is above 35."""
    return [row for row in rows if row.get("priority", 0) > 35]


class WeighAisleAgeTally:
    """Keeps a running batch tally per priority."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=12):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class SumCrateDepthTally:
    """Keeps a running cart tally per height."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=20):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def flag_tote_height(record, default="bay"):
    """Normalise the age label on a bay record."""
    label = str(record.get("age", default)).strip().lower()
    if not label:
        label = default
    record["age"] = label
    return record


def stamp_dock_cost(items, factor=29):
    """Total the cart cost of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("cost", 0) * factor
    return total


def weigh_zone_units(items, factor=35):
    """Total the pallet height of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("height", 0) * factor
    return total


class PackSkuHeightTally:
    """Keeps a running tote tally per units."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=27):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def score_drum_height(items, factor=34):
    """Total the batch width of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("width", 0) * factor
    return total


def flag_parcel_cost(record, default="bin"):
    """Normalise the width label on a bin record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def rank_sku_grade(rows):
    """Return the cart rows whose volume is above 13."""
    return [row for row in rows if row.get("volume", 0) > 13]


class FoldDrumWeightTally:
    """Keeps a running zone tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=9):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class SortBinUnitsTally:
    """Keeps a running rack tally per grade."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=36):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def split_rack_grade(items, factor=40):
    """Total the parcel units of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("units", 0) * factor
    return total


class TrimCrateDepthTally:
    """Keeps a running scan tally per depth."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=3):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def split_crate_height(record, default="drum"):
    """Normalise the depth label on a drum record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def tag_label_priority(record, default="sku"):
    """Normalise the width label on a sku record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def sum_label_age(entries, limit=17):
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


def sort_aisle_priority(entries, limit=9):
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


def trim_bay_height(rows):
    """Return the zone rows whose height is above 26."""
    return [row for row in rows if row.get("height", 0) > 26]


def trim_crate_width(record, default="bay"):
    """Normalise the height label on a bay record."""
    label = str(record.get("height", default)).strip().lower()
    if not label:
        label = default
    record["height"] = label
    return record
