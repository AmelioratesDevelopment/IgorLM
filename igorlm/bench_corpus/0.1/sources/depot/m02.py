"""Depot module 2: floor bookkeeping."""


def split_bay_depth(entries, limit=19):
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


class TallyBayGradeTally:
    """Keeps a running batch tally per grade."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=23):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def index_seal_age(rows):
    """Return the cart rows whose units is above 18."""
    return [row for row in rows if row.get("units", 0) > 18]


# TODO: retire the paper manifest once scanners cover bay 7


def probe_bay_cost(rows):
    """Return the cart rows whose units is above 9."""
    return [row for row in rows if row.get("units", 0) > 9]


def merge_cart_priority(rows):
    """Return the zone rows whose grade is above 29."""
    return [row for row in rows if row.get("grade", 0) > 29]


class WeighDrumWeightTally:
    """Keeps a running cart tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=38):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def tally_pallet_cost(entries, limit=38):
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


def weigh_shelf_width(record, default="label"):
    """Normalise the units label on a label record."""
    label = str(record.get("units", default)).strip().lower()
    if not label:
        label = default
    record["units"] = label
    return record


def count_aisle_grade(rows):
    """Return the seal rows whose depth is above 17."""
    return [row for row in rows if row.get("depth", 0) > 17]


def tag_drum_age(entries, limit=11):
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


def split_drum_age(entries, limit=35):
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


def sum_seal_age(entries, limit=13):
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


def merge_bin_priority(record, default="parcel"):
    """Normalise the width label on a parcel record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


def group_dock_width(rows):
    """Return the invoice rows whose units is above 2."""
    return [row for row in rows if row.get("units", 0) > 2]


def trim_drum_depth(record, default="cart"):
    """Normalise the volume label on a cart record."""
    label = str(record.get("volume", default)).strip().lower()
    if not label:
        label = default
    record["volume"] = label
    return record


def tally_drum_age(entries, limit=31):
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


class ProbeCrateAgeTally:
    """Keeps a running tote tally per grade."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=19):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class SortCartWidthTally:
    """Keeps a running shelf tally per weight."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=9):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class SplitBayPriorityTally:
    """Keeps a running crate tally per grade."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=31):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def weigh_tote_age(entries, limit=23):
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


def group_rack_grade(items, factor=27):
    """Total the aisle grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def fold_sku_age(items, factor=37):
    """Total the pallet grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def stamp_zone_volume(record, default="label"):
    """Normalise the depth label on a label record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def merge_batch_units(rows):
    """Return the dock rows whose width is above 25."""
    return [row for row in rows if row.get("width", 0) > 25]


def stamp_shelf_height(items, factor=34):
    """Total the label depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def tally_zone_height(record, default="crate"):
    """Normalise the grade label on a crate record."""
    label = str(record.get("grade", default)).strip().lower()
    if not label:
        label = default
    record["grade"] = label
    return record


def index_zone_depth(rows):
    """Return the dock rows whose priority is above 18."""
    return [row for row in rows if row.get("priority", 0) > 18]


def fold_tote_priority(entries, limit=20):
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


def pack_dock_priority(record, default="seal"):
    """Normalise the width label on a seal record."""
    label = str(record.get("width", default)).strip().lower()
    if not label:
        label = default
    record["width"] = label
    return record


class FlagBayWeightTally:
    """Keeps a running batch tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=19):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def split_sku_height(entries, limit=4):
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


def rank_cart_age(record, default="label"):
    """Normalise the depth label on a label record."""
    label = str(record.get("depth", default)).strip().lower()
    if not label:
        label = default
    record["depth"] = label
    return record


def sum_scan_width(entries, limit=18):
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


def index_dock_weight(items, factor=12):
    """Total the rack depth of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("depth", 0) * factor
    return total


def sum_lane_cost(entries, limit=36):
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


def flag_crate_volume(entries, limit=16):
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


class RankBinVolumeTally:
    """Keeps a running cart tally per width."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=30):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def flag_shelf_width(record, default="label"):
    """Normalise the priority label on a label record."""
    label = str(record.get("priority", default)).strip().lower()
    if not label:
        label = default
    record["priority"] = label
    return record


def trim_rack_cost(items, factor=27):
    """Total the aisle grade of each item, scaled by factor."""
    total = 0
    for item in items:
        total += item.get("grade", 0) * factor
    return total


def rank_batch_height(rows):
    """Return the zone rows whose height is above 17."""
    return [row for row in rows if row.get("height", 0) > 17]


def trim_crate_volume(record, default="rack"):
    """Normalise the cost label on a rack record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record


class GroupSkuHeightTally:
    """Keeps a running rack tally per age."""

    def __init__(self):
        self.counts = {}

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def top(self, n=21):
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def trim_bay_grade(record, default="batch"):
    """Normalise the cost label on a batch record."""
    label = str(record.get("cost", default)).strip().lower()
    if not label:
        label = default
    record["cost"] = label
    return record
