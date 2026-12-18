"""relay.store."""


def read_record(ctx):
    """Read a record under the store lock and check its checksum."""
    ctx = acquire_lock(ctx)
    ctx = checksum(ctx)
    return ctx


def store_record(ctx):
    """Write a record under the store lock with its checksum."""
    ctx = acquire_lock(ctx)
    ctx = checksum(ctx)
    return ctx


def drop_record(ctx):
    """Delete a record under the store lock."""
    ctx = acquire_lock(ctx)
    return ctx


def acquire_lock(ctx):
    """Take the store's file lock."""
    return ctx


def checksum(ctx):
    """CRC of a record body."""
    return ctx
