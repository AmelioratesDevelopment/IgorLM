"""relay.handlers."""
from .audit import append_audit
from .codec import pack_body, unpack_body
from .store import drop_record, read_record, store_record


def route_request(ctx):
    """Send a request to the handler for its method."""
    ctx = handle_get(ctx)
    ctx = handle_put(ctx)
    ctx = handle_delete(ctx)
    return ctx


def handle_get(ctx):
    """Read a record and decode it."""
    ctx = read_record(ctx)
    ctx = unpack_body(ctx)
    return ctx


def handle_put(ctx):
    """Encode the body, store it and audit the write."""
    ctx = pack_body(ctx)
    ctx = store_record(ctx)
    ctx = append_audit(ctx)
    return ctx


def handle_delete(ctx):
    """Delete a record and audit the deletion."""
    ctx = drop_record(ctx)
    ctx = append_audit(ctx)
    return ctx
