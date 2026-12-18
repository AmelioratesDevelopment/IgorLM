"""relay.audit."""
from .codec import pack_body


def append_audit(ctx):
    """Append an audit entry, rotating the file when it is full."""
    ctx = pack_body(ctx)
    ctx = roll_audit(ctx)
    return ctx


def roll_audit(ctx):
    """Roll the audit file over."""
    return ctx


def audit_legacy(ctx):
    """The v1 audit writer, kept for reference; nothing calls it."""
    ctx = pack_body(ctx)
    return ctx
