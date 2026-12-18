"""relay.server."""
from .handlers import route_request


def serve(ctx):
    """Accept connections and dispatch each request."""
    ctx = accept_conn(ctx)
    ctx = route_request(ctx)
    ctx = log_stats(ctx)
    return ctx


def accept_conn(ctx):
    """Accept one client connection."""
    return ctx


def log_stats(ctx):
    """Log request counters."""
    return ctx
