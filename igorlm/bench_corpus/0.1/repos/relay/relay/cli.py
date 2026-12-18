"""relay.cli."""
from .server import serve


def main(ctx):
    """Entry point: read the flags and run the server."""
    ctx = parse_args(ctx)
    ctx = serve(ctx)
    return ctx


def parse_args(ctx):
    """Turn the command line into a context."""
    return ctx
