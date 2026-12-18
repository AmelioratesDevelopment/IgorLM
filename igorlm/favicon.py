"""A PNG under assets/ as a data: URI, or nothing: the tab icon every page IgorLM opens carries,
and the lockup in the dashboard's heading.

data_uri(path) returns the bare `data:image/png;base64,...` URI of the PNG at `path`.
link_tag() wraps the shipped tab icon's (assets/igorlm-64.png, 64 x 64) in one
<link rel="icon">, and lockup_uri() is the shipped lockup's (assets/igorlm-lockup-96.png,
263 x 96); the <img> around it is the page's business (settings_page.heading). A data: URI
keeps a report that is opened from a file:// URL, or copied elsewhere, showing the icon, and
means no route and no second request. The dashboard's CSP allows it with `img-src data:`.

A page never fails over an image: a missing, unreadable, oversized or non-PNG file gives "", and
the page simply goes without it. The read, the size cap and the signature check live in one
function (_read_png), and the URI of a shipped file is built once per process.

Stdlib only: the launcher imports this on the system python3 with no venv.
"""
import base64
import functools
import os

_ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
ICON = os.path.join(_ASSETS, "igorlm-64.png")        # the tab icon
LOCKUP = os.path.join(_ASSETS, "igorlm-lockup-96.png")   # the dashboard heading: tile and wordmark
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_BYTES = 64 * 1024      # the one cap: a bigger file is not an image to inline in every page
URI_PREFIX = "data:image/png;base64,"     # how every URI this module returns begins
_LINK = '<link rel="icon" type="image/png" sizes="64x64" href="{}">'


def _read_png(path: str | os.PathLike[str]) -> bytes | None:
    """The file's bytes when it is a readable PNG of at most MAX_BYTES, else None."""
    try:
        with open(path, "rb") as f:
            data = f.read(MAX_BYTES + 1)
    except (OSError, ValueError):         # missing, a directory, unreadable, a NUL in the path
        return None
    if len(data) > MAX_BYTES or not data.startswith(PNG_SIGNATURE):
        return None
    return data


def data_uri(path: str | os.PathLike[str]) -> str:
    """The bare data: URI of the PNG at `path`; "" when that file is missing, unreadable, over
    MAX_BYTES or does not start with the PNG signature."""
    data = _read_png(path)
    if data is None:
        return ""
    return URI_PREFIX + base64.b64encode(data).decode("ascii")


@functools.cache
def _shipped_uri(path: str) -> str:
    """data_uri() of a shipped file, built once per process."""
    return data_uri(path)


def link_tag(path: str | os.PathLike[str] | None = None) -> str:
    """The <link rel="icon"> tag for the PNG at `path`, or for the shipped tab icon when `path`
    is None (built once and cached); "" when data_uri() gives "" for that file."""
    uri = _shipped_uri(ICON) if path is None else data_uri(path)
    return _LINK.format(uri) if uri else ""


def lockup_uri() -> str:
    """The shipped lockup's bare data: URI (built once and cached), or "" as data_uri() gives."""
    return _shipped_uri(LOCKUP)
