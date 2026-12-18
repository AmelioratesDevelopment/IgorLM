#!/usr/bin/env python3
"""feature_rename_project Task 4.3 (FR-17, NFR-7): every browser tab IgorLM opens shows the
IgorLM icon.

Four places emit a full HTML document, and none set an icon, so a tab showed the browser's
default. The icon is assets/igorlm-64.png, put in each page's <head> as one data: URI by
igorlm/favicon.py, so it works the same when a report is opened from a file:// URL and needs
no route. The dashboard's CSP gains `img-src data:` and nothing else (without it the browser
blocks the icon).

  * the asset is a 64 x 64, 8-bit RGBA PNG (IHDR read with struct)
  * data_uri(path) is the bare data: URI of the PNG at that path, decoding to exactly the
    file's bytes, and link_tag() is one <link rel=icon> around the same URI (T-14)
  * a missing, empty, truncated, non-PNG, oversized or unreadable file gives "" from both
    (never an exception); the one cap is 64 KB, and a file of exactly that size is accepted
  * lockup_uri() is the same for the page heading's image, assets/igorlm-lockup-96.png
    (Task 4.4, FR-16; the page's own assertions are in test_settings_tabs)
  * the dashboard page (GET /settings and GET /dashboard are served from page_html) has the tag
    once, in its <head>, and no template marker is left over
  * the dashboard CSP is the old string plus `img-src data:` (the served route is pinned in
    test_settings_api and test_dashboard_api)
  * the performance report (its page, working page and failure page), the cost report and the
    launcher's failure page each have the tag in their <head>

MOCKING (RULE 5): none. A missing asset is a path that does not exist, handed to the helper;
every other failure case is a real file in a scratch directory. The pages are rendered by their
own entry points.

Run: .venv/bin/python tests/test_favicon.py (from the repo root)
"""
import atexit
import base64
import json
import os
import pathlib
import re
import shutil
import struct
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

# Hermetic: HOME is a temp dir (no state dir or Claude settings of the user's can be read or
# written), cost.py reads the Claude settings file named here at import, never the real one,
# and the page module sees a closed port as the balancer, never the live one.
SCRATCH = tempfile.mkdtemp(prefix="igorlm-favicon-test-")
atexit.register(shutil.rmtree, SCRATCH, True)
os.environ["HOME"] = SCRATCH
SETTINGS = os.path.join(SCRATCH, "settings.json")
with open(SETTINGS, "w", encoding="utf-8") as _f:
    json.dump({"cleanupPeriodDays": 30}, _f)
os.environ["IGORLM_CLAUDE_SETTINGS"] = SETTINGS
os.environ["IGORLM_BALANCER"] = st.closed_url() + "/v1"

ASSET = os.path.join(ROOT, "assets", "igorlm-64.png")
LOCKUP = os.path.join(ROOT, "assets", "igorlm-lockup-96.png")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_HEAD = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01"     # how a JPEG file starts: not a PNG
URI_SHAPE = re.compile(r"data:image/png;base64,([A-Za-z0-9+/=]+)")
TAG_SHAPE = re.compile(r'<link rel="icon" type="image/png" sizes="64x64" '
                       r'href="(data:image/png;base64,[A-Za-z0-9+/=]+)">')
OLD_CSP = ("frame-ancestors 'none'; default-src 'none'; script-src 'nonce-{n}'; "
           "style-src 'nonce-{n}'; connect-src 'self'; frame-src 'self'")
NONCE = "favicontest0123456789"
EFF_DATA = os.path.join(ROOT, "tests", "fixtures", "perf_golden", "eff_section_data.json")


def asset_bytes():
    with open(ASSET, "rb") as f:
        return f.read()


def scratch_file(name, content):
    """A real file in the scratch directory holding `content`."""
    path = os.path.join(SCRATCH, name)
    with open(path, "wb") as f:
        f.write(content)
    return path


def unusable_files(cap):
    """label -> a path the helper must refuse: none is a readable PNG of at most `cap` bytes."""
    cases = {"missing": os.path.join(SCRATCH, "no-such-icon.png"), "directory": SCRATCH}
    for label, content in (("empty", b""), ("text", b"not a png at all"), ("jpeg", JPEG_HEAD),
                           ("short signature", PNG_SIGNATURE[:5]),
                           ("wrong signature", PNG_SIGNATURE[:7] + b"X"),
                           ("oversized", PNG_SIGNATURE + b"\0" * (cap - len(PNG_SIGNATURE) + 1))):
        cases[label] = scratch_file(label.replace(" ", "-") + ".png", content)
    return cases


def tag():
    """The tag the pages must carry (the module's own default)."""
    from igorlm import favicon
    return favicon.link_tag()


def assert_in_head(page, what):
    """The tag appears exactly once and between <head> and </head>."""
    t = tag()
    assert t, "the shipped asset gives a tag"
    assert page.count(t) == 1, f"{what}: the icon tag appears {page.count(t)} times"
    assert page.index("<head") < page.index(t) < page.index("</head>"), f"{what}: not in <head>"


# ---- the asset and the module ----------------------------------------------------------------
def t1_the_asset_is_a_64x64_rgba_png():
    data = asset_bytes()
    assert data[:8] == PNG_SIGNATURE, data[:8]
    length, kind = struct.unpack(">I4s", data[8:16])
    assert (length, kind) == (13, b"IHDR"), (length, kind)
    width, height, depth, colour = struct.unpack(">IIBB", data[16:26])
    assert (width, height) == (64, 64), (width, height)
    assert (depth, colour) == (8, 6), f"8-bit RGBA expected, got depth {depth} colour {colour}"


def t2_link_tag_is_one_icon_link_that_decodes_to_the_asset():
    from igorlm import favicon
    t = favicon.link_tag()
    m = TAG_SHAPE.fullmatch(t)
    assert m, t[:200]
    assert base64.b64decode(m.group(1).split(",", 1)[1], validate=True) == asset_bytes()
    assert favicon.link_tag(ASSET) == t, "an explicit path to the asset gives the default tag"
    assert favicon.link_tag() == t, "a second default call gives the same tag"
    assert favicon.ICON == ASSET, "the module names the shipped tab icon"


def t3_a_file_that_is_not_a_readable_png_gives_an_empty_tag():
    from igorlm import favicon
    for label, path in unusable_files(favicon.MAX_BYTES).items():
        assert favicon.link_tag(path) == "", label


def t9_data_uri_of_a_png_decodes_to_the_files_bytes():
    from igorlm import favicon
    assert favicon.MAX_BYTES == 64 * 1024, "one cap, 64 KB"
    at_the_cap = PNG_SIGNATURE + b"\x01" * (favicon.MAX_BYTES - len(PNG_SIGNATURE))
    for label, content in (("the shipped icon", asset_bytes()),
                           ("a signature and nothing else", PNG_SIGNATURE),
                           ("exactly the cap", at_the_cap)):
        path = scratch_file("valid-" + label.replace(" ", "-") + ".png", content)
        m = URI_SHAPE.fullmatch(favicon.data_uri(path))
        assert m, (label, favicon.data_uri(path)[:80])
        assert base64.b64decode(m.group(1), validate=True) == content, label
    assert favicon.data_uri(pathlib.Path(ASSET)) == favicon.data_uri(ASSET), "str or PathLike"


def t10_data_uri_of_an_unusable_file_is_empty():
    from igorlm import favicon
    for label, path in unusable_files(favicon.MAX_BYTES).items():
        assert favicon.data_uri(path) == "", label


def t11_link_tag_wraps_data_uri():
    from igorlm import favicon
    path = scratch_file("wrapped.png", PNG_SIGNATURE + b"wrapped")
    uri = favicon.data_uri(path)
    m = TAG_SHAPE.fullmatch(favicon.link_tag(path))
    assert uri and m and m.group(1) == uri, favicon.link_tag(path)[:200]
    assert TAG_SHAPE.fullmatch(favicon.link_tag()).group(1) == favicon.data_uri(favicon.ICON)


def t12_lockup_uri_is_the_shipped_lockup_under_the_one_cap():
    """Task 4.4 (FR-16): the page heading's image goes through the same helper."""
    from igorlm import favicon
    assert favicon.LOCKUP == LOCKUP, "the module names the shipped lockup"
    with open(LOCKUP, "rb") as f:
        data = f.read()
    assert data[:8] == PNG_SIGNATURE and len(data) <= favicon.MAX_BYTES, len(data)
    assert struct.unpack(">II", data[16:24]) == (263, 96), "263 x 96"
    m = URI_SHAPE.fullmatch(favicon.lockup_uri())
    assert m and base64.b64decode(m.group(1), validate=True) == data
    assert favicon.lockup_uri() == favicon.data_uri(LOCKUP) == favicon.lockup_uri()


# ---- the dashboard ---------------------------------------------------------------------------
def t4_the_dashboard_page_has_the_tag_in_its_head_and_no_marker_is_left():
    from igorlm import settings_page as sp
    page = sp.page_html(NONCE)
    assert_in_head(page, "dashboard")
    assert "{{" not in page, "every template marker is replaced"


def t5_the_dashboard_csp_gains_img_src_data_and_nothing_else():
    from igorlm import settings_page as sp
    headers, nonce = sp._headers()
    csp = headers["Content-Security-Policy"]
    assert csp.endswith("; img-src data:"), csp
    old = OLD_CSP.format(n=nonce)
    assert csp.replace("; img-src data:", "", 1) == old, csp
    assert [d for d in csp.split("; ") if d.startswith("img-src")] == ["img-src data:"], csp


# ---- the reports and the launcher ------------------------------------------------------------
def t6_the_performance_report_pages_have_the_tag_in_their_head():
    from igorlm import perf_render
    with open(EFF_DATA, encoding="utf-8") as f:
        report = json.load(f)
    assert_in_head(perf_render.page({"claude_use": {"report": report}}), "performance report")
    assert_in_head(perf_render.progress_page([("check the indexes", "running")], 1.0),
                   "performance working page")
    assert_in_head(perf_render.error_page("it failed", "igorlmctl performance"),
                   "performance failure page")


def t7_the_cost_report_has_the_tag_in_its_head():
    from igorlm import cost
    d = os.path.join(SCRATCH, "cost")
    page = cost.render_html(days=None, roots=[os.path.join(d, "projects")],
                            index_path=os.path.join(d, "idx.json"),
                            ledger_path=os.path.join(d, "ledger.jsonl"),
                            pricing_path=os.path.join(d, "absent.toml"))
    assert_in_head(page, "cost report")
    assert page.index(tag()) + len(tag()) == page.index("<title>"), "immediately before <title>"


def t8_the_launcher_failure_page_has_the_tag_in_its_head():
    from igorlm import launch
    state = os.path.join(SCRATCH, "launch-state")
    os.makedirs(state)
    path = launch.write_error_page(state, "start igorlm.service", "exit 1",
                                   "http://127.0.0.1:1236/dashboard", ["a note"])
    with open(path, encoding="utf-8") as f:
        page = f.read()
    assert_in_head(page, "launcher failure page")
    assert tag() + "<title>IgorLM did not start</title>" in page, page[:400]


TESTS = [t1_the_asset_is_a_64x64_rgba_png,
         t2_link_tag_is_one_icon_link_that_decodes_to_the_asset,
         t3_a_file_that_is_not_a_readable_png_gives_an_empty_tag,
         t9_data_uri_of_a_png_decodes_to_the_files_bytes,
         t10_data_uri_of_an_unusable_file_is_empty,
         t11_link_tag_wraps_data_uri,
         t12_lockup_uri_is_the_shipped_lockup_under_the_one_cap,
         t4_the_dashboard_page_has_the_tag_in_its_head_and_no_marker_is_left,
         t5_the_dashboard_csp_gains_img_src_data_and_nothing_else,
         t6_the_performance_report_pages_have_the_tag_in_their_head,
         t7_the_cost_report_has_the_tag_in_its_head,
         t8_the_launcher_failure_page_has_the_tag_in_its_head]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                 # a red test names itself and the reason
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
