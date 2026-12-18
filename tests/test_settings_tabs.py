#!/usr/bin/env python3
"""feature_lmstudio_model_catalog Phase 2, Task 2.2/2.3: the tabbed Settings page.

Covers T-20 (the assembled page parsed with html.parser: one vertical tablist, four tabs whose
aria-controls name existing tabpanels labelled back by them, exactly one selected tab holding
tabindex 0, the footer credit outside every panel, every script and style nonce'd, nothing
loaded from another origin, text-only rendering, the About and LM Studio content), T-21 (the
assembler: the order comes from settings_page.PANELS, and a missing or malformed fragment fails
with a named error), and `igorlmctl settings [panel]` (FR-13: `/settings#<panel>`, an unknown
panel refused). feature_dashboard Task 2.1: T-28 (the page's tabs are model_select.SETTINGS_PANELS,
Home first in U-2's order, the TUI's are TUI_PANELS, a subset) and T-34's settings_url half.

The page is the module's own assembled document (settings_page.page_html), and the assembler is
run on real fragment files: the shipped ones, and copies in a temp folder for the failure cases.
The CLI cases run the real bin/igorlmctl and `python3 -m igorlm.model_select` as child
processes with DISPLAY and WAYLAND_DISPLAY unset, so nothing is opened on the desktop, and with
IGORLM_BALANCER on a closed port. No daemon is needed here: nothing in this suite serves.

bug_mmproj_beside_chat_entry gate H1 (the catalog card's projector state): the badge, the
server's verdict shown as text, the job box's projector and a growing .part kept off the rebuild
check. Their pure functions run in node over plain data when a node runs here (found as
test_dashboard_page finds it); without one only their static checks run.

feature_rename_project Task 4.3 and 4.4 (FR-16, FR-17): the page's one <link> is the tab icon
and its heading is the lockup image, both inline data: PNGs and the only ones (T-13, T-16); with
no usable image file the heading is the name as text (T-14, EC-17: real unusable files in a temp
folder, handed to the real helper).

MOCKING (RULE 5): none.

Run: .venv/bin/python tests/test_settings_tabs.py (from the repo root)
"""
import atexit
import base64
import html.parser
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

# Nothing here saves a selection, but the model_select CLI runs as a child: it and this process
# see a closed port as the balancer, never the live :1235 (multi_engine T-39).
CLOSED_BALANCER = st.closed_url() + "/v1"
os.environ["IGORLM_BALANCER"] = CLOSED_BALANCER
try:
    from igorlm import settings_page as sp  # noqa: E402
except Exception as _exc:                      # the red phase: every test fails on its own
    print(f"settings_page not importable: {type(_exc).__name__}: {_exc}")
    sp = None
from igorlm import favicon  # noqa: E402
from igorlm import model_select as ms  # noqa: E402

CREDIT = "IgorLM, created by Blake Azuela"
LICENCE = "MIT"
NONCE = "t20nonce0123456789"
# The page's tabs and their labels, in the dashboard's order (feature_dashboard U-2: Home,
# Performance, then the four Settings tabs). The four Settings tabs' fragments must exist; Home's
# and Performance's arrive with Phase 3 (the page), and from then on the page must show them:
# WANT_PANELS is every page tab whose fragment ships, so the pins below need no skip.
PAGE_LABELS = [("home", "Home"), ("performance", "Performance"), ("models", "Models"),
               ("catalog", "Model catalog"), ("lmstudio", "LM Studio"), ("about", "About")]
SETTINGS_TABS = ("models", "catalog", "lmstudio", "about")
PANELS_DIR = os.path.join(ROOT, "igorlm", "settings_panels")
WANT_PANELS = [(i, label) for i, label in PAGE_LABELS
               if i in SETTINGS_TABS or os.path.exists(os.path.join(PANELS_DIR, f"{i}.html"))]
# Today's Models page ids, kept by the move into a fragment (Task 2.2).
MODELS_IDS = ("source", "note", "list", "privacy", "discovery", "candidates", "spread", "vision",
              "conn", "test", "test-result", "errors", "result", "save", "reload")
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source",
        "track", "wbr"}
FOREIGN = re.compile(r"^\s*(?:[a-z][a-z0-9+.-]*:|//)", re.I)
SHELL = os.path.join(ROOT, "igorlm", "settings_page.html")
# feature_rename_project Task 4.4 (FR-16): the page heading is the lockup image, inline
DISPLAY_NAME = "IgorLM"
LOCKUP = os.path.join(ROOT, "assets", "igorlm-lockup-96.png")
DATA_PNG = "data:image/png;base64,"


class Page(html.parser.HTMLParser):
    """Every start tag with its attributes and its ancestors' attributes, and every text run
    with the attributes of the elements around it."""

    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.stack, self.elements, self.texts = [], [], []
        self.feed(text)
        self.close()

    def _ancestors(self):
        return tuple(dict(attrs, _tag=tag) for tag, attrs in self.stack)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.elements.append((tag, a, self._ancestors()))
        if tag not in VOID:
            self.stack.append((tag, a))

    def handle_startendtag(self, tag, attrs):
        self.elements.append((tag, dict(attrs), self._ancestors()))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        if data.strip():
            self.texts.append((data.strip(), self._ancestors()))

    def role(self, role):
        return [(t, a) for t, a, _anc in self.elements if a.get("role") == role]

    def by_id(self, ident):
        return [(t, a) for t, a, _anc in self.elements if a.get("id") == ident]

    def text_of(self, ident):
        """All text inside the element with this id."""
        return " ".join(t for t, anc in self.texts if any(x.get("id") == ident for x in anc))


def page():
    return Page(sp.page_html(NONCE))


def _in_panel(ancestors):
    return any(x.get("role") == "tabpanel" for x in ancestors)


def _under_title(ancestors):
    return any(x.get("id") == "page-title" for x in ancestors)


# ---- T-20: the assembled page ----------------------------------------------------------------
def t20_one_vertical_tablist_and_four_tabs_with_their_panels():
    p = page()
    lists = p.role("tablist")
    assert len(lists) == 1, lists
    assert lists[0][1].get("aria-orientation") == "vertical", lists[0]
    assert lists[0][1].get("aria-label"), "the tablist is named for screen readers"
    tabs = p.role("tab")
    assert [a["id"] for _t, a in tabs] == [f"tab-{i}" for i, _l in WANT_PANELS], tabs
    assert [p.text_of(a["id"]) for _t, a in tabs] == [label for _i, label in WANT_PANELS]
    panels = {a["id"]: a for _t, a in p.role("tabpanel")}
    assert len(panels) == len(WANT_PANELS), sorted(panels)
    for _t, a in tabs:
        assert a.get("aria-controls") in panels, a
        assert panels[a["aria-controls"]].get("aria-labelledby") == a["id"], a
        assert _t == "button" and a.get("type") == "button", "a native button: Enter and Space"


def t20_exactly_one_selected_tab_holds_tabindex_zero():
    p = page()
    tabs = [a for _t, a in p.role("tab")]
    selected = [a for a in tabs if a.get("aria-selected") == "true"]
    assert len(selected) == 1 and selected[0]["id"] == "tab-home", selected
    assert all(a.get("aria-selected") in ("true", "false") for a in tabs), tabs
    assert [a["id"] for a in tabs if a.get("tabindex") == "0"] == ["tab-home"], tabs
    assert all(a.get("tabindex") == "-1" for a in tabs if a is not selected[0]), tabs
    panels = [a for _t, a in p.role("tabpanel")]
    shown = [a["id"] for a in panels if "hidden" not in a]
    assert shown == ["panel-home"], f"only the selected panel is shown: {shown}"


def t20_the_footer_credit_is_outside_every_panel():
    p = page()
    hits = [anc for text, anc in p.texts if CREDIT in text]
    outside = [anc for anc in hits if not _in_panel(anc)]
    assert outside, "the author credit is on the page itself, not in a panel"
    assert any(x["_tag"] == "footer" for x in outside[0]), outside[0]


def t20_every_script_and_style_carries_the_nonce():
    p = page()
    tags = [(t, a) for t, a, _anc in p.elements if t in ("script", "style")]
    assert len([t for t, _a in tags if t == "script"]) >= 2 + len(WANT_PANELS), tags
    assert all(a.get("nonce") == NONCE for _t, a in tags), tags
    assert "{{" not in sp.page_html(NONCE), "every template marker is replaced"


def _markup_findings(p):
    """[(tag, attribute, the value's first characters)] for every attribute of the parsed page
    `p` that loads from somewhere else or that the page's policy refuses: a URL attribute with
    a scheme or a `//` host, a style attribute, an event-handler attribute. The page's two
    inline PNGs are held to their own rule instead of the URL rule (FOREIGN matches any
    scheme, data: included): the heading's lockup must be one, and a <link>'s href is checked
    by the caller. Nothing else about a <link> is exempt."""
    found = []
    for tag, a, anc in p.elements:
        for attr in ("src", "href", "action", "formaction", "srcset"):
            if attr not in a or (tag, attr) == ("link", "href"):
                continue
            if (tag, attr) == ("img", "src") and _under_title(anc):
                # Task 4.4 (FR-16): the heading's lockup, the page's one other data: URI
                ok = a[attr].startswith(DATA_PNG)
            else:
                ok = not FOREIGN.match(a[attr])
            if not ok:
                found.append((tag, attr, a[attr][:60]))
        found += [(tag, k, (a[k] or "")[:60]) for k in a if k == "style" or k.startswith("on")]
    return found


def t20_nothing_comes_from_another_origin_and_markup_is_csp_safe():
    p = page()
    # feature_rename_project T-16 (FR-17): the one <link> is the tab icon, a data: URI the page
    # carries itself
    icons = [a for t, a, _anc in p.elements if t == "link"]
    assert len(icons) == 1 and icons[0].get("rel") == "icon", icons
    assert icons[0]["href"].startswith(DATA_PNG), icons[0]["href"][:60]
    assert _markup_findings(p) == [], _markup_findings(p)
    assert not [t for t, _a, _anc in p.elements if t in ("iframe", "object", "embed")]


def t20_the_markup_check_refuses_what_it_names_on_every_element():
    """The check itself, on the real page with one attribute planted at a time: a style, an
    event handler or a URL from elsewhere is a finding on any element, the tab icon's <link>
    included (tab-icon gate L3: only that element's href is exempt from the URL rule)."""
    text = sp.page_html(NONCE)
    assert _markup_findings(Page(text)) == []
    link, button = '<link rel="icon"', '<button type="button" role="tab"'
    planted = {(link, 'style="display:none"'): ("link", "style", "display:none"),
               (link, 'onload="x()"'): ("link", "onload", "x()"),
               (link, 'onerror="x()"'): ("link", "onerror", "x()"),
               (link, 'src="https://example.invalid/a.png"'):
                   ("link", "src", "https://example.invalid/a.png"),
               (button, 'style="color:red"'): ("button", "style", "color:red"),
               (button, 'onclick="x()"'): ("button", "onclick", "x()"),
               (button, 'formaction="//example.invalid/x"'):
                   ("button", "formaction", "//example.invalid/x")}
    for (opening, attribute), finding in planted.items():
        assert opening in text, f"the page has no {opening}"
        changed = text.replace(opening, f"{opening} {attribute}", 1)
        assert _markup_findings(Page(changed)) == [finding], (attribute, finding)


def t20_text_only_rendering_in_the_shell_and_every_fragment():
    sources = [SHELL] + [os.path.join(PANELS_DIR, f"{i}.html") for i, _l in WANT_PANELS]
    for path in sources:
        with open(path, encoding="utf-8") as f:
            src = f.read()
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write",
                       "eval(", "new Function"):
            assert banned not in src, (path, banned)


def t20_ids_are_unique_and_no_id_shadows_a_panel_hash():
    p = page()
    ids = [a["id"] for _t, a, _anc in p.elements if "id" in a]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    assert not dupes, dupes
    assert not set(ids) & {i for i, _l in WANT_PANELS}, "a #<panel> hash must not scroll"


def t20_the_models_panel_keeps_todays_ids():
    p = page()
    for ident in MODELS_IDS:
        found = [(t, a, anc) for t, a, anc in p.elements if a.get("id") == ident]
        assert len(found) == 1, (ident, found)
        assert any(x.get("id") == "panel-models" for x in found[0][2]), ident


def _fact(p, panel, term):
    """All the text of the <dd> after the <dt> saying `term` in `panel` (its runs, inline markup
    included, joined by spaces), or None when no <dt> says `term`."""
    runs = [(text, [x["_tag"] for x in anc]) for text, anc in p.texts
            if any(x.get("id") == panel for x in anc)]
    for i, (text, tags) in enumerate(runs):
        if tags[-1] == "dt" and text == term:
            value = []
            for later, later_tags in runs[i + 1:]:
                if "dd" not in later_tags:
                    break
                value.append(later)
            return " ".join(value)
    return None


def t20_about_and_lmstudio_content():
    p = page()
    about = p.text_of("panel-about")
    assert CREDIT in about, about
    licence = _fact(p, "panel-about", "Licence")
    assert licence == LICENCE, (licence, about)
    assert p.by_id("about-commit"), "the commit line is filled from the API"
    lms = p.by_id("lms-guidance")
    assert lms and lms[0][0] == "pre", "the install guidance is copyable text, never a link"
    with open(os.path.join(PANELS_DIR, "lmstudio.html"), encoding="utf-8") as f:
        script = f.read()
    assert "guidance.text" in script and "textContent" in script, "set as text"


def t20_the_tab_controller_handles_the_apg_keys_and_the_hash():
    with open(SHELL, encoding="utf-8") as f:
        src = f.read()
    for key in ('"ArrowDown"', '"ArrowUp"', '"Home"', '"End"'):
        assert key in src, key
    assert "hashchange" in src and "location.hash" in src, "hash deep links (FR-11)"
    assert "panels" in src and "register" in src, "the panels registry"


# ---- T-21: the assembler ---------------------------------------------------------------------
def _shell():
    with open(SHELL, encoding="utf-8") as f:
        return f.read()


# ---- feature_rename_project T-13, T-14, EC-17 (FR-16): the lockup in the page heading --------
def _lockup_bytes():
    with open(LOCKUP, "rb") as f:
        return f.read()


def rename_t13_the_heading_is_one_lockup_image_named_for_the_product():
    p = page()
    assert [t for t, _a in p.by_id("page-title")] == ["h1"], p.by_id("page-title")
    inside = [(t, a) for t, a, anc in p.elements if _under_title(anc)]
    assert [t for t, _a in inside] == ["img"], f"one img, no svg: {inside}"
    img = inside[0][1]
    assert img.get("alt") == DISPLAY_NAME == sp.DISPLAY_NAME, img.get("alt")
    assert img["src"].startswith(DATA_PNG), img["src"][:60]
    assert base64.b64decode(img["src"][len(DATA_PNG):], validate=True) == _lockup_bytes()
    assert p.text_of("page-title") == "", "the image is the heading's only content"
    # a class for the size, the real pixel size for the layout; no title, no style, not hidden
    assert sorted(img) == ["alt", "class", "height", "src", "width"], sorted(img)
    real = struct.unpack(">II", _lockup_bytes()[16:24])
    assert (int(img["width"]), int(img["height"])) == real == (263, 96), (img, real)
    text = sp.page_html(NONCE)
    assert "{{" not in text, "every template marker is replaced"
    assert f'<h1 id="page-title">{sp.heading(favicon.lockup_uri())}</h1>' in text


def rename_t13_the_only_data_uris_are_the_tab_icon_and_the_lockup():
    p = page()
    found = [(t, k) for t, a, _anc in p.elements for k, v in a.items()
             if v is not None and re.match(r"\s*data:", v, re.I)]
    assert found == [("link", "href"), ("img", "src")], found
    assert sp.page_html(NONCE).count("base64,") == 2, "no script or style carries one either"


def rename_t13_the_lockup_is_sized_by_one_class_rule_in_the_nonced_style():
    p = page()
    cls = [a["class"] for t, a, anc in p.elements if t == "img" and _under_title(anc)]
    assert len(cls) == 1, f"one image in the heading: {cls}"
    css = re.search(r'<style nonce="\{\{NONCE\}\}">(.*?)</style>', _shell(), re.S).group(1)
    rules = re.findall(r"(?m)^\." + re.escape(cls[0]) + r"\s*\{([^}]*)\}", css)
    assert len(rules) == 1, (cls, rules)
    assert re.search(r"\bheight:\s*\d+px", rules[0]) and re.search(r"\bwidth:\s*auto", rules[0])
    assert "brand-mark" not in _shell() and "filter" not in rules[0], "one image, both themes"


def rename_t14_the_heading_without_an_image_is_the_name_as_text():
    assert sp.heading("") == DISPLAY_NAME, "the fallback and the alt read one definition"
    assert f'alt="{sp.heading("")}"' in sp.heading(favicon.lockup_uri())
    hostile = sp.heading(DATA_PNG + '"><script>')
    assert hostile.startswith("<img ") and '"><script>' not in hostile, \
        "the URI is escaped as an attribute"


def rename_t14_a_value_that_is_not_an_inline_png_is_never_a_src():
    """Tab-icon gate L8: heading() makes an <img> only from the form favicon.data_uri() returns,
    an inline PNG. Any other string gives the name as text, like the empty string."""
    for value in ("x", 'x"><script>', "https://example.invalid/lockup.png",
                  "//example.invalid/lockup.png", "/assets/igorlm-lockup-96.png",
                  "javascript:alert(1)", "data:image/svg+xml;base64,AAAA",
                  "data:text/html;base64,AAAA", "data:image/png,AAAA", DATA_PNG[:-1],
                  " " + DATA_PNG + "AAAA", DATA_PNG.upper() + "AAAA"):
        assert sp.heading(value) == DISPLAY_NAME, value
    inline = sp.heading(DATA_PNG + "AAAA")
    assert inline.startswith(f'<img class="brand-lockup" src="{DATA_PNG}AAAA" '), inline
    assert sp.heading(favicon.lockup_uri()).startswith("<img "), "the shipped lockup is one"


def rename_ec17_an_unusable_lockup_file_leaves_the_name_as_text_and_the_page_whole():
    with tempfile.TemporaryDirectory(prefix="igorlm-lockup-test-") as d:
        cases = {"missing": os.path.join(d, "absent.png"), "a directory": d}
        for label, content in (("empty", b""), ("not a PNG", b"\xff\xd8\xff\xe0 a jpeg"),
                               ("too large", _lockup_bytes()[:8] + b"\0" * favicon.MAX_BYTES)):
            cases[label] = os.path.join(d, label.replace(" ", "-") + ".png")
            with open(cases[label], "wb") as f:
                f.write(content)
        for label, path in cases.items():
            shell = _shell().replace("{{HEADING}}", sp.heading(favicon.data_uri(path)))
            text = sp.assemble(shell, sp.PANELS, PANELS_DIR).replace("{{NONCE}}", NONCE)
            p = Page(text)
            assert p.text_of("page-title") == DISPLAY_NAME, (label, p.text_of("page-title"))
            assert not [t for t, _a, anc in p.elements if _under_title(anc)], label
            assert "{{HEADING}}" not in text and "<img" not in text, label
            assert [a["id"] for _t, a in p.role("tab")] == [f"tab-{i}" for i, _l in WANT_PANELS]


def t21_panels_and_order_come_from_settings_page_panels():
    assert sp.PANELS == WANT_PANELS, sp.PANELS
    for ident in SETTINGS_TABS:
        assert os.path.exists(os.path.join(PANELS_DIR, f"{ident}.html")), ident
    reordered = list(reversed(sp.PANELS))
    p = Page(sp.assemble(_shell(), reordered, PANELS_DIR).replace("{{NONCE}}", NONCE))
    assert [a["id"] for _t, a in p.role("tab")] == [f"tab-{i}" for i, _l in reordered]
    assert [a["id"] for _t, a in p.role("tabpanel")] == [f"panel-{i}" for i, _l in reordered]
    first = [a for _t, a in p.role("tab") if a.get("aria-selected") == "true"]
    assert [a["id"] for a in first] == ["tab-about"], first
    shown = [a["id"] for _t, a in p.role("tabpanel") if "hidden" not in a]
    assert shown == ["panel-about"], shown


# ---- T-28 (feature_dashboard Task 2.1): the page's tabs and the TUI's are two lists -------
def t28_the_page_tabs_are_model_select_settings_panels_home_first():
    assert ms.SETTINGS_PANELS == tuple(i for i, _l in PAGE_LABELS), ms.SETTINGS_PANELS
    assert ms.TUI_PANELS == SETTINGS_TABS, ms.TUI_PANELS
    assert set(ms.TUI_PANELS) <= set(ms.SETTINGS_PANELS), "every TUI tab is a page tab"
    assert [i for i, _l in sp.PANELS] == [i for i in ms.SETTINGS_PANELS
                                          if i in dict(WANT_PANELS)], "page order is U-2's"
    assert {i: sp.PANEL_LABELS[i] for i in ms.SETTINGS_PANELS} == dict(PAGE_LABELS)


def t34_settings_url_deep_links_the_dashboard_tabs():
    for panel in ("home", "performance"):
        assert ms.settings_url(panel).endswith(f"/settings#{panel}"), ms.settings_url(panel)
    r = _url("home")
    assert r.returncode == 0 and r.stdout.strip() == "http://127.0.0.1:45999/settings#home", r


def _refusal(folder):
    try:
        sp.assemble(_shell(), sp.PANELS, folder)
    except sp.PanelError as e:
        return str(e)
    raise AssertionError("assemble() accepted a broken panel folder")


def t21_a_missing_or_malformed_fragment_fails_with_a_named_error():
    with tempfile.TemporaryDirectory() as d:
        for ident, _l in sp.PANELS:
            shutil.copy(os.path.join(PANELS_DIR, f"{ident}.html"), d)
        os.unlink(os.path.join(d, "lmstudio.html"))
        text = _refusal(d)
        assert "lmstudio" in text and os.path.join(d, "lmstudio.html") in text, text
        with open(os.path.join(d, "lmstudio.html"), "w") as f:
            f.write('<section id="panel-lmstudio">no role</section>')
        text = _refusal(d)
        assert "lmstudio" in text and "tabpanel" in text, text
    with open(sp.__file__, encoding="utf-8") as f:
        src = f.read()
    assert re.search(r"^_PAGE = assemble\(", src, re.M), "assembled once, at import"


# ---- FR-13: igorlmctl settings [panel] -----------------------------------------------------
_SCRATCH = tempfile.mkdtemp(prefix="igorlm-settings-tabs-")
atexit.register(shutil.rmtree, _SCRATCH, True)


def _quiet_env(**extra):
    """The CLI runs' environment: nothing to open a browser on, a daemon port that is only
    text, a closed balancer port, and a scratch HOME (never the caller's)."""
    home = os.path.join(_SCRATCH, "home")
    os.makedirs(home, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY")}
    env.update(IGORLM_DAEMON_PORT="45999", IGORLM_BALANCER=CLOSED_BALANCER, HOME=home)
    env.update(extra)
    return env


def _url(*args):
    return subprocess.run([sys.executable, "-m", "igorlm.model_select", "url", *args],
                          cwd=ROOT, env=_quiet_env(), capture_output=True, text=True, timeout=30)


def t13_the_url_command_deep_links_a_panel():
    run = _url
    r = run()
    assert r.returncode == 0 and r.stdout.strip() == "http://127.0.0.1:45999/settings", r
    r = run("catalog")
    assert r.returncode == 0 and r.stdout.strip() == "http://127.0.0.1:45999/settings#catalog", r
    r = run("bogus")
    assert r.returncode == 2 and "bogus" in r.stderr and "catalog" in r.stderr, r
    assert r.stdout == "", "nothing to open on a refusal"


def t13_igorlmctl_settings_passes_the_panel():
    r = subprocess.run([os.path.join(ROOT, "bin", "igorlmctl"), "settings", "lmstudio"],
                       cwd=ROOT, env=_quiet_env(), capture_output=True, text=True, timeout=60)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "http://127.0.0.1:45999/settings#lmstudio" in out, (r, out)


def t13_the_cli_runs_get_a_scratch_home():
    """bug_install_check_reads_live_host Task 2.2 (owner decision D-6): the two CLI runs above
    are given a scratch HOME, never the home of whoever started the suite."""
    home = _quiet_env()["HOME"]
    assert home != os.environ.get("HOME"), home
    assert os.path.isdir(home) and home.startswith(_SCRATCH + os.sep), home
    assert _quiet_env(HOME="/elsewhere")["HOME"] == "/elsewhere", "a test may still name its own"


# ---- T-S19 (feature_lmstudio_setup_assistant Task 2.1): the Setup section --------------------
SETUP_IDS = ["lms-setup", "lms-setup-summary", "lms-setup-list", "lms-details"]


def t_s19_the_lmstudio_tab_holds_the_setup_section_above_the_details():
    p = page()
    order = [a["id"] for _t, a, anc in p.elements
             if a.get("id") in SETUP_IDS + ["lms-facts"]]
    assert order == SETUP_IDS + ["lms-facts"], order
    for ident in SETUP_IDS + ["lms-facts"]:
        found = [(t, a, anc) for t, a, anc in p.elements if a.get("id") == ident]
        assert len(found) == 1 and any(x.get("id") == "panel-lmstudio" for x in found[0][2])
    assert p.by_id("lms-setup-list")[0][0] == "ol", "an ordered list: the checks are a sequence"
    assert "Setup" in p.text_of("lms-setup") and "Details" in p.text_of("lms-details")
    facts = [anc for t, a, anc in p.elements if a.get("id") == "lms-facts"][0]
    assert any(x.get("id") == "lms-details" for x in facts), "the facts list is the Details"
    with open(os.path.join(PANELS_DIR, "lmstudio.html"), encoding="utf-8") as f:
        script = f.read()
    assert "d.setup" in script, "rendered from the catalog payload's setup key"
    # A view-only host's note follows the summary line. Since feature_dashboard Task 3.3 the
    # line is the shell's one sentence over setup_check.summary(), which carries the note.
    assert "S.setupSentence(setup.summary)" in script, "the summary line is the shared one"
    sentence = _shell().split("function setupSentence(summary)", 1)[1].split("\n  }", 1)[0]
    assert sentence.index("summary.text") < sentence.index("summary.note"), sentence
    for word in ("fix.text", "fix.href", "fix.reason", "disabled"):
        assert word in script, word
    # T-S31 (Phase 2b): one line per engine under a check that carries `engines`.
    for word in ("c.engines", "setup-engines", "e.label", "e.url", "e.detail"):
        assert word in script, word
    # Phase 3: the tab posts one thing, a confirmed action, and only to its route.
    assert script.count("/settings/api/") == 2 and "/settings/api/catalog" in script
    assert "/settings/api/setup/act" in script and script.count("S.api(") == 1, script
    assert CREDIT in page().text_of("panel-about"), "the credit stays on the page"


CONFIRM_IDS = ["lms-confirm", "lms-confirm-title", "lms-confirm-will", "lms-confirm-undo",
               "lms-confirm-cancel", "lms-confirm-run"]


def t_s19_phase3_one_confirm_dialog_shows_what_runs_with_cancel_first():
    """Task 3.4: the dialog shows will_run and undo verbatim, Cancel has the default focus,
    and confirming posts {action, fingerprint}."""
    p = page()
    for ident in CONFIRM_IDS + ["lms-act-result"]:
        found = [(t, a, anc) for t, a, anc in p.elements if a.get("id") == ident]
        assert len(found) == 1, (ident, found)
        assert any(x.get("id") == "panel-lmstudio" for x in found[0][2]), ident
    tag, attrs = p.by_id("lms-confirm")[0]
    assert tag == "dialog" and attrs.get("aria-labelledby") == "lms-confirm-title", attrs
    assert p.by_id("lms-confirm-will")[0][0] == "pre" and p.by_id("lms-confirm-undo")[0][0] \
        == "pre", "verbatim text"
    order = [a["id"] for _t, a, _anc in p.elements if a.get("id") in CONFIRM_IDS[-2:]]
    assert order == ["lms-confirm-cancel", "lms-confirm-run"], "Cancel comes first"
    cancel = p.by_id("lms-confirm-cancel")[0][1]
    assert "autofocus" in cancel and cancel.get("type") == "button", cancel
    assert p.by_id("lms-act-result")[0][1].get("role") == "status"
    with open(os.path.join(PANELS_DIR, "lmstudio.html"), encoding="utf-8") as f:
        script = f.read()
    for word in ("fix.will_run", "fix.undo", "fix.fingerprint", "fix.action", "fix.enabled",
                 "showModal", "lms-confirm-cancel", ".focus()", "action:", "fingerprint:"):
        assert word in script, word


CAT_DIALOG_IDS = ["cat-dialog", "cat-dialog-title", "cat-dialog-text", "cat-dialog-cancel",
                  "cat-dialog-go"]


def t_cat3a_the_catalog_card_installs_through_one_confirm_dialog():
    """feature_lmstudio_model_catalog slice 3a (Task 3.5): the card's Install/Verify opens one
    focus-trapped dialog (Cancel first and focused) that says what happens; confirming posts
    {entry} to the install route; a running job shows progress in a live region, polls every
    2 s and offers Stop watching; a finished one offers Dismiss."""
    p = page()
    for ident in CAT_DIALOG_IDS + ["cat-job"]:
        found = [(t, a, anc) for t, a, anc in p.elements if a.get("id") == ident]
        assert len(found) == 1, (ident, found)
        assert any(x.get("id") == "panel-catalog" for x in found[0][2]), ident
    tag, attrs = p.by_id("cat-dialog")[0]
    assert tag == "dialog" and attrs.get("aria-labelledby") == "cat-dialog-title", attrs
    assert attrs.get("aria-describedby") == "cat-dialog-text", attrs
    order = [a["id"] for _t, a, _anc in p.elements if a.get("id") in CAT_DIALOG_IDS[-2:]]
    assert order == ["cat-dialog-cancel", "cat-dialog-go"], "Cancel comes first"
    for ident in CAT_DIALOG_IDS[-2:]:
        assert p.by_id(ident)[0][1].get("type") == "button", ident
    assert "autofocus" in p.by_id("cat-dialog-cancel")[0][1]
    live = p.by_id("cat-job")[0][1]
    assert live.get("role") == "status" and live.get("aria-live") == "polite", live
    with open(os.path.join(PANELS_DIR, "catalog.html"), encoding="utf-8") as f:
        text = f.read()
    script = "\n".join(re.findall(r"<script[^>]*>(.*?)</script>", text, re.S))
    for route in ("/settings/api/catalog/install", "/settings/api/catalog/stop",
                  "/settings/api/catalog/dismiss"):
        assert route in script, route
    for word in ("c.install.label", "c.install.enabled", "c.install.reason", "showModal",
                 "cat-dialog-cancel", ".focus()", "entry:", "every:", "2000", "Stop watching",
                 "Dismiss", "\"wrong size\": \"err\"", "bytes_done", "bytes_hashed",
                 "aria-describedby", "S.panels.reschedule"):
        assert word in script, word
    for phrase in ("IgorLM will download and verify it. It does not load it",
                   "LM Studio may report a failure while it is still downloading",
                   "LM Studio keeps downloading"):
        assert phrase in text, phrase
    assert "innerHTML" not in script and "INSTALL_LATER" not in script
    assert "This view is read-only for now" not in text, "Install is live now"


def _catalog_script():
    with open(os.path.join(PANELS_DIR, "catalog.html"), encoding="utf-8") as f:
        return "\n".join(re.findall(r"<script[^>]*>(.*?)</script>", f.read(), re.S))


def _js_function(script, name):
    """The source of `function name(...) { ... }` in `script`, braces balanced."""
    start = script.index(f"function {name}(")
    depth, i = 0, script.index("{", start)
    while True:
        depth += {"{": 1, "}": -1}.get(script[i], 0)
        if depth == 0:
            return script[start:i + 1]
        i += 1


def t_cat3a_regate_a_growing_part_updates_in_place():
    """Re-gate M3-bis: while LM Studio downloads, the .part grows and changes
    state.files[].partial and the install block's download_bytes and note on every poll.
    Those are left out of the change check, so the card list is not rebuilt (a screen reader
    keeps its place), and the partial-download line is updated in place instead."""
    script = _catalog_script()
    shape = _js_function(script, "shapeOf")
    for key in ("partial", "download_bytes", "note"):
        assert f'"{key}"' in script.split("function shapeOf")[0], key
    assert "SHAPE_SKIP" in shape and "without(" in shape, shape
    # Gate M1: the install numbers are skipped only while the job runs (their row is hidden
    # then); with no job they rebuild, so a stopped-watching download is never shown stale.
    assert "running(c.job) ? without(c.install, SHAPE_SKIP.install) : c.install" in shape
    update = _js_function(script, "updateProgress")
    assert "data-file" in update and "fileLine(" in update, update
    assert 'setAttribute("data-file"' in script, "file lines carry their key for that update"


def t_cat3a_regate_focus_returns_to_the_job_block_after_a_rebuild():
    """Re-gate M4: after Install or Verify the focus is on the card's job block; a state
    change rebuilds the list, and the rebuild puts the focus back on the new job block."""
    render = _js_function(_catalog_script(), "render")
    assert 'getAttribute("data-job")' in render, render
    assert 'closest("[data-job]")' in render, "Stop watching, inside the block, counts too"
    assert 'querySelectorAll("[data-job]")' in render, render


def _models_script():
    with open(os.path.join(PANELS_DIR, "models.html"), encoding="utf-8") as f:
        return "\n".join(re.findall(r"<script[^>]*>(.*?)</script>", f.read(), re.S))


def t_cat3b_the_card_adds_to_the_list_and_loads_now():
    """feature_lmstudio_model_catalog slice 3b (Task 3.5): a verified entry not in the list
    offers "Add to my list (loads it now)" (enabled per catalog_panel's add state, its reason
    or note shown); it hands the plan to the Models tab, which inserts the entry at rank 0
    unsaved and opens the review with the load warning; a listed, not-loaded autoload entry
    shows the healer's stack state and Load now, which posts to the load route. The card
    shows the K/V line and D-C19's projector text from state_of()."""
    script = _catalog_script()
    for word in ("/settings/api/catalog/load", "c.add.shown", "c.add.enabled", "c.add.reason",
                 "c.add.note", "c.add.plan", "c.load_now.shown", "c.load_now.enabled",
                 "c.load_now.stack", "Add to my list (loads it now)", "Load now",
                 "S.catalogAdd", "kv_note", "projector", "other_instance", "#models"):
        assert word in script, word
    models = _models_script()
    for word in ("S.catalogAdd", "plan.entry", "plan.disable", "plan.autoload_from",
                 "plan.review", "unshift", "kick", "loading now",
                 "after the current repair", "$(\"save\").focus()"):
        assert word in models, word
    from igorlm import catalog_panel
    assert catalog_panel.REVIEW_LOAD.startswith(
        "Saving makes this the model IgorLM loads on this machine, and loads it now"), \
        "the review (plan.review, shown by the Models tab) warns before the save"
    assert "innerHTML" not in script and "innerHTML" not in models


# bug_mmproj_beside_chat_entry, the card's half of gate H1: the server's projector verdict
# (catalog.projector_refusal()) as the card receives it. A .part path while LM Studio still
# downloads the projector (EC-1); markup in the text proves it is shown as text, never parsed.
PART = "/m/unsloth/gemma-4-12b-it-GGUF/downloading_mmproj-F32.gguf.part"
REASON = ("<img src=x onerror=alert(1)>mmproj-F32.gguf (0.10 GB so far) is still downloading "
          "beside the model in unsloth/gemma-4-12b-it-GGUF. This entry was measured without it "
          "and LM Studio may load it too. Once done, move it out (IgorLM never moves files in "
          "LM Studio's folder), then press Load now")
HTML_SINKS = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "DOMParser",
              "createContextualFragment")


def _catalog_js(script, names, body):
    """Run the catalog panel's own `names` (functions, and `var` statements by their name) with
    `body` in node, in strict mode as the panel's own IIFE runs, and return what `body` prints as
    JSON; None when no node runs here (only the static checks then run). Plain data in, no DOM:
    no double of anything."""
    from test_dashboard_page import _node
    node = _node()
    if node is None:
        print("NOTE: no working node here; only the static checks of the catalog card ran")
        return None
    parts = []
    for name in names:
        if name.isupper():
            parts.append(re.search(r"^  var %s = .*?;$" % name, script, re.M | re.S).group(0))
        else:
            parts.append(_js_function(script, name))
    r = subprocess.run([node, "-e", '"use strict";\n' + "\n".join(parts) + "\n" + body],
                       capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def t_card_projector_beside_has_a_warn_badge_and_keeps_the_verified_file_line():
    """bug_mmproj_beside_chat_entry OD-3 (gate H1): the state "verified, projector beside" has a
    warning badge, as "downloaded, not verified" has (every file is proven; it is just not
    loadable yet), and D-C22's "Loaded on this machine from the verified file" line is shown for
    it as for "verified"."""
    from igorlm import catalog
    script = _catalog_script()
    kinds = json.loads(re.search(r"var STATE_KIND = (\{.*?\});", script, re.S).group(1))
    assert kinds.get(catalog.PROJECTOR_BESIDE) == "warn", kinds
    assert 'STATE_KIND[c.state.state]' in _js_function(script, "card")
    assert "fileInstancesLine(" in _js_function(script, "stateDetail")
    got = _catalog_js(script, ["FILES_PROVEN", "fileInstancesLine"], """
var out = {};
["verified", %s, "loaded differently", "downloaded, not verified"].forEach(function (k) {
  out[k] = fileInstancesLine({ state: k, file_instances: ["gemma-a", "gemma-b"] });
});
out.none = fileInstancesLine({ state: "verified", file_instances: [] });
console.log(JSON.stringify(out));
""" % json.dumps(catalog.PROJECTOR_BESIDE))
    if got is None:
        return
    line = "Loaded on this machine from the verified file as gemma-a, gemma-b."
    assert got == {"verified": line, catalog.PROJECTOR_BESIDE: line, "loaded differently": "",
                   "downloaded, not verified": "", "none": ""}, got


def t_card_projector_line_is_the_servers_reason_as_text():
    """Gate H1: the card's projector line is state.projector_reason (one verdict, worded by the
    server: hedged, the file name and size, a .part read as "still downloading"), never the
    raw path and never the old unhedged "LM Studio would load it with the model." Every
    server string reaches the page through S.el (textContent), never an HTML sink."""
    script = _catalog_script()
    assert "LM Studio would load it with the model" not in script
    detail = _js_function(script, "stateDetail")
    assert "projectorLine(" in detail and "s.projector +" not in detail, detail
    assert "data-projector" in detail, "the line carries its key for the in-place update"
    for sink in HTML_SINKS:
        assert sink not in script, sink
    got = _catalog_js(script, ["projectorLine"], """
console.log(JSON.stringify([
  projectorLine({ projector: %s, projector_reason: %s }),
  projectorLine({ projector: null, projector_reason: null }),
  projectorLine({ projector: %s, projector_reason: null })]));
""" % (json.dumps(PART), json.dumps(REASON), json.dumps(PART)))
    if got is None:
        return
    assert got[0] == REASON + ".", got
    assert got[1] == "", got
    assert PART not in got[2] and "may load it too" in got[2], "no reason: still hedged"


def t_card_job_box_shows_the_projector_found_at_verification():
    """Gate H1: a verified job's `projector` (the verdict recorded at verify time, None
    otherwise) is shown in its job box as a warning beside the verified line, and is said in
    #cat-job's one announcement of the state change, so a screen reader hears it too."""
    script = _catalog_script()
    block = _js_function(script, "jobBlock")
    assert "jobOutcome(" in block and "el(" in block, block
    assert "jobSaid(" in _js_function(script, "announceJob")
    got = _catalog_js(script, ["JOB_WORDS", "jobOutcome", "jobSaid"], """
var withP = { entry: "gemma", state: "verified", projector: %s },
    clean = { entry: "gemma", state: "verified", projector: null },
    failed = { entry: "gemma", state: "failed", error: "the download stopped" };
console.log(JSON.stringify({ withP: jobOutcome(withP), clean: jobOutcome(clean),
  failed: jobOutcome(failed), saidP: jobSaid(withP), saidClean: jobSaid(clean),
  saidNone: jobSaid(null) }));
""" % json.dumps(REASON))
    if got is None:
        return
    verified = ["ok", "Install job: verified. Every file matches its SHA-256."]
    assert got["withP"] == [verified, ["warn", "Found at verification: " + REASON + "."]], got
    assert got["clean"] == [verified], got
    assert got["failed"] == [["err", "Install job failed: the download stopped."]], got
    assert got["saidP"] == "Install job for gemma: verified. " + REASON + ".", got
    assert got["saidClean"] == "Install job for gemma: verified.", got
    assert got["saidNone"] == "", got


def t_card_a_growing_projector_part_does_not_rebuild_the_list():
    """Gate H1, re-gate M3-bis kept: the projector verdict names its size on disk, which grows on
    every poll while LM Studio still downloads it. That size alone must not rebuild the card
    list (a screen reader keeps its place); the projector line and the Add / Load now reasons
    that repeat it are updated in place instead, and only when their text changed. The .part
    becoming the file still rebuilds, and so does an Add reason that is not the verdict."""
    from igorlm import catalog
    script = _catalog_script()
    assert "updateProjector(c)" in _js_function(script, "updateProgress")
    update = _js_function(script, "updateProjector")
    for key in ("data-projector", "cat-add-why-", "cat-load-why-", "projectorLine(", "setText("):
        assert key in update, key
    got = _catalog_js(script, ["PROGRESS_KEYS", "SHAPE_SKIP", "running", "without",
                               "steadyReason", "shapeOf", "setText"], """
function payload(path, reason, why) {
  return { catalog: {}, actions: { ok: true }, entries: [{ id: "gemma", fit: {},
    state: { state: %s, files: [], projector: path, projector_reason: reason },
    install: { label: "Install", enabled: false }, job: null,
    add: { shown: true, enabled: false, reason: why === undefined ? reason : why },
    load_now: { shown: false, enabled: false, reason: "" } }] };
}
var a = payload(%s, %s), b = payload(%s, %s), c = payload(%s, %s),
    d = payload(%s, %s, "the gate is closed"), e = payload(%s, %s, "LM Link is off");
var same = Object.freeze({ textContent: "x" }), wrote = false;   /* strict: a write throws */
setText(same, "x");
try { setText(same, "y"); } catch (err) { wrote = err instanceof TypeError; }
console.log(JSON.stringify([shapeOf(a) === shapeOf(b), shapeOf(a) === shapeOf(c),
                            shapeOf(d) === shapeOf(e), wrote]));
""" % (json.dumps(catalog.PROJECTOR_BESIDE), json.dumps(PART), json.dumps(REASON),
       json.dumps(PART), json.dumps(REASON.replace("0.10 GB", "0.20 GB")),
       json.dumps(PART.replace("downloading_", "").replace(".part", "")),
       json.dumps(REASON.replace(" so far", "")),
       json.dumps(PART), json.dumps(REASON), json.dumps(PART), json.dumps(REASON)))
    if got is None:
        return
    assert got[:2] == [True, False], "a grown .part: same shape; the finished file: a rebuild"
    assert got[2] is False, "an Add reason that is not the verdict stays in the change check"
    assert got[3] is True, "an unchanged text is not written again; a changed one is"


TESTS = [t20_one_vertical_tablist_and_four_tabs_with_their_panels,
         t20_exactly_one_selected_tab_holds_tabindex_zero,
         t20_the_footer_credit_is_outside_every_panel,
         t20_every_script_and_style_carries_the_nonce,
         t20_nothing_comes_from_another_origin_and_markup_is_csp_safe,
         t20_the_markup_check_refuses_what_it_names_on_every_element,
         t20_text_only_rendering_in_the_shell_and_every_fragment,
         t20_ids_are_unique_and_no_id_shadows_a_panel_hash,
         t20_the_models_panel_keeps_todays_ids, t20_about_and_lmstudio_content,
         t20_the_tab_controller_handles_the_apg_keys_and_the_hash,
         t21_panels_and_order_come_from_settings_page_panels,
         t28_the_page_tabs_are_model_select_settings_panels_home_first,
         t34_settings_url_deep_links_the_dashboard_tabs,
         t21_a_missing_or_malformed_fragment_fails_with_a_named_error,
         rename_t13_the_heading_is_one_lockup_image_named_for_the_product,
         rename_t13_the_only_data_uris_are_the_tab_icon_and_the_lockup,
         rename_t13_the_lockup_is_sized_by_one_class_rule_in_the_nonced_style,
         rename_t14_the_heading_without_an_image_is_the_name_as_text,
         rename_t14_a_value_that_is_not_an_inline_png_is_never_a_src,
         rename_ec17_an_unusable_lockup_file_leaves_the_name_as_text_and_the_page_whole,
         t13_the_url_command_deep_links_a_panel, t13_igorlmctl_settings_passes_the_panel,
         t13_the_cli_runs_get_a_scratch_home,
         t_s19_the_lmstudio_tab_holds_the_setup_section_above_the_details,
         t_s19_phase3_one_confirm_dialog_shows_what_runs_with_cancel_first,
         t_cat3a_the_catalog_card_installs_through_one_confirm_dialog,
         t_cat3a_regate_a_growing_part_updates_in_place,
         t_cat3a_regate_focus_returns_to_the_job_block_after_a_rebuild,
         t_cat3b_the_card_adds_to_the_list_and_loads_now,
         t_card_projector_beside_has_a_warn_badge_and_keeps_the_verified_file_line,
         t_card_projector_line_is_the_servers_reason_as_text,
         t_card_job_box_shows_the_projector_found_at_verification,
         t_card_a_growing_projector_part_does_not_rebuild_the_list]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
