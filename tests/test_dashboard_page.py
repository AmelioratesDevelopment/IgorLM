#!/usr/bin/env python3
"""Static-source tests for the dashboard page (feature_dashboard Phase 3, Tasks 3.1-3.4).

The house style for the page: the shell (igorlm/settings_page.html) and the panel
fragments (igorlm/settings_panels/*.html) are read as text and parsed with html.parser;
the JS rules are checked on the source. Nothing is served and no browser is opened.

  * T-27 (the page half) the title and the heading are "IgorLM" (U-3)
  * T-30 Home keeps its Restart control in the IgorLM card and, since U-10 superseded D-4
    (Phase 7), offers an App Control card: Unload models, Quit LM Studio, Stop IgorLM and Stop
    everything, each behind its own confirm dialog that says what it will do (FR-30..FR-33)
  * T-72 an accepted Stop (202) ends Home's own poll and shows the fixed "IgorLM is
    stopped" message, halting every poll through the shell's stopped state, only once the old
    daemon no longer answers; it never runs the reconnect (FR-30 as changed by
    bug_stop_everything_relaunch_race Q-3, FR-33); Unload and Quit show the answer's text in
    the live status region and re-GET Home
  * bug_stop_everything_relaunch_race RT-08..RT-10: a confirmed stop says "Stopping…" at once,
    before the POST; the 202 hands the page to the shell's S.waitGone(), which says stopped
    only when nothing answers, reloads when another daemon answers and shows a failed stop's
    error; its stopVerdict() also runs in node, when a node runs here
  * bug_stop_everything_relaunch_race follow-up M2: a routine force-quit ("killed") is a plain
    answer on Home; only an error, a failed or impossible unload, or LM Studio processes still
    running after the SIGKILL ("still-running") warn; answerKind() also runs in node
  * T-32 the registry's timer runs a panel's poll only while that panel is shown and the
    document is not hidden; Home registers every 10 s, Performance 2 s only while a build
    runs (NFR-3)
  * T-33 the LM Studio and Home tabs render the setup sentence from setup_check.summary()'s
    fields, and neither counts checks in JS (Task 3.3, FR-1)
  * T-35 the new fragments open with their tabpanel section (settings_page._fragment's
    rule), have an aria-live region, and every control that can be unavailable says why
    through aria-disabled and aria-describedby (NFR-8)
  * EC-13 the shell's api() reloads the page on the guard's token refusal, and only on it
  * Task 3.1 S.reconnect(): poll Home every 1 s, reload on a new boot_id, give up after 60 s
  * bug_dashboard_followups FR-C3: an engine the balancer found unreachable reads
    "unreachable" in the engines card and its Details view, from one helper
  * M2 (the launcher's quality gate) Home shows an unmanaged daemon's managed_reason beside
    Restart and says Restart is unavailable, and names the served checkout when it is not
    the one the launcher opened the page for
  * Task 3.4 Performance: the sandboxed report frame with a top-level link as its fallback
    (Design Risk Register 2.4), reloaded only when built_at changes; Refresh is the only
    rebuild and a second click starts nothing (U-5); the job states are perf_job's
  * the static-HTML rules for both new fragments: nonce'd scripts, no innerHTML, no inline
    handlers or style attributes, every POST through S.api (the token), the routes of the
    plan's Interfaces section only

MOCKING (RULE 5): none. Every check reads the shipped files; RT-10's node run executes the
shell's own stopVerdict() over plain data.

Run: python3 tests/test_dashboard_page.py
"""
import html.parser
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import perf_job  # noqa: E402  (stdlib only: no report modules)

SHELL = os.path.join(ROOT, "igorlm", "settings_page.html")
PANELS_DIR = os.path.join(ROOT, "igorlm", "settings_panels")
SETTINGS_PAGE_PY = os.path.join(ROOT, "igorlm", "settings_page.py")
NEW_PANELS = ("home", "performance")
HOME_API = "/settings/api/home"
PERF_API = "/settings/api/performance"
REFRESH_API = "/settings/api/performance/refresh"
REPORT_API = "/settings/api/performance/report"
DATA_API = "/settings/api/performance/data"          # Phase 10 FR-60/FR-61 (the cards' JSON)
# The plan's Interfaces section: the routes each new fragment may name, and no other.
AUTOSTART_API = "/settings/api/autostart"          # Phase 6 FR-23
CADENCE_API = "/settings/api/history-scan/cadence"  # Phase 6 FR-20
STOP_API = "/settings/api/stop"                     # Phase 7 FR-30
UNLOAD_API = "/settings/api/lmstudio/unload"        # Phase 7 FR-31
QUIT_API = "/settings/api/lmstudio/quit"            # Phase 7 FR-32
STOP_ALL_API = "/settings/api/stop-all"             # Phase 7 FR-33
UPDATE_API = "/settings/api/update"                 # Phase 9 FR-51, FR-52
UPDATE_CHECK_API = "/settings/api/update/check"     # Phase 9, the check-for-updates addition
ROUTES = {"home": {HOME_API, "/settings/api/mode", "/settings/api/footer",
                   "/settings/api/restart", AUTOSTART_API, CADENCE_API, STOP_API, UNLOAD_API,
                   QUIT_API, STOP_ALL_API, UPDATE_API, UPDATE_CHECK_API,
                   # feature_model_profiles Task 4.2: the Model configuration card
                   "/settings/api/profiles/set", "/settings/api/profiles/reset",
                   # feature_release_updates Task 3.4: Roll back, the channel and the token
                   "/settings/api/update/rollback", "/settings/api/release/channel",
                   "/settings/api/release/token"},
          "performance": {PERF_API, REFRESH_API, REPORT_API, DATA_API}}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source",
        "track", "wbr"}


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def fragment(ident):
    return _read(os.path.join(PANELS_DIR, f"{ident}.html"))


def script_of(text):
    """The JS of a fragment or the shell: every <script> body, joined."""
    return "\n".join(re.findall(r"<script[^>]*>(.*?)</script>", text, re.S))


def markup_of(text):
    """The markup of a fragment: the text with its scripts removed."""
    return re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.S)


class Doc(html.parser.HTMLParser):
    """Every start tag with its attributes and its ancestors, and every text run with its
    ancestors (enough for the structure rules; the fuller parser is test_settings_tabs')."""

    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.stack, self.elements, self.texts = [], [], []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.elements.append((tag, a, tuple(x for _t, x in self.stack)))
        if tag not in VOID:
            self.stack.append((tag, dict(a, _tag=tag)))

    def handle_startendtag(self, tag, attrs):
        self.elements.append((tag, dict(attrs), tuple(x for _t, x in self.stack)))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        if data.strip():
            self.texts.append((data.strip(), tuple(x for _t, x in self.stack)))

    def by_id(self, ident):
        found = [(t, a, anc) for t, a, anc in self.elements if a.get("id") == ident]
        assert len(found) == 1, (ident, found)
        return found[0]

    def text_of(self, ident):
        return " ".join(t for t, anc in self.texts if any(x.get("id") == ident for x in anc))


def _registration(src, ident):
    """The S.panels.register(<ident>, {...}) call's object text."""
    m = re.search(r'S\.panels\.register\("' + ident + r'",\s*(\{[^}]*\})\)', src)
    assert m, f"{ident} registers with the shell"
    return m.group(1)


# ---- Task 3.1: the shell ---------------------------------------------------------------------
def t27_the_title_and_heading_are_igorlm():
    doc = Doc(_read(SHELL))
    assert "<title>IgorLM</title>" in _read(SHELL), "U-3: the page title"
    # feature_rename_project T-13 (FR-16): the heading holds one marker and no element; the
    # page module fills it with the lockup image, or with the name as text
    heads = [t for t, anc in doc.texts if any(x.get("id") == "page-title" for x in anc)]
    assert heads == ["{{HEADING}}"], heads
    inside = [t for t, _a, anc in doc.elements if any(x.get("id") == "page-title" for x in anc)]
    assert inside == [], f"no svg in the heading: {inside}"
    assert "brand-mark" not in _read(SHELL), "the old mark's rules are gone"


def t32_the_registry_timer_runs_only_for_the_shown_panel_while_visible():
    src = script_of(_read(SHELL))
    assert "hooks.every" in src, "the opt-in every: <ms> (or a function giving it)"
    assert "visibilitychange" in src and "document.hidden" in src, "nothing polls hidden"
    tick = re.search(r"function tick\(\) \{(.*?)\n  \}", src, re.S)
    assert tick, "one timer callback"
    body = tick.group(1)
    assert "document.hidden" in body and "registry[current]" in body, body
    sched = re.search(r"function schedule\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "clearTimeout" in sched and "document.hidden" in sched, sched
    assert "registry[current]" in sched and "setTimeout(tick" in sched, sched
    assert src.count("setTimeout(tick") == 1, "one timer for the whole page"
    shown = re.search(r"function shown\(id\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "current = id" in shown and "schedule" in shown, shown
    home = _registration(script_of(fragment("home")), "home")
    assert re.search(r"every:\s*HOME_POLL_MS", home), home
    assert re.search(r"HOME_POLL_MS = 10000;", fragment("home"))
    perf = _registration(script_of(fragment("performance")), "performance")
    assert re.search(r"every:\s*pollEvery", perf), perf
    every = re.search(r"function pollEvery\(\) \{(.*?)\}", fragment("performance"), re.S)
    # 2 s while a build runs, and (H1, EC-11) while another process's build is awaited
    assert every and "running(job) || awaitingOther(job) ? PERF_POLL_MS : 0" in every.group(1)
    assert "PERF_POLL_MS = 2000;" in fragment("performance")


def ec13_api_reloads_on_the_token_refusal_only():
    src = script_of(_read(SHELL))
    api = re.search(r"function api\(path, body\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "r.status === 403" in api and "TOKEN_REFUSAL.test" in api, api
    assert "location.reload()" in api, api
    pattern = re.search(r"TOKEN_REFUSAL = /(\w+)/;", src)
    assert pattern, "the refusal is recognised by one word"
    word = pattern.group(1)
    py = _read(SETTINGS_PAGE_PY)
    refusals = re.findall(r'return 403, "([^"]*)"', py)
    token = [r for r in refusals if word in r]
    assert len(token) == 1 and "token" in token[0], (word, refusals)
    for name in ("PEER_REFUSAL", "FORWARDED_REFUSAL"):
        block = re.search(name + r" = \((.*?)\)\n", py, re.S).group(1)
        assert word not in block, (name, block)
    assert not [r for r in refusals if r is not token[0] and word in r], refusals


def t31_reconnect_polls_home_and_reloads_on_a_new_daemon():
    src = script_of(_read(SHELL))
    body = re.search(r"function reconnect\(oldBootId, onWait\) \{(.*?)\n  \}", src, re.S)
    assert body, "S.reconnect(oldBootId)"
    body = body.group(1)
    assert "HOME_API" in body and "boot_id !== oldBootId" in body, body
    assert "RECONNECT_EVERY_MS" in body and "RECONNECT_LIMIT_MS" in body, body
    assert body.count("location.reload()") == 2, "a new daemon, or the hard limit"
    assert "RECONNECT_EVERY_MS = 1000" in src and "RECONNECT_LIMIT_MS = 60000" in src
    assert 'HOME_API = "' + HOME_API + '"' in src
    seen = re.search(r"function sameDaemon\(bootId\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "location.reload()" in seen, "another tab's restart reloads this one (EC-3)"
    for name in ("reconnect: reconnect", "sameDaemon: sameDaemon", "announce: announce"):
        assert name in src, name


def t35_the_shell_has_a_polite_live_region():
    doc = Doc(_read(SHELL))
    _t, a, _anc = doc.by_id("live-status")
    assert a.get("aria-live") == "polite" and a.get("role") == "status", a
    assert "function announce(text)" in _read(SHELL)
    assert 'button[aria-disabled="true"]' in _read(SHELL), "an unavailable button looks it"


# ---- the new fragments: structure and the static-HTML rules ---------------------------------
def t35_new_fragments_open_with_their_tabpanel_and_have_a_live_region():
    for ident in NEW_PANELS:
        text = fragment(ident)
        head = f'<section role="tabpanel" id="panel-{ident}" aria-labelledby="tab-{ident}"'
        assert text.lstrip().startswith(head), ident
        doc = Doc(markup_of(text))
        live = [a for _t, a, _anc in doc.elements if a.get("aria-live") == "polite"]
        assert live, f"{ident}: progress and status changes are announced"
        assert [a for _t, a, _anc in doc.elements if a.get("role") == "alert"], ident


def t35_unavailable_controls_say_why():
    """A control that can be unavailable keeps focus (aria-disabled, not disabled) and points
    at the visible reason (aria-describedby), so a keyboard user can find out why."""
    for ident, buttons in (("home", ("home-restart",) + APP_BUTTONS),
                           ("performance", ("perf-refresh",))):
        text = fragment(ident)
        doc = Doc(markup_of(text))
        for b in buttons:
            tag, a, _anc = doc.by_id(b)
            assert tag == "button" and a.get("type") == "button", a
            why = (a.get("aria-describedby") or "").split()
            assert why and all(doc.by_id(w) for w in why), (b, a)
        src = script_of(text)
        assert 'setAttribute("aria-disabled"' in src, ident
        assert re.search(r'getAttribute\("aria-disabled"\) === "true"\) \{ return; \}', src), \
            f"{ident}: a click on an unavailable control does nothing"
    src = script_of(fragment("home"))
    assert "function choice(" in src and "aria-pressed" in src, "the mode and footer buttons"
    assert "aria-describedby" in src, "an unavailable mode's button points at its reason"


def t20_new_fragments_keep_the_static_html_rules():
    for ident in NEW_PANELS:
        text = fragment(ident)
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write",
                       "eval(", "new Function", "window.confirm", "confirm(", "fetch("):
            assert banned not in text, (ident, banned)
        scripts = re.findall(r"<script([^>]*)>", text)
        assert scripts and all('nonce="{{NONCE}}"' in s for s in scripts), (ident, scripts)
        assert "<style" not in text, f"{ident}: styles live in the shell"
        doc = Doc(markup_of(text))
        for tag, a, _anc in doc.elements:
            assert "style" not in a, (ident, tag, a)
            assert not any(k.startswith("on") for k in a), (ident, tag, a)
            assert tag not in ("iframe", "object", "embed", "link"), (ident, tag)
        ids = [a["id"] for _t, a, _anc in doc.elements if "id" in a]
        assert len(ids) == len(set(ids)), ident
        assert all(i.startswith(ident[:4] + "-") or i == f"panel-{ident}" for i in ids), ids


def t20_ids_stay_unique_across_the_shell_and_every_fragment():
    """The new fragments join the page the shell assembles: no id of theirs may repeat one of
    the shell's or another fragment's, or shadow a #<panel> hash (U-2's six panels)."""
    names = sorted(f[:-5] for f in os.listdir(PANELS_DIR) if f.endswith(".html"))
    assert set(NEW_PANELS) <= set(names), names
    ids = [a["id"] for _t, a, _anc in Doc(markup_of(_read(SHELL))).elements if "id" in a]
    for name in names:
        ids += [a["id"] for _t, a, _anc in Doc(markup_of(fragment(name))).elements if "id" in a]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    assert not dupes, dupes
    assert not set(ids) & set(names), "a #<panel> hash must not scroll"


def t20_every_post_goes_through_s_api_to_a_planned_route():
    for ident in NEW_PANELS:
        src = script_of(fragment(ident))
        named = set(re.findall(r'"(/settings/api/[a-z/-]+)"', src))
        assert named <= ROUTES[ident], (ident, named - ROUTES[ident])
        posts = re.findall(r"S\.api\(([A-Z_]+), \{", src)
        assert posts, f"{ident}: its POSTs are S.api(path, body), the helper that sends the token"
        assert "S.fetchInto(" in src, f"{ident}: its GETs use the shared helper"
    shell = script_of(_read(SHELL))
    assert '"X-IgorLM-Token": TOKEN' in shell, "S.api sends the guard's token"


# ---- Phase 7 (U-10 supersedes D-4): the App Control card ----------------------------------------
# button id -> (its label, the route it posts to, a sentence its confirm must say)
APP_CONTROL = {
    "home-unload": ("Unload models", UNLOAD_API,
                    "Unloads the models loaded on this machine (never the home server's) to free "
                    "GPU and memory. IgorLM loads them again when it next needs one."),
    "home-quit": ("Quit LM Studio", QUIT_API,
                  "Closes LM Studio. IgorLM starts it again when it next needs a model."),
    "home-stop": ("Stop IgorLM", STOP_API,
                  "Stops IgorLM and its balancer. Claude Code's IgorLM tools stop working "
                  "until you open IgorLM from the app grid."),
    "home-stopall": ("Stop everything", STOP_ALL_API, None),
}
APP_BUTTONS = tuple(APP_CONTROL)
STOPPED_TEXT = "IgorLM is stopped. Open IgorLM from the app grid to start it again."
NO_REASON = "not available in this IgorLM"


def _squash(text):
    return re.sub(r"\s+", " ", text).strip()


def t30_home_keeps_restart_and_offers_the_app_control_card():
    text = fragment("home")
    doc = Doc(markup_of(text))
    tag, _a, anc = doc.by_id("home-restart")
    assert tag == "button" and "Restart" in doc.text_of("home-restart")
    assert any(x.get("id") == "home-daemon" for x in anc), "Restart stays in the IgorLM card"
    _t, card, _anc = doc.by_id("home-appcontrol")
    assert card.get("aria-labelledby") == "home-appcontrol-title", card
    assert doc.text_of("home-appcontrol-title") == "App Control"
    shown = " ".join(t for t, _anc in doc.texts) + " " + " ".join(
        re.findall(r'"([^"]*)"', script_of(text)))
    assert not re.search(r"\bpower\b", shown, re.I), "nothing the user reads says Power"
    for ident, (label, _api, _say) in APP_CONTROL.items():
        tag, a, anc = doc.by_id(ident)
        assert tag == "button" and a.get("type") == "button", (ident, a)
        assert any(x.get("id") == "home-appcontrol" for x in anc), \
            f"{ident} is on the App Control card"
        assert _squash(doc.text_of(ident)) == label, (ident, doc.text_of(ident))
        assert a.get("aria-disabled") == "true", f"{ident}: unavailable until the payload says"
        assert f"{ident}-why" in (a.get("aria-describedby") or "").split(), (ident, a)
        doc.by_id(f"{ident}-why")


def t30_each_app_control_button_has_its_own_confirm_that_says_what_it_does():
    text = fragment("home")
    doc = Doc(markup_of(text))
    for ident, (_label, _api, says) in APP_CONTROL.items():
        tag, a, _anc = doc.by_id(f"{ident}-confirm")
        assert tag == "dialog", (ident, tag)
        assert a.get("aria-labelledby") == f"{ident}-title", (ident, a)
        assert f"{ident}-text" in (a.get("aria-describedby") or "").split(), (ident, a)
        told = _squash(doc.text_of(f"{ident}-text"))
        if says is None:                   # Stop everything: both of the others, in order
            quit_says, stop_says = APP_CONTROL["home-quit"][2], APP_CONTROL["home-stop"][2]
            assert quit_says in told and stop_says in told, told
            assert told.index(quit_says) < told.index(stop_says), "LM Studio first (FR-33)"
        else:
            assert says in told, (ident, told)
        order = [x["id"] for _t, x, _anc in doc.elements
                 if x.get("id") in (f"{ident}-cancel", f"{ident}-run")]
        assert order == [f"{ident}-cancel", f"{ident}-run"], f"{ident}: Cancel comes first"
        assert "autofocus" in doc.by_id(f"{ident}-cancel")[1], ident
        assert doc.by_id(f"{ident}-run")[0] == "button", ident
    for ident in ("home-stop", "home-stopall"):        # EC-2, as on Restart's confirm
        assert "home-stop" in doc.by_id(f"{ident}-build")[1].get("id", ""), ident
    src = script_of(text)
    ask = re.search(r"function askAction\(a\) \{(.*?)\n  \}", src, re.S)
    assert ask, "one opener for the four confirms"
    body = ask.group(1)
    assert re.search(r'getAttribute\("aria-disabled"\) === "true"\) \{ return; \}', body), \
        "a click on an unavailable App Control button does nothing"
    assert ".showModal()" in body and '"-cancel").focus()' in body, \
        "Cancel is focused: Enter does not stop anything"
    assert "building" in body, "the stop confirms say when a report build would be stopped"


def fr30_fr33_the_app_control_card_follows_the_payload():
    src = script_of(fragment("home"))
    for name, path in (("STOP_API", STOP_API), ("STOP_ALL_API", STOP_ALL_API),
                       ("UNLOAD_API", UNLOAD_API), ("QUIT_API", QUIT_API)):
        assert f'{name} = "{path}"' in src, name
    for field in ("d.power", "power[name]", "block.available",
                  "block.reason", "lms.kind", "lms.running"):
        assert field in src, field
    assert f'NO_REASON = "{NO_REASON}"' in src, "a payload without power: the buttons say why"
    table = re.search(r"var ACTIONS = \[(.*?)\];", src, re.S)
    assert table, "one table of the four actions"
    rows = re.findall(r'\{ id: "([a-z-]+)", api: ([A-Z_]+), block: "(\w+)", ends: (\w+) \}',
                      table.group(1))
    assert rows == [("home-unload", "UNLOAD_API", "lmstudio", "false"),
                    ("home-quit", "QUIT_API", "lmstudio", "false"),
                    ("home-stop", "STOP_API", "stop", "true"),
                    ("home-stopall", "STOP_ALL_API", "stop", "true")], rows
    power = re.search(r"function renderAppControl\(power\) \{(.*?)\n  \}", src, re.S)
    assert power, "the card is rendered from the payload's power block"
    body = power.group(1)
    assert 'setAttribute("aria-disabled"' in body and "-why" in body, body
    assert "renderAppControl(d.power)" in src, "every Home answer re-renders the card"
    assert src.count("S.api(a.api, {})") == 1, "the one App Control POST, through S.api"
    for name in ("STOP_API", "STOP_ALL_API", "UNLOAD_API", "QUIT_API"):
        assert src.count(name) == 2, f"{name}: named once, used once, in the table"


def fr31_fr32_unload_and_quit_say_the_answer_and_get_home_again():
    src = script_of(fragment("home"))
    run = re.search(r"function actionConfirmed\(a\) \{(.*?)\n  \}", src, re.S)
    assert run, "one handler for an accepted confirm"
    body = run.group(1)
    assert '"-confirm").close()' in body and "lockActions()" in body, body
    assert "a.ends && r.status === 202" in body and "igorLmStopped(" in body, body
    assert "actionAnswered(r)" in body, body
    answered = re.search(r"function actionAnswered\(r\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "r.data.text" in answered and "say(" in answered, answered
    assert "r.data.error" in answered and "load()" in answered, answered
    kind = re.search(r"function answerKind\(data\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "data.failed" in kind and "data.error" in kind, kind
    doc = Doc(markup_of(fragment("home")))
    _t, status, _anc = doc.by_id("home-status")
    assert status.get("role") == "status" and status.get("aria-live") == "polite", status


def t72_stop_says_stopped_once_gone_halts_polling_and_never_reconnects():
    """FR-30 as changed by bug_stop_everything_relaunch_race Q-3 (the user, 2026-11-24): the
    fixed stopped message and the halt come only once the old daemon no longer answers
    (S.waitGone's gone callback); Home's own poll ends at the 202; nothing reconnects. The only
    reload is the shell's, when another daemon answers (IgorLM was opened again)."""
    src = script_of(fragment("home"))
    assert f'STOPPED_TEXT = "{STOPPED_TEXT}"' in src, "the fixed message (FR-30)"
    gone = re.search(r"function igorLmStopped\(data\) \{(.*?)\n  \}", src, re.S)
    assert gone, "one place where the page learns IgorLM is going away"
    body = gone.group(1)
    assert "stopped = true" in body and "S.waitGone(" in body, body
    assert "S.halt(STOPPED_TEXT)" in body, body
    assert body.index("S.waitGone(") < body.index("S.halt(STOPPED_TEXT)"), \
        "the halt is inside waitGone's gone callback, not before it"
    assert src.count("S.halt(") == 1, "nothing else halts the page"
    assert "reconnect" not in body and "location.reload" not in body, body
    # Restart and (Phase 9 FR-52) an update, which restarts IgorLM, reconnect; a Stop never
    assert src.count("S.reconnect(") == 2, "only Restart and an update reconnect"
    restart = re.search(r"function restartConfirmed\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "S.reconnect(" in restart, "the restart flow's reconnect is untouched"
    lost = re.search(r"function awaitUpdateRestart\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "S.reconnect(" in lost, "the update's restart is followed by the same reconnect"
    load = re.search(r"function load\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "if (restarting || stopped) { return null; }" in load, load
    shell = _read(SHELL)
    doc = Doc(markup_of(shell))
    _t, banner, _anc = doc.by_id("page-stopped")
    assert banner.get("role") == "alert" and "hidden" in banner.get("class", ""), banner
    js = script_of(shell)
    halt = re.search(r"function halt\(text\) \{(.*?)\n  \}", js, re.S)
    assert halt, "the shell's stopped state"
    body = halt.group(1)
    assert "halted = true" in body and "clearTimeout(timer)" in body, body
    assert 'message($("page-stopped"), "warn", text)' in body, body
    assert "halt: halt" in js, "S.halt"
    for name, sig in (("schedule", r"schedule\(\)"), ("tick", r"tick\(\)"),
                      ("shown", r"shown\(id\)")):
        fn = re.search(r"function " + sig + r" \{(.*?)\n  \}", js, re.S).group(1)
        assert "halted" in fn, f"{name}: nothing polls once IgorLM is stopped"
    shown = re.search(r"function shown\(id\) \{(.*?)\n  \}", js, re.S).group(1)
    assert shown.index("halted") < shown.index("p.hooks.load"), "no tab loads either"


# ---- bug_stop_everything_relaunch_race Phase C: Home says "Stopping…" until it is gone -------
STOPPING_TEXT = {
    "home-stop": "Stopping IgorLM…",
    "home-stopall": "Stopping everything… LM Studio closes first (this can take about 10 s), "
                    "then IgorLM stops.",
}
STOPALL_TIMING = ("This takes about 10 s. If you open IgorLM meanwhile, it starts again once "
                  "the stop is done.")
STOPALL_ABOUT = "about 10 s"       # Phase E (Q-5): unload, then force-quit after 3 s


def _js_string(src, name):
    """The value of `var NAME = "..." (+ "...")*;` in src, its literals joined."""
    m = re.search(r"\b" + name + r' = ((?:"[^"]*"\s*\+?\s*)+)[;,]', src)
    assert m, name
    return "".join(re.findall(r'"([^"]*)"', m.group(1)))


def rt08_a_confirmed_stop_says_stopping_at_once_before_the_post():
    """RT-08: a stop action (a.ends) says its STOPPING text in the status region before the
    POST is sent, and the region is not hidden for it (only Unload and Quit hide it, so their
    answer is announced again). Stop everything's dialog says how long it takes."""
    src = script_of(fragment("home"))
    table = re.search(r"var STOPPING_TEXT = \{(.*?)\};", src, re.S)
    assert table, "one table of the stopping texts"
    consts = {"STOPPING_IGORLM": _js_string(src, "STOPPING_IGORLM")}
    rows = dict(re.findall(r'"(home-[a-z]+)": ((?:"[^"]*"\s*\+?\s*)+|STOPPING_IGORLM)',
                           table.group(1)))
    got = {k: consts.get(v) or "".join(re.findall(r'"([^"]*)"', v)) for k, v in rows.items()}
    assert got == STOPPING_TEXT, got
    body = _js_fn(src, "actionConfirmed")
    say = 'say("warn", STOPPING_TEXT[a.id])'
    assert say in body and body.index(say) < body.index("S.api(a.api, {})"), body
    branch = re.search(r"if \(a\.ends\) \{(.*?)\} else \{(.*?)\}", body, re.S)
    assert branch, "a stop says Stopping; only the other actions hide the status region"
    assert say in branch.group(1) and "home-status" not in branch.group(1), branch.group(1)
    assert 'S.show($("home-status"), false)' in branch.group(2), branch.group(2)
    assert body.count('S.show($("home-status"), false)') == 1, body
    told = _squash(Doc(markup_of(fragment("home"))).text_of("home-stopall-text"))
    assert told.endswith(STOPALL_TIMING), told


def rte4_every_stop_everything_duration_says_the_same_shorter_figure():
    """RT-E4 (Phase E, Q-5): the shell and Home state Stop everything's duration as one figure,
    the one after the 3 s force-quit, and none still says the 15 s wait's "about 20 s"."""
    for name, src, want in (("settings_page.html", _read(SHELL), 1),
                            ("home.html", fragment("home"), 5)):
        said = [m.group(0) for m in re.finditer(r"about \d+ s\b", src)
                if re.search(r"Stop everything|LM\s+Studio|This takes",
                             src[max(0, m.start() - 80):m.end() + 40])]
        assert len(said) == want and set(said) == {STOPALL_ABOUT}, (name, said)


def rt09_an_accepted_stop_waits_for_the_old_daemon_before_saying_stopped():
    """RT-09: the 202 does not halt the page. igorLmStopped says "Stopping IgorLM…" with LM
    Studio's answer, marks every button "IgorLM is stopping.", and hands the rest to
    S.waitGone(the 202's boot_id): STOPPED_TEXT and the stopped reasons only in its gone
    callback, the stop's error (Home usable again) when it failed, and a warning when slow."""
    src = script_of(fragment("home"))
    assert _js_string(src, "STOPPING_WHY") == "IgorLM is stopping.", "the buttons' reason"
    body = _js_fn(src, "igorLmStopped")
    call = body.index("S.waitGone(")
    before, after = body[:call], body[call:]
    assert "explainStopped(STOPPING_WHY)" in before and "STOPPED" not in before, before
    assert "STOPPING_IGORLM" in before and "say(" in before, before
    assert "S.waitGone(data.boot_id || (last && last.boot_id)," in after, after
    gone = after.index("explainStopped(STOPPED_WHY)")
    assert gone < after.index("S.halt(STOPPED_TEXT)"), after
    assert "stopFailed" in after, "the failed stop's callback"
    assert "gaveUp" in after, "the slow stop's callback says when the wait gave up"
    failed = _js_fn(src, "stopFailed")
    assert "stopped = false" in failed and 'say("err"' in failed, failed
    assert "relock()" in failed and "load()" in failed, "the buttons follow the facts again"
    explain = _js_fn(src, "explainStopped")
    assert "stopWhy = why" in explain and '"-why").textContent = stopWhy' in explain, explain
    assert '["home-restart-why", "home-autostart-why"]' in explain, explain


def rt10_wait_gone_polls_home_until_the_old_daemon_has_gone():
    """RT-10: the shell's waitGone is exported, asks HOME_API every WAIT_GONE_EVERY_MS, decides
    through stopVerdict (a refused request is gone, another boot_id reloads), warns once late,
    has a ceiling that holds even when one request never answers, and asks nothing once the
    page is halted, hidden or being left."""
    js = script_of(_read(SHELL))
    assert "waitGone: waitGone" in js, "S.waitGone"
    for name, ms in (("WAIT_GONE_EVERY_MS", 1000), ("WAIT_GONE_LATE_MS", 30000),
                     ("WAIT_GONE_LIMIT_MS", 180000)):
        assert re.search(r"\b%s = %d\b" % (name, ms), js), name
    body = re.search(r"function waitGone\(oldBootId, onGone, onFailed, onLate\) \{(.*?)\n  \}",
                     js, re.S)
    assert body, "S.waitGone(oldBootId, onGone, onFailed, onLate)"
    body = body.group(1)
    assert "api(HOME_API).then(decide, function () { decide(null); })" in body, body
    assert "stopVerdict(r, oldBootId || knownBoot)" in body, body
    assert 'verdict === "reload") { location.reload(); }' in body, body
    assert 'verdict === "gone") { onGone(); }' in body, body
    assert "setTimeout(attempt, WAIT_GONE_EVERY_MS)" in body, body
    assert "WAIT_GONE_LATE_MS" in body and "onLate(waited(), false)" in body, body
    assert "WAIT_GONE_LIMIT_MS" in body and "onLate(waited(), true)" in body, body
    assert "!ended && !halted" in body, "a halted page asks nothing"
    assert "document.hidden" in body and '"visibilitychange", resume' in body, body
    assert 'addEventListener("pagehide", end)' in body, "a page being left asks nothing"
    assert 'removeEventListener("pagehide", end)' in body, body
    assert "e.persisted && ended && !halted) { location.reload(); }" in body, \
        "a page restored from the back-forward cache mid-wait shows the facts afresh"
    assert "clearTimeout" in body, "the wait's timers end with it"


def _node():
    """A node interpreter that runs here (a version-manager shim may not, under a temp HOME);
    as tests/test_release_symlink_identity.py finds it."""
    for name in ("node", "nodejs"):
        exe = shutil.which(name)
        if exe and subprocess.run([exe, "-e", "0"], capture_output=True,
                                  timeout=30).returncode == 0:
            return exe
    return None


def rt_m2_a_routine_force_quit_is_a_plain_answer_and_only_what_went_wrong_warns():
    """bug_stop_everything_relaunch_race follow-up M2 (EC-42 as reworded): since Phase E the
    force-quit 3 s after SIGTERM is how every LM Studio 0.4.x quit ends, so Home shows a
    "killed" Quit or Stop everything as a plain answer. A warning is kept for what went wrong:
    an error, an unload that failed or could not run, or LM Studio processes still running after
    the SIGKILL ("still-running"). Home's own answerKind(), run in node when one runs here."""
    src = script_of(fragment("home"))
    kind = _js_fn(src, "answerKind")
    assert '"killed"' not in kind, "a routine force-quit is no warning"
    for field in ("data.error", "data.unload_error", "data.failed", '"still-running"'):
        assert field in kind, (field, kind)
    node = _node()
    if node is None:
        print("NOTE rt_m2_a_routine_force_quit_is_a_plain_answer_and_only_what_went_wrong_warns: "
              "no working node here; only the static checks ran")
        return
    cases = {
        "quit on SIGTERM": ({"state": "quit", "text": "LM Studio quit"}, "ok"),
        "force-quit after the wait": ({"state": "killed", "text": "LM Studio closed"}, "ok"),
        "not running": ({"state": "not-running"}, "ok"),
        "daemon down": ({"state": "daemon-down"}, "ok"),
        "unload, none failed": ({"unloaded": ["a"], "failed": []}, "ok"),
        "processes left": ({"state": "still-running", "left": [12]}, "warn"),
        "an error": ({"error": "an LM Studio action is already running"}, "warn"),
        "an unload failed": ({"state": "killed", "failed": ["b (rc=1)"]}, "warn"),
        "the unload could not run": ({"state": "killed", "unload_error": "`lms ps` failed"},
                                     "warn"),
    }
    fn = re.search(r"^  function answerKind\(.*?^  \}", src, re.M | re.S).group(0)
    script = fn + """
var cases = %s, out = {};
Object.keys(cases).forEach(function (k) { out[k] = answerKind(cases[k][0]); });
console.log(JSON.stringify(out));
""" % json.dumps(cases)
    r = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got == {k: v[1] for k, v in cases.items()}, got


def rt10_stop_verdict_runs_in_node_over_home_answers():
    """RT-10, executed: the shell's own stopVerdict(), run in node (when one runs here) over
    Home answers of the contract's shape. No double: the function and plain data only."""
    js = script_of(_read(SHELL))
    fn = re.search(r"^  function stopVerdict\(.*?^  \}", js, re.M | re.S)
    assert fn, "the shell has stopVerdict"
    node = _node()
    if node is None:
        print("NOTE rt10_stop_verdict_runs_in_node_over_home_answers: no working node here; "
              "only the static checks ran")
        return
    old, new = "boot-old", "boot-new"
    cases = {
        "refused": (None, "gone"),
        "same, pending": ({"status": 200, "data": {"boot_id": old, "power": {"stop": {
            "available": False, "pending": True, "error": None}}}}, "wait"),
        "same, older daemon": ({"status": 200, "data": {"boot_id": old, "power": {"stop": {
            "available": False, "error": None}}}}, "wait"),
        "same, no power": ({"status": 200, "data": {"boot_id": old}}, "wait"),
        "same, error": ({"status": 200, "data": {"boot_id": old, "power": {"stop": {
            "available": True, "pending": False, "error": "systemctl failed"}}}}, "failed"),
        "same, error, older daemon": ({"status": 200, "data": {"boot_id": old, "power": {
            "stop": {"available": True, "error": "systemctl failed"}}}}, "failed"),
        "same, no longer pending": ({"status": 200, "data": {"boot_id": old, "power": {
            "stop": {"available": True, "pending": False, "error": None}}}}, "failed"),
        "another daemon": ({"status": 200, "data": {"boot_id": new, "power": {"stop": {
            "available": True, "pending": False, "error": None}}}}, "reload"),
        "not 200": ({"status": 503, "data": {"error": "busy"}}, "wait"),
        "no old boot": ({"status": 200, "data": {"boot_id": new}}, "wait"),
    }
    script = fn.group(0) + """
var cases = %s, out = {};
Object.keys(cases).forEach(function (k) {
  out[k] = stopVerdict(cases[k][0], k === "no old boot" ? null : %s);
});
console.log(JSON.stringify(out));
""" % (json.dumps(cases), json.dumps(old))
    r = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got == {k: v[1] for k, v in cases.items()}, got


def m1_m2_a_stopped_page_never_reloads_and_says_why():
    """The gate's M1: once halted, the shell sends nothing and never reloads, so a click on an
    old page after IgorLM was opened again cannot reconnect it through the token refusal; a
    poll already on its way says nothing (L1). M2: every stopped button says why. L2: one
    stopped flag, not borrowed ones. L4: Stop everything's answer is a warning when its LM
    Studio part was."""
    js = script_of(_read(SHELL))
    api = re.search(r"function api\(path, body\) \{(.*?)\n  \}", js, re.S).group(1)
    assert "if (halted)" in api and api.index("if (halted)") < api.index("fetch(path"), api
    assert "!halted && r.status === 403" in api, "no reload once IgorLM is stopped"
    into = re.search(r"function fetchInto\(path, errNode, render\) \{(.*?)\n  \}", js,
                     re.S).group(1)
    assert into.count("if (halted) { return; }") == 2, "an answer after the stop is dropped"
    src = script_of(fragment("home"))
    assert 'STOPPED_WHY = "IgorLM is stopped."' in src
    gone = re.search(r"function igorLmStopped\(data\) \{(.*?)\n  \}", src, re.S).group(1)
    explain = _js_fn(src, "explainStopped")       # stopping first, then stopped (RT-09)
    assert '"-why").textContent = stopWhy' in explain, explain
    assert '["home-restart-why", "home-autostart-why"]' in explain, explain
    assert "answerKind(data.lmstudio || {})" in gone, gone
    assert "posting = switching" not in src, "L2"
    assert 'reason || posting || stopped ? "true"' in src, "the mode buttons when stopped"
    assert '!autostart.available || switching || stopped ? "true"' in src, "the switch too"
    load = re.search(r"function load\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "!answered && !stopped" in load, load
    power = re.search(r"function renderAppControl\(power\) \{(.*?)\n  \}", src,
                      re.S).group(1)
    assert "Unavailable:" not in power and "Cannot be used here: " in power, "L3"


def n1_n2_a_late_answer_changes_nothing_and_the_choices_say_why():
    """The re-gate's LOWs. N1: a mode or start-at-login answer that lands after a Stop renders
    nothing, so the stopped reasons stay. N2: once stopped, the Routing, Answer footer and
    History scan buttons show "IgorLM is stopped." beside them and point at it."""
    src = script_of(fragment("home"))
    render = re.search(r"function render\(d\) \{(.*?)\n  \}", src, re.S).group(1)
    first = render.strip().splitlines()[0]
    assert first.startswith("if (stopped) { return; }"), "N1: render() stops first"
    choice = re.search(r"function choice\(box, modes, labels, mode, reasons, onPick\) "
                       r"\{(.*?)\n  \}", src, re.S).group(1)
    assert "reason = stopped ? stopWhy : reasons[m]" in choice, "N2: the stopped reason"
    assert 'why.textContent = reason || ""' in choice, choice
    assert "if (reason) { btn.setAttribute(\"aria-describedby\", why.id); }" in choice, choice


def fr31_the_lmstudio_tab_points_at_the_app_control_card():
    doc = Doc(markup_of(fragment("lmstudio")))
    links = [a for t, a, _anc in doc.elements if t == "a" and a.get("href") == "#home"]
    assert links, "Unload and Quit live on Home's App Control card"
    assert "App Control card" in markup_of(fragment("lmstudio"))
    assert not re.search(r"\bpower\b", markup_of(fragment("lmstudio")), re.I)


# ---- Task 3.2: Home ---------------------------------------------------------------------------
def t11_home_renders_every_card_from_the_one_payload():
    text = fragment("home")
    doc = Doc(markup_of(text))
    for ident in ("home-status", "home-facts", "home-restart-why", "home-engines",
                  "home-engine-list", "home-setup", "home-setup-link", "home-routing",
                  "home-modes", "home-footer", "home-footer-modes", "home-savings",
                  "home-confirm", "home-confirm-cancel", "home-confirm-run"):
        doc.by_id(ident)
    src = script_of(text)
    for field in ("d.boot_id", "d.daemon", "d.freshness", "d.engines", "d.setup",
                  "d.routing", "d.footer", "d.savings", "d.job",
                  "daemon.pid", "daemon.commit", "daemon.uptime_s", "daemon.repo",
                  "freshness.notes", "freshness.dirty", "engines.line", "engines.rows",
                  "savings.today", "savings.alltime", "routing.source", "routing.available",
                  "routing.labels", "routing.summary", "footer.modes", "footer.labels",
                  "footer.mode"):
        assert field in src, field
    assert src.count("S.fetchInto(HOME_API") == 1, "one payload, no second fetch"
    assert "No calls recorded yet" in src, "EC-6"
    assert "S.sameDaemon(d.boot_id)" in src, "a new daemon reloads the page"
    link = doc.by_id("home-setup-link")[1]
    assert link.get("href") == "#lmstudio", link
    assert 'href", "#models"' in src or "#models" in markup_of(text), "saved list -> Models"


def u1_home_shows_freshness_beside_restart_and_restarts_nothing_itself():
    text = fragment("home")
    doc = Doc(markup_of(text))
    restart = [anc for t, a, anc in doc.elements if a.get("id") == "home-restart"][0]
    why = [anc for t, a, anc in doc.elements if a.get("id") == "home-restart-why"][0]
    assert restart[-1] is why[-1], "the notice sits beside the Restart button"
    src = script_of(text)
    assert "freshness.notes" in src, "the server's notes: stale code, N updates available"
    assert src.count("RESTART_API") == 2, "named once, posted once: from the confirm only"
    run = re.search(r"function restartConfirmed\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "S.api(RESTART_API, {})" in run and "S.reconnect(" in run, run
    assert "showModal" in src, "an inline confirm, never window.confirm (nonce-only CSP)"
    order = [a["id"] for _t, a, _anc in doc.elements
             if a.get("id") in ("home-confirm-cancel", "home-confirm-run")]
    assert order == ["home-confirm-cancel", "home-confirm-run"], "Cancel comes first"
    assert "autofocus" in doc.by_id("home-confirm-cancel")[1]
    assert "perf_job_running" not in src and 'job.state === "running"' in src, \
        "the confirm says when a report build would be stopped (EC-2)"


def m2_home_shows_an_unmanaged_daemon_and_a_foreign_checkout():
    src = script_of(fragment("home"))
    assert "daemon.managed_reason" in src and "!daemon.managed" in src, src
    assert "Restart is unavailable" in src, "the restart route answers 409 then"
    notices = re.search(r"function restartNotices\(d\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "daemon.managed_reason" in notices and "freshness.notes" in notices, notices
    assert "foreignCheckout(" in notices, notices
    foreign = re.search(r"function foreignCheckout\(daemon\) \{(.*?)\n  \}", src, re.S)
    assert foreign, "the served checkout against the one the page was opened for"
    body = foreign.group(1)
    assert "daemon.repo" in body and "EXPECTED_CHECKOUT" in body, body
    assert 'URLSearchParams(location.search).get("checkout")' in src
    # bug_release_install_fresh_findings FR-15 / L2: the daemon names what it serves (an
    # install on a release), and the advice is fixFor()'s for the page's tree, shown as a path
    assert '"This IgorLM serves the " + noun + " at "' in body, body
    assert 'daemon.advice' in body and '"install"' in body and '"checkout"' in body, body
    assert body.rstrip().endswith('[fixFor(EXPECTED_CHECKOUT, daemon), "mono"]];'), body
    assert "INSTALL_FIX" not in body, "the advice comes from fixFor(), never a fixed string"


# ---- Phase 6 FR-23: Start IgorLM at login ---------------------------------------------------
def t65_home_has_a_start_at_login_switch_that_says_why_it_is_unavailable():
    text = fragment("home")
    doc = Doc(markup_of(text))
    doc.by_id("home-autostart")
    tag, a, _anc = doc.by_id("home-autostart-toggle")
    assert tag == "button" and a.get("type") == "button" and a.get("role") == "switch", a
    assert "aria-checked" in a and a.get("aria-disabled") == "true", "off until the payload says"
    why = (a.get("aria-describedby") or "").split()
    assert "home-autostart-why" in why and all(doc.by_id(w) for w in why), a
    assert "login" in doc.text_of("home-autostart-toggle").lower()
    src = script_of(text)
    for field in ("d.autostart", "autostart.available", "autostart.reason",
                  "autostart.enabled", "autostart.units"):
        assert field in src, field
    toggle = re.search(r"function toggleAutostart\(\) \{(.*?)\n  \}", src, re.S)
    assert toggle, "one click handler"
    body = toggle.group(1)
    assert re.search(r'getAttribute\("aria-disabled"\) === "true"\) \{ return; \}', body), \
        "a click on an unavailable switch does nothing"
    assert "S.api(AUTOSTART_API, { enabled: " in body, body
    assert "r.data.error" in body and "load()" in body, \
        "EC-32: a failure shows the error and the switch follows the units again"
    assert f'AUTOSTART_API = "{AUTOSTART_API}"' in src
    assert src.count("S.api(AUTOSTART_API") == 1


def m1_home_says_when_the_setup_sentence_is_from_the_last_check():
    src = script_of(fragment("home"))
    setup = re.search(r"function renderSetup\(setup\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "S.setupSentence(setup)" in setup and "setup.cached" in setup, setup
    assert "setup.time" in setup, "the cached sentence says when it was checked"


# ---- Task 3.3: one setup sentence -------------------------------------------------------------
def t33_setup_sentence_comes_from_the_summary_in_both_tabs():
    lms = script_of(fragment("lmstudio"))
    home = script_of(fragment("home"))
    assert "S.setupSentence(setup.summary)" in lms, "the catalog payload's setup.summary"
    assert "S.setupSentence(setup)" in home, "Home's setup IS setup_check.summary()"
    for src, where in ((lms, "lmstudio"), (home, "home")):
        assert "counts" not in src, f"{where}: no counting in JS"
        assert not re.search(r"\.length\s*-", src), f"{where}: no counting in JS"
    shell = script_of(_read(SHELL))
    sentence = re.search(r"function setupSentence\(summary\) \{(.*?)\n  \}", shell, re.S)
    assert sentence, "the one sentence, in the shell"
    for field in ("summary.text", "summary.ready", "summary.note"):
        assert field in sentence.group(1), field
    assert "counts" not in sentence.group(1) and ".length" not in sentence.group(1)
    assert "setupSentence: setupSentence" in shell


# ---- Task 3.4: Performance --------------------------------------------------------------------
def t25_the_report_is_a_sandboxed_frame_with_a_top_level_fallback():
    text = fragment("performance")
    src = script_of(text)
    frame = re.search(r"function frameFor\(builtAt\) \{(.*?)\n  \}", src, re.S)
    assert frame, "the frame is built in one place"
    body = frame.group(1)
    assert 'S.el("iframe"' in body, body
    assert 'setAttribute("sandbox", "")' in body, "no scripts, no same origin"
    assert 'title = "Performance report"' in body, body
    assert "REPORT_API" in body and "builtAt" in body, body
    assert "allow-scripts" not in text and "allow-same-origin" not in text
    doc = Doc(markup_of(text))
    tag, a, _anc = doc.by_id("perf-open")
    assert tag == "a" and a.get("href") == REPORT_API, a
    assert a.get("target") == "_blank" and "noopener" in a.get("rel", ""), a
    assert "built_at !== shownBuiltAt" in src, "the frame reloads only when built_at changes"


def u5_refresh_is_the_only_rebuild_and_a_second_click_starts_nothing():
    src = script_of(fragment("performance"))
    assert src.count("REFRESH_API") == 2, "named once, posted once"
    click = re.search(r"function refresh\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "posting" in click and "running(job)" in click, click
    assert "S.api(REFRESH_API, {})" in click, click
    assert "r.data.job" in src, "202 and 200 already both carry the job"
    load = re.search(r"function load\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "REFRESH_API" not in load, "showing the tab never rebuilds"
    assert "Building… (step " in src, "the button while a build runs"
    assert "report.text" in src, "U-5: the tab always says when the shown results were built"
    assert "S.panels.reschedule()" in src, "polling at 2 s starts with the build"


def t10_the_job_states_are_perf_jobs():
    src = script_of(fragment("performance"))
    names = dict(re.findall(r'(RUNNING|DONE|FAILED|TIMED_OUT|BUSY|INTERRUPTED) = "([a-z_]+)"',
                            src))
    assert names == {"RUNNING": perf_job.RUNNING, "DONE": perf_job.DONE,
                     "FAILED": perf_job.FAILED,
                     "TIMED_OUT": perf_job.TIMED_OUT, "BUSY": perf_job.BUSY,
                     "INTERRUPTED": perf_job.INTERRUPTED}, names
    for field in ("job.state", "job.step", "job.steps", "job.text", "job.started",
                  "report.exists", "report.built_at"):
        assert field in src, field


# ---- the quality gate's findings (H1, M1-M8), pinned before the fixes -------------------------
def h1_a_busy_build_keeps_polling_until_the_other_build_lands():
    """EC-11: a build held by another process ends `busy`; the tab keeps polling until a report
    stamped after that job ended shows (bounded by the build limit), then stops."""
    src = script_of(fragment("performance"))
    every = re.search(r"function pollEvery\(\) \{(.*?)\}", src, re.S).group(1)
    assert "awaitingOther(job)" in every, every
    wait = re.search(r"function awaitingOther\(j\) \{(.*?)\n  \}", src, re.S)
    assert wait, "one rule for waiting on another process's build"
    body = wait.group(1)
    for word in ("BUSY", "j.ended", "report.built_at", "OTHER_BUILD_WAIT_S"):
        assert word in body, (word, body)
    assert "OTHER_BUILD_WAIT_S = %d;" % perf_job.TIMEOUT_S in src, "the build limit"


def m1_a_panel_switch_cancels_the_old_timer_and_tick_needs_a_poll():
    src = script_of(_read(SHELL))
    shown = re.search(r"function shown\(id\) \{(.*?)\n  \}", src, re.S).group(1)
    assert shown.index("clearTimeout(timer)") < shown.index("current = id"), shown
    tick = re.search(r"function tick\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "!p.hooks.poll" in tick and "!interval(p)" in tick, tick


def m2_an_older_get_never_overwrites_a_refresh_answer():
    src = script_of(fragment("performance"))
    load = re.search(r"function load\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "++seq" in load and "mine < postSeq" in load, load
    click = re.search(r"function refresh\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "postSeq = ++seq" in click, click


def m3_reconnect_has_a_hard_ceiling():
    src = script_of(_read(SHELL))
    body = re.search(r"function reconnect\(oldBootId, onWait\) \{(.*?)\n  \}", src,
                     re.S).group(1)
    assert "setTimeout(function () { location.reload(); }, RECONNECT_LIMIT_MS)" in body, body


def m5_an_unchanged_message_is_not_rewritten():
    src = script_of(_read(SHELL))
    msg = re.search(r"function message\(node, kind, lines\) \{(.*?)\n  \}", src, re.S)
    body = msg.group(1)
    assert "data-shown" in body and body.index("return") < body.index("clear(node)"), body


def m6_home_says_when_igorlm_does_not_answer():
    src = script_of(fragment("home"))
    load = re.search(r"function load\(\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "answered" in load and "NOT_ANSWERING" in load, load
    assert 'NOT_ANSWERING = "IgorLM is not answering"' in src


def rt_c3_home_shows_an_unreachable_engine_in_the_card_and_the_detail():
    """bug_dashboard_followups FR-C3: an engine the balancer's probe found refused reads
    "unreachable" (value-crit), before "marked down"; the engines card and its Details view
    both take the text from one helper, so they cannot disagree."""
    src = script_of(fragment("home"))
    helper = re.search(r"function engineHealth\(row\) \{(.*?)\n  \}", src, re.S)
    assert helper, "one helper decides an engine's health text"
    body = helper.group(1)
    for needed in ("row.reachable === false", '"unreachable"', "row.healthy === false",
                   '"marked down"', '"answering"', "value-crit", "value-good"):
        assert needed in body, (needed, body)
    assert body.index("row.reachable === false") < body.index("row.healthy === false"), body
    for name in ("renderEngines", "enginesDetail"):
        fn = re.search(r"function %s\((.*?)\n  \}" % name, src, re.S).group(1)
        assert "engineHealth(row)" in fn and '"marked down"' not in fn, (name, fn)


def m4_m8_the_dialog_names_the_build_and_the_note_shows_once():
    text = fragment("home")
    ask = re.search(r"function askRestart\(\) \{(.*?)\n  \}", script_of(text), re.S).group(1)
    assert '"home-confirm-text home-confirm-build"' in ask and "aria-describedby" in ask, ask
    assert "home-setup-note" not in text, "the sentence already carries the note (Task 3.3)"


def m7_a_finished_build_is_announced():
    src = script_of(fragment("performance"))
    job = re.search(r"function renderJob\(next\) \{(.*?)\n  \}", src, re.S).group(1)
    assert "was && job && job.state === DONE" in job and "S.announce(" in job, job


def l4_only_an_absolute_checkout_path_is_taken_from_the_url():
    src = script_of(fragment("home"))
    expected = re.search(r"function expectedCheckout\(\) \{(.*?)\n  \}", src, re.S)
    assert expected, "the ?checkout= value is checked before it is shown"
    body = expected.group(1)
    assert "ABSOLUTE.test" in body and "MAX_PATH" in body, body
    # L1: a path with a `.` or `..` segment is not taken (it would not be a canonical root)
    assert "!DOT_SEGMENT.test(p)" in body, body
    assert "function samePath(" in src and "toLowerCase" in src, "Windows paths compare"


def n1_n5_the_recheck_lows_stay_fixed():
    """The re-check's LOWs: the ?checkout= path is one line and shown apart, as a path (N1);
    a landed report hides the busy warning (N2); a repeated announcement is announced (N3);
    a repeated Home answer is re-shown (N4); the buttons come back when a refetch fails (N5)."""
    home = script_of(fragment("home"))
    expected = re.search(r"function expectedCheckout\(\) \{(.*?)\n  \}", home, re.S).group(1)
    assert "!CONTROL.test(p)" in expected, expected
    foreign = re.search(r"function foreignCheckout\(daemon\) \{(.*?)\n  \}", home,
                        re.S).group(1)
    assert '[daemon.repo, "mono"]' in foreign and '[EXPECTED_CHECKOUT, "mono"]' in foreign
    post = re.search(r"function post\(path, mode, done\) \{(.*?)\n  \}", home, re.S).group(1)
    assert 'S.show($("home-status"), false)' in post, post
    assert post.count("renderChoices()") == 3, "before the POST, after a failure, before load"
    perf = script_of(fragment("performance"))
    job = re.search(r"function renderJob\(next\) \{(.*?)\n  \}", perf, re.S).group(1)
    assert "report.built_at >= job.ended" in job and "!landed" in job, job
    shell = script_of(_read(SHELL))
    ann = re.search(r"function announce\(text\) \{(.*?)\n  \}", shell, re.S).group(1)
    assert ann.index('textContent = ""') < ann.index("setTimeout"), ann


# ---- bug_update_fetch_failure RT-13 (FR-7, FR-9): Home shows a failed fetch, never "Up to date" --
def _js_fn(src, name):
    m = re.search(r"function " + name + r"\([^)]*\) \{(.*?)\n  \}", src, re.S)
    assert m, name
    return m.group(1)


def rt13_home_shows_a_failed_fetch_and_a_failed_updates_reason():
    src = script_of(fragment("home"))
    line = _js_fn(src, "updatesLine")
    assert "fetch_error" in line and '"Could not check for updates: "' in line, line
    assert line.index("fetch_error") < line.index('"Up to date"'), \
        "a failed fetch returns before the line can say Up to date"
    check = _js_fn(src, "checkForUpdates")
    failed = check.split("if (r.status !== 200) {", 1)[1].split("return;", 1)[0]
    assert "r.status === 503" in failed and "fetch_error: r.data.error" in failed, failed
    assert "renderDaemon(last)" in failed, "the line changes at once"
    ok = check.split("if (r.status !== 200) {", 1)[1].split("return;", 1)[1]
    assert "fetch_error: null" in ok, "a check that worked clears the failure at once"
    view = _js_fn(src, "renderUpdateView")
    assert "u.failed_reason" in view and \
        '"The update could not fetch from origin: "' in view, view


TESTS = [t27_the_title_and_heading_are_igorlm,
         rt13_home_shows_a_failed_fetch_and_a_failed_updates_reason,
         t32_the_registry_timer_runs_only_for_the_shown_panel_while_visible,
         ec13_api_reloads_on_the_token_refusal_only,
         t31_reconnect_polls_home_and_reloads_on_a_new_daemon,
         t35_the_shell_has_a_polite_live_region,
         t35_new_fragments_open_with_their_tabpanel_and_have_a_live_region,
         t35_unavailable_controls_say_why,
         t20_new_fragments_keep_the_static_html_rules,
         t20_ids_stay_unique_across_the_shell_and_every_fragment,
         t20_every_post_goes_through_s_api_to_a_planned_route,
         t30_home_keeps_restart_and_offers_the_app_control_card,
         t30_each_app_control_button_has_its_own_confirm_that_says_what_it_does,
         fr30_fr33_the_app_control_card_follows_the_payload,
         fr31_fr32_unload_and_quit_say_the_answer_and_get_home_again,
         t72_stop_says_stopped_once_gone_halts_polling_and_never_reconnects,
         rt08_a_confirmed_stop_says_stopping_at_once_before_the_post,
         rte4_every_stop_everything_duration_says_the_same_shorter_figure,
         rt09_an_accepted_stop_waits_for_the_old_daemon_before_saying_stopped,
         rt10_wait_gone_polls_home_until_the_old_daemon_has_gone,
         rt10_stop_verdict_runs_in_node_over_home_answers,
         rt_m2_a_routine_force_quit_is_a_plain_answer_and_only_what_went_wrong_warns,
         fr31_the_lmstudio_tab_points_at_the_app_control_card,
         m1_m2_a_stopped_page_never_reloads_and_says_why,
         n1_n2_a_late_answer_changes_nothing_and_the_choices_say_why,
         t11_home_renders_every_card_from_the_one_payload,
         u1_home_shows_freshness_beside_restart_and_restarts_nothing_itself,
         m2_home_shows_an_unmanaged_daemon_and_a_foreign_checkout,
         t65_home_has_a_start_at_login_switch_that_says_why_it_is_unavailable,
         m1_home_says_when_the_setup_sentence_is_from_the_last_check,
         t33_setup_sentence_comes_from_the_summary_in_both_tabs,
         t25_the_report_is_a_sandboxed_frame_with_a_top_level_fallback,
         u5_refresh_is_the_only_rebuild_and_a_second_click_starts_nothing,
         t10_the_job_states_are_perf_jobs,
         h1_a_busy_build_keeps_polling_until_the_other_build_lands,
         m1_a_panel_switch_cancels_the_old_timer_and_tick_needs_a_poll,
         m2_an_older_get_never_overwrites_a_refresh_answer,
         m3_reconnect_has_a_hard_ceiling,
         m5_an_unchanged_message_is_not_rewritten,
         m6_home_says_when_igorlm_does_not_answer,
         rt_c3_home_shows_an_unreachable_engine_in_the_card_and_the_detail,
         m4_m8_the_dialog_names_the_build_and_the_note_shows_once,
         m7_a_finished_build_is_announced,
         l4_only_an_absolute_checkout_path_is_taken_from_the_url,
         n1_n5_the_recheck_lows_stay_fixed]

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
