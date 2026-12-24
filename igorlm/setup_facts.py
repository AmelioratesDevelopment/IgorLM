"""
The setup checklist's new facts and its composition (feature_lmstudio_setup_assistant Task 1.3).

The checklist (setup_check) judges facts the catalog already computes: Panel.facts(),
catalog.lmstudio_facts(), fit() and state_of(). Nobody computed these five, so they are
added here, once:

  cli_on_path     the `lms` a terminal finds on PATH, or None       (the locator's H7)
  disk_free_mib   free space in LM Studio's models folder, or None  (the locator's H8)
  compat_api_up   whether the OpenAI-compatible /v1/models answers, asked only when REST v1
                  (/api/v1/models) does not: together they say "older than 0.4"
  link            LM Link's state: {"state": on | off | unknown, "peers_seen", "reason"}
  engines         one row per enabled engine, in rank order (Phase 2b, FR-S11): whether
                  the LM Studio at that engine's address answers, and where the engine is
                  served ("location", model_select's one rule: S9 reads it). engine_rows()
                  builds them from backends.effective()'s enabled engines and the answers
                  Panel.facts() gathered, so "ready" is judged over every engine IgorLM
                  would send work to and not over the catalog's one discovery address. An
                  address set only by IGORLM_LMSTUDIO is not an engine and gets no row.
  launch          (Phase 3) what the healer's launcher would do now, read-only:
                  {"plan", "detail", "in_progress"} (server._launch_preview()), asked only
                  where IgorLM manages LM Studio; None elsewhere, or where no preview port
                  was given. A1's will_run and its refusals read it.
  link_last       (Phase 3) the last LM Link action IgorLM ran (setup_actions'
                  journal), or None: A3 is offered from it.
  owner           (feature_shared_lmstudio_keeper Phase 5) S17's and S18's fact: the role,
                  the configured and detected owner, the owner unit's ActiveState, the
                  keeper's eligibility and last tick, an active conflicting unit
                  (keeper.setup_fact(), built by server._setup_owner_facts()); None where the
                  Panel was given no owner port.
  interfaces      (Phase 5) S8's fact: this machine's interfaces, which are bridges and their
                  networks (net_interfaces.read_interfaces(), read-only), or None where they
                  could not be read.

This module is also the one site of FR-S9: on a view-only host (`applies()` False) setup runs
no `lms` command of its own, not even to read a fact. gated_runner() is that refusal, and
link_fact() reads nothing there. `igorlmctl setup` gives its whole Panel the gated runner, so
that process spawns no `lms` at all on such a host. The daemon's Panel keeps the runner it
always had: the catalog's existing discovery listing (`lms ps` / `lms ls` through the wake
gate) is unchanged by setup, and whether it too should stop on view-only hosts is the plan's
open premise challenge 2.

LM Link today comes from discovery's rows only (a row another device serves proves it is on).
`lms link status` is NOT run yet: its output format is unrecorded (spike step S-13), and a
parser written without it would be a guess (D11). The confirmed link actions (Phase 3) run
their verb and then re-read this fact; they parse nothing. Until S-13, "no peer seen" is
`unknown`, never `off`.

OS-specific detection stays behind the injected locator (igorlm.lmstudio_locate, which covers
Linux and Windows) and igorlm.hostos. Stdlib only.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from igorlm import backends
from igorlm import lmstudio
from igorlm import model_select as ms

ON, OFF, UNKNOWN = "on", "off", "unknown"
API_TIMEOUT_S = 0.75                 # one /api/v1/models read; NFR-2: the answer within 1 s
COMPAT_TIMEOUT_S = 0.25              # asked only after REST v1 failed; NFR-S1's 1 s answer
VIEW_ONLY_RC = 1
NOT_READ_VIEW_ONLY = ("not read on a view-only host: IgorLM runs no lms command where it "
                      "does not manage LM Studio")
LINK_PEERS = "discovery lists models served by other devices over LM Link"
LINK_NOT_READ = ("no LM Link device is in use right now; whether LM Link itself is on is not "
                 "read yet (see LM Studio's LM Link page)")
LINK_PREFIX = "link:"                # model_select's location of a row another device serves

Runner = Callable[..., tuple[int, str]]


def gated_runner(runner: Runner, applies: Callable[[], bool]) -> Runner:
    """`runner` behind FR-S9: where `applies()` is False the returned runner answers
    (VIEW_ONLY_RC, NOT_READ_VIEW_ONLY) and never calls `runner`; elsewhere it passes the call
    through unchanged. `applies` is asked on every call, as the daemon's gate is."""
    def run(*args: str) -> tuple[int, str]:
        if not applies():
            return VIEW_ONLY_RC, NOT_READ_VIEW_ONLY
        return runner(*args)
    return run


def compat_api_up(url: str, timeout: float = COMPAT_TIMEOUT_S) -> bool:
    """True iff LM Studio's OpenAI-compatible listing answers at `url` (one bounded GET of
    <url>/v1/models, never via a proxy)."""
    try:
        ms.get_json(url + "/v1/models", timeout)
    except (OSError, ValueError):
        return False
    return True


def link_fact(applies: bool, rows: Iterable[Mapping]) -> dict:
    """S9's fact from discovery's rows. View-only: unknown and nothing read (FR-S9). A row
    served by another device: on. Otherwise unknown, with the reason (never `off`: an idle LM
    Link has no row to show)."""
    if not applies:
        return {"state": UNKNOWN, "peers_seen": False, "reason": NOT_READ_VIEW_ONLY}
    if any(str(r.get("location") or "").startswith(LINK_PREFIX) for r in rows):
        return {"state": ON, "peers_seen": True, "reason": LINK_PEERS}
    return {"state": UNKNOWN, "peers_seen": False, "reason": LINK_NOT_READ}


def _cli_on_path(locator: Any, env: Mapping[str, str] | None, system: str | None) -> str | None:
    try:
        return locator.cli_on_path(env=env, system=system)
    except NotImplementedError:                   # lmstudio_locate.UnsupportedOS
        return None


def host_facts(locator: Any, lm: Mapping, env: Mapping[str, str] | None = None,
               system: str | None = None) -> dict:
    """The two new facts the locator reads: H7's `lms` on PATH and H8's free space in the
    models folder of `lm` (catalog.lmstudio_facts()'s dict)."""
    return {"cli_on_path": _cli_on_path(locator, env, system),
            "disk_free_mib": locator.disk_free_mib(lm.get("models_dir"))}


def engine_rows(engines: Iterable[Mapping],
                answers: Mapping[str, tuple[bool, bool | None]],
                locations: Mapping[str, str] | None = None) -> list[dict]:
    """One row per engine, in the order given (FR-S11). Pure.

    Args:
        engines: backends.effective().enabled_engines.
        answers: address -> (REST v1 answers there, the OpenAI-compatible API answers there
            or None when it was not asked). Two engines at one address share one answer.
        locations: engine name -> where it is served (local | unknown | link:<device>), as
            model_select.engine_locations() decides it; a name it lacks is "unknown".

    Returns:
        [{"name", "label" (backends.display_name()), "url", "loopback"
        (lmstudio.is_loopback_url(), the function applies() uses), "api_up",
        "compat_api_up", "location"}].
    """
    where = locations or {}
    rows = []
    for engine in engines:
        api_up, compat = answers[engine["url"]]
        rows.append({"name": engine["name"], "label": backends.display_name(engine),
                     "url": engine["url"], "loopback": lmstudio.is_loopback_url(engine["url"]),
                     "api_up": api_up, "compat_api_up": compat,
                     "location": where.get(engine["name"], UNKNOWN)})
    return rows


def extra(host: Mapping, applies: bool, rows: Iterable[Mapping], compat: bool | None,
          engines: Iterable[Mapping] = (), launch: Mapping | None = None,
          link_last: Mapping | None = None, owner: Mapping | None = None,
          interfaces: Mapping | None = None) -> dict:
    """The new facts: `host` is host_facts()'s dict, `rows` are discovery's, `compat` is
    compat_api_up()'s answer at the discovery address or None when it was not asked (REST v1
    answered), `engines` are engine_rows()'s rows, `launch` the launch preview (None where it
    was not asked), `link_last` setup_actions.last_link_change()'s answer, `owner` S17's and
    S18's fact (keeper.setup_fact(), None where no port gave it) and `interfaces` S8's
    (net_interfaces.read_interfaces(), None where they could not be read)."""
    return dict(host, compat_api_up=compat, link=link_fact(applies, rows),
                engines=list(engines), launch=dict(launch) if launch else None,
                link_last=dict(link_last) if link_last else None,
                owner=dict(owner) if owner else None,
                interfaces=dict(interfaces) if interfaces is not None else None)


def local_panel() -> Any:
    """The Panel `igorlmctl setup` judges from, built in this process so it works while the
    daemon is down. The runner, the "IgorLM manages LM Studio here" answer, the launch
    preview and S17/S18's owner facts are the daemon's own (server._lms, with its wake gate,
    server._lmstudio_applies_here, server._launch_preview and server._setup_owner_facts),
    and the Panel gets the runner
    behind gated_runner(): on a view-only host this process spawns no `lms` at all, discovery
    included.

    Raises:
        ImportError: the daemon's Python environment is not installed (no `mcp` module).
    """
    from igorlm import catalog_panel             # late: catalog_panel imports this module
    from igorlm import server

    def applies() -> bool:
        return bool(server._lmstudio_applies_here())

    def runner(*args: str) -> tuple[int, str]:
        return server._lms(*args, timeout=30)

    # The one catalog identity, the persisted install job (the read-only Runner reads its file)
    # and the healer's model, so S14/S15 judge what the page judges; the healer's stack state
    # lives in the daemon, not in this process (S15 says so when it waits).
    return catalog_panel.Panel(gated_runner(runner, applies), applies,
                               launch_preview=server._launch_preview,
                               identity=server._catalog_identity,
                               job=server._CATALOG_JOBS.job,
                               autoload=lambda: server._chat_model() or None,
                               owner=server._setup_owner_facts)


def local_checklist(write: bool = True) -> dict:
    """The checklist as `igorlmctl setup` shows it: local_panel().checklist().

    Args:
        write: also write <state>/setup-summary.json (False for install.sh --check).

    Raises:
        ImportError: the daemon's Python environment is not installed (no `mcp` module).
    """
    return local_panel().checklist(write=write)
