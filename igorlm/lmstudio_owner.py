"""Who owns this machine's LM Studio, and what IgorLM may do to it (feature_shared_lmstudio_keeper
Phase 1: FR-K2..FR-K6, FR-K10; Phase 6: the protected identifiers, FR-K28/FR-K29; Phase 7: the
[lmstudio.lease] sub-table, FR-K28's lease part).

WHY THIS EXISTS. A machine's LM Studio can be started by another system (a system unit such as
`lmstudio.service` with Delegate=yes) and shared with other callers. IgorLM must then load
and unload only its own instances there, and never start, quit, restart or signal the process:
on 2026-10-08 an `lms` call woke llmster inside a caller's cgroup and the host lost its model
server for 8 h. Before this module, the only question was "is an engine URL loopback?"
(lmstudio.applies), so a loopback URL to such a host would have let "Quit LM Studio" run
`lms daemon down` on the other system's daemon.

The ROLE of a host:

  view-only   no engine URL names this machine's LM Studio (lmstudio.applies() is False)
  shared      it is this machine's, but another system owns the process: the `[lmstudio] owner`
              setting says so, or (fail safe, it can only downgrade own to shared) the LM
              Studio process runs as a service that is not one of IgorLM's own (detect_owner:
              its cgroup on Linux, the services' session on Windows)
  own         IgorLM may start, quit and load (today's loopback hosts)

The `[lmstudio]` table lives in backends.toml, the per-host hand-written file `install.sh
--refresh` never rewrites; backends.load() reads only `[engine.*]`, so an older build ignores
the table (rollback safe, NFR-K7). An invalid table fails safe to owner "external", never to
"igorlm".

UNITS ARE SYSTEMD'S. "system:<unit>" and "user:<unit>" name systemd units, and every question
IgorLM asks about one is a `systemctl` call. A system without systemd (Windows, whose
services are of another kind) has nothing those names could mean, so there a table that names
a unit is refused like any other invalid table (on_host(): owner "external", the keeper off,
and the problem says what to write instead). `owner = "external"` is the owner such a system
has: the shared role, the keeper, the holds and the protected identifiers work with it as
they do on Linux. What needs a unit does not exist there: reading the owner's state, starting
a user unit, standing down for `conflicting_units`, and the keeper lease (its partners are
units).

Everything here is pure or reads files and process facts only (backends.toml, and through
igorlm.hostos.procs the LM Studio process's cgroup or session); commands are run by server.py.
Stdlib only.
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import NamedTuple

from igorlm import backends
from igorlm.hostos import paths as hostpaths
from igorlm.hostos import procs as hostprocs
from igorlm.hostos import services as hostservices

OWN, SHARED, VIEW_ONLY = "own", "shared", "view-only"
OWNER_IGORLM, OWNER_EXTERNAL = "igorlm", "external"
KEEPER_VALUES = ("auto", "on", "off")
SCOPES = ("system", "user")
TABLE = "lmstudio"
RECOVERY_MAX = 300
PROTECTED_MAX = 16           # FR-K28: [lmstudio] protected_identifiers holds at most this many
IDENTIFIER_MAX = 255
WINDOW_COMMAND = "igorlmctl lmstudio window"
WINDOW_HINT = f"open a maintenance window with `{WINDOW_COMMAND}`"
LISTED = "protected"         # a listed identifier's cause, as Power's reply says it (FR-K29)
# A systemd unit name safe as one argv element: no leading "-" (never an option), no spaces.
_UNIT = re.compile(r"[A-Za-z0-9][A-Za-z0-9:_.@\\-]{0,254}")
# IgorLM's own user units (igorlm.service, igorlm-balancer.service, igorlm-lmstudio.service
# ...): an LM Studio found in one of them was started by IgorLM (its launcher, or `lms` woken
# from its daemon), so it is IgorLM's to stop as it is today.
_OWN_UNIT_PREFIX = "igorlm"
CGROUP_FOREIGN, CGROUP_OWN, CGROUP_SESSION, CGROUP_UNKNOWN = "foreign", "own", "session", "unknown"


class Config(NamedTuple):
    """The `[lmstudio]` table of backends.toml, validated (FR-K2).

    Attributes:
        owner: "igorlm" | "system:<unit>" | "user:<unit>" | "external".
        keeper: "auto" | "on" | "off" (read by the keeper, Phase 3).
        conflicting_units: "system:<unit>" / "user:<unit>" refs of other keepers.
        external_hold_files: absolute paths whose presence holds LM Studio.
        recovery: the owner's documented recovery text for a down LM Studio ("" = generic).
        protected_identifiers: instances IgorLM never unloads outside a maintenance window
            (FR-K28, FR-K29), beside the chat model where another system owns LM Studio.
        present: the table is in the file.
        problems: why the table is invalid (then owner is "external": fail safe).
        lease: the `[lmstudio.lease]` sub-table (LeaseConfig), None without it.
    """
    owner: str = OWNER_IGORLM
    keeper: str = "auto"
    conflicting_units: tuple[str, ...] = ()
    external_hold_files: tuple[str, ...] = ()
    recovery: str = ""
    protected_identifiers: tuple[str, ...] = ()
    present: bool = False
    problems: tuple[str, ...] = ()
    lease: LeaseConfig | None = None


class Role(NamedTuple):
    """The host's LM Studio role (FR-K3).

    Attributes:
        name: OWN, SHARED or VIEW_ONLY.
        owner: who owns the process ("igorlm", a unit ref or "external").
        why: one sentence saying how the role was decided.
        detected: the foreign owner detect_owner() found (a unit ref the cgroup named, or
            "external"), or None.
    """
    name: str
    owner: str
    why: str
    detected: str | None = None


# ---- the [lmstudio] table (FR-K2) --------------------------------------------------------------
def unit_ref(value: object) -> tuple[str, str] | None:
    """("system" | "user", unit) of a "system:<unit>" / "user:<unit>" ref, else None."""
    if not isinstance(value, str) or ":" not in value:
        return None
    scope, unit = value.split(":", 1)
    if scope not in SCOPES or not _UNIT.fullmatch(unit):
        return None
    return scope, unit


def _owner_problem(value: object) -> str:
    if value in (OWNER_IGORLM, OWNER_EXTERNAL) or unit_ref(value):
        return ""
    return (f'owner must be "igorlm", "external", "system:<unit>" or "user:<unit>", '
            f"got {value!r}")


def _keeper_problem(value: object) -> str:
    if value in KEEPER_VALUES:
        return ""
    return f"keeper must be one of {list(KEEPER_VALUES)}, got {value!r}"


def _units_problem(value: object) -> str:
    if isinstance(value, list) and all(unit_ref(v) for v in value):
        return ""
    return f'conflicting_units must be a list of "system:<unit>" / "user:<unit>", got {value!r}'


def _files_problem(value: object) -> str:
    if isinstance(value, list) and all(_abs_path(v) for v in value):
        return ""
    return f"external_hold_files must be a list of absolute paths, got {value!r}"


def _recovery_problem(value: object) -> str:
    if isinstance(value, str) and len(value) <= RECOVERY_MAX and value.isprintable():
        return ""
    return f"recovery must be one printable line of at most {RECOVERY_MAX} characters"


def _identifier_ok(value: object) -> bool:
    return (isinstance(value, str) and 0 < len(value) <= IDENTIFIER_MAX and value.isprintable()
            and not any(c.isspace() for c in value))


def _protected_problem(value: object) -> str:
    if isinstance(value, list) and len(value) <= PROTECTED_MAX and all(map(_identifier_ok, value)):
        return ""
    return (f"protected_identifiers must be a list of at most {PROTECTED_MAX} identifiers "
            f"(printable, no whitespace), got {value!r}")


# ---- the [lmstudio.lease] sub-table (feature_shared_lmstudio_keeper Phase 7, FR-K28) ----------
LEASE_KEY = "lease"
ACK_TTL_MIN, ACK_TTL_MAX, ACK_TTL_DEFAULT = 60, 1800, 300


class LeaseConfig(NamedTuple):
    """The keeper lease's configuration (FR-K28), validated.

    Attributes:
        ack_file: the absolute path the partner's watchdog writes its acknowledgement to.
        partners: the conflicting_units refs that may defer to the keeper (each also listed in
            conflicting_units).
        file: the lease's absolute path; "" means the default under $XDG_RUNTIME_DIR.
        ack_ttl_s: how old an acknowledgement may be (ACK_TTL_MIN..ACK_TTL_MAX seconds).
    """
    ack_file: str
    partners: tuple[str, ...]
    file: str = ""
    ack_ttl_s: int = ACK_TTL_DEFAULT


def _abs_path(value: object) -> bool:
    """A text that names one place wherever the daemon stands (hostpaths.absolute: on Windows
    a path needs its drive, whatever the Python version's own isabs says)."""
    return isinstance(value, str) and hostpaths.absolute(value)


def _ttl_ok(value: object) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)
            and ACK_TTL_MIN <= value <= ACK_TTL_MAX)


_LEASE_CHECKS: Mapping[str, tuple[bool, Callable[[object], bool], str]] = {
    # key: (required, valid, what it must be)
    "ack_file": (True, _abs_path, "an absolute path"),
    "partners": (True, lambda v: isinstance(v, list) and bool(v) and all(unit_ref(x) for x in v),
                 'a non-empty list of "system:<unit>" / "user:<unit>"'),
    "file": (False, _abs_path, "an absolute path"),
    "ack_ttl_s": (False, _ttl_ok, f"an integer from {ACK_TTL_MIN} to {ACK_TTL_MAX}")}


def _lease_problem(value: object) -> str:
    """Why a `lease` value is not a valid sub-table on its own ("" when it is); whether its
    partners are conflicting_units is _partners_problem's question."""
    if not isinstance(value, dict):
        return f"{LEASE_KEY} must be a table ([{TABLE}.{LEASE_KEY}]), got {value!r}"
    why = [f"has an unknown key {k!r} (known: {', '.join(_LEASE_CHECKS)})"
           for k in sorted(set(value) - set(_LEASE_CHECKS))]
    for key, (required, valid, must) in _LEASE_CHECKS.items():
        if key not in value:
            why += [f"needs {key} ({must})"] if required else []
        elif not valid(value[key]):
            why.append(f"{key} must be {must}, got {value[key]!r}")
    return "; ".join(f"{LEASE_KEY}: {w}" for w in why)       # _fail_safe adds "[lmstudio] "


def _partners_problem(table: Mapping) -> str:
    """Why a valid lease's partners are not all in conflicting_units ("" when they are, or
    when there is no valid lease to ask about)."""
    lease = table.get(LEASE_KEY)
    if lease is None or _lease_problem(lease):
        return ""
    units = table.get("conflicting_units", [])
    stray = [p for p in lease["partners"] if not isinstance(units, list) or p not in units]
    return (f"{LEASE_KEY}: partners must also be in conflicting_units: "
            f"{', '.join(stray)}") if stray else ""


def lease_config(value: object) -> LeaseConfig | None:
    """The LeaseConfig of a `lease` value parse() has validated; None without one."""
    if not isinstance(value, dict):
        return None
    return LeaseConfig(ack_file=value["ack_file"], partners=tuple(value["partners"]),
                       file=value.get("file", ""),
                       ack_ttl_s=value.get("ack_ttl_s", ACK_TTL_DEFAULT))


_CHECKS: Mapping[str, Callable[[object], str]] = {
    "owner": _owner_problem, "keeper": _keeper_problem, "conflicting_units": _units_problem,
    "external_hold_files": _files_problem, "recovery": _recovery_problem,
    "protected_identifiers": _protected_problem,
    LEASE_KEY: _lease_problem}


def _fail_safe(problems: Iterable[str]) -> Config:
    """An invalid table: owner "external" (IgorLM never starts or stops LM Studio)."""
    return Config(owner=OWNER_EXTERNAL, present=True,
                  problems=tuple(f"[{TABLE}] {p}" for p in problems))


def parse(table: object) -> Config:
    """The Config of a `[lmstudio]` value from tomllib (None: the table is absent). Pure."""
    if table is None:
        return Config()
    if not isinstance(table, dict):
        return _fail_safe([f"must be a table, got {table!r}"])
    problems = [f"has an unknown key {k!r} (known: {', '.join(_CHECKS)})"
                for k in sorted(set(table) - set(_CHECKS))]
    problems += [why for key, check in _CHECKS.items() if key in table
                 for why in (check(table[key]),) if why]
    problems += [why for why in (_partners_problem(table),) if why]
    if problems:
        return _fail_safe(problems)
    return Config(owner=table.get("owner", OWNER_IGORLM), keeper=table.get("keeper", "auto"),
                  conflicting_units=tuple(table.get("conflicting_units", ())),
                  external_hold_files=tuple(table.get("external_hold_files", ())),
                  recovery=table.get("recovery", ""),
                  protected_identifiers=tuple(table.get("protected_identifiers", ())),
                  present=True,
                  lease=lease_config(table.get(LEASE_KEY)))


def unit_host() -> bool:
    """Whether this system has the units a "system:<unit>" / "user:<unit>" ref names:
    systemd's (igorlm.hostos.services.manager(), the one answer to "which service manager is
    this system's")."""
    return hostservices.manager() == hostservices.SYSTEMD


NO_UNITS = "and this system has no systemd"


def unit_problems(cfg: Config) -> list[str]:
    """Why `cfg` cannot be used on a system without systemd: one line per key that names a
    unit, each saying what to write instead ([] when it names none). Pure."""
    problems = []
    if unit_ref(cfg.owner):
        problems.append(f'owner = "{cfg.owner}" names a systemd unit, {NO_UNITS}: write '
                        f'owner = "{OWNER_EXTERNAL}" for an LM Studio that another program '
                        "starts (IgorLM then never starts or stops it)")
    if cfg.conflicting_units:
        problems.append(f"conflicting_units names systemd units "
                        f"({', '.join(cfg.conflicting_units)}), {NO_UNITS}: remove the key (no "
                        "such unit can run here, and IgorLM has no other way to ask whether "
                        "another program keeps models loaded)")
    if cfg.lease is not None:
        problems.append(f"{LEASE_KEY}: its partners are systemd units, {NO_UNITS}: remove the "
                        f"[{TABLE}.{LEASE_KEY}] table")
    return problems


def on_host(cfg: Config, units: bool) -> Config:
    """`cfg` as this system can use it. `units`: the system has systemd units (unit_host()).
    Without them a valid table that names a unit is refused: the fail-safe of every invalid
    table (owner "external", the keeper off), with unit_problems() as its problems. A table
    that names none, an absent one and an already invalid one are returned as they are.
    Pure."""
    if units or cfg.problems:
        return cfg
    problems = unit_problems(cfg)
    return _fail_safe(problems) if problems else cfg


def read_config(path: str | None = None) -> Config:
    """The `[lmstudio]` table of backends.toml (backends.config_path(path), the one file
    backends.load() reads), as this system can use it (on_host()). No file: the defaults. An
    unreadable or invalid file fails safe."""
    path = backends.config_path(path)
    if not os.path.isfile(path):
        return Config()
    try:
        doc = backends.read_doc(path)
    except (backends.ConfigError, OSError) as e:
        return _fail_safe([f"could not be read: {e}"])
    return on_host(parse(doc.get(TABLE)), unit_host())


# ---- the detection fail-safe (FR-K3) ------------------------------------------------------------
# What the system itself records about the running LM Studio process (detect_owner()). Linux
# records the service a process belongs to in its cgroup, which classify_cgroup() reads.
# Windows has no cgroups; what it records is the session a process runs in, and session 0 is
# kept for services (igorlm.hostos.procs.service_session).
def _cgroup_path(text: str) -> str:
    """The cgroup v2 path of /proc/<pid>/cgroup text ("0::<path>"), else the v1 systemd one."""
    lines = (text or "").splitlines()
    for line in lines:
        if line.startswith("0::"):
            return line[3:].strip()
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[1] == "name=systemd":
            return parts[2].strip()
    return ""


def _unit_kind(parts: list[str]) -> tuple[str, str | None]:
    """The verdict for a cgroup path (split, non-empty) whose leaf is a service: a desktop
    app launch (systemd-xdg-autostart's `app-<name>@autostart.service`, a terminal run as an
    `app-...` service under app.slice) is a session; an IgorLM user unit is IgorLM's own;
    the user manager itself is unknown; any other service is foreign."""
    leaf = parts[-1]
    under_user = any(p.startswith("user@") and p.endswith(".service") for p in parts[:-1])
    if leaf.startswith("user@"):
        return CGROUP_UNKNOWN, None           # the user manager itself, not a service of it
    if under_user and "app.slice" in parts[:-1] and leaf.startswith("app-"):
        return CGROUP_SESSION, None
    if under_user and leaf.startswith(_OWN_UNIT_PREFIX):
        return CGROUP_OWN, None
    return CGROUP_FOREIGN, f"{'user' if under_user else 'system'}:{leaf}"


def classify_cgroup(text: str, own_text: str = "") -> tuple[str, str | None]:
    """What the cgroup of the LM Studio process says about its owner. Pure.

    `own_text` is IgorLM's own /proc/self/cgroup: an LM Studio in the very cgroup of the
    IgorLM process asking was started by IgorLM (its launcher, or `lms` woken from it), so
    it is IgorLM's own whatever the unit is called.

    Returns:
        (CGROUP_FOREIGN, "system:<unit>" | "user:<unit>") inside a service that is not one of
        IgorLM's own; (CGROUP_OWN, None) inside an IgorLM user unit or IgorLM's own
        cgroup; (CGROUP_SESSION, None) inside a scope or a desktop app launch (a login
        session, a terminal, an autostart); (CGROUP_UNKNOWN, None) when nothing can be read.
        Only CGROUP_FOREIGN downgrades own to shared.
    """
    path = _cgroup_path(text)
    parts = [p for p in path.split("/") if p]
    if not parts:
        return CGROUP_UNKNOWN, None
    if path == _cgroup_path(own_text):
        return CGROUP_OWN, None
    leaf = parts[-1]
    if leaf.endswith(".scope"):
        return CGROUP_SESSION, None
    if not leaf.endswith(".service") or not _UNIT.fullmatch(leaf):
        return CGROUP_UNKNOWN, None
    return _unit_kind(parts)


def detect_owner(pid: int | None, read: Callable[[str], str] | None = None) -> str | None:
    """The foreign owner the system's own records show for LM Studio's process `pid`, else
    None (no pid, nothing readable, IgorLM's own unit or cgroup, a desktop session).

    Where the system keeps cgroups (Linux), the foreign unit ref the process's cgroup names
    (classify_cgroup). Where it keeps none (Windows: hostprocs.cgroup() is None), "external"
    when the process runs in the services' session and IgorLM does not (_service_owner). It
    can only say "another program's service runs it", never that IgorLM owns it.

    `read(path)`, when given, reads the cgroup texts instead of the host layer: of
    `/proc/<pid>/cgroup` and of `/proc/self/cgroup` (IgorLM's own)."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if read is None:
        text, own = hostprocs.cgroup(pid), hostprocs.cgroup(os.getpid()) or ""
        if text is None:
            return _service_owner(pid)
    else:
        try:
            text = read(f"/proc/{pid}/cgroup")
        except OSError:
            return None
        try:
            own = read("/proc/self/cgroup")
        except OSError:
            own = ""
    kind, ref = classify_cgroup(text, own)
    return ref if kind == CGROUP_FOREIGN else None


def _service_owner(pid: int) -> str | None:
    """OWNER_EXTERNAL when `pid` runs in the session the system keeps for services and this
    process does not, else None. A process in that session was started by a service or by a
    task that runs without a logged-on user; IgorLM, in a person's session, cannot have
    started it, and a program a person opened is never there. The system names no unit for
    it, so the owner is "external". When IgorLM itself runs in that session, or either
    answer is not known (always, on a system with no such session), nothing is detected."""
    theirs, mine = hostprocs.service_session(pid), hostprocs.service_session(os.getpid())
    return OWNER_EXTERNAL if theirs is True and mine is False else None


# ---- the role (FR-K3) --------------------------------------------------------------------------
def runs_where(detected: str) -> str:
    """Where LM Studio runs, after "LM Studio runs", for what detect_owner() found: "in
    system:<unit>" for a unit the cgroup named; for "external" (a system that names no unit
    for it) "as a service of this system that IgorLM did not start". Pure."""
    if detected == OWNER_EXTERNAL:
        return "as a service of this system that IgorLM did not start"
    return f"in {detected}"


def role(here: bool, cfg: Config, detected: str | None) -> Role:
    """The role from plain facts. `here`: an engine URL names this machine's LM Studio
    (lmstudio.applies); `cfg`: the [lmstudio] table; `detected`: detect_owner()'s answer.
    Config is the authority; detection can only turn own into shared, never back. Pure."""
    if not here:
        return Role(VIEW_ONLY, cfg.owner, "no engine URL names this machine's LM Studio",
                    detected)
    if cfg.problems:
        return Role(SHARED, cfg.owner, "the [lmstudio] table in backends.toml is invalid, so "
                    f"IgorLM fails safe to owner external: {'; '.join(cfg.problems)}", detected)
    if cfg.owner != OWNER_IGORLM:
        return Role(SHARED, cfg.owner, f'configured: [lmstudio] owner = "{cfg.owner}"', detected)
    if detected:
        return Role(SHARED, detected, f"detected: LM Studio runs {runs_where(detected)}; set "
                    f'[lmstudio] owner = "{detected}" in backends.toml to say so', detected)
    return Role(OWN, OWNER_IGORLM, "IgorLM starts and stops LM Studio here")


def host_role(here: bool, cfg: Config, detect: Callable[[], str | None],
              always_detect: bool = False) -> Role:
    """role() with the detection run only when it could still matter: the role could be own
    (no owner configured, a valid table), or `always_detect` (the CLI's dry check shows what
    the system records beside a configured owner). `detect()` is detect_owner() over the
    running LM Studio process."""
    may_detect = always_detect or (here and cfg.owner == OWNER_IGORLM and not cfg.problems)
    return role(here, cfg, detect() if may_detect else None)


def engine_urls(explicit_lmstudio: str | None = None) -> list[str]:
    """The URLs LM Studio would serve here: every engine backends.effective() admits to
    (backends.toml's engines until a selection is saved, the enabled entries after it), plus
    `explicit_lmstudio` (IGORLM_LMSTUDIO when it is set explicitly: its default is loopback
    on every host, so it alone says nothing). An unreadable or invalid config is no engines,
    never an exception."""
    try:
        engines = backends.effective(mode=backends.MIGRATION_DEFAULT_MODE).engines
        urls = [e["url"] for e in engines]
    except (backends.ConfigError, OSError):
        urls = []
    if explicit_lmstudio:
        urls.append(explicit_lmstudio)
    return urls


def owner_text(owner: str) -> str:
    """How an owner reads in a sentence: "lmstudio.service", "the user unit x.service". A
    label `owner <X>` prints the configured ref instead (keeper.where_text, role_line)."""
    ref = unit_ref(owner)
    if ref is None:
        return "IgorLM" if owner == OWNER_IGORLM else "another program"
    scope, unit = ref
    return unit if scope == "system" else f"the user unit {unit}"


def foreign_owned(r: Role) -> bool:
    """Another system owns this machine's LM Studio: the shared role, or a view-only host
    whose [lmstudio] table names another owner (the hand-off window before the url switch).
    The lifecycle refusal and the strict `lms` gate both ask this. Pure."""
    return r.name == SHARED or (r.name == VIEW_ONLY and r.owner != OWNER_IGORLM)


def lifecycle_refusal(r: Role, action: str) -> str | None:
    """FR-K4: the refusal of a lifecycle `action` (start, quit, restart, update, signal) on
    this host, or None when IgorLM may take it (foreign_owned). Pure."""
    if foreign_owned(r):
        return (f"LM Studio here is owned by {owner_text(r.owner)}; IgorLM does not start or "
                f"stop it ({action} refused)")
    return None


def shared_lms_allowed(api_up: bool, wake: bool) -> bool:
    """FR-K6, the shared role's strict `lms` gate: only while LM Studio's API answers (a live
    pid alone is not enough: lms would start llmster in IgorLM's cgroup when it is in fact
    down), and never a deliberate wake. Pure."""
    return bool(api_up) and not wake


# ---- the owner-down texts and the one start IgorLM may run (FR-K5) ---------------------------
def owner_start_argv(owner: str) -> list[str] | None:
    """The only lifecycle command the shared role may run: `systemctl --user start <unit>`
    for a USER unit owner; None for every other owner (a system unit, external)."""
    ref = unit_ref(owner)
    if ref is None or ref[0] != "user":
        return None
    return ["systemctl", "--user", "start", ref[1]]


def owner_state_argv(owner: str) -> list[str] | None:
    """The read-only `systemctl [--user] show -p ActiveState --value <unit>` of a unit owner,
    or None (external: no unit to ask)."""
    ref = unit_ref(owner)
    if ref is None:
        return None
    scope, unit = ref
    return ["systemctl", *(["--user"] if scope == "user" else []), "show", "-p", "ActiveState",
            "--value", unit]


# ---- other keepers and external holds (FR-K12, FR-K19) -------------------------------------------
UNIT_ACTIVE_STATES = ("active", "activating", "reloading", "refreshing")


def unit_active_argv(ref: str) -> list[str] | None:
    """The read-only `systemctl [--user] is-active <unit>` of a "system:" / "user:" ref."""
    parsed = unit_ref(ref)
    if parsed is None:
        return None
    scope, unit = parsed
    return ["systemctl", *(["--user"] if scope == "user" else []), "is-active", unit]


UNIT_IDLE_STATES = ("inactive", "failed", "deactivating", "maintenance")
UNREADABLE = "its state could not be read (counted as active and not deferring)"


def unit_state(output: object) -> bool | None:
    """systemctl is-active's word read: True (it can act), False (it cannot), None when the
    answer is none of systemd's states (a failed or timed-out query). Pure."""
    word = output.strip() if isinstance(output, str) else ""
    if word in UNIT_ACTIVE_STATES:
        return True
    return False if word in UNIT_IDLE_STATES else None


def unit_active(output: str) -> bool:
    """True iff `systemctl is-active` printed a state in which the unit can act. Pure."""
    return (output or "").strip() in UNIT_ACTIVE_STATES


def active_units(refs: Iterable[str],
                 run: Callable[[list[str]], tuple[int, str]]) -> Iterator[str]:
    """The `refs` (conflicting_units) whose unit is active, in order, each unit asked only
    when the caller wants the next one. `run(argv)` -> (rc, output) runs the read-only
    is-active query; no answer is "not active" (the keeper and a bench session then act, as
    they would without the setting)."""
    for ref in refs:
        argv = unit_active_argv(ref)
        if argv is not None and unit_active(run(argv)[1]):
            yield ref


def first_active(refs: Iterable[str], run: Callable[[list[str]], tuple[int, str]]) -> str | None:
    """The first of `refs` whose unit is active, else None (active_units: the units after it
    are not asked). Without [lmstudio.lease] the one conflicting predicate is this."""
    return next(active_units(refs, run), None)


NOT_ACKNOWLEDGED = "has not acknowledged the keeper lease"   # FR-K26's first stand-down reason


def undeferred(active_refs: Iterable[str], cfg: Config, handshake: tuple[bool, str] | None,
               unreadable: Iterable[str] = ()) -> tuple[str, str] | None:
    """The one conflicting predicate behind the keeper, bench begin (FR-K19) and S18
    (FR-K26): (the first active conflicting unit that does not defer, why it does not), or
    None. `active_refs` are the active conflicting_units refs in order; `handshake` is
    (live, why not) of the keeper lease's handshake, None when it was not read.

    A non-partner is always conflicting ("" why: the text it had before the lease); a lease
    partner is not while the handshake is live, else it is, with the handshake's reason. A
    partner in `unreadable` (its is-active state could not be read) fails closed: active and
    not deferring, whatever the handshake says (UNREADABLE).
    Without [lmstudio.lease] the answer is the first active ref, as first_active gives it
    (NFR-K9). Pure."""
    for ref in active_refs:
        if cfg.lease is None or ref not in cfg.lease.partners:
            return ref, ""
        if ref in unreadable:
            return ref, UNREADABLE
        live, why = handshake if handshake is not None else (False, NOT_ACKNOWLEDGED)
        if not live:
            return ref, why
    return None


def external_hold(paths: Iterable[str],
                  exists: Callable[[str], bool] = os.path.exists) -> str | None:
    """The hold text of the first `external_hold_files` path that exists (another system's
    hold file, such as a watchdog's /run/lmstudio-hold, OD-K9), else None."""
    for path in paths:
        if exists(path):
            return f"{path} exists (an external hold)"
    return None


def _default_recovery(owner: str) -> str:
    ref = unit_ref(owner)
    if ref is None:
        return "start LM Studio the way its owner does"
    if ref[0] == "user":
        return (f"restart it with `systemctl --user restart {ref[1]}` yourself (IgorLM only "
                "starts it, and only once no LM Studio process is left)")
    return f"ask whoever runs {owner_text(owner)} to restart it (IgorLM never uses sudo)"


def owner_text_for(plan: str, owner: str, state: str | None, recovery: str = "") -> str:
    """What the healer and doctor say for an owner plan ("owner-down" / "owner-busy"). Pure."""
    who = owner_text(owner)
    if plan == "owner-busy":
        return (f"LM Studio's owner {who} is {state or 'busy'}; IgorLM runs no lms until it "
                f"settles (owner busy)")
    return (f"LM Studio is not answering and it is owned by {who}, which IgorLM does not start "
            f"or restart: {recovery or _default_recovery(owner)}")


# ---- the instances IgorLM owns (FR-K10) -------------------------------------------------------
def owned_identifiers(chat: str | None, vision_ids: Iterable[str],
                      session_x: str | None) -> frozenset[str]:
    """The instances IgorLM owns on this host: the autoload chat identifier, IgorLM's
    vision instances and the live bench session's X. Everything else is foreign. Pure."""
    return frozenset(i for i in (chat, *vision_ids, session_x) if isinstance(i, str) and i)


# ---- protected identifiers and the maintenance window (FR-K29) ---------------------------------
Window = tuple[float, float]            # (from, until) epoch seconds: lmstudio_jobs.window_span()


def protection_reason(identifier: str, r: Role, chat: str | None,
                      listed: Iterable[str] = ()) -> str | None:
    """Why `identifier` is protected here, or None when it is not. The one protected set:
    `[lmstudio] protected_identifiers` (LISTED), and the chat identifier wherever another
    system owns LM Studio (foreign_owned: other callers use that instance;
    bug_free_until_needed_unloads_shared_chat). Pure."""
    if identifier in tuple(listed):
        return LISTED
    if chat and identifier == chat and foreign_owned(r):
        owner = f"another system ({owner_text(r.owner)})" if unit_ref(r.owner) else "another system"
        return f"LM Studio here is owned by {owner}, and other callers use the chat model"
    return None


def protected_ids(listed: Iterable[str], r: Role, chat: str | None) -> frozenset[str]:
    """The protected set itself (protection_reason's two halves). Pure."""
    return frozenset((*listed, *((chat,) if chat and foreign_owned(r) else ())))


def is_protected(identifier: str, r: Role, chat: str | None, listed: Iterable[str] = ()) -> bool:
    """protection_reason() is not None: the keeper's protected-drift fact (FR-K30). Pure."""
    return protection_reason(identifier, r, chat, listed) is not None


def window_open(window: Window | None, now: float) -> bool:
    """A maintenance window is open at `now`: from <= now < until. Pure."""
    return window is not None and window[0] <= now < window[1]


def window_covers(window: Window | None, start: float, end: float) -> bool:
    """The window is open at `start` and lasts until `end` at least (a bench session's
    [now, ends_by], FR-K32). Pure."""
    return window_open(window, start) and end <= window[1]


def unload_refusal(identifier: str, r: Role, chat: str | None, now: float = 0.0,
                   listed: Iterable[str] = (), window: Window | None = None) -> str | None:
    """Why IgorLM may not unload `identifier` on this host now, or None when it may: a
    protected identifier (protection_reason) while no maintenance window is open at `now`.
    owned_identifiers() answers "whose is it"; this answers "may IgorLM unload it". Every
    unload runner asks it (T-K43). Without protected_identifiers the own role never refuses
    (NFR-K9). Pure."""
    reason = protection_reason(identifier, r, chat, listed)
    if reason is None or window_open(window, now):
        return None
    return f"kept {identifier} loaded: {reason}; {WINDOW_HINT}"


def kept_line(identifier: str, refusal: str) -> str:
    """The journal line of a refused unload (Task 6.3, A.11): "igorlm: kept <id> loaded
    (protected): <why>". It never starts with `lms unload` nor says "unload", so a check
    that greps the journal for unloads does not count it. Pure."""
    why = refusal.removeprefix(f"kept {identifier} loaded: ").removeprefix(f"{LISTED}; ")
    return f"igorlm: kept {identifier} loaded (protected): {why}"


# ---- doctor ------------------------------------------------------------------------------------
def role_line(r: Role) -> str:
    """The one `lm studio role` line (doctor and `igorlmctl lmstudio role`). A view-only
    host with no owner configured says so and how to name one, rather than "owner igorlm":
    IgorLM does not manage an LM Studio it only calls."""
    if r.name == VIEW_ONLY and r.owner == OWNER_IGORLM:
        head = "lm studio role: view-only (no owner configured"
        tail = (f"{r.why}, so IgorLM only calls it; if another system runs this machine's LM "
                f"Studio, name it with [lmstudio] {owner_hint()} in backends.toml")
    else:
        head, tail = f"lm studio role: {r.name} (owner {r.owner}", r.why
    head += f"; detected {r.detected})" if r.detected else ")"
    return f"{head} — {tail}"


def owner_hint() -> str:
    """How to write another program's ownership on this system: a unit ref where the system
    has units (unit_host()), else "external", the one foreign owner it has."""
    if unit_host():
        return 'owner = "system:<unit>" (or "user:<unit>")'
    return f'owner = "{OWNER_EXTERNAL}"'


def doctor_lines(r: Role, cfg: Config) -> list[str]:
    """doctor's `lm studio role` line, only when there is something to say: the shared role,
    a configured table, or a problem with it (an own host with no table prints nothing, as
    before)."""
    if r.name == OWN and not cfg.present:
        return []
    lines = [role_line(r)]
    if r.detected and cfg.owner == OWNER_IGORLM and not cfg.problems:
        lines.append(f'  WARN: configure [lmstudio] owner = "{r.detected}" in backends.toml')
    return lines
