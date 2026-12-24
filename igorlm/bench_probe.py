"""The facts an IgorLM bench run records, and its 1 Hz sampler (feature_igorlm_bench Task 2.3,
FR-8, FR-9).

WHY THIS EXISTS. A score means nothing without the configuration it was measured on, so every
run records the hardware, the LM Studio runtime, the model file (name, size, sha256, catalog
entry), the profile and the IgorLM commit. Facts gathering lives here, out of the runner.

  * snapshot_from(Facts) is pure: fixed nvidia-smi, /proc/meminfo, /etc/os-release and cpuinfo
    texts plus LM Studio facts give the FR-8 hardware fields. read_facts() takes the three
    texts from the host layer (hostos.procs.meminfo, hostos.machine.os_release and cpuinfo),
    which gives them in that form on Linux and on Windows. The accelerator is parsed by
    lmstudio_locate.parse_nvidia_smi (H5, the card with the most memory, EC-9), from the same
    query extended by one field (the driver). The GPU class is model_profiles.gpu_class(),
    never re-spelled here (null when the accelerator is unknown, EC-8). The LM Studio block
    is the installed version, the install kind and the selected runtime; read_facts() adds the
    version from the LM Studio tab's own reader (lmstudio_manage.kind_facts, through
    _app_version(); bug_bench_lmstudio_version_null).
  * model_identity() maps the loaded instance's file to its catalog entry by the entry's own
    pinned path (catalog.pinned_path) and takes the sha256 from the catalog's hash cache when
    the cache row still describes the file (catalog.cache_row_trusted), else hashes it with
    catalog_jobs.sha256_file. An unknown file is entry_id null (EC-3: an unofficial run).
  * The loaded instance's file comes from `lms ps --json` (bug_bench_profile_probe_identity:
    LM Studio's /api/v1/models carries no path), the source the daemon and the catalog read.
    read_ps() runs it only when the LM Studio API answers (FR-A3: `lms` starts LM Studio when
    it is down); instance_path() and probe_model() pick THIS machine's row (catalog.local_row,
    never an LM Link peer's) by the identifier the run measures. probe_model()'s model block
    has three outcomes: a file, absent (not loaded here) and unknown (UNKNOWN_MODEL with a
    reason: rows not read, no path, or no identifier and two local LLMs). Unknown is never
    reported as "nothing loaded" (FR-8).
  * Sampler: GPU memory used (lmstudio_power's read-only query and parser), system RAM used
    (/proc/meminfo) and the live balancer's in-flight count, at 1 Hz on a daemon thread, with
    the baseline taken before start() returns and the peak kept. A reader that cannot read
    gives null, never 0 (EC-8). contended() says whether another client's call overlapped a
    window (EC-5).
  * The chat model's GPU footprint (feature_vram_tiers FR-1): FootprintReader is a Sampler
    reader over nvidia-smi's compute-apps query that returns the model engine's own memory
    (llama-server; spike S1 found per-process memory reported on Linux). LM Studio's other GPU
    processes (its node utility) and foreign CUDA processes are recorded apart, never added;
    the engine's llama.cpp runtime is read from its path. footprint_block() composes the run's
    record: absolute footprint peak, device used peak, graphics baseline (device used - compute
    sum at the first sample) and every process seen. Unreadable is null, never 0 (EC-1, EC-2).
  * Host memory (bug_bench_host_ram_and_dead_session Phase 2): HostReader is the CLI's
    `ram_mib` reader. Each tick it also reads /proc/pressure/memory and the RSS of the engine
    pids and of the stage's own CPU vision engine, keeps FR-9's `sampler.host` block (the
    Sampler's summary carries it) and feeds the memory guard (FR-7), which the runner asks
    through Sampler.memory_pressure(). engine_processes() lists the llama-servers in /proc
    with their --model path and RSS (begin's freed memory, FR-8). Every path is a parameter.
  * Where the host's facts come from. Each reader's source defaults to HOST: this machine,
    read through igorlm.hostos.procs (which processes run, a process's command line and its
    memory as a /proc/<pid>/status text, the host's memory as a /proc/meminfo text, its
    memory pressure), so a run samples the same facts on Linux and on Windows. A test gives
    a /proc-shaped tree or a file of its own instead. Two facts have no Windows source and
    read "not known" there, as on a Linux kernel without them: memory pressure (PSI:
    hostos.procs.memory_pressure is None, so `psi_full_avg10_max` is null and the guard's
    pressure rule never fires; its MemAvailable and swap rules work), and the split of a
    process's memory into anonymous and file pages (hostos.procs.status has VmRSS and VmHWM
    only, so an engine's freeable memory is its whole working set).
  * profile_snapshot(): the profile id, status, effective settings and their sha256 from
    model_profiles.resolve() over the REAL state's overrides (FR-8, EC-10).
  * git_state(): the commit and whether the tree is dirty (EC-4).
  * tool_versions(): the clew-trace and doxygen versions (bug_bench_unverified_citations D2):
    the clew tasks' answers depend on them, so `bench compare` caveats a pair that differs.
    An absent tool is null, never an error; clew stays optional.
  * collect() composes the above for the CLI, reading the REAL state dir and LM Studio before
    the run is staged.

Stdlib only (NFR-5).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple

from igorlm import bench_host
from igorlm import catalog
from igorlm import clew_state
from igorlm import lmstudio
from igorlm import lmstudio_locate
from igorlm import lmstudio_manage
from igorlm import lmstudio_power
from igorlm import model_profiles
from igorlm import model_select
from igorlm import version
from igorlm.hostos import devices as hostdevices
from igorlm.hostos import machine as hostmachine
from igorlm.hostos import procs as hostprocs

GPU_QUERY = ("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits")
SAMPLE_INTERVAL_S = 1.0
GIT_TIMEOUT_S = 10
API_TIMEOUT_S = 5
KIB_PER_MIB = bench_host.KIB_PER_MIB
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_OS_NAMES = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}
# lmstudio_app's OS names (its _OS_ROWS keys, as catalog_panel._OS_NAMES maps them): Darwin is
# "darwin" there, never the run record's "macos".
_APP_OS_NAMES = {**_OS_NAMES, "Darwin": "darwin"}
_NO_MODEL = {"entry_id": None, "file": None, "size": None, "sha256": None}
PS_TIMEOUT_S = 15                        # one bounded `lms ps --json` read
UNKNOWN = object()                       # instance_path(): the rows cannot say
PS_UNREAD = "`lms ps` did not answer"
TWO_LOCAL_LLMS = "two or more models are loaded on this machine and the run names none"

Reader = Callable[[], "float | int | None"]
# A reader's source "this machine" (the default): read through igorlm.hostos. Anything else
# is a path: a /proc-shaped tree, or a file in /proc's format (what the tests write).
HOST = None


class Facts(NamedTuple):
    """The raw inputs of a snapshot; None where a source could not be read."""
    system: str
    kernel: str | None
    nvidia: str | None            # GPU_QUERY's output
    meminfo: str | None
    os_release: str | None
    cpuinfo: str | None
    lmstudio: Mapping[str, Any]   # catalog.lmstudio_facts()


# ---- pure parsers ---------------------------------------------------------------------------
def ram_total_mib(text: str | None) -> int | None:
    return bench_host.meminfo_mib(text, "MemTotal")


def ram_used_mib(text: str | None) -> int | None:
    """MemTotal − MemAvailable in MiB, or None when either is missing."""
    return bench_host.used_mib(text)


def _os_version(text: str | None) -> str | None:
    fields = dict(re.findall(r'^(\w+)="?([^"\n]*)"?$', text or "", re.M))
    return fields.get("PRETTY_NAME") or fields.get("VERSION_ID") or None


def _cpu(text: str | None) -> str | None:
    m = re.search(r"^model name\s*:\s*(.+)$", text or "", re.M)
    return m.group(1).strip() if m else None


def _gpus(text: str | None) -> tuple[list[dict], str | None, dict | None]:
    """(gpus, driver, accelerator) from GPU_QUERY's output. Each line's last field is the
    driver; the rest is the H5 line parse_nvidia_smi reads."""
    gpus, driver, h5_lines = [], None, []
    for line in (text or "").splitlines():
        head, sep, drv = line.rpartition(",")
        name, sep2, mem = head.rpartition(",")
        if not (sep and sep2 and mem.strip().isdigit() and name.strip()):
            continue
        gpus.append({"name": name.strip(), "vram_mib": int(mem.strip())})
        driver = driver or drv.strip() or None
        h5_lines.append(head)
    return gpus, driver, lmstudio_locate.parse_nvidia_smi("\n".join(h5_lines))


def accelerator_from(facts: Facts) -> dict:
    """The H5 accelerator dict of `facts` (the largest card), "unknown" without one."""
    return _gpus(facts.nvidia)[2] or dict(lmstudio_locate.UNKNOWN_ACCELERATOR)


def snapshot_from(facts: Facts) -> dict:
    """{"hardware", "lmstudio"}: every FR-8 hardware and runtime field from `facts`. The
    lmstudio block is the installed version (read_facts() adds it), the install kind
    ("desktop-app" / "llmster") and the selected runtime; no path (an install lies in the
    user's home). Pure."""
    gpus, driver, _ = _gpus(facts.nvidia)
    acc = accelerator_from(facts)
    lm = facts.lmstudio if facts.lmstudio.get("supported") else {}
    hardware = {"os": _OS_NAMES.get(facts.system, facts.system.lower()),
                "os_version": _os_version(facts.os_release), "kernel": facts.kernel,
                "cpu": _cpu(facts.cpuinfo), "ram_mib": ram_total_mib(facts.meminfo),
                "gpus": gpus, "gpu_count": len(gpus), "driver": driver,
                "accelerator": acc["kind"], "gpu_class": model_profiles.gpu_class(acc)}
    return {"hardware": hardware,
            "lmstudio": {"version": lm.get("version"), "kind": lm.get("kind"),
                         "runtime": lm.get("runtime")}}


# ---- the model under test -------------------------------------------------------------------
def _single_local_llm(rows: list[Mapping]) -> Mapping | None | object:
    """With no identifier: this machine's one LLM row, None without one, UNKNOWN for two or
    more (the chat and the vision model both loaded: EC-5)."""
    llms = [r for r in rows if r.get("type") == "llm" and not r.get("deviceIdentifier")]
    if len(llms) > 1:
        return UNKNOWN
    return llms[0] if llms else None


def _measured_row(ps_rows: Iterable | None, identifier: str | None) -> Mapping | None | object:
    """The `lms ps` row of the instance the run measures: catalog.local_row() for
    `identifier` (never a peer's row), or the single local LLM row without one; None when
    absent, UNKNOWN when the rows were not read or cannot decide."""
    if ps_rows is None:
        return UNKNOWN
    rows = [r for r in ps_rows if isinstance(r, Mapping)]
    if identifier is None:
        return _single_local_llm(rows)
    return catalog.local_row(rows, identifier)


def _row_path(row: Mapping) -> str | None:
    path = row.get("path")
    return path if isinstance(path, str) and path else None


def instance_path(ps_rows: Iterable | None, identifier: str | None) -> str | None | object:
    """The file path of this machine's instance `identifier` in RAW `lms ps --json` rows:
    None when it is not loaded here, UNKNOWN when the rows were not read (None), when its row
    carries no path (EC-4), or when no identifier is given and this machine has two or more
    LLM rows (EC-5). Without an identifier the single local LLM row is the instance."""
    row = _measured_row(ps_rows, identifier)
    if row is None or row is UNKNOWN:
        return row
    return _row_path(row) or UNKNOWN


def _entry_for(path: str, models_dir: str, entries: Iterable[Mapping],
               prefer: str | None = None) -> str | None:
    """The catalog entry whose pinned file is `path`. Two entries may pin one file (the same
    model at another context, OD-C4 (a)); `prefer` (a bench session's entry) wins then, else
    the approved entry (the one the healer loads for the shared identifier), in any order."""
    entries = list(entries)
    entries.sort(key=lambda e: (e["id"] != prefer, e.get("status") != "approved"))  # stable
    for e in entries:
        for pin in e.get("files") or ():
            if catalog.pinned_path(models_dir, pin) == path:
                return e["id"]
    return None


def _sha256(path: str, st: os.stat_result, cache: Mapping[str, Mapping],
            hash_missing: bool) -> str | None:
    row = cache.get(path) or {}
    if catalog.cache_row_trusted(row, st):
        return row["sha256"]
    if not hash_missing:
        return None
    from igorlm import catalog_jobs            # lazy: it brings the install job's imports
    return catalog_jobs.sha256_file(path)


def model_identity(instance_path: str | None, models_dir: str, entries: Iterable[Mapping],
                   hash_cache: Mapping[str, Mapping], hash_missing: bool = True,
                   prefer: str | None = None) -> dict:
    """{"entry_id", "file", "size", "sha256"} of the loaded model file. `instance_path` is
    absolute or relative to `models_dir`; the cache is keyed by catalog.pinned_path's spelling.
    `hash_missing=False` never reads the file (sha256 null without a trusted cache row).
    `prefer` names the entry a file pinned by two entries belongs to (_entry_for)."""
    if not instance_path:
        return dict(_NO_MODEL)
    path = (instance_path if os.path.isabs(instance_path)
            else os.path.join(models_dir, *instance_path.split("/")))
    out = {"entry_id": _entry_for(path, models_dir, entries, prefer),
           "file": os.path.basename(path),
           "size": None, "sha256": None}
    try:
        st = os.stat(path)
    except OSError:
        return out
    out.update(size=st.st_size, sha256=_sha256(path, st, hash_cache, hash_missing))
    return out


def unknown_model(why: str, identifier: str | None = None) -> dict:
    """The model block of a probe that could not tell what is loaded: every fact null and
    `unknown` saying why. Never "nothing is loaded" (FR-8: None means UNKNOWN)."""
    return {**_NO_MODEL, "identifier": identifier, "unknown": why}


UNKNOWN_MODEL = unknown_model(PS_UNREAD)


def probe_model(ps_rows: Iterable | None, identifier: str | None, models_dir: str,
                entries: Iterable[Mapping], hash_cache: Mapping[str, Mapping],
                hash_missing: bool = True, prefer: str | None = None) -> dict:
    """The run's model block from RAW `lms ps --json` rows (None: not read): model_identity()
    of the measured instance's file plus its `identifier`. Three outcomes: a file (named or
    not by the catalog); absent (file null, no `unknown`: `identifier` is not loaded on this
    machine); unknown (`unknown` says why: rows not read, a row with no path, or no
    identifier and two local LLMs)."""
    row = _measured_row(ps_rows, identifier)
    if row is UNKNOWN:
        return unknown_model(PS_UNREAD if ps_rows is None else TWO_LOCAL_LLMS, identifier)
    if row is None:
        return {**_NO_MODEL, "identifier": identifier}
    ident = row.get("identifier")
    path = _row_path(row)
    if path is None:
        return unknown_model(f"`lms ps` gives no path for {ident}", ident)
    return {**model_identity(path, models_dir, entries, hash_cache, hash_missing, prefer),
            "identifier": ident}


NO_PROFILE = "no approved profile"       # FR-8's word for model_profiles.NONE


def profile_snapshot(entry: Mapping | None, accelerator: Mapping, state: str,
                     pins_only: bool = False) -> dict:
    """{"id", "status", "settings", "settings_sha256"} of the loaded model's catalog `entry`
    on this machine, by model_profiles.resolve() over the overrides in the REAL `state` dir:
    status "approved", "custom" (EC-10) or "no approved profile" (also for a model outside
    the catalog, EC-3). The sha256 is over the effective settings, sorted. `pins_only`: the
    entry as a bench session loads it, at its catalog pins with no user override and no
    IGORLM_CHAT_* knob (FR-C9)."""
    if entry is None:
        return {"id": None, "status": NO_PROFILE, "settings": None, "settings_sha256": None}
    res = (model_profiles.resolve(entry, accelerator, state=state, env={}, overrides=({}, []))
           if pins_only else model_profiles.resolve(entry, accelerator, state=state))
    settings = {k: v.get("value") for k, v in sorted(res["settings"].items())}
    blob = json.dumps(settings, sort_keys=True, default=str).encode()
    status = NO_PROFILE if res["status"] == model_profiles.NONE else res["status"]
    return {"id": res["profile_id"], "status": status, "settings": settings,
            "settings_sha256": hashlib.sha256(blob).hexdigest()}


# ---- git ------------------------------------------------------------------------------------
def git_state(repo: str) -> dict:
    """{"commit", "dirty"} of the checkout at `repo`; a release tree's commit from its
    RELEASE.json (never dirty: version.py, FR-1); nulls when neither can say."""
    rel = version.release_facts(repo)
    if rel is not None:
        return {"commit": rel.commit, "dirty": False if rel.commit else None}
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True,
                              timeout=GIT_TIMEOUT_S)
    try:
        head = git("rev-parse", "HEAD")
        status = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.TimeoutExpired):
        return {"commit": None, "dirty": None}
    if head.returncode != 0 or status.returncode != 0:
        return {"commit": None, "dirty": None}
    return {"commit": head.stdout.strip(), "dirty": bool(status.stdout.strip())}


# ---- the sampler ----------------------------------------------------------------------------
class Sampler:
    """Named readers sampled at `interval` s on a daemon thread; baseline = the first sample,
    peak = the largest reading per name, None-safe. `inflight` samples are kept with their
    time so contended() can answer for a window."""

    def __init__(self, readers: Mapping[str, Reader], interval: float = SAMPLE_INTERVAL_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._readers, self._interval, self._clock = dict(readers), interval, clock
        self._lock = threading.Lock()
        self._baseline: dict[str, Any] = {}
        self._peak: dict[str, Any] = {name: None for name in readers}
        self._busy: list[tuple[float, int]] = []
        self._n = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample_once(self) -> None:
        """Read every reader once; a reader that raises OSError or ValueError reads None."""
        now = self._clock()
        values = {}
        for name, read in self._readers.items():
            try:
                values[name] = read()
            except (OSError, ValueError):
                values[name] = None
        with self._lock:
            if not self._n:
                self._baseline = dict(values)
            for name, v in values.items():
                if v is not None and (self._peak[name] is None or v > self._peak[name]):
                    self._peak[name] = v
            if values.get("inflight") is not None:
                self._busy.append((now, int(values["inflight"])))
            self._n += 1

    def start(self) -> None:
        """Take the baseline now, then sample on a daemon thread until stop()."""
        self.sample_once()
        self._thread = threading.Thread(target=self._loop, name="bench-sampler", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            self.sample_once()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval + 5)

    def summary(self) -> dict:
        """{"baseline", "peak", "samples_n"}, with a null for every unread value, and "host"
        (HostReader.details(), FR-9) when a host reader is sampled."""
        with self._lock:
            names = list(self._readers)
            out = {"baseline": {k: self._baseline.get(k) for k in names if k != "inflight"},
                   "peak": {k: self._peak[k] for k in names if k != "inflight"},
                   "samples_n": self._n}
        if self.host is not None:
            out["host"] = self.host.details()
        return out

    @property
    def host(self) -> HostReader | None:
        """The host-memory reader among the readers (bug_bench_host_ram_and_dead_session Phase
        2), or None."""
        return next((r for r in self._readers.values() if isinstance(r, HostReader)), None)

    def memory_pressure(self) -> str:
        """The memory guard's trip reason (FR-7), "" while it has not tripped or without a
        host reader."""
        return self.host.pressure() if self.host is not None else ""

    def memory_warning(self) -> str:
        """The memory guard's stall-without-shortage warning, "" while there is none or
        without a host reader (FR-4 and FR-7 of bug_bench_guard_stall_without_shortage)."""
        return self.host.warning() if self.host is not None else ""

    @property
    def sampled_inflight(self) -> bool:
        return "inflight" in self._readers

    def engine_gone(self) -> bool:
        """True when a reader that watches the chat engine (FootprintReader.engine_gone) saw
        it exit (bug_bench_host_ram_and_dead_session Task 1.2); False without such a reader."""
        return any(callable(getattr(r, "engine_gone", None)) and r.engine_gone()
                   for r in self._readers.values())

    def samples_since(self, t: float) -> list[tuple[float, int]]:
        """The (time, in-flight) samples taken at or after `t`."""
        with self._lock:
            return [(ts, n) for ts, n in self._busy if ts >= t]

    def contended(self, start: float, end: float, own: int) -> bool:
        """True when a sample in [start, end] saw more calls in flight than `own` (ours)."""
        with self._lock:
            return any(start <= t <= end and n > own for t, n in self._busy)


def vram_used_reader(env: Mapping[str, str]) -> Reader:
    """GPU memory in use (MiB, summed over GPUs) by lmstudio_power's read-only query, or a
    reader that always gives None when there is no nvidia-smi (EC-8)."""
    smi = lmstudio_locate._find_nvidia_smi(env)          # H5's lookup, not a copy of it
    if smi is None:
        return lambda: None

    def read() -> int | None:
        rc, out = lmstudio.run_cmd([smi, *lmstudio_power.VRAM_QUERY],
                                   lmstudio_power.VRAM_TIMEOUT_S)
        return lmstudio_power.parse_vram_used(out) if rc == 0 else None
    return read


# ---- the chat model's GPU footprint (feature_vram_tiers Task 1.1, FR-1) ----------------------
COMPUTE_APPS_QUERY = ("--query-compute-apps=pid,process_name,used_memory",
                      "--format=csv,noheader,nounits")
ENGINE_NAMES = ("llama-server",)         # the model engine's process (spike S1, both hosts)
ENGINE, LMSTUDIO, OTHER = "engine", "lmstudio", "other"
ENGINE_SCOPE_MODEL, ENGINE_SCOPE_ALL = "model", "all"   # which engines a run's engine pids are (M5)
_RUNTIME_PREFIX = "llama.cpp-"           # LM Studio's backends/<runtime>/llama-server
_NOT_AVAILABLE = ("[N/A]", "N/A")


class GpuProcess(NamedTuple):
    """One compute-apps row: its pid, process name (a path on Linux) and MiB (None: [N/A])."""
    pid: int
    name: str
    mib: int | None


class ComputeApps(NamedTuple):
    """parse_compute_apps()'s result: the rows that parsed, and how many lines did not."""
    processes: tuple[GpuProcess, ...]
    malformed: int


def _compute_row(line: str) -> GpuProcess | None:
    """A row "pid, name, MiB" (the name may hold commas; "MiB" may follow), or None."""
    pid, sep, rest = line.partition(",")
    name, sep2, mem = rest.rpartition(",")
    mem = mem.strip().removesuffix("MiB").strip()
    if not (sep and sep2 and pid.strip().isdigit() and name.strip()):
        return None
    if mem in _NOT_AVAILABLE:
        return GpuProcess(int(pid), name.strip(), None)
    return GpuProcess(int(pid), name.strip(), int(mem)) if mem.isdigit() else None


def parse_compute_apps(text: str | None) -> ComputeApps:
    """COMPUTE_APPS_QUERY's output as rows; a blank line is skipped, a line that does not parse
    is skipped and counted. Pure."""
    rows, malformed = [], 0
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        row = _compute_row(line)
        if row is None:
            malformed += 1
        else:
            rows.append(row)
    return ComputeApps(tuple(rows), malformed)


def _base(name: str) -> str:
    return re.split(r"[\\/]", name)[-1].lower().removesuffix(".exe")


def process_role(name: str) -> str:
    """ENGINE for the model engine (llama-server), LMSTUDIO for LM Studio's other processes
    (its node utility), OTHER for anything else on the GPU (a foreign CUDA process, EC-3)."""
    if _base(name) in ENGINE_NAMES:
        return ENGINE
    low = name.lower()
    return LMSTUDIO if (".lmstudio" in low or "lm studio" in low or "lm-studio" in low) else OTHER


def engine_runtime(name: str) -> str | None:
    """The llama.cpp runtime an engine process runs, from its path (LM Studio keeps each runtime
    in backends/<runtime>/), e.g. "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.31.2"; None when
    the path does not say."""
    parts = re.split(r"[\\/]", name)
    if len(parts) < 2 or process_role(name) != ENGINE:
        return None
    return parts[-2] if parts[-2].startswith(_RUNTIME_PREFIX) else None


def _sum(rows: Iterable[GpuProcess]) -> int | None:
    """The rows' MiB summed; None for no row or any [N/A]."""
    mibs = [r.mib for r in rows]
    return None if not mibs or None in mibs else sum(mibs)


def engine_mib(apps: ComputeApps) -> int | None:
    """The chat model's footprint: the summed MiB of the engine processes (None when no engine
    is on the GPU or its memory is [N/A], EC-2). LM Studio's other processes are not added."""
    return _sum(p for p in apps.processes if process_role(p.name) == ENGINE)


def compute_mib(apps: ComputeApps) -> int | None:
    """Every compute process's MiB summed (the graphics baseline's subtrahend)."""
    return _sum(apps.processes)


class FootprintReader:
    """A Sampler reader (`footprint_mib`): each call runs COMPUTE_APPS_QUERY once (NFR-3,
    bounded by lmstudio_power.VRAM_TIMEOUT_S) and returns engine_mib(), None when nvidia-smi is
    absent, fails or times out (EC-1). Every llama-server on the GPU is summed: another model
    LM Studio keeps resident can only over-state the footprint, never fake a fit, and
    details() counts the engines so a reviewer sees it (engine_processes > 1). It also keeps
    what a reviewer needs (details()): every process seen with its role and peak, the LM
    Studio and foreign peaks apart, the compute sum at the first read and the engine's
    runtime. `run(argv, timeout) -> (rc, output)` defaults to lmstudio.run_cmd (bounded,
    never raises).

    A row whose memory nvidia-smi answers [N/A] (the Windows driver model gives none per
    process) takes its MiB from `host_mib() -> {pid: MiB}` (default hostdevices.gpu_process_mib,
    the system's own counter) when that has the pid; the call is made once per sample and only
    when a row is [N/A]. details() "memory_source" says where the numbers came from:
    "system counter" when any row was filled that way, "nvidia-smi" when rows were read and none
    was, None when nothing was read.

    engine_gone() (bug_bench_host_ram_and_dead_session Task 1.2) says the chat engine exited:
    every engine pid the reader saw, and saw alive under `proc_root` (HOST: this machine's
    processes), is gone. A pid the source never showed (another pid namespace) never counts,
    so the signal can only stop a run whose engine really exited.

    `model_path` (bug_cli_help_keeper_tick_lows M5): the session's model file, absolute or
    relative to the models folder (a catalog pin). Given, only engines whose --model is that
    file are the run's engine pids (engine_pids(), engine_gone(), the host reader's engine
    RSS), and `scope` is ENGINE_SCOPE_MODEL; None keeps every engine (ENGINE_SCOPE_ALL). The
    footprint (VRAM) sums every engine either way, by the rule above."""

    def __init__(self, smi: str | None,
                 run: Callable[[list[str], float], tuple[int, str]] | None = None,
                 proc_root: str | None = HOST, model_path: str | None = None,
                 host_mib: Callable[[], Mapping[int, int]] | None = None) -> None:
        self._smi, self._run, self._proc = smi, run or lmstudio.run_cmd, proc_root
        self._host_mib = host_mib or hostdevices.gpu_process_mib
        self._from_host = self._from_smi = False
        self._model_path = model_path
        self.scope = ENGINE_SCOPE_MODEL if model_path else ENGINE_SCOPE_ALL
        self._lock = threading.Lock()
        self._reads = self._failed = self._malformed = 0
        self._first_compute: int | None = None
        self._seen: dict[tuple[int, str], int | None] = {}
        self._role_peak: dict[str, int | None] = {LMSTUDIO: None, OTHER: None}
        self._engine_pids: set[int] = set()       # engine pids seen alive under proc_root
        self._other_model: set[int] = set()       # engine pids running another model file

    def __call__(self) -> int | None:
        if self._smi is None:
            return None
        rc, out = self._run([self._smi, *COMPUTE_APPS_QUERY], lmstudio_power.VRAM_TIMEOUT_S)
        return self.observe(self._filled(parse_compute_apps(out)) if rc == 0 else None)

    def _filled(self, apps: ComputeApps) -> ComputeApps:
        """`apps` with each [N/A] row's MiB from the host's reading where it has the pid."""
        if any(p.mib is not None for p in apps.processes):
            self._from_smi = True
        if all(p.mib is not None for p in apps.processes):
            return apps
        try:
            known = self._host_mib()
        except Exception:                      # a host reading never fails a sample
            known = {}
        rows = tuple(p if p.mib is not None or p.pid not in known
                     else p._replace(mib=known[p.pid]) for p in apps.processes)
        if rows != apps.processes:
            self._from_host = True
        return apps._replace(processes=rows)

    def observe(self, apps: ComputeApps | None) -> int | None:
        """Keep one reading (None: the query failed) and return its engine footprint."""
        with self._lock:
            self._record(apps)
        return None if apps is None else engine_mib(apps)

    def _alive(self, pid: int) -> bool:
        return _alive(self._proc, pid)

    def engine_gone(self) -> bool:
        """True when every engine pid seen alive is gone from proc_root (class docstring)."""
        with self._lock:
            pids = set(self._engine_pids)
        return bool(pids) and not any(self._alive(pid) for pid in pids)

    def engine_pids(self) -> list[int]:
        """The engine pids seen alive that are still alive, sorted (the host reader's engine
        RSS, FR-9)."""
        with self._lock:
            pids = sorted(self._engine_pids)
        return [pid for pid in pids if self._alive(pid)]

    def _record(self, apps: ComputeApps | None) -> None:
        first, self._reads = self._reads == 0, self._reads + 1
        if apps is None:
            self._failed += 1
            return
        if first:
            self._first_compute = compute_mib(apps)
        self._malformed += apps.malformed
        for p in apps.processes:
            self._seen[(p.pid, p.name)] = _max(self._seen.get((p.pid, p.name)), p.mib)
            if process_role(p.name) == ENGINE and self._alive(p.pid) and self._ours(p.pid):
                self._engine_pids.add(p.pid)
        for role in (LMSTUDIO, OTHER):
            rows = [p for p in apps.processes if process_role(p.name) == role]
            if rows:
                self._role_peak[role] = _max(self._role_peak[role], _sum(rows))

    def _ours(self, pid: int) -> bool:
        """The engine `pid` runs the session's model file (always, without `model_path`). A
        pid whose cmdline names another file is remembered as such; one whose cmdline could
        not be read yet is read again on the next sample."""
        if self._model_path is None or pid in self._engine_pids:
            return True
        if pid in self._other_model:
            return False
        model = _engine_model(self._proc, pid)
        if model is not None and same_file(model, self._model_path):
            return True
        if model is not None:
            self._other_model.add(pid)
        return False

    def details(self) -> dict:
        """What the reader saw (footprint_block's reader half)."""
        with self._lock:
            procs = [{"pid": pid, "name": name, "role": process_role(name), "peak_mib": mib}
                     for (pid, name), mib in sorted(self._seen.items())]
            engines = [p for p in procs if p["role"] == ENGINE]
            # the largest engine is the likeliest chat model when several are summed (EC-3)
            largest = max(engines, key=lambda p: p["peak_mib"] or 0, default=None)
            return {"engine_runtime": largest and engine_runtime(largest["name"]),
                    "engine_processes": len(engines), "engine_scope": self.scope,
                    # the run's engines (scope "model" with none: the known file matched no
                    # engine, so engine RSS and engine_gone() saw nothing)
                    "engine_pids": sorted(self._engine_pids),
                    "processes": procs, "first_compute_mib": self._first_compute,
                    "lmstudio_other_peak_mib": self._role_peak[LMSTUDIO],
                    "foreign_peak_mib": self._role_peak[OTHER],
                    "malformed_lines": self._malformed, "reads_failed": self._failed,
                    "memory_source": ("system counter" if self._from_host else
                                      "nvidia-smi" if self._from_smi else None)}


def _max(a: int | None, b: int | None) -> int | None:
    return b if a is None else a if b is None else max(a, b)


def footprint_reader(env: Mapping[str, str], model_path: str | None = None) -> FootprintReader:
    """The footprint reader over the nvidia-smi H5 finds in `env` (none: it reads None), its
    engine pids narrowed to `model_path` when the session's model file is known (M5)."""
    return FootprintReader(lmstudio_locate._find_nvidia_smi(env), model_path=model_path)


def footprint_block(summary: Mapping, reader: FootprintReader) -> dict:
    """The run's footprint record (FR-1) from a Sampler summary whose readers were `vram_mib`
    (device-wide used) and `footprint_mib` (`reader`): the footprint peak (absolute), the device
    used peak, the graphics baseline (device used - compute sum, both at the first sample) and
    the reader's details. Every value is None when it was not read, never 0."""
    baseline, peak = summary.get("baseline") or {}, summary.get("peak") or {}
    details = reader.details()
    device0, compute0 = baseline.get("vram_mib"), details["first_compute_mib"]
    graphics = None if device0 is None or compute0 is None else device0 - compute0
    return {"footprint_peak_mib": peak.get("footprint_mib"),
            "device_used_peak_mib": peak.get("vram_mib"), "graphics_baseline_mib": graphics,
            **details}


def ram_used_reader(path: str | None = HOST) -> Reader:
    """A reader of the RAM in use (MiB) from this machine's memory, or from the
    /proc/meminfo-format file `path`; it raises OSError when that cannot be read (the
    Sampler records a reader that raises as null)."""
    def read() -> int | None:
        text = _meminfo(path)
        if text is None:
            raise OSError(f"the host's memory could not be read ({path or 'this machine'})")
        return ram_used_mib(text)
    return read


def model_arg(argv: Iterable[str]) -> str | None:
    """The model file an engine was started with (llama-server's `--model PATH`, `-m PATH` or
    `--model=PATH`), or None. Pure."""
    args = list(argv)
    for i, arg in enumerate(args):
        if arg.startswith("--model="):
            return arg.split("=", 1)[1] or None
        if arg in ("--model", "-m") and i + 1 < len(args):
            return args[i + 1]
    return None


def same_file(engine_path: str, row_path: str | None) -> bool:
    """An engine's absolute --model path names `row_path`: the same absolute path, or a path
    relative to the models folder (an `lms ps` row's or a catalog pin's). Pure."""
    if not row_path:
        return False
    a, b = engine_path.replace("\\", "/"), row_path.replace("\\", "/").lstrip("/")
    return a == b or a.endswith("/" + b)


# ---- the process source: HOST (igorlm.hostos.procs), or a /proc-shaped tree ---------------------
def _pids(proc_root: str | None) -> list[int]:
    """Every pid in the source ([] when it cannot be listed)."""
    if proc_root is HOST:
        return hostprocs.pids()
    try:
        return [int(name) for name in os.listdir(proc_root) if name.isdigit()]
    except OSError:
        return []


def _alive(proc_root: str | None, pid: int) -> bool:
    if proc_root is HOST:
        return hostprocs.alive(pid)
    return os.path.isdir(os.path.join(proc_root, str(pid)))


def _argv(proc_root: str | None, pid: int | str) -> list[str]:
    """The command line of `pid` as an argv ([""] when it is gone or unreadable)."""
    if proc_root is HOST:
        return hostprocs.cmdline(int(pid)) or [""]
    return (_read(os.path.join(proc_root, str(pid), "cmdline")) or "").split("\0")


def _engine_model(proc_root: str | None, pid: int) -> str | None:
    """The --model path of process `pid` in the source, or None."""
    return model_arg(_argv(proc_root, pid))


def _status(proc_root: str | None, pid: int) -> str | None:
    """The /proc/<pid>/status text of `pid` (hostprocs.status: VmRSS and VmHWM on every
    system, RssAnon and RssShmem where the kernel splits them), or None."""
    if proc_root is HOST:
        return hostprocs.status(pid)
    return _read(os.path.join(proc_root, str(pid), "status"))


def _meminfo(path: str | None) -> str | None:
    """The host's memory as a /proc/meminfo text, or None."""
    return hostprocs.meminfo() if path is HOST else _read(path)


def _pressure(path: str | None) -> str | None:
    """The host's memory pressure as a /proc/pressure/memory text, or None: not known
    (Windows keeps no such figure; nor does a Linux kernel without PSI)."""
    return hostprocs.memory_pressure() if path is HOST else _read(path)


def meminfo_text(proc_root: str | None = HOST) -> str | None:
    """The memory of the source `proc_root` as a /proc/meminfo text, or None: this machine's
    (HOST), or <proc_root>/meminfo of a /proc-shaped tree. For a caller that reads the
    engines from the same source (engine_processes)."""
    return _meminfo(proc_root if proc_root is HOST else os.path.join(proc_root, "meminfo"))


def pressure_text(proc_root: str | None = HOST) -> str | None:
    """The memory pressure of the source `proc_root` as a /proc/pressure/memory text, or
    None when it is not known (_pressure): this machine's (HOST), or
    <proc_root>/pressure/memory of a /proc-shaped tree."""
    return _pressure(proc_root if proc_root is HOST
                     else os.path.join(proc_root, "pressure", "memory"))


def _freeable_mib(text: str | None) -> int | None:
    """What unloading the process gives back to MemAvailable: RssAnon + RssShmem (its file
    pages are page cache, already counted as available), else VmRSS on a kernel without the
    split; None when it is gone or has none."""
    anon = bench_host.status_mib(text, "RssAnon")
    if anon is None:
        return bench_host.status_mib(text, "VmRSS")
    return anon + (bench_host.status_mib(text, "RssShmem") or 0)


def _rss_sums(proc_root: str | None, pids: Iterable[int]) -> tuple[int | None, int | None]:
    """(Σ VmRSS, Σ max(VmRSS, VmHWM)) over `pids`, one status read each; VmHWM keeps a peak
    between two samples. None for a sum with nothing read."""
    now, peak = [], []
    for pid in pids:
        text = _status(proc_root, pid)
        rss, hwm = bench_host.status_mib(text, "VmRSS"), bench_host.status_mib(text, "VmHWM")
        if rss is not None:
            now.append(rss)
        if rss is not None or hwm is not None:
            peak.append(max(v for v in (rss, hwm) if v is not None))
    return (sum(now) if now else None), (sum(peak) if peak else None)


class HostReader:
    """The run's host-memory reader (bug_bench_host_ram_and_dead_session Phase 2): the CLI
    samples it as `ram_mib` (it returns MemTotal − MemAvailable, as ram_used_reader did), and
    each tick it also reads /proc/pressure/memory (one line more, NFR-1), the RSS of the engine
    pids `engine_pids()` names (the footprint reader's; `engine_scope` records which engines
    those are, FootprintReader.scope) and of the stage's own CPU vision engine
    (watch_vision()), keeps FR-9's figures (details()) and feeds the memory guard (FR-7;
    pressure()). Every source is a parameter (default HOST: this machine, through the host
    layer), so tests read fixture files; an unreadable source reads None and is recorded
    null, never 0. Memory pressure has no source on Windows: null there."""

    def __init__(self, meminfo: str | None = HOST, pressure: str | None = HOST,
                 proc_root: str | None = HOST,
                 engine_pids: Callable[[], Iterable[int]] = tuple,
                 guard: bench_host.MemoryGuard | None = None,
                 engine_scope: str = ENGINE_SCOPE_ALL) -> None:
        self._meminfo, self._pressure, self._proc = meminfo, pressure, proc_root
        self._engine_pids, self._engine_scope = engine_pids, engine_scope
        self._vision_pid: Callable[[], int | None] = lambda: None
        self.guard = guard or bench_host.MemoryGuard()
        self._lock = threading.Lock()
        self._first: dict[str, Any] = {}
        self._low: dict[str, Any] = {"mem_available_min_mib": None, "swap_free_min_mib": None}
        self._high: dict[str, Any] = {"engine_rss_peak_mib": None, "vision_rss_peak_mib": None,
                                      "ram_used_peak_mib": None, "psi_full_avg10_max": None}

    def watch_vision(self, pid_of: Callable[[], int | None]) -> None:
        """Read the CPU vision engine named by `pid_of()` each tick (the stage's own engine
        starts mid-run, when describe_image's setup runs)."""
        self._vision_pid = pid_of

    def __call__(self) -> int | None:
        meminfo, psi = _meminfo(self._meminfo), _pressure(self._pressure)
        vision = self._vision_pid()
        engine_now, engine_peak = _rss_sums(self._proc, self._engine_pids())
        values = {"ram_used": bench_host.used_mib(meminfo),
                  "ram_total_mib": bench_host.meminfo_mib(meminfo, "MemTotal"),
                  "engine_now": engine_now, "engine": engine_peak,
                  "vision": _rss_sums(self._proc, [vision] if vision else ())[1],
                  "available": bench_host.meminfo_mib(meminfo, "MemAvailable"),
                  "swap_free": bench_host.meminfo_mib(meminfo, "SwapFree"),
                  "psi_full": bench_host.psi_value(psi, "full", "avg10")}
        with self._lock:
            self._keep(values)
        self.guard.observe(meminfo, psi)
        return values["ram_used"]

    def _keep(self, v: Mapping[str, Any]) -> None:
        for key in ("ram_used", "ram_total_mib", "engine_now"):
            if key not in self._first and v[key] is not None:
                self._first[key] = v[key]
        for name, key in (("mem_available_min_mib", "available"),
                          ("swap_free_min_mib", "swap_free")):
            if v[key] is not None:
                self._low[name] = v[key] if self._low[name] is None else min(self._low[name],
                                                                             v[key])
        for name, key in (("engine_rss_peak_mib", "engine"), ("vision_rss_peak_mib", "vision"),
                          ("ram_used_peak_mib", "ram_used"), ("psi_full_avg10_max", "psi_full")):
            self._high[name] = _max(self._high[name], v[key])

    def pressure(self) -> str:
        """The memory guard's trip reason, or "" (FR-7)."""
        return self.guard.tripped

    def warning(self) -> str:
        """The memory guard's stall-without-shortage warning, or "" (FR-4 of
        bug_bench_guard_stall_without_shortage)."""
        return self.guard.warning

    def details(self) -> dict:
        """FR-9's `sampler.host` block (null for whatever was never read), with the guard's
        `pressure_warning` (str or null) and `psi_over_samples` (FR-4 of
        bug_bench_guard_stall_without_shortage)."""
        warning, psi_over = self.guard.snapshot()     # one guard read, outside self._lock
        with self._lock:
            used0, peak = self._first.get("ram_used"), self._high["ram_used_peak_mib"]
            return {"engine_rss_peak_mib": self._high["engine_rss_peak_mib"],
                    "engine_scope": self._engine_scope,
                    "engine_rss_at_start_mib": self._first.get("engine_now"),
                    "vision_rss_peak_mib": self._high["vision_rss_peak_mib"],
                    "system_ram_peak_delta_mib": None if used0 is None else peak - used0,
                    "swap_free_min_mib": self._low["swap_free_min_mib"],
                    "psi_full_avg10_max": self._high["psi_full_avg10_max"],
                    "mem_available_min_mib": self._low["mem_available_min_mib"],
                    "ram_total_mib": self._first.get("ram_total_mib"),
                    "pressure_warning": warning or None,
                    "psi_over_samples": psi_over}


def engine_processes(proc_root: str | None = HOST) -> dict[int, tuple[str | None, int | None]]:
    """{pid: (its --model path, the MiB its exit frees: _freeable_mib)} of every llama-server
    process in `proc_root` (HOST: this machine's processes; begin's freed memory, FR-8: only
    the process table is read, never LM Studio, NFR-5). A process that is gone or unreadable
    is left out."""
    out = {}
    for pid in _pids(proc_root):
        argv = _argv(proc_root, pid)
        if not argv[0] or process_role(argv[0]) != ENGINE:
            continue
        out[pid] = (model_arg(argv), _freeable_mib(_status(proc_root, pid)))
    return out


def inflight_total(payload: Any) -> int | None:
    """Σ backends[].inflight of a balancer /status payload, or None when it has none."""
    rows = payload.get("backends") if isinstance(payload, Mapping) else None
    counts = [r["inflight"] for r in rows or () if isinstance(r, Mapping)
              and isinstance(r.get("inflight"), int)]
    return sum(counts) if counts else None


def inflight_reader(balancer_v1: str) -> Reader:
    """The in-flight count at the balancer whose OpenAI base is `balancer_v1` (…/v1)."""
    url = balancer_v1.rstrip("/").removesuffix("/v1") + "/status"

    def read() -> int | None:
        with _OPENER.open(url, timeout=API_TIMEOUT_S) as r:
            return inflight_total(json.load(r))
    return read


# ---- composition (the CLI's view) -----------------------------------------------------------
def read_text(path: str) -> str | None:
    """A text file's content, or None when it cannot be read (the /proc facts' reader)."""
    return _read(path)


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _app_version(lm: Mapping, system: str) -> str | None:
    """The installed LM Studio's version as the LM Studio tab reads it: the one existing reader,
    lmstudio_manage.kind_facts() (lmstudio_app.app_version: the desktop app's package.json,
    llmster's install folder), over `lm`'s installs (catalog.lmstudio_facts()). `system` is
    lmstudio_app's OS name (linux, darwin, windows). None when LM Studio is not supported here,
    when the reader cannot tell, or on an OSError (a run never fails on it, NFR-4)."""
    if not lm.get("supported"):
        return None
    try:
        _, version, _ = lmstudio_manage.kind_facts(lm.get("installs") or (), system)
    except OSError:
        return None
    return version.version if version else None


def read_facts(env: Mapping[str, str]) -> Facts:
    """The live inputs of snapshot_from(): bounded nvidia-smi, the host layer's memory,
    system and processor texts, and LM Studio's files."""
    smi = lmstudio_locate._find_nvidia_smi(env)
    nvidia = None
    if smi is not None:
        rc, out = lmstudio.run_cmd([smi, *GPU_QUERY], lmstudio_locate.NVIDIA_TIMEOUT_S)
        nvidia = out if rc == 0 else None
    system = platform.system()
    try:
        lm = catalog.lmstudio_facts(lmstudio_locate, lmstudio.runtime_selected, env=env)
    except OSError:
        lm = {"supported": False}
    lm = {**lm, "version": _app_version(lm, _APP_OS_NAMES.get(system, system.lower()))}
    return Facts(system=system, kernel=platform.release(), nvidia=nvidia,
                 meminfo=hostprocs.meminfo(), os_release=hostmachine.os_release(),
                 cpuinfo=hostmachine.cpuinfo(), lmstudio=lm)


def api_answers(api: str | None) -> bool:
    """True when LM Studio's API answers a read-only GET /api/v1/models with JSON. Only the
    FR-A3 gate of read_ps(): its records carry no file path (bug_bench_profile_probe_identity,
    LM Studio 0.4.x), so the model under test is never read from them."""
    if not api:
        return False
    root = api.rstrip("/").removesuffix("/v1")
    try:
        with _OPENER.open(root + "/api/v1/models", timeout=API_TIMEOUT_S) as r:
            return isinstance(json.load(r), dict)
    except (OSError, ValueError):
        return False


LmsRunner = Callable[..., "tuple[int, str]"]     # (*args, timeout) -> (rc, combined output)


def read_ps(lm: Mapping[str, Any], api_up: bool, runner: LmsRunner | None = None) -> list | None:
    """RAW `lms ps --json` rows (read-only, bounded by PS_TIMEOUT_S), or None (unknown).

    FR-A3: `lms` starts LM Studio when it is down, so it runs only when the API answered
    (`api_up`), never on a mere live process. `runner` takes the lms arguments and a
    `timeout` keyword; the default runs `lm["lms"]` through lmstudio.run_cmd, and no lms
    binary is None. Rows go through model_select.lms_rows, the catalog's own `ps` reader."""
    run = runner or _lms_runner(lm.get("lms"))
    if not api_up or run is None:
        return None
    return model_select.lms_rows(lambda *args: run(*args, timeout=PS_TIMEOUT_S), "ps")


def _lms_runner(lms: str | None) -> LmsRunner | None:
    """read_ps()'s default runner: the lms binary `lms` through lmstudio.run_cmd (bounded,
    never raises), or None without a binary."""
    if not lms:
        return None

    def run(*args: str, timeout: float) -> tuple[int, str]:
        return lmstudio.run_cmd([lms, *args], timeout)
    return run


def _read_ps_gated(lm: Mapping[str, Any], runner: LmsRunner | None = None) -> list | None:
    """collect()'s default `ps` reader: read_ps() behind api_answers() (FR-A3). A small
    window between the GET and `lms ps` remains (LM Studio stopping in between); accepted."""
    return read_ps(lm, api_answers(lm.get("api")), runner)


def tool_versions(env: Mapping[str, str]) -> dict:
    """{"clew_version", "doxygen_version"} for a run record (D2): the clew-trace version of
    the clew-mcp the daemon would find (clew_state.find_clew_mcp over `env`) and
    `doxygen --version` on `env`'s PATH. Either is None when its tool is absent or does not
    say; nothing here raises or refuses."""
    return {"clew_version": clew_state.clew_version(clew_state.find_clew_mcp(env)),
            "doxygen_version": clew_state.doxygen_version(
                "doxygen", path=env.get("PATH", os.defpath))}


def collect(env: Mapping[str, str], real_state: str, repo: str,
            session_entry: str | None = None, identifier: str | None = None,
            ps_reader: Callable[[Mapping[str, Any]], list | None] | None = None) -> dict:
    """Every FR-8 fact for a run, read BEFORE staging: {"hardware", "lmstudio", "model",
    "profile", "igorlm", "clew_version", "doxygen_version"} (the last two from
    tool_versions()). Hashing the model file happens here when the catalog's hash cache
    has no trusted row for it (once per file; the cache is never written by the bench).
    `session_entry` (a --profile run, Phase C3): the entry the daemon's session loaded, so a
    file it shares with another entry is named as it, and its profile is read at its pins.
    `identifier`: LM Studio's identifier of the instance the run measures (the session's for
    --profile, else the local engine's model); its file comes from this machine's `lms ps`
    row (probe_model). `ps_reader(lm)` reads the rows (default: read_ps behind the API gate)."""
    facts = read_facts(env)
    snap = snapshot_from(facts)
    lm = facts.lmstudio if facts.lmstudio.get("supported") else {}
    entries, _problems = catalog.load()
    rows = (ps_reader or _read_ps_gated)(lm) if lm else None
    model = probe_model(rows, identifier, lm.get("models_dir") or "", entries,
                        catalog.read_hash_cache(real_state), prefer=session_entry)
    entry = next((e for e in entries if e["id"] == model["entry_id"]), None)
    pins_only = session_entry is not None and model["entry_id"] == session_entry
    return {**snap, "model": model,
            "profile": profile_snapshot(entry, accelerator_from(facts), real_state, pins_only),
            "igorlm": git_state(repo), **tool_versions(env)}
