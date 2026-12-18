#!/usr/bin/env python3
"""vision_placement — where the vision model runs: the one rule every daemon placement point
asks (feature_model_profiles Phase 3, FR-12..FR-16).

The placement in force is a model profile setting (model_profiles: `cpu`, `gpu` or `auto`;
the approved vision profile says `cpu`, and `auto` where no approved profile applies, D-5).
This module turns it, with the facts of the moment, into a decision. It is pure: the daemon
gathers the facts (server._vision_facts) and acts on the answer.

    decide(placement, facts) -> Decision(target, reason, refused)

  * cpu   IgorLM's own engine, held to the CPU, always.
  * auto  today's rule (FR-B1): the GPU through LM Studio only where IgorLM manages LM Studio
          (D-6: never into an LM Studio managed elsewhere), with a measurable GPU, once a
          configured chat model is resident, and with the free VRAM measured after it leaving
          vision's need plus the chat headroom; otherwise the CPU. Auto's reasons keep today's
          wording, so doctor output only gains lines.
  * gpu   the same LM Studio load (D-3 (a)). When it cannot be placed it is REFUSED with a
          reason and vision is served on the CPU (D-4); the chat model is never unloaded for
          vision. The refusal is shown on every surface (FR-16), and the daemon retries the GPU
          at most once a minute at a vision request (FR-15, retry_due()).

    endpoint_policy(placement, own_ok, lms_loaded, slot) -> OWN | LMSTUDIO | None | SLOT

  * cpu never answers with an LM Studio instance; gpu prefers a loaded local LM Studio
    instance; auto keeps today's order (own engine first); an explicit or "off" vision slot is
    not placed by IgorLM at all (SLOT).

stop_own_for_gpu() and unload_for_cpu() are the reconcile's rules: nothing that is answering a
request is stopped or unloaded (the lane says so), and an LM Studio instance is unloaded only
where IgorLM manages LM Studio. record(), doctor_line() and state_block() format where
vision runs and why.

Stdlib only, no I/O.
"""
from __future__ import annotations

from typing import NamedTuple

CPU, GPU, AUTO = "cpu", "gpu", "auto"
PLACEMENTS = (CPU, GPU, AUTO)
LABELS = {CPU: "CPU", GPU: "GPU", AUTO: "Auto"}
OWN, LMSTUDIO, SLOT = "own", "lmstudio", "slot"
RETRY_S = 60                                  # FR-15: at most one GPU retry per minute
LOADING_CHAT = "loading-chat"                 # the stack state of a chat load (server.py)
VIEW_ONLY_AUTO = ("IgorLM does not manage LM Studio on this host, so vision runs on "
                  "IgorLM's own engine on the CPU")
VIEW_ONLY_GPU = ("IgorLM does not manage LM Studio on this host, so it cannot load vision on "
                 "the GPU")
NO_GPU = "no GPU that nvidia-smi can measure"
CHAT_FIRST_GPU = "the chat model has the GPU first and is not loaded yet"
NEVER_UNLOAD = "the chat model is never unloaded for vision"
PLACEMENT_LABEL = "placement  : "


class Facts(NamedTuple):
    """What decide() needs. `applies`: IgorLM manages this host's LM Studio. `gpu`: free
    VRAM in MiB, None when no GPU can be measured (absent or failing nvidia-smi). The chat
    facts are FR-B1's: a configured local chat model has the GPU first."""
    applies: bool
    gpu: int | None
    chat_required: bool
    chat_resident: bool
    need_mb: int
    headroom_mb: int
    chat_model: str = ""


class Decision(NamedTuple):
    """`target` CPU or GPU; `reason` why (today's wording for Auto); `refused` True when GPU
    was chosen but cannot be placed now (vision is then served on the CPU)."""
    target: str
    reason: str
    refused: bool


def gpu_ok(free_mb: int, chat_required: bool, chat_resident: bool, need_mb: int,
           headroom_mb: int) -> bool:
    """FR-B1: may vision load into LM Studio on the GPU? Without a local chat model, free >=
    need. With one, only once it is resident, and with its headroom left."""
    if not chat_required:
        return free_mb >= need_mb
    return bool(chat_resident) and free_mb >= need_mb + headroom_mb


def _gpu_verdict(facts: Facts) -> tuple[bool, str, str]:
    """(fits, auto's reason, gpu's refusal reason) for a host where IgorLM manages LM
    Studio. The chat model's residency is judged before the VRAM, as FR-B1 reads them."""
    if facts.gpu is None:
        return False, NO_GPU, NO_GPU
    if facts.chat_required and not facts.chat_resident:
        return (False, f"the chat model {facts.chat_model} is not resident, and it has the GPU "
                       "first", CHAT_FIRST_GPU)
    if gpu_ok(facts.gpu, facts.chat_required, facts.chat_resident, facts.need_mb,
              facts.headroom_mb):
        return True, f"{facts.gpu} MiB free", ""
    need = facts.need_mb + (facts.headroom_mb if facts.chat_required else 0)
    room = f"{facts.gpu} MiB VRAM free, {need} MiB needed"
    return False, room, f"{room}; {NEVER_UNLOAD}"


def decide(placement: str, facts: Facts | None) -> Decision:
    """The one placement rule (§ Vision placement design). `facts` may be None for CPU,
    which needs none (the daemon then probes nothing). ValueError for an unknown placement
    (resolve() never passes one)."""
    if placement not in PLACEMENTS:
        raise ValueError(f"{placement!r} is not one of: {', '.join(PLACEMENTS)}")
    if placement == CPU:
        return Decision(CPU, "the placement is CPU", False)
    if facts is None:
        raise ValueError(f"placement {placement!r} needs the facts of the moment")
    if not facts.applies:
        return (Decision(CPU, VIEW_ONLY_GPU, True) if placement == GPU
                else Decision(CPU, VIEW_ONLY_AUTO, False))
    fits, auto_reason, gpu_reason = _gpu_verdict(facts)
    if fits:
        return Decision(GPU, auto_reason, False)
    if placement == GPU:
        return Decision(CPU, gpu_reason, True)
    return Decision(CPU, auto_reason, False)


def placement_applies(slot: str) -> bool:
    """True iff the vision slot is "auto": only then does IgorLM place VISION_MODEL (an
    explicit or "off" slot is the user's own choice, EC-7)."""
    return slot == AUTO


def endpoint_policy(placement: str, own_ok: bool, lms_loaded: bool,
                    slot: str = AUTO) -> str | None:
    """Which engine answers a vision request now: OWN, LMSTUDIO (the local LM Studio
    instance), None (nothing serves it: resolve first) or SLOT (not placed by IgorLM)."""
    if not placement_applies(slot):
        return SLOT
    if placement == CPU:
        return OWN if own_ok else None
    if placement == GPU and lms_loaded:
        return LMSTUDIO
    if own_ok:
        return OWN
    return LMSTUDIO if lms_loaded else None


def retry_due(now: float, last: float | None, stack_state: str,
              interval: float = RETRY_S) -> bool:
    """FR-15: may a vision request try the GPU again now? Never while the chat model is
    loading, and at most once per `interval` seconds (`last`: the previous try, monotonic)."""
    if stack_state == LOADING_CHAT:
        return False
    return last is None or now - last >= interval


def stop_own_for_gpu(placement: str, gpu_answers: bool, own_running: bool, busy: bool) -> bool:
    """The reconcile's third reap reason (beside TTL and a stale argv): under GPU placement,
    stop the own CPU engine once the GPU instance answers, never while it answers a request."""
    return placement == GPU and gpu_answers and own_running and not busy


def unload_for_cpu(placement: str, applies: bool, lms_loaded: bool, busy: bool) -> bool:
    """Under CPU placement, unload IgorLM's local LM Studio vision instance: only where
    IgorLM manages LM Studio, and never while it answers a request."""
    return placement == CPU and applies and lms_loaded and not busy


def record(placement: str, source: str, decision: Decision, at: float) -> dict:
    """The placement record the daemon keeps in memory (Task 3.3): the placement in force and
    its source, where vision was put, why, whether GPU was refused, and when."""
    return {"placement": placement, "source": source, "target": decision.target,
            "reason": decision.reason, "refused": decision.refused, "at": at}


def doctor_line(rec: dict | None) -> str:
    """doctor's placement line (without its indent): `placement  : CPU (approved profile) —
    runs on the CPU`, or `... — not placed: <reason>; runs on the CPU` for a refusal."""
    if rec is None:
        return PLACEMENT_LABEL + "not decided yet (no vision request since start)"
    head = f"{PLACEMENT_LABEL}{LABELS.get(rec['placement'], rec['placement'])} ({rec['source']})"
    where = f"runs on the {LABELS.get(rec['target'], rec['target'])}"
    if rec["refused"]:
        return f"{head} — not placed: {rec['reason']}; {where}"
    if rec["target"] == GPU:
        return f"{head} — {where}: {rec['reason']}"
    return f"{head} — {where}"


def state_block(rec: dict | None) -> dict | None:
    """The record as the dashboard and the profiles API show it (None before any decision)."""
    if rec is None:
        return None
    return {"placement": rec["placement"], "placement_label": LABELS.get(rec["placement"]),
            "source": rec["source"], "target": rec["target"],
            "target_label": LABELS.get(rec["target"]), "refused": rec["refused"],
            "reason": rec["reason"], "at": rec["at"]}
