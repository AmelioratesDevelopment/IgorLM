#!/usr/bin/env python3
"""holdout — a holdout window and its arm, for every A/B this package runs.

WHY (feature_offset_gaps_phase5). The evidence pack's A/B (2026-10-12: a share of calls gets
no evidence block) and the capacity footer's (a share of the time gets the plain tag) are the
same experiment with different names: a stamp file that starts the window at the FIRST
eligible call and ends it by itself, an environment prefix for the fraction, the days and an
explicit end, and an arm. This module is that experiment once; evidence.py and capacity.py are
two instances (their stamp is `evidence-holdout.json` / `footer-holdout.json`, their env
prefix IGORLM_EVIDENCE / IGORLM_FOOTER).

An Experiment(file, env_prefix, fraction, days):

  * window(state_dir, now, env): the daemon's side. The first call that asks stamps
    `state_dir`/`file` (start = now, stamped_end = start + days), so the window ends with no
    code change; every call then writes the effective window (the env's explicit end, the
    fraction in effect) back into the stamp when it differs. None when the stamp cannot be
    kept: then nothing is held out.
  * read_window(state_dir): the report's side. Reads only the stamp, never the environment,
    never starts a window, so a report always sees the daemon's effective window.
  * arm(state_dir, now, env, bucket_s): ARM_HOLDOUT or ARM_ON. Without `bucket_s` a coin flip
    per call with the fraction; with it, the arm of the `bucket_s`-second slot the call falls
    in, counted from the stamped start and derived from a hash, so every call in one slot
    (and every process) agrees: a user sees one arm at a time, and what Claude does after the
    footer can be attributed to it.

Env, with prefix P: P_HOLDOUT (the fraction, clamped to [0, 1]; malformed holds nothing out),
P_HOLDOUT_DAYS (the window length when it is stamped, clamped to max_days) and P_HOLDOUT_END
(an ISO date or datetime: an explicit end; malformed closes the window now).

Stdlib only, and no server import: the effectiveness report and the suite run on the system
python3.
"""
import datetime as _dt
import hashlib
import json
import os
import random
import time

from igorlm.hostos import files as hostfiles

ARM_ON, ARM_HOLDOUT = "on", "holdout"
MAX_DAYS = 3_650                       # an absurd window length is clamped to this


def iso(ts):
    """`ts` (epoch seconds) as an ISO 8601 UTC string."""
    return _dt.datetime.fromtimestamp(ts, tz=_dt.timezone.utc).isoformat(timespec="seconds")


def parse_end(text):
    """An ISO date or datetime as epoch seconds (a naive one is local time), else None."""
    try:
        return _dt.datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def env_num(env, name, default, kind=int):
    """`env[name]` as a non-negative `kind`, `default` when unset, None when malformed."""
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        return max(kind(0), kind(raw))
    except ValueError:
        return None


def _write_stamp(path, record, replace=False):
    """Write `record` as JSON to `path` atomically, fsynced before anyone can read it: only
    if the file is absent (two first calls racing leave one window), or, with `replace`,
    over it. Fails silently: the read that follows then finds the old file or nothing."""
    try:
        fd, tmp = hostfiles.create_temp(os.path.dirname(path), prefix=".holdout-")
    except OSError:
        return
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(record, f)
            f.flush()
            os.fsync(f.fileno())
        if replace:
            hostfiles.replace(tmp, path)
        else:
            os.link(tmp, path)                 # fails if another call created it first
    except OSError:
        pass
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _read_stamp(path):
    """The stamp's fields, start/end/stamped_end as floats, or None when it is missing or
    unreadable. A stamp from before stamped_end existed has its end as the stamped one."""
    try:
        kept = json.loads(hostfiles.read_replaced(path).decode("utf-8"))
        kept["start"], kept["end"] = float(kept["start"]), float(kept["end"])
        kept["stamped_end"] = float(kept.get("stamped_end", kept["end"]))
        return kept
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _bucket_draw(start, bucket):
    """A number in [0, 1) that depends only on the stamped start and the bucket index."""
    digest = hashlib.sha256(f"{start!r}:{bucket}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


class Experiment:
    """One holdout A/B: its stamp file, env prefix, default fraction and window length."""

    def __init__(self, file, env_prefix, fraction, days, max_days=MAX_DAYS):
        self.file, self.env_prefix = file, env_prefix
        self.default_fraction, self.days, self.max_days = fraction, days, max_days
        self.fraction_env = f"{env_prefix}_HOLDOUT"
        self.days_env = f"{env_prefix}_HOLDOUT_DAYS"
        self.end_env = f"{env_prefix}_HOLDOUT_END"

    def path(self, state_dir):
        """Where the stamp lives."""
        return os.path.join(state_dir, self.file)

    def read_window(self, state_dir):
        """(start, end) of the window stamped in `state_dir`, as the daemon last wrote it, or
        None when there is no readable stamp. Never stamps, never reads the environment."""
        kept = _read_stamp(self.path(state_dir))
        return None if kept is None else (kept["start"], kept["end"])

    def fraction(self, env):
        """The share of eligible calls (or slots) held out, clamped to [0, 1]; 0 when
        malformed."""
        return min(1.0, env_num(env, self.fraction_env, self.default_fraction, float) or 0.0)

    def _effective_end(self, kept, env, now):
        """The end the daemon acts on: the explicit end env when set (an ISO date), else the
        stamped length. A malformed explicit end closes the window now: nothing is held out,
        and the stamp says when that began."""
        explicit = env.get(self.end_env)
        if not explicit:
            return kept["stamped_end"]
        end = parse_end(explicit)
        return min(kept["end"], now) if end is None else end

    def window(self, state_dir, now=None, env=None):
        """(start, end) of the window in epoch seconds, the daemon's side: stamps it at the
        first call that asks, and keeps the stamp's effective window current. None when the
        stamp cannot be written or read."""
        env = os.environ if env is None else env
        now = time.time() if now is None else now
        path = self.path(state_dir)
        if not os.path.exists(path):
            days = env_num(env, self.days_env, self.days, float)
            end = now + min(self.max_days, self.days if days is None else days) * 86400
            _write_stamp(path, {"start": now, "stamped_end": end, "end": end})
        kept = _read_stamp(path)
        if kept is None:
            return None
        end = self._effective_end(kept, env, now)
        effective = dict(kept, end=end, fraction=self.fraction(env),
                         start_utc=iso(kept["start"]), end_utc=iso(end))
        if effective != kept:
            _write_stamp(path, effective, replace=True)
        return kept["start"], end

    def is_open(self, state_dir, now=None, env=None):
        """True while the window is open at `now` (default: the current time)."""
        now = time.time() if now is None else now
        window = self.window(state_dir, now, env)
        return window is not None and now < window[1]

    def arm(self, state_dir, now=None, env=None, bucket_s=None):
        """ARM_HOLDOUT or ARM_ON for a call at `now`. ARM_ON when the fraction is zero or
        malformed (no window is stamped then), when the window cannot be kept, or once it has
        closed. Otherwise a coin flip per call, or, with `bucket_s`, the arm of the call's
        `bucket_s`-second slot (see the module docstring)."""
        env = os.environ if env is None else env
        now = time.time() if now is None else now
        fraction = self.fraction(env)
        if not fraction:
            return ARM_ON
        window = self.window(state_dir, now, env)
        if window is None or now >= window[1]:
            return ARM_ON
        if bucket_s:
            draw = _bucket_draw(window[0], int((now - window[0]) // bucket_s))
        else:
            draw = random.random()
        return ARM_HOLDOUT if draw < fraction else ARM_ON
