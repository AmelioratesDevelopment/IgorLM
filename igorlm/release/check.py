"""The update check (feature_release_updates FR-6, FR-10; Task 2.9's `check`).

    find the channel's head -> fetch manifest + signature -> verify against the keyring
    -> parse -> product, channel, release tag, requires_python, anti-replay
    -> compare with the running version -> min_version

Nothing in the manifest is believed before its signature verifies. The answer is one of:

    current <v>            the channel's head is the running version
    available <v>          a newer version may be installed
    refused <reason>       downgrade, min-version, python, channel, product, tag, replay,
                           signature (the manifest must not be acted on)
    failed                 the channel could not be read (network, missing files, mid-publish)

EC-5: a Forgejo head whose manifest is listed but answers 404 (withdrawn between the list and
the download) is looked up once more; a second miss is FAILED "channel is being published, try
again". The check has no side effect: the caller records the answer (state.record_check).
"""
from __future__ import annotations

from dataclasses import dataclass

from igorlm.release import channel as ch
from igorlm.release import manifest as mf
from igorlm.release import verify

MANIFEST_CAP = 64 << 10
SIGNATURE_CAP = 4 << 10
CURRENT, AVAILABLE, REFUSED, FAILED = "current", "available", "refused", "failed"


@dataclass(frozen=True)
class Answer:
    """A check's outcome. `manifest`/`manifest_url`/`published` are set once the manifest's
    signature has verified (also for most refusals, so the caller can record `published`)."""

    status: str
    message: str = ""
    reason: str | None = None
    version: str | None = None
    manifest: mf.Manifest | None = None
    manifest_url: str | None = None

    @property
    def published(self) -> str | None:
        return self.manifest.published if self.manifest else None

    def line(self) -> str:
        """The one-line answer (module docstring)."""
        if self.status in (CURRENT, AVAILABLE):
            return f"{self.status} {self.version}"
        if self.status == REFUSED:
            return f"refused {self.reason}: {self.message}"
        return f"failed: {self.message}"


def _fetch_signed(cfg: ch.ChannelConfig, timeout: float) -> tuple[ch.Head, bytes, bytes]:
    """The head and its manifest and signature bytes, with EC-5's single retry."""
    for attempt in (1, 2):
        head = ch.find_head(cfg, timeout=timeout)
        try:
            body = ch.fetch(cfg, head.manifest_url, max_bytes=MANIFEST_CAP, timeout=timeout)
            sig = ch.fetch(cfg, head.signature_url, max_bytes=SIGNATURE_CAP, timeout=timeout)
            return head, body, sig
        except ch.ChannelError as e:
            if e.reason != "not-found" or head.tag is None:
                raise
            if attempt == 2:
                raise ch.ChannelError("publishing", f"{head.tag} lists {cfg.channel}'s manifest "
                                                    "but it cannot be downloaded: the channel is "
                                                    "being published, try again") from e
    raise AssertionError("unreachable")


def _refuse(reason: str, message: str, m: mf.Manifest | None = None,
            url: str | None = None) -> Answer:
    return Answer(REFUSED, message, reason, m.version if m else None, m, url)


def _judge(m: mf.Manifest, head: ch.Head, *, cfg: ch.ChannelConfig, current: str | None,
           seen: str | None, python: tuple[int, ...]) -> Answer:
    """The answer for a verified, parsed manifest (FR-6, FR-10). With no `current` (a first
    install: a migration from git) there is nothing to downgrade from or to be too old for."""
    url = head.manifest_url
    if m.product != mf.PRODUCT:
        return _refuse("product", f"the manifest is for {m.product!r}, not {mf.PRODUCT}", m, url)
    if m.channel != cfg.channel:
        return _refuse("channel", f"the manifest is for channel {m.channel}, but this install "
                                  f"follows {cfg.channel}", m, url)
    if head.version is not None and head.version != m.version:
        return _refuse("tag", f"release {head.tag} carries a signed manifest for {m.version}",
                       m, url)
    if not mf.python_ok(m.requires_python, python):
        have = ".".join(str(p) for p in python[:2])
        return _refuse("python", f"{m.version} needs Python {m.requires_python} or newer; this "
                                 f"install runs {have}", m, url)
    if seen is not None and m.published < seen:
        return _refuse("replay", f"the channel offers a manifest published {m.published}, older "
                                 f"than one already seen ({seen}); it may be a replay", m, url)
    if current is None:
        return Answer(AVAILABLE, f"{m.version} is available (no release installed yet)", None,
                      m.version, m, url)
    order = mf.compare(m.version, current)
    if order == 0:
        return Answer(CURRENT, f"already current at {current}", None, m.version, m, url)
    if order < 0:
        return _refuse("downgrade", f"{cfg.channel} is at {m.version}, you have {current}; you "
                                    f"will get the next {cfg.channel} release above it", m, url)
    if mf.compare(current, m.min_version) < 0:
        return _refuse("min-version", f"{m.version} can only be installed over {m.min_version} "
                                      f"or newer; you have {current}", m, url)
    return Answer(AVAILABLE, f"{m.version} is available (you have {current})", None, m.version,
                  m, url)


def check(cfg: ch.ChannelConfig, *, current: str | None, seen: str | None,
          ring: dict[bytes, verify.PublicKey], python: tuple[int, ...],
          timeout: float = ch.DEFAULT_TIMEOUT_S) -> Answer:
    """Check `cfg`'s channel against the running version `current` (module docstring).

    Args:
        cfg: The resolved channel.
        current: The running version; None when no release is installed yet (FR-15: the
            channel's head is then available whatever its version or min_version).
        seen: The newest `published` already seen on this channel (anti-replay), or None.
        ring: The trusted keys (the running tree's built-in keyring).
        python: The interpreter version the new release would run on.
        timeout: Seconds per request.
    """
    try:
        head, body, sig = _fetch_signed(cfg, timeout)
    except ch.ChannelError as e:
        return Answer(FAILED, str(e), e.reason)
    try:
        verify.verify(body, sig, ring)
    except verify.VerifyError as e:
        return _refuse("signature", f"the {cfg.channel} manifest's signature was refused: {e}")
    try:
        m = mf.parse(body)
    except mf.ManifestError as e:
        return _refuse("manifest", str(e))
    return _judge(m, head, cfg=cfg, current=current, seen=seen, python=python)
