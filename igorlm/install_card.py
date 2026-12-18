"""The card the Linux installer picks its chat model for (feature_vram_tiers FR-15, OD-11).

`python3 -m igorlm.catalog installer-pins --card` (install.sh) and `--vram-mib MIB` (a
named card) come here: the card is read with H5's read-only nvidia-smi query, the catalog's one
selection (catalog.chat_for_machine) picks the chat entry for it, and the installer gets that
entry's CHAT_* pins plus three lines of its own:

  CHAT_DOWNLOAD  the entry's download size ("13.2 GB"), shown before any download
  CARD_STATUS    ok (the card was read and the entry fits it) or todo (anything else)
  CARD_LINE      one sentence: the card, then the pick with its size first

No card read (no nvidia-smi, a failed run, no memory listed) picks what no machine facts pick,
the largest approved entry, and the line says why the card was not read (EC-12). sysfs is read
only to word that line (is an NVIDIA GPU on the PCI bus at all?); it never changes the pick.
Nothing here writes anything or needs root. Stdlib only, on the system python3.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, NamedTuple

from igorlm import catalog
from igorlm import lmstudio_locate

PCI_DEVICES = "/sys/bus/pci/devices"
NVIDIA_PCI_VENDOR = "0x10de"
DISPLAY_CLASS_PREFIX = "0x03"          # PCI base class 03: display controller (VGA, 3D, other)
NOT_READ = "the card could not be read"
_DETAIL_MAX = 100                      # characters of nvidia-smi's own message kept in the line


class Card(NamedTuple):
    """A card read for the installer: H5's accelerator dict, or None and why it is None."""
    accelerator: dict[str, Any] | None
    why: str | None


def _first_line(text: str) -> str:
    """The first non-blank line of `text`, cut to _DETAIL_MAX characters."""
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return line if len(line) <= _DETAIL_MAX else line[:_DETAIL_MAX - 3] + "..."


def card_from_smi(rc: int, output: str) -> Card:
    """The card from one nvidia-smi run (exit code and output, H5's query): the largest card
    it lists, else no card and why (EC-12)."""
    parsed = lmstudio_locate.parse_nvidia_smi(output) if rc == 0 else None
    if parsed is not None:
        return Card(parsed, None)
    detail = _first_line(output)
    if rc != 0:
        said = f"exit {rc}: {detail}" if detail else f"exit {rc}"
        return Card(None, f"nvidia-smi failed ({said}), so {NOT_READ}")
    said = f" ({detail})" if detail else ""
    return Card(None, f"nvidia-smi listed no card memory{said}, so {NOT_READ}")


def card_without_smi(nvidia_present: bool) -> Card:
    """No nvidia-smi was found: why there is no card, by whether sysfs shows an NVIDIA GPU."""
    if nvidia_present:
        return Card(None, "an NVIDIA card is present but nvidia-smi was not found (is the "
                          f"NVIDIA driver installed?), so {NOT_READ}")
    return Card(None, "no NVIDIA card found (no nvidia-smi; a CPU-only machine or another "
                      "vendor's GPU)")


def _read_text(path: str) -> str:
    """A small sysfs file's stripped text, "" when it cannot be read."""
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            return f.read(64).strip().lower()
    except OSError:
        return ""


def nvidia_on_pci(root: str = PCI_DEVICES) -> bool:
    """Whether any PCI device under `root` (sysfs's /sys/bus/pci/devices layout) is an NVIDIA
    display controller. Read-only; an unreadable tree is False."""
    try:
        slots = os.listdir(root)
    except OSError:
        return False
    return any(_read_text(os.path.join(root, s, "vendor")) == NVIDIA_PCI_VENDOR
               and _read_text(os.path.join(root, s, "class")).startswith(DISPLAY_CLASS_PREFIX)
               for s in slots)


def read_card(env: Mapping[str, str] | None = None, pci_root: str = PCI_DEVICES) -> Card:
    """This machine's card: H5's read-only nvidia-smi query (IGORLM_NVIDIA_SMI, else PATH,
    bounded), and sysfs under `pci_root` only when no nvidia-smi is found."""
    exe, rc, output = lmstudio_locate.nvidia_smi_query(os.environ if env is None else env)
    if exe is None:
        return card_without_smi(nvidia_on_pci(pci_root))
    return card_from_smi(rc, output)


def from_vram_mib(mib: int) -> Card:
    """A named NVIDIA card of `mib` MiB (installer-pins --vram-mib)."""
    return Card({"kind": "cuda", "vram_mib": mib, "unified_mib": None, "gpu": None}, None)


def download_bytes(entry: Mapping) -> int:
    """The bytes an entry's files take to download."""
    return sum(f["size"] for f in entry["files"])


def download_text(entry: Mapping) -> str:
    """An entry's download size as the installer shows it: "13.2 GB" (decimal GB)."""
    return f"{download_bytes(entry) / 1e9:.1f} GB"


def _class_text(acc: Mapping) -> str:
    """ "16 GB class", or "below the 4 GB class" for a card smaller than every class."""
    key = catalog.class_key(catalog.gpu_class(acc))
    if key is None:
        return f"below the {catalog.TIERS_GB[0]} GB class"
    return f"{key[1]} GB class"


def _pick_text(chat: Mapping) -> str:
    """The pick, size first: "13.2 GB, qwen3.6-35b-a3b (context 172,032)"."""
    return (f"{download_text(chat)}, {chat['model_key']} "
            f"(context {chat['load']['context_length']:,})")


def card_line(card: Card, chat: Mapping) -> tuple[str, str]:
    """(CARD_STATUS, CARD_LINE) for `card` and the chat entry picked for it."""
    acc = card.accelerator
    if acc is None:
        return "todo", f"GPU: {card.why}. Chat model (no card read, the largest approved): " \
                       f"{_pick_text(chat)}"
    named = f"{acc['gpu']}, " if acc.get("gpu") else ""
    line = (f"GPU: {named}{acc['vram_mib']:,} MiB ({_class_text(acc)}). "
            f"Chat model for this card: {_pick_text(chat)}")
    verdict, _why = catalog.vram_verdict(chat, acc)
    if verdict != catalog.TOO_LITTLE_VRAM:
        return "ok", line
    need = chat["requires"]["min_vram_mib"]
    return "todo", (f"{line}; it needs {need:,} MiB of GPU memory, more than this card has, "
                    "so it may not fit")


def card_pins(card: Card, entries: list[dict[str, Any]] | None = None) -> list[tuple[str, str]]:
    """catalog.installer_pins() for `card`, then CHAT_DOWNLOAD, CARD_STATUS and CARD_LINE.

    Raises:
        CatalogError: the catalog is invalid or has no approved chat entry.
    """
    if entries is None:
        entries, problems = catalog.load()
        if problems:
            raise catalog.CatalogError("\n".join(problems))
    chat = catalog.chat_for_machine(entries, card.accelerator)     # picked once, passed on
    pins = catalog.installer_pins(entries, card.accelerator, chat=chat)
    status, line = card_line(card, chat)
    return pins + [("CHAT_DOWNLOAD", download_text(chat)), ("CARD_STATUS", status),
                   ("CARD_LINE", line)]
