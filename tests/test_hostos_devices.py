#!/usr/bin/env python3
"""Tests for igorlm/hostos/devices.py: the display controllers on this machine's PCI bus, one
contract on Linux and Windows.

Pinned, on both systems against the real machine:

  * display_vendors() is a set of PCI vendor ids in sysfs's spelling ("0x10de"), the same on
    two reads, or None where the bus cannot be read; it never raises;
  * gpu_process_mib() is a dict of int to int and never raises ({} on Linux), and its
    instance-name rule (pid, summed over adapters, malformed skipped) over names a test gives;
  * install_card.nvidia_on_pci(), the one caller, says exactly whether NVIDIA's id is in it.

And the Linux reader over a tree the test writes (pure file reads, so it runs on Windows
too): a display controller counts by its class, another class of the same vendor does not, an
unreadable entry is skipped and a missing tree is None.

The real bus is read, never written; nothing is mocked.

Run: python3 tests/test_hostos_devices.py
"""
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import install_card  # noqa: E402
from igorlm.hostos import devices  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402

VENDOR_ID = re.compile(r"0x[0-9a-f]{4}")


def _tree(root, slots):
    """A /sys/bus/pci/devices tree: `slots` {slot: (vendor, class) | None for no files}. The
    slot names stand in for sysfs's "0000:01:00.0" (a colon is no file name on Windows); the
    reader never reads a slot's name."""
    for slot, files in slots.items():
        folder = os.path.join(root, slot)
        os.makedirs(folder)
        for name, text in zip(("vendor", "class"), files or ()):
            with open(os.path.join(folder, name), "w", encoding="ascii") as f:
                f.write(text + "\n")
    return root


def t01_the_real_bus():
    got = devices.display_vendors()
    assert got is None or isinstance(got, set), got
    for vendor in got or ():
        assert VENDOR_ID.fullmatch(vendor), vendor
    assert devices.display_vendors() == got, "the same machine reads the same twice"
    assert install_card.nvidia_on_pci() is (install_card.NVIDIA_PCI_VENDOR in (got or ()))


def t02_the_sysfs_reader_over_a_tree_the_test_writes():
    with tempfile.TemporaryDirectory() as d:
        root = _tree(os.path.join(d, "devices"), {
            "0000-00-02.0": ("0x8086", "0x030000"),        # a display controller
            "0000-01-00.0": ("0x10DE", "0x030200"),        # another, a 3D controller
            "0000-01-00.1": ("0x10de", "0x040300"),        # the same card's audio function
            "0000-02-00.0": ("0x1af4", "0x020000"),        # a network card
            "0000-03-00.0": None,                          # an entry that cannot be read
        })
        assert devices.sysfs_display_vendors(root) == {"0x8086", "0x10de"}
        assert install_card.nvidia_on_pci(root) is True
        only_audio = _tree(os.path.join(d, "audio"), {"0000-01-00.1": ("0x10de", "0x040300")})
        assert devices.sysfs_display_vendors(only_audio) == set()
        assert install_card.nvidia_on_pci(only_audio) is False
        assert devices.sysfs_display_vendors(os.path.join(d, "absent")) is None
        assert install_card.nvidia_on_pci(os.path.join(d, "absent")) is False


def t03_gpu_process_mib_is_a_dict_of_ints_and_never_raises():
    got = devices.gpu_process_mib()
    assert isinstance(got, dict), got
    for pid, mib in got.items():
        assert type(pid) is int and type(mib) is int and pid >= 0 and mib >= 0, (pid, mib)
    if not WINDOWS:
        assert got == {}, "Linux: nvidia-smi gives the number"


def t04_the_instance_name_rule():
    adapter = "_luid_0x00000000_0x0001%s_phys_0"
    mib = 1024 * 1024
    got = devices.process_mib([
        ("pid_10200" + adapter % "aaaa", 3000 * mib + 5),
        ("pid_10200" + adapter % "bbbb", 500 * mib),             # a second adapter: summed
        ("pid_7" + adapter % "aaaa", 0),
        ("pid_x" + adapter % "aaaa", 9 * mib),                   # malformed: skipped
        ("garbage", 9 * mib), ("", 1), (None, 1),
        ("pid_8" + adapter % "aaaa", -5),                        # negative: skipped
        ("pid_9" + adapter % "aaaa", "12"),                      # not an integer: skipped
    ])
    assert got == {10200: 3500, 7: 0}, got
    assert devices.process_mib([]) == {}


TESTS = [t01_the_real_bus, t02_the_sysfs_reader_over_a_tree_the_test_writes,
         t03_gpu_process_mib_is_a_dict_of_ints_and_never_raises, t04_the_instance_name_rule]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
