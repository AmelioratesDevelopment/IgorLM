#!/usr/bin/env python3
"""T-32 (feature_release_updates NFR-1, D-R7): nothing in the release client or the maintainer
tool elevates. A sweep of igorlm/release/ and tools/release/, and of Phase 3's files (the
installer: install.sh, install.cmd, igorlm/installer.py and its host half;
bin/igorlmctl and lib/ whole, the update job, the update source and the outcome vocabulary),
for sudo, pkexec, runas and `Start-Process -Verb` finds nothing.

Run: python3 tests/test_release_sweep.py
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_fixture import ROOT  # noqa: E402

PATTERN = re.compile(r"\b(sudo|pkexec|runas)\b|Start-Process\s+[^\n]*-Verb", re.IGNORECASE)
SWEPT = ("igorlm/release", "tools/release", "lib")
SWEPT_FILES = ("install.sh", "install.cmd", "igorlm/installer.py", "igorlm/hostos/install.py",
               "igorlm/legacy_tray.py", "bin/igorlmctl", "bin/igorlmctl.cmd", "igorlm/ctl.py",
               "igorlm/ctl_link.py", "igorlm/checkout.py", "igorlm/hostos/launchers.py",
               "igorlm/update_job.py", "igorlm/update_source.py", "igorlm/update_result.py")


def _swept() -> list[str]:
    paths = [os.path.join(ROOT, f) for f in SWEPT_FILES]
    for top in SWEPT:
        for d, _dirs, names in os.walk(os.path.join(ROOT, top)):
            paths += [os.path.join(d, n) for n in names
                      if n.endswith((".py", ".sh", ".ps1", ".cmd", ".txt", ".json"))]
    return paths


def t32_no_elevation_in_the_release_code():
    hits, files = [], 0
    for path in _swept():
        files += 1
        with open(path, encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                if PATTERN.search(line):
                    hits.append(f"{os.path.relpath(path, ROOT)}:{n}: {line.strip()}")
    assert files > 5, f"the sweep read only {files} files"
    assert not hits, "\n".join(hits)


if __name__ == "__main__":
    fx.run([t32_no_elevation_in_the_release_code])
