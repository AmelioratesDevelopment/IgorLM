#!/usr/bin/env python3
"""Tests for igorlm/release/stage.py: download, hash and safe extraction (feature_release_updates
FR-7, NFR-2; Task 2.3).

  * T-15  a download whose sha256 is wrong, or which is longer than the manifest's size, fails
          before any extraction, and staging is cleaned;
  * T-16  safe_extract refuses `../x`, `/abs`, `C:\\x`, a backslash path, a symlink entry, a
          device entry, a duplicate name (also one differing only in case), an entry outside the
          single top folder, and a zip bomb past the cap; nothing is written outside staging;
  * EC-6  an archive with a valid sha256 but a zip-slip entry is refused at extraction;
  * EC-7  running out of room (the size cap) fails, staging is removed, current is untouched;
  * a good archive lands in versions/<v> with the top folder stripped and exec bits restored;
    an archive whose RELEASE.json names another version is refused; extraction never writes
    over (or deletes) a directory that already exists;
  * FR-5  the built-in channel token (tree.EMBEDDED_TOKEN) is extracted mode 0600 whatever its
    zip entry says.

Archives are real zips (the maintainer's archive.zip_bytes, or zipfile for crafted ones) served by
a real loopback server or read from disk.

Run: python3 tests/test_release_stage.py
"""
import hashlib
import io
import os
import stat
import sys
import tempfile
import warnings
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_client_fixture import (  # noqa: E402
    StaticServer,
    fake_complete_version,
    make_manifest,
    release_zip,
    tree_files,
)
from release_fixture import ROOT  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.release import channel, layout, stage, tree  # noqa: E402
from igorlm.release import manifest as mf  # noqa: E402
from tools.release.archive import zip_bytes  # noqa: E402

PREFIX = "igorlm-0.9.4"


def crafted(entries: list[tuple[str, bytes, int]]) -> bytes:
    """A zip whose entries are (name, data, unix mode incl. file type)."""
    buf = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(buf, "w") as z:
        warnings.simplefilter("ignore", UserWarning)          # duplicate names are the point
        for name, data, mode in entries:
            info = zipfile.ZipInfo("placeholder", date_time=(1980, 1, 1, 0, 0, 0))
            info.filename = name      # as given: ZipInfo(name) would cut it at a NUL, and on
            info.create_system = 3    # Windows turn each backslash into "/"
            info.external_attr = mode << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    return buf.getvalue()


REG = stat.S_IFREG | 0o644


def refused(fn, reason: str, *words: str) -> stage.StageError:
    try:
        fn()
    except stage.StageError as e:
        assert e.reason == reason, (e.reason, str(e))
        for w in words:
            assert w in str(e), (w, str(e))
        return e
    raise AssertionError(f"not refused; expected {reason}")


def everything_under(top: str) -> set[str]:
    out = set()
    for d, dirs, files in os.walk(top):
        for n in dirs + files:
            out.add(os.path.relpath(os.path.join(d, n), top))
    return out


def extract_refused(entries, reason: str, *words: str, max_total: int = 1 << 20) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        zpath = os.path.join(tmp, "a.zip")
        with open(zpath, "wb") as f:
            f.write(crafted(entries))
        dest = os.path.join(tmp, "staging", "x")
        refused(lambda: stage.safe_extract(zpath, dest, prefix=PREFIX, max_total=max_total),
                reason, *words)
        assert everything_under(tmp) <= {"a.zip", "staging"}, everything_under(tmp)


def t16_each_unsafe_entry_is_refused_and_nothing_escapes():
    good = (f"{PREFIX}/ok.txt", b"ok", REG)
    cases = [
        ([good, (f"{PREFIX}/../x", b"x", REG)], "unsafe", ".."),
        ([good, ("/abs", b"x", REG)], "unsafe", "/abs"),
        ([good, ("C:\\x", b"x", REG)], "unsafe", "C:"),
        ([good, (f"{PREFIX}/C:/x", b"x", REG)], "unsafe", "C:"),
        ([good, (f"{PREFIX}\\evil", b"x", REG)], "unsafe", "\\"),
        ([good, (f"{PREFIX}/sub\\..\\..\\evil", b"x", REG)], "unsafe", "backslash"),
        ([good, (f"{PREFIX}/ok.txt\0.exe", b"x", REG)], "unsafe", "NUL"),
        ([good, (f"{PREFIX}/link", b"/etc/passwd", stat.S_IFLNK | 0o777)], "unsafe", "symlink"),
        ([good, (f"{PREFIX}/dev", b"", stat.S_IFCHR | 0o644)], "unsafe", "not a regular file"),
        ([good, good], "unsafe", "duplicate"),
        ([good, (f"{PREFIX}/OK.txt", b"x", REG)], "unsafe", "duplicate"),
        ([(f"{PREFIX}/caf\u00e9", b"x", REG), (f"{PREFIX}/cafe\u0301", b"x", REG)], "unsafe",
         "duplicate"),
        ([good, ("other-top/x", b"x", REG)], "unsafe", PREFIX),
        ([(f"{PREFIX}/bomb", b"\0" * (2 << 20), REG)], "too-large", "cap"),
    ]
    for entries, reason, word in cases:
        extract_refused(entries, reason, word)


def _lie_about_sizes(data: bytes, size: int) -> bytes:
    """`data` with every entry's uncompressed size, in both the local and the central headers,
    rewritten to `size` (a bomb that declares itself small)."""
    out = bytearray(data)
    for sig, offset in ((b"PK\x03\x04", 22), (b"PK\x01\x02", 24)):
        at = out.find(sig)
        while at != -1:
            out[at + offset:at + offset + 4] = size.to_bytes(4, "little")
            at = out.find(sig, at + 4)
    return bytes(out)


def t16_a_zip_bomb_lying_about_its_size_is_stopped_while_reading():
    with tempfile.TemporaryDirectory() as tmp:
        data = _lie_about_sizes(crafted([(f"{PREFIX}/bomb", b"\0" * (2 << 20), REG)]), 10)
        zpath = os.path.join(tmp, "a.zip")
        with open(zpath, "wb") as f:
            f.write(data)
        dest = os.path.join(tmp, "staging", "x")
        e = refused(lambda: stage.safe_extract(zpath, dest, prefix=PREFIX, max_total=1 << 20),
                    "corrupt")
        assert "bomb" in str(e), str(e)
        assert not os.path.exists(dest)


def t_extraction_never_writes_over_an_existing_directory():
    with tempfile.TemporaryDirectory() as tmp:
        zpath = os.path.join(tmp, "a.zip")
        with open(zpath, "wb") as f:
            f.write(release_zip("0.9.4"))
        dest = os.path.join(tmp, "x")
        os.makedirs(dest)
        with open(os.path.join(dest, "precious"), "w") as f:
            f.write("keep")
        refused(lambda: stage.safe_extract(zpath, dest, prefix=PREFIX, max_total=1 << 20),
                "exists")
        assert os.listdir(dest) == ["precious"]


def t_a_good_archive_is_extracted_with_modes_and_without_the_top_folder():
    with tempfile.TemporaryDirectory() as tmp:
        zpath = os.path.join(tmp, "a.zip")
        with open(zpath, "wb") as f:
            f.write(release_zip("0.9.4"))
        dest = os.path.join(tmp, "x")
        names = stage.safe_extract(zpath, dest, prefix=PREFIX, max_total=1 << 20)
        assert "install.sh" in names and "RELEASE.json" in names, names
        assert os.path.isfile(os.path.join(dest, "igorlm", "release", "__init__.py"))
        if os.name != "nt":
            assert os.stat(os.path.join(dest, "install.sh")).st_mode & 0o777 == 0o755
            assert os.stat(os.path.join(dest, "RELEASE.json")).st_mode & 0o777 == 0o644


def fr5_the_built_in_token_is_extracted_owner_only():
    """Whatever mode its zip entry carries, the built-in channel token lands 0600 (POSIX)."""
    with tempfile.TemporaryDirectory() as tmp:
        zpath = os.path.join(tmp, "a.zip")
        with open(zpath, "wb") as f:
            f.write(release_zip("0.9.4", extra={tree.EMBEDDED_TOKEN: b"throwaway-token\n"}))
        dest = os.path.join(tmp, "x")
        names = stage.safe_extract(zpath, dest, prefix=PREFIX, max_total=1 << 20)
        assert tree.EMBEDDED_TOKEN in names, names
        if os.name != "nt":
            mode = os.stat(tree.embedded_token_path(dest)).st_mode & 0o777
            assert mode == 0o600, oct(mode)
            assert os.stat(os.path.join(dest, "RELEASE.json")).st_mode & 0o777 == 0o644


class Channel:
    """A static channel directory served over loopback, holding one archive."""

    def __init__(self, tmp: str, data: bytes, name: str = "igorlm-0.9.4.zip") -> None:
        self.dir = os.path.join(tmp, "chan")
        os.makedirs(self.dir)
        with open(os.path.join(self.dir, name), "wb") as f:
            f.write(data)
        self.srv = StaticServer(self.dir)
        self.cfg = channel.ChannelConfig(channel="pilot", url=self.srv.url + "/",
                                         source="static", token=None)
        self.manifest_url = self.srv.url + "/manifest.pilot.json"

    def stop(self) -> None:
        self.srv.stop()


def app(tmp: str) -> layout.Layout:
    lay = layout.Layout(os.path.join(tmp, "app"))
    fake_complete_version(lay.versions, "0.9.3")
    layout.switch(lay, "0.9.3")
    return lay


def staged(lay, ch, manifest_bytes, max_total=1 << 20):
    m = mf.parse(manifest_bytes)
    return stage.stage_version(lay, ch.cfg, m, ch.manifest_url, timeout=5, max_total=max_total)


def t15_a_wrong_sha256_or_an_oversize_download_fails_before_extraction():
    with tempfile.TemporaryDirectory() as tmp:
        data = release_zip("0.9.4")
        lay, ch = app(tmp), Channel(tmp, data)
        try:
            bad_sha = make_manifest("0.9.4", data, sha256=hashlib.sha256(b"other").hexdigest())
            refused(lambda: staged(lay, ch, bad_sha), "sha256")
            assert not os.path.exists(lay.staging) or os.listdir(lay.staging) == []
            short = make_manifest("0.9.4", data, size=len(data) - 1)
            refused(lambda: staged(lay, ch, short), "download")
            assert not os.path.exists(lay.staging) or os.listdir(lay.staging) == []
            assert not os.path.exists(lay.version_dir("0.9.4"))
            assert layout.current_version(lay) == "0.9.3"
        finally:
            ch.stop()


def t_a_good_download_lands_in_versions():
    with tempfile.TemporaryDirectory() as tmp:
        data = release_zip("0.9.4")
        lay, ch = app(tmp), Channel(tmp, data)
        try:
            vdir = staged(lay, ch, make_manifest("0.9.4", data))
            assert vdir == lay.version_dir("0.9.4")
            assert os.path.isfile(os.path.join(vdir, "RELEASE.json"))
            assert not os.path.exists(lay.staging) or os.listdir(lay.staging) == []
            assert layout.current_version(lay) == "0.9.3", "staging moved current"
            again = staged(lay, ch, make_manifest("0.9.4", data))     # a re-run replaces it
            assert again == vdir and os.path.isfile(os.path.join(vdir, "install.sh"))
        finally:
            ch.stop()


def ec6_a_valid_sha_with_a_zip_slip_entry_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        data = crafted([(f"{PREFIX}/RELEASE.json", b"{}", REG),
                        (f"{PREFIX}/../../evil", b"x", REG)])
        lay, ch = app(tmp), Channel(tmp, data)
        try:
            refused(lambda: staged(lay, ch, make_manifest("0.9.4", data)), "unsafe", "..")
            assert not os.path.exists(os.path.join(tmp, "evil"))
            assert not os.path.exists(os.path.join(lay.root, "evil"))
            assert not os.path.exists(lay.version_dir("0.9.4"))
        finally:
            ch.stop()


def ec7_running_out_of_room_cleans_staging_and_keeps_current():
    with tempfile.TemporaryDirectory() as tmp:
        data = release_zip("0.9.4", extra={"igorlm/big.bin": b"\0" * 300_000})
        lay, ch = app(tmp), Channel(tmp, data)
        try:
            refused(lambda: staged(lay, ch, make_manifest("0.9.4", data), max_total=100_000),
                    "too-large")
            assert not os.path.exists(lay.staging) or os.listdir(lay.staging) == []
            assert not os.path.exists(lay.version_dir("0.9.4"))
            assert layout.current_version(lay) == "0.9.3"
        finally:
            ch.stop()


def t_an_archive_for_another_version_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        files = tree_files("0.9.5")
        data = zip_bytes(files, PREFIX)                 # folder says 0.9.4, RELEASE.json 0.9.5
        lay, ch = app(tmp), Channel(tmp, data)
        try:
            refused(lambda: staged(lay, ch, make_manifest("0.9.4", data)), "mismatch", "0.9.5")
            assert not os.path.exists(lay.version_dir("0.9.4"))
        finally:
            ch.stop()


def t_staging_over_the_current_version_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        data = release_zip("0.9.3")
        lay, ch = app(tmp), Channel(tmp, data, name="igorlm-0.9.3.zip")
        try:
            refused(lambda: staged(lay, ch, make_manifest("0.9.3", data)), "current")
            assert os.path.isdir(os.path.join(lay.version_dir("0.9.3"), ".venv"))
        finally:
            ch.stop()


if __name__ == "__main__":
    fx.run([t16_each_unsafe_entry_is_refused_and_nothing_escapes,
            t16_a_zip_bomb_lying_about_its_size_is_stopped_while_reading,
            t_extraction_never_writes_over_an_existing_directory,
            t_a_good_archive_is_extracted_with_modes_and_without_the_top_folder,
            fr5_the_built_in_token_is_extracted_owner_only,
            t15_a_wrong_sha256_or_an_oversize_download_fails_before_extraction,
            t_a_good_download_lands_in_versions, ec6_a_valid_sha_with_a_zip_slip_entry_is_refused,
            ec7_running_out_of_room_cleans_staging_and_keeps_current,
            t_an_archive_for_another_version_is_refused,
            t_staging_over_the_current_version_is_refused])
