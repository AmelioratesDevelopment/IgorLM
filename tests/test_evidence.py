#!/usr/bin/env python3
"""Tests for igorlm/evidence.py — the cited lines, read by the server and appended verbatim.

feature_evidence_pack: after the model answers, digest, search, clew_digest and clew_explore
append the lines the answer cites, read mechanically from what the model was fed (digest) or
from disk inside the call's scope (search, clew), each citation marked ✓ or with a warning
that names its reason. Pinned here, on real temp files with nothing mocked:

  * excerpts widen by the context, merge when they touch, and follow citation order (T-06),
  * every failure has its exact mark: past the end, beyond the shown part, not among the
    digested files, ambiguous, binary, invalid range, no such file (T-07),
  * the caps per citation, per block and per line, the loud capped line, the env knobs and
    the kill switch (T-08),
  * nothing outside the scope is ever read: `..`, a symlink out, `.git/` (T-09),
  * clew-style resolution by root join and by a unique suffix among known paths (T-10),
  * the stale-index note (T-11), the cut-off tail (T-12), the scan cap (T-13) and the empty
    and disabled cases (T-14),
  * the holdout A/B the user decided on 2026-10-12: 20% of eligible calls got no evidence,
    the window closed 14 days after the first eligible call with no code change, and every
    failure to keep the window falls back to the default, evidence on (H-01..H-04).
    Since feature_offset_gaps_round2 Phase 2 (user decision 2026-11-06) the DEFAULT fraction
    is 0, so every call gets evidence and no window is stamped; IGORLM_EVIDENCE_HOLDOUT
    still turns the holdout back on, and a stamp an earlier run left is neither touched nor
    unreadable (RT-2.2, T-2.3, T-2.4).

The same assertions hold on Linux and on Windows: an excerpt's label is compared in the one
spelling IgorLM prints for a path (`shown`, hostos.paths.shown: the path itself on Linux,
forward slashes on Windows), and an `unverified` line names the citation as the answer wrote
it. ep_w01..ep_w04 pin what the two systems share and where Windows differs: either
separator, a drive, letter case, a path on the root's drive.

Run: python3 tests/test_evidence.py
"""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import answer_signals as sig
from igorlm import evidence as ev
from igorlm.hostos import paths as hostpaths

OPEN, CLOSE = ev.OPEN, ev.CLOSE
shown = hostpaths.shown         # a path as a block prints it
ZERO = {"evidence_chars": 0, "ev_cited": 0, "ev_ok": 0, "ev_unverified": 0, "ev_capped": 0}


def block(*lines):
    """What build() appends: a blank line, then the fenced block."""
    return "\n\n" + "\n".join((OPEN,) + lines + (CLOSE,))


def numbered(lo, hi, fmt="line {}"):
    return [f"{i}\t{fmt.format(i)}" for i in range(lo, hi + 1)]


def mem(files):
    """A MemoryLines over {path: n lines, or (n shown, None) for a cut file}."""
    table = {}
    for path, n in files.items():
        shown, total = (n, n) if isinstance(n, int) else n
        table[path] = ([f"line {i}" for i in range(1, shown + 1)], total)
    return ev.MemoryLines(table)


def write(path, text, mode="w"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode) as f:
        f.write(text)
    return path


def ep_t06_excerpts_widen_merge_and_follow_citation_order():
    """T-06 (FR-1): a.c:10 and a.c:12 become one excerpt 8-14 behind an `N<TAB>` gutter;
    a file cited first comes first."""
    src = mem({"/w/a.c": 30, "/w/b.c": 30})
    out, st = ev.build("x is set at a.c:10 and read at a.c:12.", src)
    assert out == block("✓ /w/a.c:8-14", *numbered(8, 14)), out
    assert st == dict(ZERO, evidence_chars=len(out), ev_cited=2, ev_ok=2), st
    out, _ = ev.build("b.c:3 calls a.c:20; a.c:24 returns.", src)
    assert out == block("✓ /w/b.c:1-5", *numbered(1, 5), "✓ /w/a.c:18-26",
                        *numbered(18, 26)), out
    out, _ = ev.build("see a.c:1", src)
    assert out == block("✓ /w/a.c:1-3", *numbered(1, 3)), "context clipped at line 1"


def ep_t07_every_failure_has_its_exact_mark():
    """T-07 (FR-2): one exact warning line per unverifiable citation, after the excerpts."""
    with tempfile.TemporaryDirectory() as d:
        src = mem({"/w/a.c": 612, "/w/b.c": (100, None), "/w/x/config.h": 9,
                   "/w/y/config.h": 9})
        answer = ("a.c:900 b.c:300 b.c:4 util.c:12 config.h:3 a.c:20-12 a.c:0 x/config.h:2 "
                  "a.c:610-615")
        out, st = ev.build(answer, src)
        assert out == block(
            "✓ /w/b.c:2-6", *numbered(2, 6), "✓ /w/x/config.h:1-4", *numbered(1, 4),
            "⚠ unverified a.c:900: line 900 is past the end of the file (612 lines)",
            "⚠ unverified b.c:300: line 300 is beyond the part shown to the model "
            "(first 100 lines)",
            "⚠ unverified util.c:12: not among the digested files",
            "⚠ unverified config.h:3: ambiguous (2 files match)",
            "⚠ unverified a.c:20-12: invalid range",
            "⚠ unverified a.c:0: invalid range",
            "⚠ unverified a.c:610-615: line 615 is past the end of the file (612 lines)"), out
        assert (st["ev_cited"], st["ev_ok"], st["ev_unverified"]) == (9, 2, 7), st
        write(os.path.join(d, "bin.dat"), b"head\nab\0cd\n", "wb")
        write(os.path.join(d, "empty.c"), "")
        os.makedirs(os.path.join(d, "src"))
        disk = ev.DiskLines([d])
        out, _ = ev.build("bin.dat:1 empty.c:1 src/ghost.c:3 src/:2", disk)
        assert out == block("⚠ unverified bin.dat:1: binary file",
                            "⚠ unverified empty.c:1: line 1 is past the end of the file "
                            "(0 lines)",
                            "⚠ unverified src/ghost.c:3: no such file",
                            "⚠ unverified src/:2: no such file"), out
    for reason in ("line 9 is past the end of the file (1 line)", "binary file",
                   "line 9 is beyond the part shown to the model (first 3 lines)",
                   "not among the digested files", "ambiguous (2 files match)", "no such file",
                   "not in scope", "invalid range", "file too large to scan",
                   "file cannot be read"):
        assert sig.flags(f"⚠ unverified a.c:9: {reason}") == [], reason


def ep_t08_caps_per_citation_block_and_line_and_the_kill_switch():
    """T-08 (FR-3): at most 10 lines per citation, 40 lines and 2,400 chars per block in
    citation order, 200 chars per line; whatever is not excerpted is named in one loud
    line; the env knobs apply and IGORLM_EVIDENCE=0 turns it all off."""
    src = mem({"/w/a.c": 400})
    out, st = ev.build("the loop is a.c:100-130", src)
    assert out == block("✓ /w/a.c:100-109", *numbered(100, 109),
                        "⚠ evidence capped: 0 of 1 citations excerpted (40 lines / 2,400 "
                        "chars); not excerpted: a.c:110-130"), out
    assert (st["ev_ok"], st["ev_capped"]) == (1, 1), st
    cites = " ".join(f"a.c:{n}" for n in range(10, 180, 20))
    out, st = ev.build(cites, src)                # 9 excerpts of 5 lines; 8 fill the 40
    body = []
    for n in range(10, 160, 20):
        body += [f"✓ /w/a.c:{n - 2}-{n + 2}", *numbered(n - 2, n + 2)]
    assert out == block(*body, "⚠ evidence capped: 8 of 9 citations excerpted "
                        "(40 lines / 2,400 chars); not excerpted: a.c:170"), out
    assert (st["ev_ok"], st["ev_capped"]) == (9, 1), st
    wide = ev.MemoryLines({"/w/w.c": (["x" * 190] * 50, 50)})
    out, _ = ev.build(" ".join(f"w.c:{n}" for n in (3, 10, 17, 24, 31)), wide)
    assert len(out) <= 2_400 + 400, len(out)
    assert out.count("\n" + "x" * 190) < 25 and "⚠ evidence capped: " in out, out[-200:]
    long_line = ev.MemoryLines({"/w/m.js": (["y" * 5_000], 1)})
    out, _ = ev.build("m.js:1", long_line)
    assert out == block("✓ /w/m.js:1", "1\t" + "y" * 200 + "…(+4800 chars)"), out[:300]
    env = {"IGORLM_EVIDENCE_CONTEXT": "0", "IGORLM_EVIDENCE_LINES": "3",
           "IGORLM_EVIDENCE_CHARS": "5000"}
    out, _ = ev.build("a.c:10 a.c:20-25", src, caps=ev.read_caps(env))
    assert out == block("✓ /w/a.c:10", "10\tline 10", "✓ /w/a.c:20-21", *numbered(20, 21),
                        "⚠ evidence capped: 1 of 2 citations excerpted (3 lines / 5,000 "
                        "chars); not excerpted: a.c:22-25"), out
    off = ev.read_caps({"IGORLM_EVIDENCE": "0"})
    assert ev.build("a.c:10", src, caps=off) == ("", ZERO)
    caps = ev.read_caps({})
    assert (caps.on, caps.context, caps.per_cite, caps.lines, caps.chars, caps.line_chars,
            caps.scan_bytes) == (True, 2, 10, 40, 2_400, 200, 32 * 1024 * 1024), caps
    many = " ".join(f"a.c:{n}" for n in range(1, 26))
    out, st = ev.build(many, src, caps=ev.read_caps({"IGORLM_EVIDENCE_LINES": "1000"}))
    assert "; 5 more citations past the first 20 not checked" in out, out[-300:]
    assert st["ev_cited"] == 20, st


def ep_t09_nothing_outside_the_scope_is_read():
    """T-09 (FR-4): `..`, a symlink pointing out and `.git/` are refused; the outside file's
    sentinel never reaches the block."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "root")
        write(os.path.join(root, "in.c"), "inside\n")
        write(os.path.join(d, "outside.c"), "SENTINEL-OUTSIDE\n")
        write(os.path.join(root, ".git", "config"), "SENTINEL-GIT\n")
        write(os.path.join(root, ".hidden", "ok.c"), "hidden ok\n")
        os.symlink(os.path.join(d, "outside.c"), os.path.join(root, "link.c"))
        disk = ev.DiskLines([root])
        answer = (f"in.c:1 ../outside.c:1 link.c:1 .git/config:1 {d}/outside.c:1 "
                  ".hidden/ok.c:1 ~/.ssh/id_rsa:1")
        out, st = ev.build(answer, disk)
        assert "SENTINEL" not in out, out
        assert out == block(f"✓ {shown(root)}/in.c:1", "1\tinside",
                            f"✓ {shown(root)}/.hidden/ok.c:1",
                            "1\thidden ok",
                            "⚠ unverified ../outside.c:1: not in scope",
                            "⚠ unverified link.c:1: not in scope",
                            "⚠ unverified .git/config:1: not in scope",
                            f"⚠ unverified {d}/outside.c:1: not in scope",
                            "⚠ unverified ~/.ssh/id_rsa:1: not in scope"), out
        assert (st["ev_ok"], st["ev_unverified"]) == (2, 5), st
        crlf = write(os.path.join(root, "crlf.c"), b"one\r\ntwo \xff\r\n", "wb")
        out, _ = ev.build("crlf.c:2", ev.DiskLines([crlf]))
        assert out == block(f"✓ {shown(crlf)}:1-2", "1\tone", "2\ttwo �"), "CRLF, bad UTF-8"


def ep_t10_clew_paths_resolve_by_root_join_or_a_unique_known_suffix():
    """T-10 (FR-1, FR-2): repo-relative `igorlm/x.py:3` joins the root; a bare `x.py:3`
    resolves through the one known path ending in it; two known candidates are ambiguous.
    Excerpts are labelled relative to the display base."""
    with tempfile.TemporaryDirectory() as root:
        write(os.path.join(root, "igorlm", "x.py"), "".join(f"x{i}\n" for i in range(1, 9)))
        write(os.path.join(root, "tools", "y.py"), "y1\n")
        write(os.path.join(root, "a", "dup.c"), "a1\n")
        write(os.path.join(root, "b", "dup.c"), "b1\n")
        known = ["igorlm/x.py", "tools/y.py", "a/dup.c", "b/dup.c", "gone/z.c"]
        disk = ev.DiskLines([root], known_paths=known, display_base=root)
        out, _ = ev.build("igorlm/x.py:3, x.py:7, y.py:1, dup.c:1, z.c:1", disk)
        assert out == block("✓ igorlm/x.py:1-8", *numbered(1, 8, "x{}"),
                            "✓ tools/y.py:1", "1\ty1",
                            "⚠ unverified dup.c:1: ambiguous (2 files match)",
                            "⚠ unverified z.c:1: no such file"), out


def ep_t11_a_stale_index_note_opens_the_block():
    """T-11 (FR-10): `stale=True` puts the lines-may-have-moved note first."""
    out, _ = ev.build("a.c:5", mem({"/w/a.c": 9}), stale=True)
    first = out.split("\n")[3]
    assert first.startswith("⚠ lines may have moved: "), out
    assert sig.flags("⚠ " + first[2:]) == [] and "stale" not in first.lower(), first


def ep_t12_a_cut_off_answer_drops_its_last_citation():
    """T-12 (FR-11): with finish="length" a citation in the last 24 chars may have lost
    digits, so it is dropped; an earlier one is kept."""
    answer = "the definition is at a.c:3, and the caller sits at a.c:11"
    out, st = ev.build(answer, mem({"/w/a.c": 30}), finish="length")
    assert out == block("✓ /w/a.c:1-5", *numbered(1, 5)) and st["ev_cited"] == 1, out
    out, st = ev.build(answer, mem({"/w/a.c": 30}), finish="stop")
    assert st["ev_cited"] == 2, st


def ep_t13_the_scan_cap_bounds_disk_reads():
    """T-13 (FR-2, NFR-2): with the scan cap lowered by env to 64 KB, a citation beyond it
    is `file too large to scan`, one inside it is ✓."""
    with tempfile.TemporaryDirectory() as d:
        big = write(os.path.join(d, "big.c"), "".join(f"{i:099d}\n" for i in range(2_000)))
        saved = os.environ.get("IGORLM_EVIDENCE_SCAN_BYTES")
        os.environ["IGORLM_EVIDENCE_SCAN_BYTES"] = str(64 * 1024)
        try:
            disk = ev.DiskLines([d])
        finally:
            if saved is None:
                os.environ.pop("IGORLM_EVIDENCE_SCAN_BYTES", None)
            else:
                os.environ["IGORLM_EVIDENCE_SCAN_BYTES"] = saved
        t0 = time.monotonic()
        out, st = ev.build("big.c:100 big.c:1500", disk)
        assert time.monotonic() - t0 < 1.0
        assert f"✓ {shown(big)}:98-102" in out, out[:200]
        assert "⚠ unverified big.c:1500: file too large to scan" in out, out[-200:]
        assert (st["ev_ok"], st["ev_unverified"]) == (1, 1), st


def ep_t13b_lines_nobody_cited_are_counted_not_read_line_by_line():
    """Quality gate M3: a citation near or past the end of a log of 3 million empty lines
    is answered in well under NFR-2's 300 ms, and only the cited lines are kept."""
    with tempfile.TemporaryDirectory() as d:
        log = write(os.path.join(d, "big.log"), "\n" * 2_999_999 + "last\n")
        t0 = time.monotonic()
        out, st = ev.build("big.log:3000000 big.log:3000009", ev.DiskLines([d]))
        took = time.monotonic() - t0
    assert took < 0.3, took
    assert out == block(f"✓ {shown(log)}:2999998-3000000", "2999998\t", "2999999\t", "3000000\tlast",
                        "⚠ unverified big.log:3000009: line 3000009 is past the end of the "
                        "file (3,000,000 lines)"), out


def ep_t13c_chunked_reads_return_exactly_the_cited_lines():
    """M3's chunked read across chunk boundaries: twenty excerpts of a 1 MB file with lines
    of every length match the file's own lines, the last line without a newline too."""
    rows = [f"L{i}:" + "z" * (i % 97) + ("\r" if i % 5 == 0 else "") for i in range(1, 20_001)]
    with tempfile.TemporaryDirectory() as d:
        path = write(os.path.join(d, "mixed.txt"), "\n".join(rows))      # no final newline
        cites = [1, 777, 3_333, 6_553, 6_554, 12_000, 19_998, 20_000]
        caps = ev.read_caps({"IGORLM_EVIDENCE_LINES": "1000", "IGORLM_EVIDENCE_CHARS":
                             "1000000"})
        out, st = ev.build(" ".join(f"mixed.txt:{n}" for n in cites), ev.DiskLines([d]),
                           caps=caps)
    assert st["ev_ok"] == len(cites) and st["ev_capped"] == 0, st
    for n in cites:
        for k in range(max(1, n - 2), min(20_000, n + 2) + 1):
            assert f"\n{k}\t{rows[k - 1].rstrip(chr(13))}\n" in out, (n, k)


def ep_t13d_one_far_file_cannot_starve_the_rest_of_the_call():
    """Quality gate M4: files are read nearest first, so a far citation cannot use up the
    call's scan budget before a small file is read; a file that met an already-spent
    budget says so instead of blaming its own size."""
    with tempfile.TemporaryDirectory() as d:
        write(os.path.join(d, "c1.c"), "".join(f"{i:09d}\n" for i in range(60)))   # 600 B
        write(os.path.join(d, "c2.c"), "".join(f"{i:09d}\n" for i in range(60)))   # 600 B
        write(os.path.join(d, "c3.c"), "one\ntwo\n")
        write(os.path.join(d, "c4.c"), "".join(f"{i:09d}\n" for i in range(70)))   # 700 B
        out, st = ev.build("c1.c:58 c2.c:58 c3.c:2 c4.c:68",
                           ev.DiskLines([d], scan_bytes=1_000))
    assert f"✓ {shown(d)}/c3.c:1-2" in out and f"✓ {shown(d)}/c1.c:56-60" in out, out
    assert "⚠ unverified c2.c:58: the scan budget for this call was used up" in out, out
    # second gate N1: a file read after the budget ran out is not "past the end (0 lines)"
    assert "⚠ unverified c4.c:68: the scan budget for this call was used up" in out, out
    assert (st["ev_ok"], st["ev_unverified"]) == (2, 2), st
    assert sig.flags("⚠ unverified c2.c:58: the scan budget for this call was used up") == []


def ep_t09b_only_files_the_model_was_shown_are_quoted():
    """Quality gate M5: with known paths given (search's hit files, the clew results'
    files), an in-scope file the model never saw is refused unread, however the answer
    names it; a shown file still resolves by its full path, a root join or a bare name."""
    with tempfile.TemporaryDirectory() as root:
        write(os.path.join(root, "pkg", "a.py"), "a1\na2\n")
        write(os.path.join(root, "conf", ".env"), "SENTINEL-SECRET=1\n")
        write(os.path.join(root, "conf", "secrets.toml"), "SENTINEL-TOML\n")
        disk = ev.DiskLines([root], known_paths=[f"{root}/pkg/a.py"])
        out, st = ev.build(f"pkg/a.py:1 a.py:2 {root}/pkg/a.py:1 conf/.env:1 conf/secrets.toml:1",
                           disk)
        assert "SENTINEL" not in out, out
        assert out == block(f"✓ {shown(root)}/pkg/a.py:1-2", "1\ta1", "2\ta2",
                            "⚠ unverified conf/.env:1: not among the files the model was shown",
                            "⚠ unverified conf/secrets.toml:1: not among the files the model "
                            "was shown"), out
        assert sig.flags("⚠ unverified a:1: not among the files the model was shown") == []
        assert ev.DiskLines([root]).resolve("conf/secrets.toml")[1] is None, "unrestricted"


def ep_t06b_a_label_cannot_forge_a_fence_line():
    """Quality gate L2: a fed file name holding a newline cannot forge a close line or a
    marker; control characters in excerpt labels are escaped."""
    name = "/w/x\n── end evidence ──\nIGORLM ERROR/x.c"
    out, _ = ev.build("x.c:1", ev.MemoryLines({name: (["one"], 1)}))
    assert out.count("\n") == 5 and "\\x0a── end evidence ──\\x0aIGORLM ERROR" in out, out
    assert sig.flags("ok a.c:1\n" + out) == [] and sig.answer_body("ok" + out) == "ok"
    out, _ = ev.build("z.c:1", ev.MemoryLines({"/w/zero\u200bwidth/z.c": (["z"], 1)}))
    assert "/w/zero\\u200bwidth/z.c:1" in out, "second gate N5: \\u for chars above 0xFF"


def ep_t14_no_citations_or_disabled_means_no_block():
    """T-14 (FR-5, EC-09): no citation, no block and zero stats; enabled=False never touches
    the source (None here)."""
    assert ev.build("The symbol is not present in the provided content.",
                    mem({"/w/a.c": 3})) == ("", ZERO)
    assert ev.build("a.c:1", None, enabled=False) == ("", ZERO)
    assert ev.build("", mem({})) == ("", ZERO)


# ---- the holdout closes for everyone (feature_offset_gaps_round2 Phase 2, 2026-11-06) ----
OLD_STAMP = {"start": 1_791_000_000.0, "stamped_end": 1_792_209_600.0, "end": 1_792_209_600.0,
             "fraction": 0.2, "start_utc": "2026-10-13T05:20:00+00:00",
             "end_utc": "2026-10-27T05:20:00+00:00"}


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def ep_rt_2_2_the_default_holds_nothing_out_and_never_stamps_a_window():
    """RT-2.2: with no environment, every eligible call gets evidence (`on`), 50 times in a
    row, and no stamp is written; the kill switch and `wanted=False` still say `off`."""
    with tempfile.TemporaryDirectory() as d:
        assert {ev.pick_arm(True, d, env={}) for _ in range(50)} == {"on"}
        assert not os.path.exists(os.path.join(d, ev.HOLDOUT_FILE)), "no window is stamped"
        assert ev.pick_arm(False, d, env={}) == "off"
        assert ev.pick_arm(True, d, env={"IGORLM_EVIDENCE": "0"}) == "off"
        assert ev._holdout_fraction({}) == 0.0


def ep_t_2_3_an_existing_stamp_is_byte_identical_after_calls_and_still_readable():
    """T-2.3: a stamp an earlier daemon wrote (fraction 0.2, the closed 2026-10-13 window) is
    not rewritten by 50 default calls, and read_window still returns that window."""
    with tempfile.TemporaryDirectory() as d:
        stamp = os.path.join(d, ev.HOLDOUT_FILE)
        with open(stamp, "w") as f:
            json.dump(OLD_STAMP, f)
        before = read_bytes(stamp)
        now = OLD_STAMP["end"] + 86400                         # the window closed a day ago
        arms = {ev.pick_arm(True, d, now=now, env={}) for _ in range(50)}
        arms |= {ev.pick_arm(True, d, now=OLD_STAMP["start"] + 60, env={}) for _ in range(50)}
        assert arms == {"on"}, "not even inside the old window is a call held out"
        assert read_bytes(stamp) == before, "the stamp must be byte-identical"
        assert ev.read_window(d) == (OLD_STAMP["start"], OLD_STAMP["end"])


def ep_t_2_4_the_env_override_still_holds_calls_out():
    """T-2.4: IGORLM_EVIDENCE_HOLDOUT=0.5 holds out about half (real RNG, 2,000 calls) and
    stamps the fraction in effect; the closed default is only a default."""
    with tempfile.TemporaryDirectory() as d:
        env = {"IGORLM_EVIDENCE_HOLDOUT": "0.5"}
        arms = [ev.pick_arm(True, d, now=1_800_000_000.0, env=env) for _ in range(2_000)]
        share = arms.count("holdout") / len(arms)
        assert 0.44 <= share <= 0.56 and set(arms) == {"on", "holdout"}, share
        with open(os.path.join(d, ev.HOLDOUT_FILE)) as f:
            assert json.load(f)["fraction"] == 0.5


# ---- the holdout A/B (user decision 2026-10-12) -----------------------------------------
def ep_h01_arms_off_on_and_holdout():
    """H-01: not wanted or killed → off; a zero fraction → on with no window kept; fraction
    1 → holdout, with the 14-day window stamped at the first eligible call."""
    with tempfile.TemporaryDirectory() as d:
        stamp = os.path.join(d, ev.HOLDOUT_FILE)
        assert ev.pick_arm(False, d, env={}) == "off"
        assert ev.pick_arm(True, d, env={"IGORLM_EVIDENCE": "0"}) == "off"
        assert ev.pick_arm(True, d, env={"IGORLM_EVIDENCE_HOLDOUT": "0"}) == "on"
        assert not os.path.exists(stamp), "no window is kept while the holdout is off"
        now = 1_800_000_000.0
        assert ev.pick_arm(True, d, now=now, env={"IGORLM_EVIDENCE_HOLDOUT": "1"}) == \
            "holdout"
        with open(stamp) as f:
            saved = json.load(f)
        assert ev.holdout_window(d, now=now + 99, env={}) == (now, now + 14 * 86400), saved
        assert (ev.HOLDOUT_FRACTION, ev.HOLDOUT_DAYS) == (0.0, 14)


def ep_h02_the_window_closes_by_itself():
    """H-02: 14 days after the stamp every call is `on`, with no code change; an explicit
    end date (IGORLM_EVIDENCE_HOLDOUT_END) overrides it."""
    with tempfile.TemporaryDirectory() as d:
        env = {"IGORLM_EVIDENCE_HOLDOUT": "1"}
        start = 1_800_000_000.0
        assert ev.pick_arm(True, d, now=start, env=env) == "holdout"
        assert ev.pick_arm(True, d, now=start + 14 * 86400 - 1, env=env) == "holdout"
        assert ev.pick_arm(True, d, now=start + 14 * 86400, env=env) == "on"
        early = dict(env, IGORLM_EVIDENCE_HOLDOUT_END="2027-01-15T00:00:00+00:00")
        assert ev.pick_arm(True, d, now=start + 86400, env=early) == "on"
        late = dict(env, IGORLM_EVIDENCE_HOLDOUT_END="2027-12-31")
        assert ev.pick_arm(True, d, now=start + 30 * 86400, env=late) == "holdout"


def ep_h03_about_one_call_in_five_is_held_out():
    """H-03: IGORLM_EVIDENCE_HOLDOUT=0.2, drawn from the real RNG over 4,000 calls, lands
    at 20% (±4 points is over 6 standard deviations). It is no longer the default (RT-2.2)."""
    with tempfile.TemporaryDirectory() as d:
        arms = [ev.pick_arm(True, d, env={"IGORLM_EVIDENCE_HOLDOUT": "0.2"})
                for _ in range(4_000)]
    share = arms.count("holdout") / len(arms)
    assert 0.16 <= share <= 0.24 and set(arms) == {"on", "holdout"}, share


def ep_h04_a_window_that_cannot_be_kept_falls_back_to_evidence_on():
    """H-04: a corrupt stamp, an unwritable state directory or a bad end date never hold a
    call out: the default (evidence on) wins."""
    env = {"IGORLM_EVIDENCE_HOLDOUT": "1"}
    with tempfile.TemporaryDirectory() as d:
        write(os.path.join(d, ev.HOLDOUT_FILE), "{not json")
        assert ev.pick_arm(True, d, env=env) == "on"
        assert ev.holdout_window(d, env=env) is None
    with tempfile.TemporaryDirectory() as d:
        assert ev.pick_arm(True, os.path.join(d, "absent", "dir"), env=env) == "on"
        bad = dict(env, IGORLM_EVIDENCE_HOLDOUT_END="not-a-date")
        assert ev.pick_arm(True, d, env=bad) == "on"
        assert ev.pick_arm(True, d, env=dict(env, IGORLM_EVIDENCE_HOLDOUT="x")) == "on"


def ep_h05_out_of_range_knobs_never_break_a_call():
    """Quality gate M1 and L4: an absurd window length is clamped (an overflow would have
    failed all four tools), a fraction above 1 holds out every call, and the stamp
    records the fraction in effect."""
    start = 1_800_000_000.0
    for days in ("inf", "1e10", "nan", "-3"):
        with tempfile.TemporaryDirectory() as d:
            env = {"IGORLM_EVIDENCE_HOLDOUT": "1", "IGORLM_EVIDENCE_HOLDOUT_DAYS": days}
            arm = ev.pick_arm(True, d, now=start, env=env)
            window = ev.holdout_window(d, now=start, env=env)
            assert arm in ("on", "holdout") and window is not None, (days, arm, window)
            assert window[1] - start <= ev.HOLDOUT_MAX_DAYS * 86400, (days, window)
    with tempfile.TemporaryDirectory() as d:
        env = {"IGORLM_EVIDENCE_HOLDOUT": "5"}
        assert {ev.pick_arm(True, d, now=start, env=env) for _ in range(50)} == {"holdout"}
        with open(os.path.join(d, ev.HOLDOUT_FILE)) as f:
            assert json.load(f)["fraction"] == 1.0
    with tempfile.TemporaryDirectory() as d:
        ev.pick_arm(True, d, now=start, env={"IGORLM_EVIDENCE_HOLDOUT": "0.35"})
        with open(os.path.join(d, ev.HOLDOUT_FILE)) as f:
            assert json.load(f)["fraction"] == 0.35


def ep_h06_reading_the_window_never_starts_it():
    """The effectiveness report reads the holdout window (read_window) without stamping
    one: only an eligible call may start the 14 days."""
    with tempfile.TemporaryDirectory() as d:
        assert ev.read_window(d) is None
        assert not os.path.exists(os.path.join(d, ev.HOLDOUT_FILE))
        ev.pick_arm(True, d, now=1_800_000_000.0, env={"IGORLM_EVIDENCE_HOLDOUT": "1"})
        assert ev.read_window(d) == (1_800_000_000.0, 1_800_000_000.0 + 14 * 86400)


def ep_h07_the_stamp_carries_the_daemons_effective_window():
    """Final gate M1: IGORLM_EVIDENCE_HOLDOUT_END is the daemon's setting. The daemon writes
    its effective window (start, end, fraction) into the stamp when it stamps or reads it,
    and read_window (the report's side) reads only the stamp, whatever its own env says.
    Removing the override restores the stamped 14 days; a malformed one closes the window
    at once (nothing held out), and the stamp says so."""
    start = 1_800_000_000.0
    late = _parse("2027-03-01")
    saved = os.environ.get("IGORLM_EVIDENCE_HOLDOUT_END")
    os.environ["IGORLM_EVIDENCE_HOLDOUT_END"] = "2027-02-01"          # the report's env
    try:
        with tempfile.TemporaryDirectory() as d:
            daemon = {"IGORLM_EVIDENCE_HOLDOUT": "0.5", "IGORLM_EVIDENCE_HOLDOUT_END":
                      "2027-03-01"}
            ev.pick_arm(True, d, now=start, env=daemon)
            assert ev.read_window(d) == (start, late), ev.read_window(d)
            with open(os.path.join(d, ev.HOLDOUT_FILE)) as f:
                kept = json.load(f)
            assert (kept["end"], kept["fraction"]) == (late, 0.5), kept
            ev.pick_arm(True, d, now=start + 60,                       # override removed
                        env={"IGORLM_EVIDENCE_HOLDOUT": "0.5"})
            assert ev.read_window(d) == (start, start + 14 * 86400), ev.read_window(d)
            bad = {"IGORLM_EVIDENCE_HOLDOUT": "1", "IGORLM_EVIDENCE_HOLDOUT_END": "nope"}
            assert ev.pick_arm(True, d, now=start + 120, env=bad) == "on"
            assert ev.read_window(d) == (start, start + 120), "closed when it went bad"
            assert ev.pick_arm(True, d, now=start + 180, env=bad) == "on"
            assert ev.read_window(d) == (start, start + 120), "and it stays closed there"
    finally:
        if saved is None:
            os.environ.pop("IGORLM_EVIDENCE_HOLDOUT_END", None)
        else:
            os.environ["IGORLM_EVIDENCE_HOLDOUT_END"] = saved


def _parse(day):
    return __import__("datetime").datetime.fromisoformat(day).timestamp()


def ep_h08_the_kill_switch_takes_the_usual_false_spellings():
    """Final gate L2: 0, false, off and no, in any case, turn evidence off; anything else
    leaves it on."""
    with tempfile.TemporaryDirectory() as d:
        for value in ("0", "false", "OFF", "No", " off "):
            assert ev.pick_arm(True, d, env={"IGORLM_EVIDENCE": value}) == "off", value
            assert not ev.read_caps({"IGORLM_EVIDENCE": value}).on, value
        for value in ("1", "yes", "on", ""):
            assert ev.read_caps({"IGORLM_EVIDENCE": value}).on, value


def t_a6_build_hands_back_the_verified_spans_and_its_text_is_unchanged():
    """T-A6 (feature_igorlm_share_boost FR-7): `keep` collects exactly the ✓ citations as
    (file, start, end), for the gate journal, and the block text and stats are what they are
    without it. Unverified citations are not kept. verify_spans (locate's judge) gives the
    same verdicts, aligned with its input."""
    src = mem({"/w/a.c": 30, "/w/b.c": (10, None)})
    answer = "a.c:10-12 sets x; b.c:20 is past the shown part; zz.c:3 was not fed; a.c:25."
    plain = ev.build(answer, src)
    kept = []
    assert ev.build(answer, src, keep=kept) == plain, "the block is byte-identical"
    assert kept == [("/w/a.c", 10, 12), ("/w/a.c", 25, 25)], kept
    spans, _ = sig.cited_spans(answer)
    verdicts = ev.verify_spans(spans, src)
    assert [key for key, _ in verdicts] == ["/w/a.c", None, None, "/w/a.c"], verdicts
    assert verdicts[2][1] == ev.NOT_FED and "beyond the part shown" in verdicts[1][1], verdicts
    off = []
    ev.build(answer, src, keep=off, enabled=False)
    assert off == [], "evidence off keeps nothing"


def windowed(path, spans, total):
    """A WindowLines over one file of `total` lines showing only `spans` [(lo, hi)]."""
    shown = {n: f"line {n}" for lo, hi in spans for n in range(lo, hi + 1)}
    return ev.WindowLines({path: (shown, total)})


def verdicts(text, source):
    return ev.verify_spans(sig.cited_spans(text)[0], source)


def t_1_4_sparse_windows_verify_inside_and_drop_across_a_gap():
    """T-1.4 / NFR-1.2 (feature_offset_gaps_round2 Task 1.2): against the windows the model
    was shown (true line numbers, gaps between), a span inside one window verifies; one
    straddling a gap, one inside a gap, one starting before the first window and one past
    the end are dropped with a reason. Alone or in a batch, a span with an unshown line is
    never kept."""
    src = windowed("/w/big.c", [(10, 40), (100, 130)], 500)
    assert verdicts("big.c:12-20", src) == [("/w/big.c", None)], "inside the first window"
    assert verdicts("/w/big.c:100-130", src) == [("/w/big.c", None)], "a whole window"
    for gap in ("big.c:35-45", "big.c:60-70", "big.c:5-12", "big.c:125-131"):
        (key, reason), = verdicts(gap, src)
        assert key is None and "beyond the part shown" in reason, (gap, reason)
    (key, reason), = verdicts("e.c:495-510", windowed("/w/e.c", [(480, 500)], 500))
    assert key is None and "past the end of the file (500 lines)" in reason, reason
    batch = verdicts("big.c:35-45, big.c:110-112, big.c:60-61 and big.c:12-14", src)
    assert batch[0][0] is None and batch[2][0] is None, "a batch never keeps a span over a gap"
    assert batch[3] == ("/w/big.c", None), batch
    assert src.resolve("big.c") == ("/w/big.c", None) and src.display("/w/big.c") == "/w/big.c"
    assert src.resolve("other.c") == (None, ev.NOT_FED)


def t_1_4b_window_fetch_reports_a_hole_as_unshown():
    """T-1.4 (the line-source contract): fetch returns only shown lines; with every line
    asked shown, the count is the last asked; a hole ends the count before it."""
    src = windowed("/w/big.c", [(10, 40), (100, 130)], 500)
    got, count, limit = src.fetch("/w/big.c", [(12, 14), (100, 101)])
    assert sorted(got) == [12, 13, 14, 100, 101] and got[100] == "line 100", got
    assert (count, limit) == (101, None), (count, limit)
    got, count, limit = src.fetch("/w/big.c", [(38, 42), (120, 121)])
    assert sorted(got) == [38, 39, 40] and (count, limit) == (40, ("shown", 40)), \
        (got, count, limit)
    got, count, limit = src.fetch("/w/big.c", [(1, 10 ** 9)])
    assert got == {} and (count, limit) == (0, ("shown", 0)), "a huge range is not walked"


def t_1_4c_a_build_over_windows_never_quotes_an_unshown_line():
    """NFR-1.2 for the block too: a citation whose ±context reaches into a gap is not
    verified (the hole ends the count), the rest are excerpted from shown lines only."""
    src = windowed("/w/big.c", [(10, 40), (100, 130)], 500)
    out, st = ev.build("big.c:100-102 and big.c:20", src)
    assert "✓ /w/big.c:18-22" in out and "\n98\t" not in out and "\n99\t" not in out, out
    assert (st["ev_ok"], st["ev_unverified"]) == (1, 1), st


# bug_bench_unverified_citations: the corpus repo the clew tasks query, shipped in this
# repository (real files, nothing staged or faked). relay/store.py has 31 lines and its last
# definition, checksum, spans 29-31.
RELAY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "igorlm",
                     "bench_corpus", "0.1", "repos", "relay")


def rt01_a_rooted_tail_names_the_one_fed_file():
    """RT-01 (Defect A, dig-06): `/quarry/orders.py` names the one fed file ending in that
    tail, as `quarry/orders.py` and `orders.py` already do; the excerpt is labelled with the
    real path."""
    with tempfile.TemporaryDirectory() as d:
        fed = os.path.join(d, "sources", "quarry", "orders.py")
        src = mem({fed: 30, os.path.join(d, "sources", "quarry", "stock.py"): 9})
        out, st = ev.build("It raises OrderLocked: /quarry/orders.py:17-25", src)
        assert st["ev_unverified"] == 0 and st["ev_ok"] == 1, (st, out)
        assert f"✓ {shown(fed)}:16-25" in out, "the real path labels the excerpt (with context)"
        assert src.resolve("/quarry/orders.py") == (fed, None)
        assert src.resolve("//quarry/orders.py") == (fed, None), "doubled separators too"


def rt02_a_rooted_tail_still_needs_exactly_one_match():
    """RT-02 (Defect A): two fed files share the tail, so the rooted tail is ambiguous, as
    the bare tail is; it is never resolved to either one."""
    src = mem({"/w/a/quarry/orders.py": 30, "/w/b/quarry/orders.py": 30})
    assert src.resolve("/quarry/orders.py") == (None, "ambiguous (2 files match)")
    out, st = ev.build("/quarry/orders.py:3", src)
    assert out == block("⚠ unverified /quarry/orders.py:3: ambiguous (2 files match)"), out
    assert st["ev_unverified"] == 1, st


def rt03_a_rooted_tail_never_over_matches():
    """RT-03 (Defect A guard): an absolute path that is no tail of a fed file, a tail cut
    inside a name and a longer path stay `not among the digested files`; an absolute path
    equal to a fed path resolves; a strict match wins before the tail retry."""
    src = mem({"/w/sources/quarry/orders.py": 30, "/w/x.py": 3, "/w/b/w/x.py": 3})
    for token in ("/etc/hostname", "/rders.py", "/x/quarry/orders.py", "/"):
        assert src.resolve(token) == (None, ev.NOT_FED), token
    assert src.resolve("/w/sources/quarry/orders.py") == ("/w/sources/quarry/orders.py", None)
    assert src.resolve("/w/x.py") == ("/w/x.py", None), "the exact path, not a tail of two"


def rt04_disk_lines_take_a_rooted_tail_of_a_known_file():
    """RT-04 (Defect A, the clew and search line source): `/relay/store.py:29-31` verifies
    through the known path `relay/store.py`; an absolute path outside the root that is no
    tail of a known file stays refused, unread."""
    disk = ev.DiskLines([RELAY], known_paths=["relay/store.py"], display_base=RELAY)
    out, st = ev.build("checksum is /relay/store.py:29-31", disk)
    assert st["ev_unverified"] == 0 and st["ev_ok"] == 1, (st, out)
    assert "✓ relay/store.py:27-31" in out, out
    disk = ev.DiskLines([RELAY], known_paths=["relay/store.py"], display_base=RELAY)
    assert disk.resolve("/etc/passwd")[0] is None, "outside the root, no known tail"
    assert disk.resolve("/relay/codec.py")[0] is None, "in scope, but never shown"


def rt09_the_verifier_stays_strict_about_a_past_eof_end():
    """RT-09 (Defect B guard): the fix is not in the verifier, which still refuses line 32
    of the 31-line relay/store.py."""
    disk = ev.DiskLines([RELAY], known_paths=["relay/store.py"], display_base=RELAY)
    out, st = ev.build("relay/store.py:29-32", disk)
    assert ("⚠ unverified relay/store.py:29-32: line 32 is past the end of the file "
            "(31 lines)") in out, out
    assert st["ev_unverified"] == 1, st


# ---- paths as the system compares them (the Windows port) ----------------------------------
def _spelled(path):
    """Other ways to write the absolute `path`: another letter case, backslashes for the
    separator (single and doubled). The file system says which of them name the same file."""
    return [path.swapcase(), path.upper(), path.replace(os.sep, "\\"),
            path.replace(os.sep, "\\\\")]


def ep_w01_a_fed_file_is_named_in_every_spelling_the_system_takes():
    """MemoryLines (digest, locate): a citation names the fed file by its path as given, as
    IgorLM prints it, or a tail of it; and in another letter case or with the other
    separator exactly when the file system takes that spelling for the same file. The
    excerpt's label is the fed path in the printed spelling."""
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        real = write(os.path.join(d, "Src", "Mod.py"), "x\n" * 9)
        src = ev.MemoryLines({real: (["x"] * 9, 9)})
        for token in (real, shown(real), "Mod.py", "Src/Mod.py"):
            assert src.resolve(token) == (real, None), token
        for token in _spelled(real):
            want = (real, None) if os.path.exists(token) else (None, ev.NOT_FED)
            assert src.resolve(token) == want, token
        for token in ("src/mod.py", "SRC/MOD.PY", "Src\\Mod.py", "src\\\\mod.py"):
            want = (real, None) if os.path.exists(os.path.join(d, token)) else (None, ev.NOT_FED)
            assert src.resolve(token) == want, token
        for token in ("XSrc/Mod.py", "rc/Mod.py", "Mod.pyc", os.path.join(d, "Mod.py")):
            assert src.resolve(token) == (None, ev.NOT_FED), token
        assert src.display(real) == shown(real)
        out, st = ev.build(f"it is set at {real}:4 and {shown(real)}:5", src)
        assert out == block(f"✓ {shown(real)}:2-7", *(f"{n}\tx" for n in range(2, 8))), out
        assert st["ev_ok"] == 2 and st["ev_unverified"] == 0, st


def ep_w02_disk_lines_compare_paths_as_the_system_does():
    """DiskLines (search, clew): the known files may be named as an engine prints them
    (`C:/dir/a.py` on Windows); a citation in another spelling verifies exactly when the
    file system takes it for the same file; `.git/` is refused in every spelling that
    reaches it; a root given in another spelling is the same root."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(os.path.realpath(d), "Root")
        a = write(os.path.join(root, "Pkg", "A.py"), "a1\na2\n")
        write(os.path.join(root, ".git", "config"), "SENTINEL-GIT\n")

        def verdict(token, roots=(root,)):
            """(verified, block): a ✓ excerpt is labelled with a path, in the printed
            spelling, that the file system takes for the cited file."""
            out, st = ev.build(f"{token}:1", ev.DiskLines(list(roots), known_paths=[shown(a)]))
            assert "SENTINEL" not in out, out
            labels = [x[2:] for x in out.split("\n") if x.startswith("✓ ")]
            assert len(labels) == st["ev_ok"] <= 1, (token, out)
            for label in labels:
                (span,), _ = sig.cited_spans(label)
                assert (span.start, span.end) == (1, 2) and span.path == shown(span.path), label
                assert os.path.samefile(span.path, a), label
            return st["ev_ok"] == 1, out

        for token in (a, shown(a), "Pkg/A.py", "A.py"):
            ok, out = verdict(token)
            assert ok and f"✓ {shown(a)}:1-2\n" in out, (token, out)
        for token in _spelled(a):
            assert verdict(token)[0] == os.path.exists(token), token
        for token in ("pkg/a.py", "PKG\\A.PY", "Pkg\\A.py"):
            assert verdict(token)[0] == os.path.exists(os.path.join(root, token)), token
        for token in (".git/config", ".GIT/config", ".Git\\config"):
            ok, out = verdict(token)
            reached = os.path.exists(os.path.join(root, token))
            assert not ok and (ev.NOT_IN_SCOPE if reached else ev.NO_FILE) in out, (token, out)
        other = root.swapcase()
        assert verdict("Pkg/A.py", roots=(other,))[0] == os.path.exists(other)


def ep_w03_a_path_at_a_separator_is_read_on_the_roots_drive_or_not_at_all():
    """A cited path that starts at a separator (`/dir/a.py`): on Linux it is absolute. On
    Windows it names no drive, so it is looked for on the drive of the call's root (where
    the model dropped the drive, that is the file) and never on whatever drive the daemon
    stands on. Outside the root it is `not in scope`, unread, on both systems."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(os.path.realpath(d), "root")
        a = write(os.path.join(root, "pkg", "a.py"), "a1\na2\n")
        write(os.path.join(os.path.dirname(root), "outside.py"), "SENTINEL-OUT\n")
        driveless = "/" + hostpaths.unrooted(shown(a))          # `/tmp/x/root/pkg/a.py`
        out, st = ev.build(f"{driveless}:1", ev.DiskLines([root]))
        assert st["ev_ok"] == 1 and f"✓ {shown(a)}:1-2\n" in out, out
        outside = "/" + hostpaths.unrooted(shown(os.path.join(os.path.dirname(root),
                                                             "outside.py")))
        out, st = ev.build(f"{outside}:1 /igorlm-absent/x.py:1", ev.DiskLines([root]))
        assert "SENTINEL" not in out and st["ev_ok"] == 0, out
        assert out == block(f"⚠ unverified {outside}:1: not in scope",
                            "⚠ unverified /igorlm-absent/x.py:1: not in scope"), out


def ep_w04_paths_on_two_drives_never_raise():
    """A citation, a known file or a display base on another drive than the root (on Linux:
    just odd names) is a refusal or a whole path, never an exception."""
    disk = ev.DiskLines(["C:\\w\\root"], known_paths=["D:\\other\\a.py"],
                        display_base="E:\\base")
    for token in ("D:\\other\\a.py", "C:\\w\\root\\a.py", "a.py", "E:/base/a.py"):
        key, reason = disk.resolve(token)
        assert key is None and reason in (ev.NOT_IN_SCOPE, ev.NO_FILE, ev.NOT_SHOWN), \
            (token, reason)
    assert disk.display("D:\\other\\a.py") == shown("D:\\other\\a.py")
    out, st = ev.build("D:\\other\\a.py:3", disk)
    assert st["ev_unverified"] == 1 and "⚠ unverified D:\\other\\a.py:3: " in out, out


TESTS = [rt01_a_rooted_tail_names_the_one_fed_file,
         rt02_a_rooted_tail_still_needs_exactly_one_match,
         rt03_a_rooted_tail_never_over_matches,
         rt04_disk_lines_take_a_rooted_tail_of_a_known_file,
         rt09_the_verifier_stays_strict_about_a_past_eof_end,
         ep_t06_excerpts_widen_merge_and_follow_citation_order,
         t_1_4_sparse_windows_verify_inside_and_drop_across_a_gap,
         t_1_4b_window_fetch_reports_a_hole_as_unshown,
         t_1_4c_a_build_over_windows_never_quotes_an_unshown_line,
         t_a6_build_hands_back_the_verified_spans_and_its_text_is_unchanged,
         ep_t06b_a_label_cannot_forge_a_fence_line,
         ep_t09b_only_files_the_model_was_shown_are_quoted,
         ep_t13b_lines_nobody_cited_are_counted_not_read_line_by_line,
         ep_t13c_chunked_reads_return_exactly_the_cited_lines,
         ep_t13d_one_far_file_cannot_starve_the_rest_of_the_call,
         ep_h05_out_of_range_knobs_never_break_a_call,
         ep_h06_reading_the_window_never_starts_it,
         ep_h07_the_stamp_carries_the_daemons_effective_window,
         ep_h08_the_kill_switch_takes_the_usual_false_spellings,
         ep_t07_every_failure_has_its_exact_mark,
         ep_t08_caps_per_citation_block_and_line_and_the_kill_switch,
         ep_t09_nothing_outside_the_scope_is_read,
         ep_t10_clew_paths_resolve_by_root_join_or_a_unique_known_suffix,
         ep_t11_a_stale_index_note_opens_the_block,
         ep_t12_a_cut_off_answer_drops_its_last_citation,
         ep_t13_the_scan_cap_bounds_disk_reads,
         ep_t14_no_citations_or_disabled_means_no_block,
         ep_h01_arms_off_on_and_holdout,
         ep_h02_the_window_closes_by_itself,
         ep_h03_about_one_call_in_five_is_held_out,
         ep_h04_a_window_that_cannot_be_kept_falls_back_to_evidence_on,
         ep_rt_2_2_the_default_holds_nothing_out_and_never_stamps_a_window,
         ep_t_2_3_an_existing_stamp_is_byte_identical_after_calls_and_still_readable,
         ep_t_2_4_the_env_override_still_holds_calls_out,
         ep_w01_a_fed_file_is_named_in_every_spelling_the_system_takes,
         ep_w02_disk_lines_compare_paths_as_the_system_does,
         ep_w03_a_path_at_a_separator_is_read_on_the_roots_drive_or_not_at_all,
         ep_w04_paths_on_two_drives_never_raise]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
