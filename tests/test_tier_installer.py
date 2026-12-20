#!/usr/bin/env python3
"""feature_vram_tiers Task 4.4: the installer picks the tier (FR-15, OD-11). No model loads.

Pinned here (the plan's Test Plan IDs):

  * T-22  `python3 -m igorlm.catalog installer-pins --vram-mib 8192` names the 8 GB entry's
          CHAT_* and its download size (CHAT_DOWNLOAD, and first in CARD_LINE's pick); with no
          machine argument the output is byte-identical to 0.9.6's (a committed golden file,
          so the test runs in a clone with no history). Every card class (below
          4 GB, 4, 8, 12, 16, 24 GB) gets chat_for_machine's entry; with the shipped catalog
          a 16 GB card or larger gets today's pins (RT-1 for the CLI) and, since Task 3.3, a
          smaller card 12B's; a card below every entry gets the smallest and its line warns
          (EC-5, decision 2).
  * EC-12 nvidia-smi fails (or is missing): today's CHAT_* pins, plus a line saying the card
          could not be read; a host with no NVIDIA card at all says so instead (CPU-only).
  * H5    the card readers work from fixture text and fixture directories only: nvidia-smi's
          CSV (one card, two cards, [N/A], a failed run), and a sysfs PCI tree.
  * FR-15 the installer takes CHAT_* from the pins `installer-pins --card` prints (a fixture
          catalog's largest entry is what step 5 names), prints the card line in step 4,
          keeps today's defaults when the catalog cannot answer (with the CLI's reason), and
          leaves IGORLM_CHAT_MODEL's and IGORLM_CHAT_GET's behaviour as it was (no card
          read, context 172032); IGORLM_CHAT_CTX and _PARALLEL win over the pick and the card
          line says so. The installer never calls sudo.

bug_cli_help_keeper_tick_lows (Package 1, Tasks 1.4-1.6):

  * RT-I1  the card read leaves nothing behind when it is interrupted. The bash installer
           kept the read's errors in a temp file and needed a trap to remove it; the Python
           installer reads the card in its own process and writes no file for it, turns
           Ctrl-C into exit 130 and a termination into 143, and a normal --check leaves
           nothing at all in the temp directory;
  * RTM-I1 (APPROVED by the user 2026-11-27) a sleeping stand-in nvidia-smi holds the card read
           open; Ctrl-C (SIGINT to the installer's process group) then exits 130 and leaves
           nothing in the temp directory. The stand-in is the only double in this file;
  * RT-I2  catalog.pin_lines() refuses a value with a \n or \r (no lines, each key named) and
           prints a clean list byte for byte as before;
  * RT-I3  installer_pins(chat=x) uses x; card_pins picks the chat entry once, and its CLI output
           for 2, 8, 12 and 16 GB cards is byte-identical to what it printed before that change
           (four committed golden files, made with the same fixture catalog).

The five golden files are in tests/fixtures/tier_installer/; the README there says what each
is and when one may be regenerated. No test here runs git or needs this clone's history.

Real catalog documents, the real CLI on the system Python (/usr/bin/python3; on Windows the
interpreter the suite's own was made from) and the real installer's --check, started through
install.sh (install.cmd); nothing else is mocked. nvidia-smi is never run here: every CLI and
installer run points IGORLM_NVIDIA_SMI at a path that does not exist (the "no nvidia-smi"
case is real), and HOME is a temp dir, so nothing reads LM Studio or the user's config. The
installer runs are not sealed (release_install_fixture.installer_env): each still asks this
machine's service manager whether a user session exists (step 1). That only reads, and no
test here asserts on the answer.

Run: python3 tests/test_tier_installer.py
"""
import atexit
import inspect
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_tier_select as ts  # noqa: E402  (its tier fixtures; it sandboxes HOME on import)
import release_install_fixture as rif  # noqa: E402
import standin  # noqa: E402
from igorlm import catalog, installer  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import install as hostinstall  # noqa: E402

atexit.register(shutil.rmtree, ts._SANDBOX, True)
_SANDBOX = tempfile.mkdtemp(prefix="igorlm-tier-installer-")
atexit.register(shutil.rmtree, _SANDBOX, True)

NO_SMI = os.path.join(_SANDBOX, "absent", "nvidia-smi")    # IGORLM_NVIDIA_SMI: never there
GOLDEN_DIR = os.path.join(ROOT, "tests", "fixtures", "tier_installer")
DEFAULT_PINS_GOLDEN = "installer_pins_default.txt"      # T-22: what release 0.9.6 printed
CARD_PINS_GOLDEN = "installer_pins_vram_{mib}.txt"      # RT-I3: before card_pins selected once
CARD_PINS_SIZES = (2048, 8192, 12288, 16384)
CLASS_SIZES = (2048, 3900, 8192, 12288, 16303, 24576)
SMI_ONE = "NVIDIA GeForce RTX 4060, 8188\n"
SMI_TWO = "NVIDIA RTX A2000, 6138\nNVIDIA RTX 5060 Ti, 16311\n"
SMI_NA = "NVIDIA GeForce RTX 4060, [N/A]\n"
SMI_FAILED = ("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. "
              "Make sure that the latest NVIDIA driver is installed and running.\n")


def _ic():
    from igorlm import install_card       # imported per test: the red phase fails each one
    return install_card


# ---- fixtures ---------------------------------------------------------------------------------
def tier_catalog():
    """test_tier_select's approved 4/8/12/16 entries, each with its own download size."""
    entries = ts.tiers()
    for e in entries:
        if e["role"] == "chat":
            tier = int(e["id"].split("-")[1][:-2])
            e["files"][0].update(path=f"test/tier-{tier}.gguf",   # one file, one size
                                 size=tier * 500_000_000)       # 4 GB -> 2.0 GB, 8 GB -> 4.0 GB
    assert catalog.validate_doc(ts.doc(entries)) == [], catalog.validate_doc(ts.doc(entries))
    return entries


def catalog_file(entries, name):
    path = os.path.join(_SANDBOX, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ts.doc(entries), f)
    return path


def pci_tree(devices):
    """A sysfs /sys/bus/pci/devices fixture: {slot: (vendor, class)}. One folder per device,
    named for its slot; where a file name cannot hold a colon (Windows) the slot is spelled
    without, which the reader does not mind: it reads each folder's two files."""
    root = tempfile.mkdtemp(dir=_SANDBOX)
    for slot, (vendor, cls) in devices.items():
        d = os.path.join(root, slot.replace(":", "_") if WINDOWS else slot)
        os.makedirs(d)
        for name, value in (("vendor", vendor), ("class", cls)):
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(value + "\n")
    return root


def golden(name):
    """A committed golden file's text. Read as text, so a checkout's line endings do not count."""
    with open(os.path.join(GOLDEN_DIR, name), encoding="utf-8") as f:
        return f.read()


def cli(*args, catalog_path=None):
    """`python3 -m igorlm.catalog ARGS` on the system Python (the one the installer's own
    prerequisites are about), with a temp home and nothing else of the caller's."""
    home = os.path.join(_SANDBOX, "home")
    os.makedirs(home, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k.upper() in rif.WINDOWS_KEEP}
    env.update(rif.home_vars(home), PATH=rif.SYSTEM_PATH, LC_ALL="C.UTF-8",
               IGORLM_NVIDIA_SMI=NO_SMI)
    if catalog_path:
        env["IGORLM_CATALOG_FILE"] = catalog_path
    return subprocess.run([hostinstall.system_python(), "-m", "igorlm.catalog", *args],
                          cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
                          timeout=60)


def pins_of(stdout):
    """The KEY=value lines as a dict, values shell-unquoted."""
    import shlex
    return {k: shlex.split(v)[0] if v else "" for k, _, v in
            (ln.partition("=") for ln in stdout.splitlines())}


def chat_lines(stdout):
    """The lines installer-pins printed before the card extras (the pins themselves)."""
    return "".join(ln + "\n" for ln in stdout.splitlines()
                   if not ln.startswith(("CHAT_DOWNLOAD=", "CARD_STATUS=", "CARD_LINE=")))


# ---- T-22: the machine argument ---------------------------------------------------------------
def t22_vram_mib_8192_names_the_8gb_entry_and_its_size():
    r = cli("installer-pins", "--vram-mib", "8192",
            catalog_path=catalog_file(tier_catalog(), "tiers.json"))
    assert r.returncode == 0, r.stderr
    pins = pins_of(r.stdout)
    assert pins["CHAT_MODEL"] == "tier-model-8", pins
    assert pins["CHAT_CTX"] == "65536" and pins["CHAT_SIZE_1"] == "4000000000", pins
    assert pins["CHAT_DOWNLOAD"] == "4.0 GB", pins
    line = pins["CARD_LINE"]
    assert "8,192 MiB (8 GB class)" in line, line
    assert re.search(r"Chat model for this card: 4\.0 GB, tier-model-8 \(context 65,536\)$",
                     line), line
    assert pins["CARD_STATUS"] == "ok", pins
    assert pins["VISION_MODEL"] == "qwen3-vl-4b-instruct", "vision pins are unchanged"


def t22_no_machine_argument_is_byte_identical_to_0_9_6():
    """The shipped default pins are what release 0.9.6 printed, before the machine argument
    existed. A deliberate change of the defaults regenerates the golden (see its README)."""
    old, new = golden(DEFAULT_PINS_GOLDEN), cli("installer-pins")
    assert new.returncode == 0, new.stderr
    assert new.stdout == old, (old, new.stdout)
    assert "CARD_LINE" not in new.stdout and "CHAT_DOWNLOAD" not in new.stdout


def t22_shipped_catalog_cards_get_the_172k_or_12b():
    """A 16 GB card or larger gets today's pins; since Task 3.3 (12B approved for the 12 GB
    tier) a smaller card gets 12B's, with the same vision pins."""
    today = cli("installer-pins").stdout
    vision = [ln for ln in today.splitlines() if ln.startswith("VISION_")]
    for mib in CLASS_SIZES:
        r = cli("installer-pins", "--vram-mib", str(mib))
        assert r.returncode == 0, (mib, r.stderr)
        got = pins_of(r.stdout)
        if mib >= catalog.class_floor_mib(16):
            assert chat_lines(r.stdout) == today, mib
            assert got["CHAT_DOWNLOAD"] == "13.2 GB", mib
            continue
        assert (got["CHAT_MODEL"], got["CHAT_CTX"], got["CHAT_DOWNLOAD"]) == \
            ("qwen3.5-9b", "65536", "9.5 GB"), (mib, got)
        assert [ln for ln in r.stdout.splitlines() if ln.startswith("VISION_")] == vision, mib


def t22_each_card_class_gets_its_tier_entry():
    ic, entries = _ic(), tier_catalog()
    want = {3900: 4, 8192: 8, 12288: 12, 16303: 16, 24576: 16}
    for mib, tier in want.items():
        got = dict(ic.card_pins(ic.from_vram_mib(mib), entries))
        assert got["CHAT_MODEL"] == f"tier-model-{tier}", (mib, got["CHAT_MODEL"])
        assert got["CARD_STATUS"] == "ok", (mib, got["CARD_LINE"])
        assert f"Chat model for this card: {tier / 2:.1f} GB, tier-model-{tier}" \
            in got["CARD_LINE"], got["CARD_LINE"]
    assert "(24 GB class)" in dict(ic.card_pins(ic.from_vram_mib(24576), entries))["CARD_LINE"]


def ec5_a_card_below_every_entry_gets_the_smallest_and_a_warning():
    ic = _ic()
    got = dict(ic.card_pins(ic.from_vram_mib(2048), tier_catalog()))
    assert got["CHAT_MODEL"] == "tier-model-4", got
    assert "2,048 MiB (below the 4 GB class)" in got["CARD_LINE"], got["CARD_LINE"]
    assert "needs 3,891 MiB of GPU memory, more than this card has" in got["CARD_LINE"]
    assert got["CARD_STATUS"] == "todo", got


def d1_the_future_catalog_gives_16gb_cards_the_64k():
    ic, entries = _ic(), ts.future_catalog()
    # An 8 GB card gets the shipped 12 GB entry (12B, Task 3.3), the smallest approved one.
    for mib, want in ((8192, ts.TIER_12_ID), (16311, ts.CTX_ID), (24576, ts.CHAT_ID)):
        got = dict(ic.card_pins(ic.from_vram_mib(mib), entries))
        chat = catalog.chat_for_machine(entries, ts.acc(mib))
        assert chat["id"] == want, (mib, chat["id"])
        assert got["CHAT_CTX"] == str(chat["load"]["context_length"]), (mib, got)


# ---- H5 / EC-12: the readers, from fixture text and directories --------------------------------
def h5_nvidia_smi_text_gives_the_card():
    ic = _ic()
    card = ic.card_from_smi(0, SMI_ONE)
    assert card.accelerator == {"kind": "cuda", "vram_mib": 8188, "unified_mib": None,
                                "gpu": "NVIDIA GeForce RTX 4060"}, card
    assert card.why is None
    assert ic.card_from_smi(0, SMI_TWO).accelerator["vram_mib"] == 16311, "the largest decides"


def ec12_a_failed_or_empty_nvidia_smi_is_a_card_not_read():
    ic = _ic()
    failed = ic.card_from_smi(9, SMI_FAILED)
    assert failed.accelerator is None
    assert "nvidia-smi failed (exit 9: NVIDIA-SMI has failed" in failed.why, failed.why
    assert "the card could not be read" in failed.why, failed.why
    for text in (SMI_NA, "", "garbage\n"):
        empty = ic.card_from_smi(0, text)
        assert empty.accelerator is None and "could not be read" in empty.why, (text, empty)


def h5_sysfs_tells_whether_an_nvidia_card_is_present():
    ic = _ic()
    assert ic.nvidia_on_pci(pci_tree({"0000:01:00.0": ("0x10de", "0x030000")}))
    assert ic.nvidia_on_pci(pci_tree({"0000:00:02.0": ("0x8086", "0x030000"),
                                      "0000:65:00.0": ("0x10de", "0x030200")}))
    # An NVIDIA HDMI audio function is not a GPU; an Intel GPU is not an NVIDIA one.
    assert not ic.nvidia_on_pci(pci_tree({"0000:01:00.1": ("0x10de", "0x040300"),
                                          "0000:00:02.0": ("0x8086", "0x030000")}))
    assert not ic.nvidia_on_pci(pci_tree({}))
    assert not ic.nvidia_on_pci(os.path.join(_SANDBOX, "no-such-sysfs"))


def ec12_no_nvidia_smi_says_why_the_card_was_not_read():
    ic = _ic()
    present = ic.card_without_smi(True)
    assert present.accelerator is None
    assert "an NVIDIA card is present but nvidia-smi was not found" in present.why, present
    assert "could not be read" in present.why
    absent = ic.card_without_smi(False)
    assert absent.accelerator is None and "no NVIDIA card found" in absent.why, absent


def ec12_read_card_without_nvidia_smi_is_real_and_read_only():
    ic = _ic()
    env = {"IGORLM_NVIDIA_SMI": NO_SMI, "PATH": "/usr/bin:/bin"}
    cpu = ic.read_card(env, pci_tree({"0000:00:02.0": ("0x8086", "0x030000")}))
    assert cpu.accelerator is None and "no NVIDIA card found" in cpu.why, cpu
    gpu = ic.read_card(env, pci_tree({"0000:01:00.0": ("0x10de", "0x030000")}))
    assert gpu.accelerator is None and "could not be read" in gpu.why, gpu


def ec12_the_card_cli_without_nvidia_smi_keeps_todays_pins():
    today = cli("installer-pins").stdout
    r = cli("installer-pins", "--card")
    assert r.returncode == 0, r.stderr
    assert chat_lines(r.stdout) == today, r.stdout
    pins = pins_of(r.stdout)
    assert pins["CARD_STATUS"] == "todo", pins
    line = pins["CARD_LINE"]
    assert "could not be read" in line or "no NVIDIA card found" in line, line
    assert line.endswith("Chat model (no card read, the largest approved): 13.2 GB, "
                         "qwen3.6-35b-a3b (context 172,032)"), line


def t22_usage_errors_exit_2():
    for args in (("installer-pins", "--vram-mib", "0"), ("installer-pins", "--vram-mib", "x"),
                 ("installer-pins", "--card", "--vram-mib", "8192"), ("list", "--card"),
                 ("check", "--vram-mib", "8192")):
        r = cli(*args)
        assert r.returncode == 2 and r.stdout == "", (args, r)


# ---- FR-15: the installer ---------------------------------------------------------------------
INSTALLER_FILES = [os.path.join(ROOT, *rel) for rel in (
    ("igorlm", "installer.py"), ("igorlm", "hostos", "install.py"), ("install.sh",),
    ("install.cmd",))]


def _temp_vars(folder):
    """The variables that name `folder` as the temp directory, on either system."""
    return {"TMPDIR": folder, "TEMP": folder, "TMP": folder}


def _install_check(**extra):
    home = tempfile.mkdtemp(dir=_SANDBOX)
    r = rif.run_installer(os.path.join(ROOT, "install.sh"), home, "--check",
                          IGORLM_NVIDIA_SMI=NO_SMI, **extra)
    assert r.returncode in (0, 1, 2), r.stdout[-1500:] + r.stderr[-800:]
    out = r.stdout
    return out[out.index("[4/11]"):out.index("[6/11]")]


def fr15_install_sh_takes_chat_pins_from_the_catalog():
    steps = _install_check(IGORLM_CATALOG_FILE=catalog_file(tier_catalog(), "tiers-sh.json"))
    assert re.search(r"\x1b\[33m→\x1b\[0m GPU: .*Chat model \(no card read, the largest "
                     r"approved\): 8\.0 GB, tier-model-16 \(context 65,536\)", steps), steps
    assert "naming tier-model-16 (context 65536;" in steps, steps


def fr15_install_sh_with_the_shipped_catalog_names_todays_model():
    steps = _install_check()
    assert "Chat model (no card read, the largest approved): 13.2 GB, qwen3.6-35b-a3b" in steps
    assert "naming qwen3.6-35b-a3b (context 172032;" in steps, steps


def fr15_install_sh_keeps_the_defaults_when_the_catalog_cannot_answer():
    bad = os.path.join(_SANDBOX, "bad.json")
    with open(bad, "w", encoding="utf-8") as f:
        f.write("{")
    steps = _install_check(IGORLM_CATALOG_FILE=bad)
    assert "could not choose the chat model for this card" in steps, steps
    assert re.search(r"--card, exit 1: \S*bad\.json", steps), "the CLI's own reason is shown"
    assert "naming qwen3.6-35b-a3b (context 172032;" in steps, steps


def fr15_an_overridden_chat_model_reads_no_card():
    steps = _install_check(IGORLM_CHAT_MODEL="my-model",
                           IGORLM_CATALOG_FILE=catalog_file(tier_catalog(), "tiers-ov.json"))
    assert "GPU:" not in steps and "could not choose" not in steps, steps
    assert "naming my-model (context 172032;" in steps, steps


def fr15_an_own_chat_get_reads_no_card():
    """IGORLM_CHAT_GET names the user's own download: CHAT_MODEL stays the default it
    belongs to, never the card's pick (the two would name different models)."""
    steps = _install_check(IGORLM_CHAT_GET="https://huggingface.co/a/b@q4",
                           IGORLM_CATALOG_FILE=catalog_file(tier_catalog(), "tiers-get.json"))
    assert "GPU:" not in steps and "tier-model" not in steps, steps
    assert "naming qwen3.6-35b-a3b (context 172032;" in steps, steps


def fr15_chat_ctx_wins_over_the_pick():
    steps = _install_check(IGORLM_CHAT_CTX="4096",
                           IGORLM_CATALOG_FILE=catalog_file(tier_catalog(), "tiers-ctx.json"))
    assert "naming tier-model-16 (context 4096;" in steps, steps
    assert re.search(r"GPU: .*tier-model-16 \(context 65,536\); IGORLM_CHAT_CTX sets context "
                     r"4096$", steps, re.M), steps


def fr15_install_sh_never_calls_sudo():
    """No file of the installer runs anything as root, or tells the user to in passing."""
    for path in INSTALLER_FILES:
        with open(path, encoding="utf-8") as f:
            hits = [ln.strip() for ln in f if re.search(r"\bsudo\b|\brunas\b", ln)]
        assert not hits, f"{os.path.relpath(path, ROOT)}: {hits}"


# ---- bug_cli_help_keeper_tick_lows Package 1: the card read's temp file, pin_lines, card_pins --
def rt_i1_install_sh_traps_the_card_read_temp_file():
    """Structural half. The bash installer kept the card read's errors in a temp file and
    removed it by traps (EXIT, INT with exit 130, TERM with exit 143). The Python installer
    has nothing to remove: the card is read in its own process (install_card, no file), and
    the exit codes of an interrupted run are kept."""
    card = inspect.getsource(installer.Installer.card_pins)
    assert "install_card.card_pins(install_card.read_card())" in card, card
    for made in ("mkstemp", "mktemp", "NamedTemporaryFile", "TemporaryDirectory", "open("):
        assert made not in card, f"the card read makes a file ({made})"
    main = inspect.getsource(installer.main)
    assert "except KeyboardInterrupt:" in main and "return INTERRUPTED" in main, main
    assert (installer.INTERRUPTED, installer.TERMINATED) == (130, 143)
    assert "signal.signal(signal.SIGTERM, _terminated)" in main, main
    assert "Stop(TERMINATED)" in inspect.getsource(installer._terminated)


def rt_i1_a_normal_install_check_leaves_no_card_temp_file():
    tmpdir = tempfile.mkdtemp(dir=_SANDBOX)
    steps = _install_check(**_temp_vars(tmpdir))
    assert "[4/11]" in steps
    assert os.listdir(tmpdir) == [], os.listdir(tmpdir)


def rtm_i1_ctrl_c_during_the_card_read_removes_the_temp_file():
    """RTM-I1 (APPROVED 2026-11-27): IGORLM_NVIDIA_SMI is a stand-in that marks its start and
    sleeps; SIGINT to the installer's process group (what Ctrl-C sends) lands while the card
    is read. The installer exits 130 and leaves nothing in the temp directory.

    Not run on Windows: a console's Ctrl-C reaches every process attached to that console
    (this suite and whatever started it included) and cannot be sent to one child's process
    group, which ignores it by design; rt_i1's structural half holds there."""
    if WINDOWS:
        print("  SKIPPED: Ctrl-C cannot be sent to one process group on Windows (see the "
              "docstring); the structural half, rt_i1, runs")
        return
    tmpdir = tempfile.mkdtemp(dir=_SANDBOX)
    marker = os.path.join(_SANDBOX, f"smi-started-{os.getpid()}")
    smi = standin.program(tempfile.mkdtemp(dir=_SANDBOX), "nvidia-smi",
                          f"import time\nopen({marker!r}, 'w').close()\ntime.sleep(30)\n")
    home = tempfile.mkdtemp(dir=_SANDBOX)
    env = rif.installer_env(home, IGORLM_NVIDIA_SMI=smi, **_temp_vars(tmpdir))
    proc = subprocess.Popen([*rif.installer_argv(os.path.join(ROOT, "install.sh")), "--check"],
                            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            start_new_session=True)
    try:
        deadline = time.monotonic() + 120
        while not os.path.exists(marker) and time.monotonic() < deadline \
                and proc.poll() is None:
            time.sleep(0.05)
        assert os.path.exists(marker), "the stand-in nvidia-smi never ran"
        os.killpg(proc.pid, signal.SIGINT)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
        if os.path.exists(marker):
            os.remove(marker)
    assert proc.returncode == 130, (proc.returncode, out[-800:], err[-800:])
    assert os.listdir(tmpdir) == [], os.listdir(tmpdir)
    assert "[3/11]" in out and "[4/11]" not in out, "the install went on after Ctrl-C"


def rt_i2_pin_lines_refuses_line_breaks_and_prints_clean_pins_as_before():
    lines, problems = catalog.pin_lines([("CHAT_MODEL", "a\nb"), ("X", "c\rd"), ("OK", "e")])
    assert lines == [], lines
    assert problems == ["installer-pins: a line break in CHAT_MODEL",
                        "installer-pins: a line break in X"], problems
    pins = [("CHAT_MODEL", "qwen3.6-35b-a3b"), ("CHAT_GET", "qwen/x@Q4_K_M"),
            ("CARD_LINE", "GPU: it's 8 GB; $HOME `x`"), ("EMPTY", "")]
    lines, problems = catalog.pin_lines(pins)
    assert problems == [], problems
    assert lines == [f"{k}={shlex.quote(v)}" for k, v in pins], lines


def rt_i3_installer_pins_takes_the_chosen_chat_entry():
    entries = tier_catalog()
    small = next(e for e in entries
                 if e["role"] == "chat" and int(e["id"].split("-")[1][:-2]) == 4)
    got = dict(catalog.installer_pins(entries, None, chat=small))
    assert got["CHAT_MODEL"] == "tier-model-4", got["CHAT_MODEL"]
    assert dict(catalog.installer_pins(entries, None))["CHAT_MODEL"] == "tier-model-16"
    src = inspect.getsource(_ic().card_pins)
    assert src.count("chat_for_machine(") == 1 and "chat=chat" in src, src


def rt_i3_card_pins_output_is_byte_identical_to_before():
    """With this file's fixture catalog, each card size prints what card_pins printed before
    it picked the chat entry once. A deliberate change of that catalog regenerates the goldens."""
    fixture = catalog_file(tier_catalog(), "tiers-golden.json")
    for mib in CARD_PINS_SIZES:
        old = golden(CARD_PINS_GOLDEN.format(mib=mib))
        new = cli("installer-pins", "--vram-mib", str(mib), catalog_path=fixture)
        assert new.returncode == 0, (mib, new.stderr)
        assert new.stdout == old, (mib, old, new.stdout)


TESTS = [t22_vram_mib_8192_names_the_8gb_entry_and_its_size,
         t22_no_machine_argument_is_byte_identical_to_0_9_6,
         t22_shipped_catalog_cards_get_the_172k_or_12b,
         t22_each_card_class_gets_its_tier_entry,
         ec5_a_card_below_every_entry_gets_the_smallest_and_a_warning,
         d1_the_future_catalog_gives_16gb_cards_the_64k,
         h5_nvidia_smi_text_gives_the_card,
         ec12_a_failed_or_empty_nvidia_smi_is_a_card_not_read,
         h5_sysfs_tells_whether_an_nvidia_card_is_present,
         ec12_no_nvidia_smi_says_why_the_card_was_not_read,
         ec12_read_card_without_nvidia_smi_is_real_and_read_only,
         ec12_the_card_cli_without_nvidia_smi_keeps_todays_pins,
         t22_usage_errors_exit_2,
         fr15_install_sh_takes_chat_pins_from_the_catalog,
         fr15_install_sh_with_the_shipped_catalog_names_todays_model,
         fr15_install_sh_keeps_the_defaults_when_the_catalog_cannot_answer,
         fr15_an_overridden_chat_model_reads_no_card,
         fr15_an_own_chat_get_reads_no_card,
         fr15_chat_ctx_wins_over_the_pick,
         fr15_install_sh_never_calls_sudo,
         rt_i1_install_sh_traps_the_card_read_temp_file,
         rt_i1_a_normal_install_check_leaves_no_card_temp_file,
         rtm_i1_ctrl_c_during_the_card_read_removes_the_temp_file,
         rt_i2_pin_lines_refuses_line_breaks_and_prints_clean_pins_as_before,
         rt_i3_installer_pins_takes_the_chosen_chat_entry,
         rt_i3_card_pins_output_is_byte_identical_to_before]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                                       # report and go on
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
