"""
The setup checklist's fixes, per OS: data only (feature_lmstudio_setup_assistant FR-S3).

`FIXES[system][check_id]` is the one fix a check offers when it needs one. `system` is
platform.system()'s spelling. A fix is one of three kinds:

  GUIDE  instructions the user follows; IgorLM never runs them.
  ACT    a step IgorLM runs after the user confirms it (setup_actions, the plan's Phase 3).
         The text says how to do the step by hand; what IgorLM itself would run, and how to
         undo it, is setup_actions' (will_run, undo).
  LINK   a pointer to an existing IgorLM control: `href` is a Settings tab ("#models").

The Linux rows are verified. A Windows row is `verified=True` only where its instruction was
checked on a real Windows machine, and setup_check shows a row only when it is verified: every
other Windows row is a draft that is never shown (the comment above _WINDOWS says what was
checked and why each draft is still one). A new OS is a new table here and nothing else.

`ENGINE_FIXES[variant][system][check_id]` replaces a check's row where the fix depends on the
engine the check failed for (Phase 2b, FR-S11); setup_check picks the variant from the first
failing engine. A check without a row there keeps its FIXES row.

  OFF_LOOPBACK  the engine is not on this machine's loopback address, or the host is
                view-only (catalog.view_only_reason()): IgorLM does not manage the LM
                Studio behind that engine. The fix is made where that engine runs, so these
                rows point there, name the engine and are never an ACT.
  NONE_ENABLED  no engine is enabled in the list, so there was nothing to ask.

`LINK_FIXES[LINK_ON][system]["S9"]` is S9's row once IgorLM itself turned LM Link off (its
journal says so) and nothing shows it on: the action that turns it on again (A3).

`JOB_FIXES[JOB_RUNNING][system]["S14"]` is S14's row while the catalog's install job runs: a
link to the Model catalog tab, which shows the job's progress (catalog Phase 3, Task 3.7).

`VERIFY_FIXES[ON_DISK][system]["S14"]` is S14's row when every file of the approved chat entry
is already on disk at its pinned size and only the verify record is missing
(bug_release_install_fresh_findings D3): "Verify now" (VERIFY_CHAT), the act that starts the
catalog's install job for that entry, which hashes the files in place and downloads nothing.
It is offered, never run on its own: the user confirms it (OD-1, 2026-11-23).

No text in this module says where an engine is (FR-S12): the checklist knows only whether an
address is this machine's loopback, and an engine that is not may be on another computer or
behind a bridge address on this one.

`text` may name these fields, which setup_check fills from the facts it already has:
{guidance}, {bootstrap} (catalog.install_guidance()), {lms} (H1's path), {engine} (the
approved entry's runtime), {need_gb} and {models_dir} (S13; {models_dir} also in S14's
Verify now), and, in the OFF_LOOPBACK rows only, {engine_label} and {engine_url} (the first
failing engine). Stdlib only (igorlm.catalog, for the one runtime wording, is stdlib too).
"""
from __future__ import annotations

from typing import NamedTuple

from igorlm import catalog              # RUNTIMES_CARD / RUNTIME_PLACE: one runtime wording

ACT, GUIDE, LINK = "act", "guide", "link"
_GIB = 1024 ** 3
START_SERVER, LINK_OFF, LINK_ON = "A1", "A2", "A3"   # the plan's action ids (setup_actions)
VERIFY_CHAT = "A5"       # S14's Verify now (D3); A4 stays reserved for the runtime select
OFF_LOOPBACK, NONE_ENABLED = "off-loopback", "none-enabled"       # ENGINE_FIXES' variants
JOB_RUNNING = "job-running"            # JOB_FIXES' variant: the catalog's install job runs
ON_DISK = "on-disk"      # VERIFY_FIXES' variant: the files are on disk, the record is missing
DOWNLOAD_PAGE = "https://lmstudio.ai/download"
WINDOWS_DOWNLOAD = "https://lmstudio.ai/download/latest/win32/x64"
NVIDIA_DRIVERS = "https://www.nvidia.com/drivers"
# S0 names every OS that has a table here.
_S0_TEXT = "Setup supports Linux and Windows for now."
# S4: {bootstrap} is catalog.install_guidance()'s line for the OS.
_S4_TEXT = ("Add lms to your PATH by running:\n  {bootstrap}\nthen open a new "
            "terminal. IgorLM does not need this: it calls lms by its full path.")
# S8/S10 (feature_lmstudio_management Task 1.5): read-only checks; writes wait for D-M8.
# FR-20 (feature_lmstudio_management): the reversal of "never updates", bounded by D-M2.
_LMSTUDIO_CARD = ("The LM Studio tab shows the installed version and how to update it; IgorLM "
                  "never installs LM Studio and never runs anything as administrator.")
_READS_SETTING = ("IgorLM reads this setting; change it in LM Studio's Developer tab, Server "
                  "Settings.")
_ACT_HERE = "IgorLM can do this for you once you confirm."
# S14 (catalog Phase 3, Task 3.7): setup never installs anything itself (setup D-S5, "Report
# only"); it points at the card, whose Install (or Verify) the user presses.
_S14_TEXT = ("Open the Model catalog tab and press Install (or Verify, when the file is already "
             "on disk). IgorLM downloads it through LM Studio if needed and checks its sha256.")
# S15 (catalog Phase 3, Task 3.7): the card's Add (which loads it) or, once listed, Load now.
_S15_TEXT = ("Open the Model catalog tab and press Add to my list (loads it now) on the approved "
             "model, or Load now when it is already in your list but not loaded.")
_S14_JOB_TEXT = ("IgorLM is checking the approved model's file through LM Studio. The Model "
                 "catalog tab shows its progress, and can stop watching a download.")
_S14_VERIFY_TEXT = ("Every file of the approved model is already in the models folder "
                    "({models_dir}) at its pinned size; only IgorLM's record that it was "
                    "checked is missing. Verify now reads each file and checks its sha256 "
                    "against the catalog. Nothing is downloaded. The Model catalog tab shows "
                    "its progress. " + _ACT_HERE)
_NOT_MANAGED = ("None of the engines IgorLM uses is on this machine's loopback address, so "
                "IgorLM does not manage the LM Studio behind them. Install and load models "
                "in the LM Studio that serves each engine. The Models tab shows the engines "
                "and their addresses.")
# feature_model_profiles S16: the way back to the approved settings (Home's card, or the CLI).
_S16_TEXT = ("On Home, the Model configuration card: choose Use approved settings for each model "
             "marked Custom configuration: not approved (or run igorlmctl profile reset "
             "<entry>). When the runtime is what differs, select (or download) a tested "
             f"runtime {catalog.RUNTIME_PLACE}; {catalog.RUNTIMES_CARD_MARKS}. When an "
             "environment variable is, unset it (doctor names it).")
# S12 (feature_lmstudio_management FR-7): the same place and card as S16 and doctor.
_S12_TEXT = (f"{catalog.RUNTIMES_CARD[0].upper()}{catalog.RUNTIMES_CARD[1:]} lists the installed "
             "{engine} runtimes, marks the ones tested for the approved profile and checks for "
             f"updates. Select (or download) a tested one {catalog.RUNTIME_PLACE}; IgorLM "
             "cannot select one yet.")

# S17/S18 (feature_shared_lmstudio_keeper FR-K16): a shared LM Studio's owner and the keeper.
_S17_TEXT = ("Name the program that starts LM Studio on this machine in backends.toml, for "
             "example:\n  [lmstudio]\n  owner = \"system:lmstudio.service\"\n(a user unit "
             "is \"user:<unit>\"; \"external\" when there is no unit). Check it with:\n"
             "  igorlmctl lmstudio role\nSee docs/shared-lmstudio.md.")
_S18_TEXT = ("See what the keeper does, and the load it would run, with:\n"
             "  igorlmctl lmstudio keeper status\nIf another program also keeps models "
             "loaded (a unit in [lmstudio] conflicting_units), stop it once IgorLM should keep "
             "the chat model. See docs/shared-lmstudio.md.")


class Fix(NamedTuple):
    """One check's fix on one OS.

    Attributes:
        kind: ACT, GUIDE or LINK.
        text: what the user does, what IgorLM would run and how to undo it, or where to go.
        action_id: the ACT's action id; None for the other kinds.
        verified: False for a drafted row that must not be shown yet.
        href: a LINK's Settings tab, as "#<panel>"; None for the other kinds.
        url: an official page worth showing beside the text (displayed, never fetched).
    """
    kind: str
    text: str
    action_id: str | None = None
    verified: bool = True
    href: str | None = None
    url: str | None = None


_LINUX = {
    "S0": Fix(GUIDE, _S0_TEXT),
    "S1a": Fix(GUIDE, "Run ./install.sh from your IgorLM checkout: its step 5 writes "
                      "~/.config/igorlm/backends.toml."),
    "S1b": Fix(LINK, _NOT_MANAGED, href="#models"),
    "S2": Fix(GUIDE, "{guidance}\nThe download page: " + DOWNLOAD_PAGE + "\nIgorLM never "
                     "runs these steps: copy them and run them yourself.", url=DOWNLOAD_PAGE),
    "S3": Fix(GUIDE, "Open LM Studio once from your app menu, then come back. Its first run is "
                     "where you accept LM Studio's terms, and it creates the lms command."),
    "S4": Fix(GUIDE, _S4_TEXT),
    "S5": Fix(ACT, "Open LM Studio from your app menu. " + _ACT_HERE, action_id=START_SERVER),
    "S6": Fix(ACT, "Start LM Studio's server: open LM Studio and turn the server on in its "
                   "Developer tab, or run:\n  {lms} server start\nTo undo, quit LM Studio "
                   "from its tray icon. " + _ACT_HERE, action_id=START_SERVER),
    "S7": Fix(GUIDE, "Update LM Studio from its in-app updater (Settings, then check for "
                     "updates). A headless install (llmster) updates with:\n"
                     "  {lms} daemon update\n" + _LMSTUDIO_CARD),
    "S8": Fix(GUIDE, "Turn \"Serve on Local Network\" off, so only this machine reaches "
                     "LM Studio's server. " + _READS_SETTING),
    "S9": Fix(ACT, "To turn LM Link off, run:\n  {lms} link disable\nTo undo:\n"
                   "  {lms} link enable\n" + _ACT_HERE, action_id=LINK_OFF),
    "S10": Fix(GUIDE, "\"Just-in-Time Model Loading\" decides whether a request for a model "
                      "that is not loaded loads it. " + _READS_SETTING),
    "S11": Fix(GUIDE, "Install the NVIDIA driver:\n  sudo ubuntu-drivers install\nthen "
                      "reboot. IgorLM never runs this: it needs root and a reboot."),
    "S12": Fix(GUIDE, _S12_TEXT),
    "S13": Fix(GUIDE, "Free {need_gb} in the models folder ({models_dir}), or point LM "
                      "Studio's models folder at a bigger disk (LM Studio, My Models)."),
    "S14": Fix(LINK, _S14_TEXT, href="#catalog"),
    "S15": Fix(LINK, _S15_TEXT, href="#catalog"),
    "S16": Fix(LINK, _S16_TEXT, href="#home"),
    "S17": Fix(GUIDE, _S17_TEXT),
    "S18": Fix(GUIDE, _S18_TEXT),
}

# Windows. Checked 2026-12-19 on a Windows 11 machine (LM Studio 0.3.39 installed and not
# running, an NVIDIA card with its driver), without starting LM Studio and without running
# any lms command. The verified rows, and what was checked:
#   S0   the checklist evaluates there (igorlmctl setup's own path, read-only).
#   S2   the address answers with LM Studio's Windows installer (a redirect to
#        installers.lmstudio.ai/win32/x64/<version>/LM-Studio-<version>-x64.exe); "run it at
#        least once" is what lms itself says when it finds no LM Studio.
#   S4   %USERPROFILE%\.lmstudio\bin\lms.exe is there; the `cmd /c` line resolves and runs a
#        program at that path from cmd and from PowerShell; lms's bootstrap (its code, read in
#        lms.exe) appends that bin folder to the user's PATH and says to open a new terminal.
#   S11  the address answers (NVIDIA's driver page); nvidia-smi.exe, which IgorLM reads the
#        card with, is NVIDIA's own program in C:\Windows\System32, put there by the driver.
#   S13  the models folder is the real folder LM Studio downloads to, and S13 measures the
#        free space of the drive that holds it.
# The drafts, and why each is still one:
#   S1a  names an IgorLM installer for Windows, which does not exist yet. The path is the
#        owner's decision: the same ~/.config/igorlm/backends.toml as on Linux.
#   S3, S7, S8, S10, S12   say what to open or press in LM Studio's own window (or the Start
#        menu), which was not opened: the machine's install could not be started.
#   S5, S6, S9   offer an action that starts LM Studio or runs a state-changing lms command,
#        which was not allowed to run. And `lms link` does not exist in the lms.exe of
#        LM Studio 0.3.39: S9's commands are unknown there.
#   S1b, S14, S15, S16, S18   point into IgorLM's own Settings pages or igorlmctl, which do
#        not run on Windows yet.
#   S17  names systemd units; what owns an LM Studio another program starts on Windows is not
#        decided.
_WINDOWS = {
    "S0": Fix(GUIDE, _S0_TEXT),
    "S1a": Fix(GUIDE, "Run the IgorLM installer from your IgorLM checkout: it writes "
                      "%USERPROFILE%\\.config\\igorlm\\backends.toml.", verified=False),
    "S1b": Fix(LINK, _NOT_MANAGED, verified=False, href="#models"),
    "S2": Fix(GUIDE, "Download LM Studio's installer from " + WINDOWS_DOWNLOAD + " and run "
                     "it, then open LM Studio once: you need to run it at least once before "
                     "you can use lms. IgorLM never runs these steps for you.",
              url=WINDOWS_DOWNLOAD),
    "S3": Fix(GUIDE, "Open LM Studio once from the Start menu, then come back. Its first run "
                     "is where you accept LM Studio's terms, and it creates lms.exe.",
              verified=False),
    "S4": Fix(GUIDE, _S4_TEXT),
    "S5": Fix(ACT, "Open LM Studio from the Start menu. " + _ACT_HERE,
              action_id=START_SERVER, verified=False),
    "S6": Fix(ACT, "Start LM Studio's server: open LM Studio and turn the server on in its "
                   "Developer tab, or run:\n  {lms} server start\nTo undo, quit LM Studio "
                   "from its tray icon. " + _ACT_HERE, action_id=START_SERVER, verified=False),
    "S7": Fix(GUIDE, "Update LM Studio from its in-app updater (Settings, then check for "
                     "updates). " + _LMSTUDIO_CARD, verified=False),
    "S8": Fix(GUIDE, "Turn \"Serve on Local Network\" off, so only this machine reaches "
                     "LM Studio's server. " + _READS_SETTING, verified=False),
    "S9": Fix(ACT, "To turn LM Link off, run:\n  {lms} link disable\nTo undo:\n"
                   "  {lms} link enable\n" + _ACT_HERE, action_id=LINK_OFF, verified=False),
    "S10": Fix(GUIDE, "\"Just-in-Time Model Loading\" decides whether a request for a model "
                      "that is not loaded loads it. " + _READS_SETTING, verified=False),
    "S11": Fix(GUIDE, "Install the NVIDIA driver from " + NVIDIA_DRIVERS + ". IgorLM reads "
                      "the card with nvidia-smi, which the driver installs. IgorLM never "
                      "installs a driver.", url=NVIDIA_DRIVERS),
    "S12": Fix(GUIDE, _S12_TEXT,
               verified=False),
    "S13": Fix(GUIDE, "Free {need_gb} on the drive that holds LM Studio's models folder "
                      "({models_dir})."),
    "S14": Fix(LINK, _S14_TEXT, verified=False, href="#catalog"),
    "S15": Fix(LINK, _S15_TEXT, verified=False, href="#catalog"),
    "S16": Fix(LINK, _S16_TEXT, verified=False, href="#home"),
    "S17": Fix(GUIDE, _S17_TEXT, verified=False),
    "S18": Fix(GUIDE, _S18_TEXT, verified=False),
}

FIXES: dict[str, dict[str, Fix]] = {"Linux": _LINUX, "Windows": _WINDOWS}


def _off_loopback_rows(verified: bool) -> dict[str, Fix]:
    """OFF_LOOPBACK's rows. The steps are taken where the engine runs, whatever this machine
    runs, so the text is one text; each OS still verifies its own rows."""
    return {
        "S6": Fix(LINK, "The engine {engine_label} does not answer at {engine_url}, and "
                        "IgorLM does not manage the LM Studio behind it. Where that engine "
                        "runs, open LM Studio and turn its server on, then check that this "
                        "machine can reach that address. If you do not want this engine to "
                        "count, disable it in the Models tab.",
                  verified=verified, href="#models"),
        "S7": Fix(GUIDE, "Update the LM Studio behind the engine {engine_label} "
                         "({engine_url}), where that engine runs, from its in-app updater "
                         "(Settings, then check for updates). IgorLM does not manage that "
                         "LM Studio. If you do not want this engine to count, disable it in "
                         "the Models tab.", verified=verified),
    }


def _none_enabled_rows(verified: bool) -> dict[str, Fix]:
    """NONE_ENABLED's row: the one control is IgorLM's own list, on every OS."""
    return {
        "S6": Fix(LINK, "Open the Models tab, enable at least one engine in your list and "
                        "save. IgorLM has nothing to send work to until one is enabled.",
                  verified=verified, href="#models"),
    }


ENGINE_FIXES: dict[str, dict[str, dict[str, Fix]]] = {
    OFF_LOOPBACK: {"Linux": _off_loopback_rows(True), "Windows": _off_loopback_rows(False)},
    NONE_ENABLED: {"Linux": _none_enabled_rows(True), "Windows": _none_enabled_rows(False)},
}


def _link_on_rows(verified: bool) -> dict[str, Fix]:
    """LINK_ON's row: the same lms verb on every OS (Windows unverified: no lms command
    was run there)."""
    return {
        "S9": Fix(ACT, "IgorLM turned LM Link off. To turn it on again, run:\n"
                       "  {lms} link enable\n" + _ACT_HERE, action_id=LINK_ON,
                  verified=verified),
    }


LINK_FIXES: dict[str, dict[str, dict[str, Fix]]] = {
    LINK_ON: {"Linux": _link_on_rows(True), "Windows": _link_on_rows(False)},
}


def _job_rows(verified: bool) -> dict[str, Fix]:
    """JOB_RUNNING's row: S14 while the install job runs, a link to the card that shows it
    (the one variant a `waiting` verdict shows; setup_check._fix)."""
    return {"S14": Fix(LINK, _S14_JOB_TEXT, verified=verified, href="#catalog")}


JOB_FIXES: dict[str, dict[str, dict[str, Fix]]] = {
    JOB_RUNNING: {"Linux": _job_rows(True), "Windows": _job_rows(False)},
}


def _verify_rows(verified: bool) -> dict[str, Fix]:
    """ON_DISK's row: S14's Verify now, the same act on every OS (Windows unverified: the
    install job does not run there yet)."""
    return {"S14": Fix(ACT, _S14_VERIFY_TEXT, action_id=VERIFY_CHAT, verified=verified)}


VERIFY_FIXES: dict[str, dict[str, dict[str, Fix]]] = {
    ON_DISK: {"Linux": _verify_rows(True), "Windows": _verify_rows(False)},
}
_VARIANTS = {**ENGINE_FIXES, **LINK_FIXES, **JOB_FIXES, **VERIFY_FIXES}


def gb_text(n_bytes: float) -> str:
    """A byte count as setup's texts say it ("13.5 GB"): the one formatter setup_check's
    details and setup_actions' will_run texts share."""
    return f"{n_bytes / _GIB:.1f} GB"


def fix_for(system: str, check_id: str, variant: str | None = None) -> Fix | None:
    """The fix to show for `check_id` on `system`: its row when the OS has a table and the row
    is verified, else None (an OS without a table, or a draft row, shows nothing). Given a
    `variant` (OFF_LOOPBACK, NONE_ENABLED, LINK_ON, JOB_RUNNING or ON_DISK) the row is
    ENGINE_FIXES's, LINK_FIXES's, JOB_FIXES's or VERIFY_FIXES's where the check has one
    there."""
    row = _VARIANTS.get(variant, {}).get(system, {}).get(check_id)
    if row is None:
        row = FIXES.get(system, {}).get(check_id)
    return row if row is not None and row.verified else None
