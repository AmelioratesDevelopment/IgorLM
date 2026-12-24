# get-igorlm.ps1 - one command that downloads IgorLM and starts its installer, on Windows.
# On Linux: get-igorlm.sh.
#
#   irm https://raw.githubusercontent.com/AmelioratesDevelopment/IgorLM/main/get-igorlm.ps1 | iex
#
# Paste that line into PowerShell. It needs Claude Code; everything else it brings or asks to
# bring:
#
#   1. Git for Windows and Python 3.11 or newer: when one is missing it asks, then installs it
#      with winget (Windows' own package manager). Nothing else is ever installed here. (LM
#      Studio is the installer's to ask about: when none is found it offers to install LM
#      Studio's headless engine with LM Studio's own installer.)
#   2. The code: `git clone` into %USERPROFILE%\IgorLM. A folder that already holds an
#      installed IgorLM is used as it is and never changed here (`igorlmctl update` is what
#      updates it); one that an earlier run only downloaded is brought up to date first.
#   3. The installer: that folder's install.cmd, which does the rest and says what it did.
#
# This file only gets the code and starts the installer. Everything an install does is in
# igorlm\installer.py, ONE program for Linux and Windows. Run it again at any time: every
# part is idempotent.
#
# Environment (all optional):
#   IGORLM_GET_DIR    where the code goes (default %USERPROFILE%\IgorLM)
#   IGORLM_GET_REF    the branch or tag to clone (default: the repository's default branch)
#   IGORLM_GET_REPO   the repository to clone
#   IGORLM_GET_ARGS   flags for the installer, e.g. --check (report, change nothing)
#   IGORLM_GET_YES    1: install a missing Git or Python without asking
#
# Written for Windows PowerShell 5.1 and PowerShell 7, ASCII only. It runs through `iex` in
# the user's own session, so it lives in one script block (no variable or preference of
# theirs is changed) and never calls `exit`, which would close their window: the outcome is
# in $LASTEXITCODE, 0 for an install that finished.
& {
    $ErrorActionPreference = 'Continue'      # this block's own; the session's is not touched
    $repo = 'https://github.com/AmelioratesDevelopment/IgorLM.git'
    if ($env:IGORLM_GET_REPO) { $repo = $env:IGORLM_GET_REPO }
    $dir = Join-Path $env:USERPROFILE 'IgorLM'
    if ($env:IGORLM_GET_DIR) { $dir = $env:IGORLM_GET_DIR }
    $floor = 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'

    function Say($text) { Write-Host "[get-igorlm] $text" }

    function Fail($text) {
        Say $text
        $global:LASTEXITCODE = 1
    }

    # Whether a program answers with exit code 0. One that is not there, and the Microsoft
    # Store's placeholder `python` (which only opens the Store), are a plain "no".
    function Answers($program, $arguments) {
        try {
            & $program @arguments 2>$null | Out-Null
            return ($LASTEXITCODE -eq 0)
        } catch {
            return $false
        }
    }

    function HaveGit { return (Answers 'git' @('--version')) }

    function HavePython { return (Answers 'python' @('-c', $floor)) }

    # What an installer just added to PATH, for this session too: the folders the system and
    # the user now list that this session does not have yet. Nothing is taken away.
    function LearnPath {
        $have = $env:Path -split ';'
        foreach ($scope in 'Machine', 'User') {
            foreach ($entry in ([Environment]::GetEnvironmentVariable('Path', $scope) -split ';')) {
                if ($entry -and ($have -notcontains $entry)) {
                    # In front: a Python just installed must come before the Store's placeholder.
                    $env:Path = "$entry;$env:Path"
                    $have += $entry
                }
            }
        }
    }

    function Agreed($question) {
        if ($env:IGORLM_GET_YES -eq '1') { return $true }
        $answer = Read-Host "[get-igorlm] $question [Y/n]"
        return ($answer -eq '' -or $answer -match '^[Yy]')
    }

    # $true when `name` answers afterwards. `byHand` is what the user does without winget.
    function Bring($name, $package, $have, $byHand) {
        if (& $have) { return $true }
        if (-not (Answers 'winget' @('--version'))) {
            Say "$name was not found, and neither was winget to install it with."
            Say $byHand
            return $false
        }
        if (-not (Agreed "$name was not found. Install it now with winget ($package)?")) {
            Say $byHand
            return $false
        }
        # Started as a process of its own: what it prints goes to the window, not into this
        # function's answer.
        Start-Process -FilePath 'winget' -Wait -NoNewWindow -ArgumentList @(
            'install', '--id', $package, '--exact', '--source', 'winget',
            '--accept-source-agreements', '--accept-package-agreements')
        LearnPath
        if (& $have) { return $true }
        Say "$name still does not answer in this window. Open a NEW PowerShell window and run the same command again."
        return $false
    }

    $git = Bring 'Git for Windows' 'Git.Git' ${function:HaveGit} `
        'Install it from https://git-scm.com/download/win, open a NEW PowerShell window and run the same command again.'
    $python = Bring 'Python 3.11 or newer' 'Python.Python.3.13' ${function:HavePython} `
        'Install it from https://www.python.org/downloads/windows/ (tick "Add python.exe to PATH"), open a NEW PowerShell window and run the same command again.'
    if (-not ($git -and $python)) {
        Fail 'IgorLM was not downloaded: the above is needed first.'
        return
    }

    $installer = Join-Path $dir 'install.cmd'
    if (Test-Path -LiteralPath $installer) {
        if ((Test-Path -LiteralPath (Join-Path $dir '.git')) -and -not (Test-Path -LiteralPath (Join-Path $dir '.venv'))) {
            # Downloaded by an earlier run that the installer ended before its first change.
            Say "IgorLM's code is already in $dir and nothing is installed from it yet: getting the newest"
            & git -C $dir pull --ff-only --quiet
            if ($LASTEXITCODE -ne 0) { Say 'could not get the newest code (see above): going on with what is there' }
        } else {
            Say "IgorLM is already in $dir (not changed here: igorlmctl update is what updates it)."
        }
    } elseif ((Test-Path -LiteralPath $dir) -and (Get-ChildItem -LiteralPath $dir -Force | Select-Object -First 1)) {
        Fail "$dir exists and is not IgorLM. Move it away, or name another folder in IGORLM_GET_DIR, and run the same command again."
        return
    } else {
        Say "downloading IgorLM into $dir"
        $clone = @('clone')
        if ($env:IGORLM_GET_REF) { $clone += @('--branch', $env:IGORLM_GET_REF) }
        $made = -not (Test-Path -LiteralPath $dir)
        & git @clone $repo $dir
        if ($LASTEXITCODE -ne 0) {
            Fail "git clone of $repo failed (see above). Nothing was installed."
            return
        }
        if (-not (Test-Path -LiteralPath $installer)) {
            # The clone worked, and what it brought has no installer for Windows (an IgorLM
            # from before Windows was supported, or a branch without it). The folder is this
            # run's own doing: it goes again, so that the next run is not stopped by it.
            $what = 'the default branch'
            if ($env:IGORLM_GET_REF) { $what = "'$($env:IGORLM_GET_REF)'" }
            if ($made) { Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue }
            Fail "the IgorLM that was downloaded ($what of $repo) has no installer for Windows (install.cmd). Nothing was installed and the download was removed. Name a version that has one in IGORLM_GET_REF and run the same command again."
            return
        }
        # This folder is this script's doing, so `igorlmctl uninstall --all` may remove it.
        Set-Content -LiteralPath (Join-Path $dir '.git\igorlm-fetched') -Value 'get-igorlm' -Encoding ASCII
    }

    $flags = @()
    if ($env:IGORLM_GET_ARGS) { $flags = @($env:IGORLM_GET_ARGS -split '\s+' | Where-Object { $_ }) }
    Say "starting the installer: $installer $flags"
    & $installer @flags
    $ended = $LASTEXITCODE
    # What the installer added to the user's PATH (igorlmctl's folder, when they said yes), for
    # this window too.
    LearnPath
    $global:LASTEXITCODE = $ended
    if ($LASTEXITCODE -ne 0) {
        Say "IgorLM is not installed yet (the installer ended with exit code $LASTEXITCODE): what to do is above."
    }
}
