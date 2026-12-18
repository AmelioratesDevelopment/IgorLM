# IT-H1: the Settings TUI on the reference server (user-run)

feature_settings_tui IT-H1 / SC-4. Run by hand on the reference host. Nothing here is automated,
and no test runs it. Record the `TERM` value and any key that misbehaves.

## Before

1. Over SSH on the reference server-only host (headless LM Studio, no desktop), update this checkout, then restart the daemon so it runs this
   branch: `igorlmctl update` (or `git pull` and `systemctl --user restart igorlm`).
2. Check the system Python has curses: `python3 -c "import curses; print(curses.version)"`.
   An ImportError here is a finding. The TUI would refuse with a message, the credit and the
   `ssh -L` alternative.
3. Note `echo $TERM` and the SSH client in use.

## Steps

1. `igorlmctl settings`. It prints the URL, then a line pointing at `igorlmctl tui`.
2. `igorlmctl tui`. Models opens. Check that the last line of the screen reads
   `IgorLM, created by Blake Azuela`, here and on every screen below.
3. Press `2`, `3`, `4`, `1`. Each tab draws. On the rail, Up and Down move the marker and Enter
   shows the tab.
4. Model catalog (`2`): the entry shows `Install (disabled):` with the daemon's reason, and the
   tab shows `View only: LM Studio is managed outside IgorLM on this host ...` (the reference
   host is view-only). Tab into the entries and press Enter to expand one. PgUp and PgDn scroll.
5. LM Studio (`3`): the setup checklist, the facts and, if LM Studio were missing, the
   install steps labelled "IgorLM never runs them". Press `r` to refresh.
6. About (`4`): the credit, the licence, the commit, the documentation line.
7. `?` opens the help and `Esc` closes it. Check that Esc reacts at once, with no lag of a
   second or so.
8. Models (`1`), a no-op save: Tab into the list, press `J` then `K` (the order is unchanged,
   but the edit marker shows), then `s`. Expect a result line ("applied", or a warning saying
   why not). Then `igorlmctl models` shows the same list.
9. Press `t`. The connection test result shows next to `Test:`.
10. Make an edit (`J`), then press `q`. The confirmation appears; Enter or `n` keeps the
    edits. Press `R`, then `y` to reload from disk.
11. Shift-Tab moves focus backwards. Note it if it does nothing; Tab alone also reaches every
    part.
12. Resize the terminal window. The screen redraws at the new size and the credit stays on
    the last line.
13. Stop the daemon (`systemctl --user stop igorlm`) with the TUI open. The Model catalog,
    LM Studio and About tabs show "IgorLM is not answering" with a retry countdown. Models,
    once loaded, keeps its list under "Not saved, IgorLM is not answering" and refuses Save. Start it again. The TUI recovers by
    itself; Models keeps any unsaved edit.
14. Repeat steps 2-7 inside `tmux` (TERM is `tmux-256color` or `screen`).
15. `q` quits, and the shell prompt is intact (typing echoes).

## Report back

The TERM values, the SSH client, and per step: ok, or what happened instead.
