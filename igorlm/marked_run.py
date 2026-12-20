#!/usr/bin/env python3
"""Run one command and record its exit code as the last line of its output.

    <python> marked_run.py <command> [arguments...]

A long LM Studio verb (lmstudio_jobs: `lms get`, an update) runs detached from the daemon
that started it: in a transient unit of the service manager, which a new daemon re-attaches
to after a restart, or in a process tree of its own. Either way the job later learns how the
verb ended from its log alone, so the command runs under this wrapper, which appends

    igorlm-exit: <code>

once the command has ended (MARK; lmstudio_jobs.exit_from_log() reads it back). This is the
shell line `"$@"; echo "igorlm-exit: $?"` without a shell, so it is the same program on
Linux and on Windows:

  * the command inherits this process's stdin, stdout and stderr: its output goes straight
    to the log, in order, and the mark follows it;
  * <code> is the command's exit code; 128 + N for a command a signal N ended (the shell's
    `$?`); 127 when the command does not exist and 126 when it could not be started, with
    one line saying so (the shell's codes);
  * the mark is written as bytes ending in a bare newline, so it is one line of its own on
    both systems;
  * a wrapper that is stopped itself (the unit's stop, its time limit) writes no mark, as
    the stopped shell wrote none: the job reads that as "ended without recording an exit
    code".

Stdlib only, and it imports nothing of IgorLM: it is started by path, by any Python 3.
"""
import subprocess
import sys

MARK = "igorlm-exit:"
NOT_FOUND, NOT_STARTED = 127, 126


def run(argv):
    """Run `argv` to its end and return the code to record."""
    try:
        code = subprocess.call(argv)
    except FileNotFoundError:
        print(f"{argv[0]}: not found", file=sys.stderr, flush=True)
        return NOT_FOUND
    except OSError as e:
        print(f"{argv[0]}: could not be started: {e}", file=sys.stderr, flush=True)
        return NOT_STARTED
    return 128 - code if code < 0 else code


def main(argv):
    """Run the command named in `argv`, then write the mark. The wrapper's own exit code is
    0 whatever the command's was (as the shell line's was: the echo's)."""
    if not argv:
        print("usage: marked_run.py <command> [arguments...]", file=sys.stderr)
        return 2
    code = run(argv)
    sys.stdout.flush()
    sys.stdout.buffer.write(f"{MARK} {code}\n".encode("ascii"))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
