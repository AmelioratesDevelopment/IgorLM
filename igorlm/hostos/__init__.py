"""The host layer: the ONE place IgorLM's code differs by operating system.

IgorLM runs on Linux and on Windows from one code base. A module that needs something the two
systems do differently (a file lock, a permission bit, replacing a file another process has
open) asks this package, and holds no `if windows` of its own. A new feature written against
this package therefore works on both, and a new OS difference is one more function here.

  locks      an exclusive, non-blocking lock on an open file (flock | a locked byte range)
  files      private permission bits, replacing a file a reader has open, a temporary file
             or directory that fails at once where it cannot be made, append-only logs
  links      a name for a directory that lives elsewhere (a symlink | a junction)
  procs      facts about processes (owner, program, arguments, parent, start time), the
             host's memory, and starting and ending processes and whole process trees
             (/proc and signals | the Windows API and Job Objects)
  tools      external programs: what they are called, where they are, the bash that runs
             IgorLM's scripts, and where a program finds its libraries
  net        who listens on a TCP port, this machine's interfaces, and the bounded "is this
             loopback port up" probe every local request asks first
  paths      who owns a path, whether this user may write in it, a program file's version
  devices    the display controllers on the PCI bus, driver or not
  machine    the operating system's name and the processor's, for a record of where
             something was measured
  desktop    whether this process is on a desktop, and the ONE function that hands a page
             to the desktop's opener (which IGORLM_NO_OPEN=1 shuts)
  services   IgorLM's services under Task Scheduler: the Windows half of
             igorlm/service_control.py, which is the interface every module calls
  supervise  the program a Windows service task runs: what systemd is to a unit's process

Each module's docstring states its contract and both mechanisms. `WINDOWS` (below) is the
package's own answer to "which system is this"; no module outside it asks.

Stdlib only, and it parses as Python 3.11: the gate hooks and `igorlmctl` import it on the
system Python, not the daemon's venv. Importing it runs nothing and reads nothing.
"""
import sys

WINDOWS = sys.platform.startswith("win")
