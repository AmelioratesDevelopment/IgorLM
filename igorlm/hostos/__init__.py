"""The host layer: the ONE place IgorLM's code differs by operating system.

IgorLM runs on Linux and on Windows from one code base. A module that needs something the two
systems do differently (a file lock, a permission bit, replacing a file another process has
open) asks this package, and holds no `if windows` of its own. A new feature written against
this package therefore works on both, and a new OS difference is one more function here.

  locks    an exclusive, non-blocking lock on an open file (flock | a locked byte range)
  files    private permission bits and replacing a file, where the two systems differ

Stdlib only, and it parses as Python 3.11: the gate hooks and `igorlmctl` import it on the
system Python, not the daemon's venv. Importing it runs nothing and reads nothing.
"""
import sys

WINDOWS = sys.platform.startswith("win")
