"""A name for a directory that lives somewhere else: a symbolic link on Linux, a directory
junction on Windows.

  directory(target, link)   make `link` name the existing directory `target`
  is_link(path)             whether `path` is itself such a name (not what it names)
  remove(path)              remove the name, never what it names; whether one was removed

The contract every caller relies on, on both systems:

  * a program that opens `<link>/sub/file` reads `<target>/sub/file`, and os.path.realpath of
    anything under the link is the path under the target;
  * making one needs no rights beyond writing in the link's folder;
  * removing the link leaves the target and everything in it untouched. remove() only ever
    removes a link: a real directory or file at `path` is left alone and reads as False.

Linux: os.symlink. Windows has symbolic links too, but creating one needs a privilege an
ordinary account lacks (or Developer Mode), so the link is a directory junction: no privilege,
absolute target, directories on this machine's own volumes only, which is all IgorLM links.
shutil.rmtree does not enter either kind (it removes the link), but a caller that deletes a
tree holding a link to something precious calls remove() on the link first, so no tool's
idea of a junction stands between a clean-up and the user's files.

Stdlib only.
"""
import os
import stat

from igorlm.hostos import WINDOWS

if WINDOWS:
    import _winapi

    def _is_junction(path):
        try:
            st = os.lstat(path)
        except OSError:
            return False
        return bool(st.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT) \
            and st.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT

    def directory(target, link):
        """Make `link` a junction to the directory `target`. Raises OSError (FileExistsError
        when `link` exists, NotADirectoryError when `target` is no directory)."""
        target = os.path.abspath(target)
        if not os.path.isdir(target):
            raise NotADirectoryError(f"{target} is not a directory")
        _winapi.CreateJunction(target, link)

    def is_link(path):
        """Whether `path` is a junction or a symbolic link."""
        return os.path.islink(path) or _is_junction(path)

    def remove(path):
        """Remove the link at `path` (not its target). False when `path` is no link."""
        if os.path.islink(path):
            try:
                os.unlink(path)
            except OSError:
                os.rmdir(path)                 # a symbolic link to a directory
            return True
        if _is_junction(path):
            os.rmdir(path)                     # removes the junction; never enters it
            return True
        return False
else:
    def directory(target, link):
        """Make `link` a symbolic link to the directory `target`. Raises OSError
        (FileExistsError when `link` exists, NotADirectoryError when `target` is no
        directory)."""
        if not os.path.isdir(target):
            raise NotADirectoryError(f"{target} is not a directory")
        os.symlink(target, link, target_is_directory=True)

    def is_link(path):
        """Whether `path` is a symbolic link."""
        return os.path.islink(path)

    def remove(path):
        """Remove the link at `path` (not its target). False when `path` is no link."""
        if not os.path.islink(path):
            return False
        os.unlink(path)
        return True
