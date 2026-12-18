"""The maintainer release tool's one refusal type (shared by release.py and publish.py)."""


class Refused(Exception):
    """The release cannot be built, verified or published as asked; the message says why."""
