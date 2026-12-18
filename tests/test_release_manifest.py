#!/usr/bin/env python3
"""Tests for igorlm/release/manifest.py: the signed manifest's schema and the one version
comparison (feature_release_updates FR-3, FR-10, Task 1.3: T-7 and the comparison half of T-13).

  * T-7   a manifest round-trips through dumps/parse byte for byte, and the strict parser refuses
          an unknown schema, a missing sha256 and a non-integer state_schema, each with its own
          typed reason;
  * T-13  versions are MAJOR.MINOR.PATCH integers compared numerically (0.10.0 > 0.9.9), and a
          malformed version is refused rather than guessed;
  * the archive URL is resolved relative to the manifest's URL.

Run: python3 tests/test_release_manifest.py
"""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_fixture import ROOT  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.release import manifest  # noqa: E402

DOC = {"schema": 1, "product": "igorlm", "channel": "pilot", "version": "0.9.4",
       "published": "2026-11-23T16:00:00Z", "min_version": "0.9.0", "requires_python": "3.11",
       "state_schema": 1, "notes": "Grüße: catalog update",
       "archive": {"name": "igorlm-0.9.4.zip", "url": "igorlm-0.9.4.zip",
                   "sha256": "ab" * 32, "size": 123456}}


DELETE = object()


def doc(**changes) -> dict:
    """DOC with top-level changes; a value of DELETE removes the key."""
    d = copy.deepcopy(DOC)
    for k, v in changes.items():
        if v is DELETE:
            d.pop(k)
        else:
            d[k] = v
    return d


def refused(data: bytes, reason: str, field: str | None = None) -> None:
    try:
        manifest.parse(data)
    except manifest.ManifestError as e:
        assert e.reason == reason, (e.reason, reason, str(e))
        if field is not None:
            assert e.field == field, (e.field, field, str(e))
        return
    raise AssertionError(f"parse accepted {data[:120]!r}")


def enc(d) -> bytes:
    return json.dumps(d).encode()


def t7_a_manifest_round_trips_byte_for_byte():
    m = manifest.parse(enc(DOC))
    assert (m.version, m.channel, m.state_schema, m.archive.sha256, m.archive.size) == \
        ("0.9.4", "pilot", 1, "ab" * 32, 123456), m
    data = manifest.dumps(m)
    assert data.endswith(b"\n") and "Grüße".encode() in data, data
    assert manifest.dumps(manifest.parse(data)) == data
    assert json.loads(data) == DOC


def t7_an_unknown_schema_is_refused():
    refused(enc(doc(schema=2)), "schema")
    refused(enc(doc(schema="1")), "schema")
    refused(enc(doc(schema=DELETE)), "schema")


def t7_a_missing_sha256_is_refused():
    d = doc()
    del d["archive"]["sha256"]
    refused(enc(d), "missing", "archive.sha256")
    refused(enc(doc(version=DELETE)), "missing", "version")


def t7_a_non_integer_state_schema_is_refused():
    for bad in ("1", 1.0, True, None):
        refused(enc(doc(state_schema=bad)), "type", "state_schema")


def t7_values_are_checked_not_only_types():
    bad_sha = doc()
    bad_sha["archive"]["sha256"] = "AB" * 32
    refused(enc(bad_sha), "value", "archive.sha256")
    bad_size = doc()
    bad_size["archive"]["size"] = 0
    refused(enc(bad_size), "value", "archive.size")
    bad_name = doc()
    bad_name["archive"]["name"] = "../igorlm.zip"
    refused(enc(bad_name), "value", "archive.name")
    refused(enc(doc(version="0.9")), "value", "version")
    refused(enc(doc(min_version="v0.9.0")), "value", "min_version")
    refused(enc(doc(requires_python="3")), "value", "requires_python")
    refused(enc(doc(published="2026-11-23 16:00:00")), "value", "published")
    refused(enc(doc(published="2026-1-5T1:2:3Z")), "value", "published")
    refused(enc(doc(channel="Pilot!")), "value", "channel")
    refused(enc(doc(state_schema=-1)), "value", "state_schema")


def t7_not_json_or_not_an_object_is_refused():
    refused(b"{", "json")
    refused(b"[]", "json")
    refused(b"\xff\xfe", "json")


def t7_unknown_fields_are_ignored_within_a_schema():
    m = manifest.parse(enc(doc(future_field={"x": 1})))
    assert m.version == "0.9.4"


def t13_versions_compare_as_integers():
    assert manifest.compare("0.10.0", "0.9.9") == 1
    assert manifest.compare("0.9.4", "0.9.4") == 0
    assert manifest.compare("0.9.3", "0.9.4") == -1
    assert manifest.compare("1.0.0", "0.99.99") == 1
    assert manifest.parse_version("10.0.3") == (10, 0, 3)
    for bad in ("0.9", "0.9.4.1", "0.09.4", "v0.9.4", "0.9.4-rc1", "", " 0.9.4", "0.9.x"):
        try:
            manifest.parse_version(bad)
        except ValueError:
            continue
        raise AssertionError(f"parse_version accepted {bad!r}")


def t13_requires_python_is_a_minimum():
    assert manifest.python_ok("3.11", (3, 11, 4))
    assert manifest.python_ok("3.11", (3, 12, 0))
    assert not manifest.python_ok("3.13", (3, 12, 9))


def t7_the_archive_url_resolves_against_the_manifest_url():
    m = manifest.parse(enc(DOC))
    base = "https://git.example/o/r/releases/download/channel-pilot/manifest.json"
    assert manifest.archive_url(base, m.archive) == \
        "https://git.example/o/r/releases/download/channel-pilot/igorlm-0.9.4.zip"
    up = doc()
    up["archive"]["url"] = "../v0.9.4/igorlm-0.9.4.zip"
    assert manifest.archive_url(base, manifest.parse(enc(up)).archive) == \
        "https://git.example/o/r/releases/download/v0.9.4/igorlm-0.9.4.zip"
    absolute = doc()
    absolute["archive"]["url"] = "https://cdn.example/igorlm-0.9.4.zip"
    assert manifest.archive_url(base, manifest.parse(enc(absolute)).archive) == \
        "https://cdn.example/igorlm-0.9.4.zip"


if __name__ == "__main__":
    fx.run([t7_a_manifest_round_trips_byte_for_byte, t7_an_unknown_schema_is_refused,
            t7_a_missing_sha256_is_refused, t7_a_non_integer_state_schema_is_refused,
            t7_values_are_checked_not_only_types, t7_not_json_or_not_an_object_is_refused,
            t7_unknown_fields_are_ignored_within_a_schema, t13_versions_compare_as_integers,
            t13_requires_python_is_a_minimum, t7_the_archive_url_resolves_against_the_manifest_url])
