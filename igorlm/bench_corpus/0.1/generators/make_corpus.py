"""Generate IgorLM benchmark corpus 0.1 (feature_igorlm_bench Task 1.2).

    python3 -B generators/make_corpus.py [--out DIR]

Writes every synthetic file, the task files and manifest.json into DIR (default: this
corpus version's own directory). The vendored files and these generators are copied from
this directory when DIR is elsewhere, so a regeneration into a temporary directory must
reproduce the committed corpus byte for byte (tests/test_bench_corpus.py T-1).

Material (decision D-B8, 2026-11-22): synthetic, seeded material plus a handful of
permissively licensed third-party files (vendored/, each with its SPDX id, source and licence
text in the manifest). No IgorLM source code is in the corpus. Stdlib only; no network.
"""
import argparse
import json
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION_DIR = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(VERSION_DIR)))
sys.path.insert(0, REPO)
sys.dont_write_bytecode = True        # a __pycache__ in the corpus would be pinned, then lost

from gen_repos import SHOP, relay  # noqa: E402
from gen_scripts import SCRIPTS  # noqa: E402
from gen_tasks import Builder  # noqa: E402
from gen_world import World  # noqa: E402

from igorlm import bench_corpus  # noqa: E402

VERSION = "0.1"
SEED = 20261122
RUBRIC_VERSION = "r1"
COPIED = ("generators", "vendored")
LICENCES = {
    "vendored/annotated_types/": {
        "spdx": "MIT", "source": "PyPI annotated-types 0.8.0, annotated_types/__init__.py",
        "copyright": "Copyright (c) 2022 the contributors",
        "licence_file": "vendored/annotated_types/LICENSE"},
    "vendored/click/": {
        "spdx": "BSD-3-Clause", "source": "PyPI click 8.5.0, click/_textwrap.py",
        "copyright": "Copyright 2014 Pallets", "licence_file": "vendored/click/LICENSE.txt"},
    "vendored/idna/": {
        "spdx": "BSD-3-Clause", "source": "PyPI idna 3.19, idna/intranges.py",
        "copyright": "Copyright (c) 2013-2026, Kim Davies and contributors.",
        "licence_file": "vendored/idna/LICENSE.md"},
    "vendored/starlette/": {
        "spdx": "BSD-3-Clause",
        "source": "PyPI starlette 1.6.0, starlette/convertors.py and starlette/datastructures.py",
        "copyright": "Copyright (c) 2018, Encode OSS Ltd",
        "licence_file": "vendored/starlette/LICENSE.md"},
}


def build():
    """(files {path: text|bytes}, tasks {tool: [task]}) for the corpus."""
    world = World(SEED)
    world.build_config()
    world.build_core()
    world.build_docs()
    world.build_depot()
    world.build_logs()
    world.build_data()
    world.build_images()
    for path, text in SHOP.items():
        world.put(f"repos/shop/{path}", text)
    relay_files, names = relay(random.Random(SEED + 1))
    for path, text in relay_files.items():
        world.put(path, text)
    for path, text in SCRIPTS.items():
        world.put(path, text)
    vendored_root = VERSION_DIR
    for rel in sorted(bench_corpus.file_hashes(os.path.join(vendored_root, "vendored"))):
        with open(os.path.join(vendored_root, "vendored", rel), encoding="utf-8") as f:
            world.files[f"vendored/{rel}"] = f.read()
    builder = Builder(world)
    for step in (builder.locate, builder.digest, builder.search, builder.run_and_digest,
                 builder.describe_image, builder.draft, builder.commit_message):
        step()
    builder.clew(names)
    for rel in list(world.files):
        if rel.startswith("vendored/"):
            del world.files[rel]              # copied verbatim below, never rewritten
    return world.files, builder.tasks


def write(out):
    """Write the corpus into `out` (see the module docstring)."""
    files, tasks = build()
    if os.path.realpath(out) != os.path.realpath(VERSION_DIR):
        for name in COPIED:
            shutil.copytree(os.path.join(VERSION_DIR, name), os.path.join(out, name),
                            ignore=shutil.ignore_patterns("__pycache__"))
    for rel, content in sorted(files.items()):
        path = os.path.join(out, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        mode = "wb" if isinstance(content, bytes) else "w"
        with open(path, mode, **({} if mode == "wb" else {"encoding": "utf-8"})) as f:
            f.write(content)
    task_files = {}
    for tool in bench_corpus.TOOLS:
        rel = f"tasks/{tool}.jsonl"
        task_files[tool] = rel
        with open(os.path.join(out, rel), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(t, sort_keys=True) + "\n" for t in tasks[tool]))
    every = [t for tool in bench_corpus.TOOLS for t in tasks[tool]]
    bench_corpus.write_manifest(
        out, schema=bench_corpus.SCHEMA, version=VERSION, split="public",
        rubric_version=RUBRIC_VERSION, seed=SEED, tasks=task_files,
        quick=bench_corpus.quick_pick(every, SEED), weights=None, reference_mix=None,
        licences=LICENCES)


def main(argv):
    """Parse --out and write the corpus there."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=VERSION_DIR)
    args = parser.parse_args(argv)
    os.makedirs(os.path.join(args.out, "tasks"), exist_ok=True)
    write(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
