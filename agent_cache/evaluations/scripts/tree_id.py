"""Print the git tree id of a folder, the id `git add` of its files would give it, without git and without writing.

    python3 -B evaluations/scripts/tree_id.py frozen/engine_main1f68_20261201/python

-> prints one 40-hex id. It equals `git rev-parse <commit>:python` when the folder holds exactly that commit's python/
(evaluations/ENGINES.txt); one changed, missing or extra file, or one changed executable bit, gives another id.
As git does: a file is mode 100755 when its owner may run it, else 100644; a symlink is 120000 and hashes its target;
folders with nothing to track are left out. Unlike git add, every __pycache__ folder and *.pyc file is skipped, since
Python writes them into the copy it imports. Stdlib only; SHA-1 object ids (this repository's format).
"""
from __future__ import annotations

import hashlib
import os
import stat
import sys

SKIP_DIR = b"__pycache__"
SKIP_SUFFIX = b".pyc"
EMPTY_TREE = hashlib.sha1(b"tree 0\0").hexdigest()


def _object_id(kind: bytes, body: bytes) -> bytes:
    return hashlib.sha1(b"%s %d\0%s" % (kind, len(body), body)).digest()


def _entry(entry: os.DirEntry) -> tuple[bytes, bytes, bytes] | None:
    """(sort key, mode, raw id) of one folder entry, or None when git would not track it."""
    name = entry.name
    if name == b".git":
        sys.exit(f"STOP: {os.fsdecode(entry.path)}: a nested git repository; tree_id.py hashes plain folders only")
    if entry.is_symlink():
        return name, b"120000", _object_id(b"blob", os.readlink(entry.path))
    if entry.is_dir(follow_symlinks=False):
        sub = None if name == SKIP_DIR else _tree(entry.path)
        # git orders a folder as if its name ended in "/"
        return None if sub is None else (name + b"/", b"40000", sub)
    if entry.is_file(follow_symlinks=False):
        if name.endswith(SKIP_SUFFIX):
            return None
        mode = b"100755" if entry.stat(follow_symlinks=False).st_mode & stat.S_IXUSR else b"100644"
        with open(entry.path, "rb") as f:
            return name, mode, _object_id(b"blob", f.read())
    sys.exit(f"STOP: {os.fsdecode(entry.path)} is not a file, folder or symlink; git cannot track it")


def _tree(path: bytes) -> bytes | None:
    """Raw id of the tree under path, or None when nothing in it would be tracked (git keeps no empty folders)."""
    with os.scandir(path) as it:
        entries = sorted(e for e in map(_entry, it) if e is not None)
    if not entries:
        return None
    body = b"".join(b"%s %s\0%s" % (mode, key.rstrip(b"/"), oid) for key, mode, oid in entries)
    return _object_id(b"tree", body)


def tree_id(folder: str) -> str:
    oid = _tree(os.fsencode(folder))
    return EMPTY_TREE if oid is None else oid.hex()


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: tree_id.py <folder>")
    if not os.path.isdir(sys.argv[1]) or os.path.islink(sys.argv[1]):
        sys.exit(f"STOP: {sys.argv[1]} is not a folder")
    print(tree_id(sys.argv[1]))


if __name__ == "__main__":
    main()
