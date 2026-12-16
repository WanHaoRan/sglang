"""Tests of tree_id.py; no GPU, no network. From agent_cache/evaluations/scripts/ (host; the first test needs git):
  python3 -B -m unittest -q test_tree_id
The first test is the one evaluations/ENGINES.txt rests on: on a folder holding every kind of entry git tells apart,
tree_id.py prints the id git itself records. The second skips a copy that is not on this box.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
AC = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import tree_id  # noqa: E402


def _write(path: str, data: bytes, mode: int = 0o644) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    os.chmod(path, mode)


def _fixture(root: str) -> None:
    """Entries git hashes differently, and entries git leaves out (empty folders, __pycache__, *.pyc)."""
    _write(f"{root}/plain.py", b"x = 1\n")
    _write(f"{root}/empty.txt", b"")
    _write(f"{root}/binary.bin", bytes(range(256)) * 4)
    _write(f"{root}/run.sh", b"#!/bin/sh\necho hi\n", 0o755)
    _write(f"{root}/owner_x", b"owner may run it\n", 0o744)
    _write(f"{root}/group_x", b"only the group may run it: git records 100644\n", 0o654)
    _write(f"{root}/caf\u00e9.txt", b"a name outside ASCII\n")
    # git sorts the folder "a" as "a/": after "a-b" and "a.b", before "a0"
    _write(f"{root}/a/inner.py", b"y = 2\n")
    _write(f"{root}/a-b", b"dash\n")
    _write(f"{root}/a.b", b"dot\n")
    _write(f"{root}/a0", b"zero\n")
    os.symlink("plain.py", f"{root}/link_file")
    os.symlink("a", f"{root}/link_dir")
    os.symlink("missing", f"{root}/link_dangling")
    _write(f"{root}/pkg/__init__.py", b"")
    _write(f"{root}/pkg/__pycache__/__init__.cpython-312.pyc", b"bytecode")
    # the temporary name CPython writes bytecode under before renaming it: skipped with its folder, not as *.pyc
    _write(f"{root}/pkg/__pycache__/__init__.cpython-312.pyc.140234", b"partial bytecode")
    _write(f"{root}/pkg/stale.pyc", b"bytecode")
    _write(f"{root}/only_cache/__pycache__/m.cpython-312.pyc", b"bytecode")
    os.makedirs(f"{root}/empty_dir/deeper")


def _git_tree(repo: str, sub: str) -> str:
    """The tree id git records for repo/sub, with __pycache__ and *.pyc excluded as tree_id.py skips them."""
    home = os.path.join(repo, ".home")
    os.makedirs(home)
    env = dict(os.environ, HOME=home, XDG_CONFIG_HOME=home, GIT_CONFIG_NOSYSTEM="1")
    git = ["git", "-C", repo, "-c", "core.autocrlf=false"]
    subprocess.run(["git", "init", "-q", repo], env=env, check=True)
    with open(os.path.join(repo, ".git", "info", "exclude"), "w") as f:
        f.write("__pycache__/\n*.pyc\n/.home/\n")
    subprocess.run([*git, "add", "-A"], env=env, check=True)
    tree = subprocess.run([*git, "write-tree"], env=env, check=True, capture_output=True, text=True).stdout.strip()
    return subprocess.run([*git, "rev-parse", f"{tree}:{sub}"], env=env, check=True, capture_output=True,
                          text=True).stdout.strip()


def _engines() -> list[list[str]]:
    with open(os.path.join(AC, "evaluations", "ENGINES.txt")) as f:
        return [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]


class TreeIdTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_matches_git(self):
        with tempfile.TemporaryDirectory() as repo:
            _fixture(os.path.join(repo, "fix"))
            self.assertEqual(tree_id.tree_id(os.path.join(repo, "fix")), _git_tree(repo, "fix"))

    def test_engine_copies_match_engines_txt(self):
        """Each copy on this box, and git when the clone holds the commit, against its ENGINES.txt line."""
        rows = _engines()
        self.assertTrue(rows and all(len(r) == 3 and len(r[1]) == 40 and len(r[2]) == 40 for r in rows), rows)
        for name, commit, tree in rows:
            with self.subTest(copy=name):
                if shutil.which("git"):
                    git = subprocess.run(["git", "-C", AC, "rev-parse", "-q", "--verify", f"{commit}:python"],
                                         capture_output=True, text=True)
                    if git.returncode == 0:
                        self.assertEqual(git.stdout.strip(), tree)
                copy = os.path.join(AC, "frozen", name, "python")
                if not os.path.isdir(copy):
                    self.skipTest(f"{copy} is not on this box")
                self.assertEqual(tree_id.tree_id(copy), tree)


if __name__ == "__main__":
    unittest.main()
