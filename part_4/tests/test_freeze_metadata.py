#!/usr/bin/env python
"""Freeze metadata must inspect the Part 4 subtree, including untracked files."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import make_freeze  # noqa: E402


def git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    with tempfile.TemporaryDirectory() as d:
        repo = os.path.join(d, "repo")
        part = os.path.join(repo, "rime_part4")
        os.makedirs(part)
        git(["init", "-q"], repo)
        git(["config", "user.email", "test@example.invalid"], repo)
        git(["config", "user.name", "Test"], repo)
        source = os.path.join(part, "source.txt")
        open(source, "w", encoding="utf-8").write("committed\n")
        git(["add", "rime_part4/source.txt"], repo)
        git(["commit", "-qm", "test"], repo)

        original_root, original_run = make_freeze.ROOT, make_freeze.run
        make_freeze.ROOT = part
        make_freeze.run = lambda cmd, cwd=None: subprocess.run(
            cmd, cwd=cwd or part, capture_output=True, text=True, check=False
        ).stdout.strip()
        try:
            clean = make_freeze.git_info()
            assert clean["directory_in_repository"] == "rime_part4", clean
            assert clean["working_tree_clean"], clean["dirty_files"]
            open(os.path.join(part, "new_untracked.txt"), "w", encoding="utf-8").write("not frozen\n")
            dirty = make_freeze.git_info()
            assert not dirty["working_tree_clean"], "untracked Part 4 file was missed"
            assert any("new_untracked.txt" in line for line in dirty["dirty_files"]), dirty["dirty_files"]
        finally:
            make_freeze.ROOT, make_freeze.run = original_root, original_run
    print("ALL PASS")


if __name__ == "__main__":
    main()
