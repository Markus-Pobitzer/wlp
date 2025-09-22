"""Utility for Git."""

import subprocess


def get_git_hash():
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
    except Exception:
        git_hash = "unknown"
    return git_hash
