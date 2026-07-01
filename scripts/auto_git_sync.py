#!/usr/bin/env python3
"""Debounced auto-commit and push loop for a local Git workspace."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path


def log(message: str) -> None:
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def run_git(repo: Path, args: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc.returncode, proc.stdout.strip()


def status(repo: Path) -> str:
    code, output = run_git(repo, ["status", "--porcelain=v1", "-uall"])
    if code != 0:
        raise RuntimeError(output or "git status failed")
    return output


def upstream_ahead(repo: Path) -> int:
    code, output = run_git(repo, ["rev-list", "--count", "@{u}..HEAD"])
    if code != 0:
        return 0
    try:
        return int(output)
    except ValueError:
        return 0


def git_lock_exists(repo: Path) -> bool:
    git_dir_code, git_dir = run_git(repo, ["rev-parse", "--git-dir"])
    if git_dir_code != 0:
        return False
    git_path = Path(git_dir)
    if not git_path.is_absolute():
        git_path = repo / git_path
    return any((git_path / name).exists() for name in ("index.lock", "shallow.lock"))


def commit_and_push(repo: Path, message_prefix: str) -> None:
    if git_lock_exists(repo):
        log("Git lock is present; waiting for the current Git operation to finish")
        return

    current = status(repo)
    if current:
        code, output = run_git(repo, ["add", "-A"])
        if code != 0:
            log(f"git add failed: {output}")
            return

        code, _ = run_git(repo, ["diff", "--cached", "--quiet"])
        if code != 0:
            message = f"{message_prefix}: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            code, output = run_git(repo, ["commit", "-m", message])
            if code != 0:
                log(f"git commit failed: {output}")
                return
            log(output.splitlines()[0] if output else f"Committed: {message}")

    if current or upstream_ahead(repo) > 0:
        code, output = run_git(repo, ["push"])
        if code != 0:
            log(f"git push failed; will retry: {output}")
            return
        log(output or "Pushed latest commit")


def watch(repo: Path, poll_seconds: float, debounce_seconds: float, message_prefix: str) -> None:
    lock_path = repo / ".git" / "auto_git_sync.lock"
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log(f"Watching {repo} every {poll_seconds:g}s with {debounce_seconds:g}s debounce")

        pending_snapshot = ""
        pending_since = 0.0

        while True:
            try:
                current = status(repo)
                now = time.monotonic()

                if current:
                    if current != pending_snapshot:
                        pending_snapshot = current
                        pending_since = now
                        log("Change detected; waiting for a stable workspace")
                    elif now - pending_since >= debounce_seconds:
                        commit_and_push(repo, message_prefix)
                        pending_snapshot = ""
                        pending_since = 0.0
                else:
                    pending_snapshot = ""
                    pending_since = 0.0
                    if upstream_ahead(repo) > 0:
                        commit_and_push(repo, message_prefix)
            except BlockingIOError:
                log("Another auto-sync process is already running")
                return
            except Exception as exc:  # Keep the watcher alive after transient Git/network errors.
                log(f"auto-sync error; will retry: {exc}")

            time.sleep(poll_seconds)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Auto-sync a Git workspace to its upstream remote.")
    parser.add_argument("--repo", default=os.getcwd(), help="Git workspace path")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--debounce-seconds", type=float, default=15.0)
    parser.add_argument("--message-prefix", default="Auto-sync workspace")
    args = parser.parse_args(argv)

    repo = Path(args.repo).expanduser().resolve()
    watch(repo, args.poll_seconds, args.debounce_seconds, args.message_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
