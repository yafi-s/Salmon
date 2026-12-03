"""Commit and push a verified Salmon checkpoint to GitHub (yafi-s/Salmon).

Verifies fresh checkpoint load from disk, ensures every file is <90MB,
writes clean commit message with Co-authored-by trailer, creates a git tag, and pushes.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmon.checkpoint import load_checkpoint
from salmon.engine import SalmonEngine


def git_run(repo_dir: Path, args: list[str], with_auth: bool = False) -> str:
    env = os.environ.copy()
    cmd = ["git"]
    if with_auth:
        token = env.get("QUALIA_GITHUB_BASIC")
        if not token:
            raise RuntimeError("QUALIA_GITHUB_BASIC environment variable is not set")
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_CONFIG_COUNT"] = "2"
        env["GIT_CONFIG_KEY_0"] = "http.extraHeader"
        env["GIT_CONFIG_VALUE_0"] = f"Authorization: Basic {token}"
        env["GIT_CONFIG_KEY_1"] = "http.followRedirects"
        env["GIT_CONFIG_VALUE_1"] = "false"
    proc = subprocess.run(
        cmd + args,
        cwd=str(repo_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return proc.stdout.strip()


def verify_checkpoint(ckpt_dir: Path) -> None:
    # Check file sizes (< 90 MB per file for GitHub safety)
    for p in ckpt_dir.rglob("*"):
        if p.is_file():
            mb = p.stat().st_size / (1024 * 1024)
            if mb > 90.0:
                raise RuntimeError(f"File {p} is {mb:.1f} MB (>90 MB GitHub safety limit)")

    # Verify fresh load & single-pass move prediction
    model = load_checkpoint(ckpt_dir, device="cpu")
    eng = SalmonEngine(model, device="cpu", use_bf16=False)
    pred = eng.predict_move(chess.Board(), search_nodes=1)
    assert pred.move in chess.Board().legal_moves
    print(f"Verified checkpoint {ckpt_dir}: {model.num_parameters():,} params, startpos -> {pred.move.uci()} (wp={pred.win_prob:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Salmon")
    parser.add_argument("--ckpt", default=None, help="Checkpoint dir relative to repo root to verify")
    parser.add_argument("--tag", default=None, help="Optional git tag (e.g. v0.1)")
    parser.add_argument("--title", required=True, help="Commit headline")
    parser.add_argument("--body", default="", help="Commit body details")
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()

    repo_dir = Path(args.repo).resolve()
    if args.ckpt:
        verify_checkpoint(repo_dir / args.ckpt)

    git_run(repo_dir, ["add", "-A"])
    status = git_run(repo_dir, ["status", "--short"])
    if not status:
        print("Nothing to commit.")
        return
    print("Staged changes:\n" + status)

    msg_parts = [args.title.strip()]
    if args.body.strip():
        msg_parts.append("")
        msg_parts.append(args.body.strip())
    msg_parts.append("")
    msg_parts.append("Co-authored-by: Qualia <noreply@quadrillion.io>")
    commit_msg = "\n".join(msg_parts)

    git_run(repo_dir, ["commit", "-m", commit_msg])
    sha = git_run(repo_dir, ["rev-parse", "--short", "HEAD"])
    print(f"Committed {sha}: {args.title}")

    if args.tag:
        git_run(repo_dir, ["tag", "-f", args.tag])
        print(f"Tagged {args.tag} -> {sha}")

    if not args.no_push:
        git_run(repo_dir, ["push", "-u", "origin", "main"], with_auth=True)
        if args.tag:
            git_run(repo_dir, ["push", "-f", "origin", args.tag], with_auth=True)
        print("Pushed to https://github.com/yafi-s/Salmon")


if __name__ == "__main__":
    main()
