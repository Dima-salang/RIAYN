#!/usr/bin/env python3
"""Back up and restore thesis run checkpoints on the Hugging Face Hub.

The Hub is used only as artifact storage: a private Dataset repo such as
``<username>/thesis-runs`` mirrors ``<runs_dir>/<run_name>/``.  Code and configs
stay in git; checkpoints stay out of git.

The training script can upload directly per checkpoint when enabled with
``train.hf_upload=true`` plus ``train.hf_repo_id`` (or CLI
``--hf-upload --hf-repo USER/thesis-runs``; default off, override with
``--no-hf-upload``).  This helper remains useful for creating the repo,
pulling/restoring runs for --resume, and manual ``push`` or periodic ``watch``
sync when built-in upload is off.

Authentication comes from ``HF_TOKEN`` in the environment (or an existing
``huggingface-cli login`` / ``hf auth login`` session).  Use a token with write
access for ``push``/``watch``/``init`` and read access for ``pull``.

Install:
    pip install -U huggingface_hub

Examples:
    python hf_sync.py init  --repo-id USER/thesis-runs
    python hf_sync.py push  --repo-id USER/thesis-runs --runs-dir "$RUNS" --run main_recursive
    python hf_sync.py pull  --repo-id USER/thesis-runs --runs-dir "$RUNS" --run main_recursive
    python hf_sync.py watch --repo-id USER/thesis-runs --runs-dir "$RUNS" --run main_recursive

``push``/``pull`` work with one or more ``--run`` arguments; pass ``--all`` to
push/watch every local run or pull every run found in the repo.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

DEFAULT_PATTERNS = ("last.pt", "best.pt", "metrics.jsonl", "config.json")


def _import_hub():
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise SystemExit(
            "huggingface_hub is required: pip install -U huggingface_hub"
        ) from exc
    return HfApi, snapshot_download


def _token(args: argparse.Namespace) -> str | None:
    return os.environ.get("HF_TOKEN") or args.token


def _api(args: argparse.Namespace):
    HfApi, _ = _import_hub()
    return HfApi(token=_token(args))


def _matches(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)


def _matched_files(run_dir: Path, patterns: Sequence[str]) -> list[Path]:
    if not run_dir.is_dir():
        return []
    files = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        rel = path.relative_to(run_dir)
        if _matches(str(rel), patterns) or _matches(path.name, patterns):
            files.append(path)
    return files


def _local_runs(args: argparse.Namespace) -> list[str]:
    if args.run:
        return list(args.run)
    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_dir():
        return []
    discovered = []
    for child in sorted(runs_dir.iterdir()):
        if child.is_dir() and _matched_files(child, args.patterns):
            discovered.append(child.name)
    return discovered


def _signature(run_dir: Path, files: Sequence[Path]) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        (str(path.relative_to(run_dir)), path.stat().st_size, path.stat().st_mtime_ns)
        for path in files
    )


def _push_run(
    api: Any,
    args: argparse.Namespace,
    run_name: str,
    signatures: dict[str, tuple] | None = None,
) -> bool:
    run_dir = Path(args.runs_dir) / run_name
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    files = _matched_files(run_dir, args.patterns)
    if not files:
        print(f"[skip] {run_name}: no files match {list(args.patterns)} in {run_dir}")
        return False
    signature = _signature(run_dir, files)
    if signatures is not None and signatures.get(run_name) == signature:
        return False
    api.upload_folder(
        folder_path=str(run_dir),
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        path_in_repo=run_name,
        allow_patterns=list(args.patterns),
        commit_message=f"Back up {run_name} checkpoints",
    )
    if signatures is not None:
        signatures[run_name] = signature
    print(f"[ok] uploaded {len(files)} file(s): {run_name} -> {args.repo_id}/{run_name}")
    return True


def cmd_init(args: argparse.Namespace) -> int:
    api = _api(args)
    api.create_repo(
        args.repo_id,
        repo_type=args.repo_type,
        private=not args.public,
        exist_ok=True,
    )
    kind = "datasets/" if args.repo_type == "dataset" else "spaces/" if args.repo_type == "space" else ""
    visibility = "public" if args.public else "private"
    print(f"[ok] {visibility} {args.repo_type} repo ready: https://huggingface.co/{kind}{args.repo_id}")
    return 0


def cmd_push(args: argparse.Namespace) -> int:
    api = _api(args)
    runs = _local_runs(args)
    if not runs:
        raise SystemExit(f"No matching runs found in {args.runs_dir}")
    for run in runs:
        try:
            _push_run(api, args, run)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
    return 0


def _remote_runs(api: Any, args: argparse.Namespace) -> list[str]:
    files = api.list_repo_files(args.repo_id, repo_type=args.repo_type)
    runs = set()
    for filename in files:
        parts = filename.split("/", 1)
        if len(parts) == 2 and _matches(parts[1], args.patterns):
            runs.add(parts[0])
    return sorted(runs)


def cmd_pull(args: argparse.Namespace) -> int:
    api = _api(args)
    _, snapshot_download = _import_hub()
    runs = list(args.run) if args.run else _remote_runs(api, args)
    if not runs:
        raise SystemExit(f"No matching runs found in {args.repo_id}")
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    patterns = [f"{run}/*" for run in runs]
    snapshot_download(
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        allow_patterns=patterns,
        local_dir=str(runs_dir),
        token=_token(args),
    )
    for run in runs:
        local_dir = runs_dir / run
        checkpoints = sorted(local_dir.glob("*.pt"))
        if checkpoints:
            print(f"[ok] restored {run}: {len(checkpoints)} checkpoint(s) in {local_dir}")
        else:
            print(f"[warn] no .pt files restored for {run} in {local_dir}", file=sys.stderr)
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    api = _api(args)
    signatures: dict[str, tuple] = {}
    print(
        f"[watch] {args.runs_dir} -> {args.repo_id} every {args.interval}s "
        "(Ctrl-C to stop)"
    )
    try:
        while True:
            for run in _local_runs(args):
                # The run directory may not exist yet when the watcher starts,
                # or may be temporarily absent; retry on the next scan.
                if not (Path(args.runs_dir) / run).is_dir():
                    continue
                try:
                    _push_run(api, args, run, signatures)
                except Exception as exc:  # keep watching after transient errors
                    print(f"[warn] upload failed for {run}: {exc}", file=sys.stderr)
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[watch] stopped")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync thesis run checkpoints with a Hugging Face Hub repo."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--repo-id", required=True, help="e.g. USER/thesis-runs")
        p.add_argument(
            "--repo-type",
            default="dataset",
            choices=["dataset", "model"],
            help="Hub repo type (default: dataset; keep the repo private)",
        )
        p.add_argument(
            "--token",
            default=None,
            help="Hub token; prefer the HF_TOKEN environment/secret instead",
        )

    p_init = sub.add_parser("init", help="create the (private by default) Hub repo")
    add_common(p_init)
    p_init.add_argument("--public", action="store_true", help="create a public repo")
    p_init.set_defaults(func=cmd_init)

    for name, func, help_text in [
        ("push", cmd_push, "upload selected run directories now"),
        ("pull", cmd_pull, "download selected run directories for --resume"),
        ("watch", cmd_watch, "periodically upload changed checkpoints"),
    ]:
        p = sub.add_parser(name, help=help_text)
        add_common(p)
        p.add_argument("--runs-dir", required=True, help="local directory holding run folders")
        p.add_argument(
            "--run",
            action="append",
            default=[],
            help="run name (repeatable); omit to use --all / auto-discover",
        )
        if name != "pull":
            p.add_argument(
                "--all",
                action="store_true",
                help="process every local run directory with matching files (default if --run omitted)",
            )
        p.add_argument(
            "--pattern",
            dest="patterns",
            action="append",
            default=None,
            help=f"file glob to sync (repeatable; default: {', '.join(DEFAULT_PATTERNS)})",
        )
        if name == "watch":
            p.add_argument(
                "--interval",
                type=int,
                default=600,
                help="seconds between scans (default: 600)",
            )
            p.add_argument(
                "--once",
                action="store_true",
                help="scan/upload once and exit (useful for testing)",
            )
        p.set_defaults(func=func)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "patterns"):
        args.patterns = tuple(args.patterns or DEFAULT_PATTERNS)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
