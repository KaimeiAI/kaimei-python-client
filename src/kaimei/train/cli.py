"""The ``kaimei`` command.

::

    kaimei login                              # store an API key for this machine
    kaimei sync [DIR | RUN ...]               # upload offline, unfinished or crashed runs' journals
    kaimei runs ls [--local]                  # runs in Kaimei, or the journals on this machine
    kaimei export RUN [--format jsonl|csv|parquet] [--out DIR]
    kaimei gc [--dry-run]                     # delete journals Kaimei already holds in full
    kaimei tensorboard [--follow] LOGDIR      # mirror TensorBoard event files, one run per subdirectory
    kaimei import SOURCE TARGET               # copy past runs from W&B, MLflow, TensorBoard, Neptune, Comet, ClearML,
                                              # Aim, CSV or JSON Lines, with their original timestamps
    kaimei landscape --run RUN --checkpoints DIR --loss MOD:FN --data MOD:NAME [--kind pca-plane]
"""

from __future__ import annotations

import argparse
import getpass
import os
import shutil
import stat
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence

from .._credentials import store
from ._util import holder_alive, journal_root, lock_is_fresh, read_json
from .journal import T_FINISH, JournalReader, find_journals, read_manifest


def _client(args: argparse.Namespace) -> Any:
    from ..client import Kaimei

    return Kaimei(api_key=getattr(args, "api_key", None), base_url=getattr(args, "base_url", None), max_retries=2)


def _print(*parts: Any) -> None:
    print(*parts, flush=True)


# --- login ----------------------------------------------------------------------------------------------------------


def cmd_login(args: argparse.Namespace) -> int:
    key = args.key or os.environ.get("KAIMEI_API_KEY")
    if not key:
        if not sys.stdin.isatty():
            key = sys.stdin.readline().strip()
        else:
            _print("Paste an API key from Settings → API keys (a key limited to runs:write is enough for training).")
            key = getpass.getpass("API key: ").strip()
    if not key:
        _print("No key given; nothing stored.")
        return 1
    if not args.no_verify:
        from ..client import Kaimei

        client = Kaimei(api_key=key, base_url=args.base_url, max_retries=1)
        try:
            response = client._transport._client.request("GET", "/v1/runs", params={"limit": 1}, timeout=15.0)
            if response.status_code == 401:
                _print(f"Kaimei at {client.base_url} refused this key (401). Nothing stored.")
                return 1
        except Exception as exc:  # noqa: BLE001 - offline machines may still store a key
            _print(f"Couldn't reach {client.base_url} to check the key ({type(exc).__name__}); storing it anyway.")
        finally:
            client.close()
    where = store(key, args.base_url)
    _print(f"Stored the key in {where}. KAIMEI_API_KEY, when set, still comes first.")
    return 0


# --- sync -----------------------------------------------------------------------------------------------------------


def cmd_sync(args: argparse.Namespace) -> int:
    from .sync import resolve, sync_journal

    try:
        journals = resolve(args.targets, args.dir)
    except FileNotFoundError as exc:
        _print(str(exc))
        return 1
    if not journals:
        _print(f"No run journals under {journal_root(args.dir)}.")
        return 0
    client = _client(args)
    if not client._transport.api_key:
        _print("No API key: set KAIMEI_API_KEY or run `kaimei login` first.")
        return 1
    failed = 0
    for directory in journals:
        result = sync_journal(directory, client, progress=not args.quiet)
        _print(str(result))
        if result.outcome.startswith("stopped"):
            failed += 1
    return 1 if failed else 0


# --- runs ls ----------------------------------------------------------------------------------------------------------


def _table(rows: List[List[str]], headers: List[str]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(w, len(cell)) for w, cell in zip(widths, row)]
    _print("  ".join(h.ljust(w) for h, w in zip(headers, widths)).rstrip())
    for row in rows:
        _print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip())


def local_status(directory: Path) -> dict:
    """What a journal holds and how much of it Kaimei has."""
    manifest = read_manifest(directory) or {}
    total = 0
    last_type = None
    last_finish: Optional[dict] = None
    end = [0, 0]
    reader = JournalReader(directory)
    for entry in reader.entries():
        total += entry.points
        last_type = entry.type
        end = list(entry.end)
    if last_type == T_FINISH:
        for record in reader.records():
            if record.type == T_FINISH and isinstance(record.header, dict):
                last_finish = record.header
    state = read_json(directory / "upload.json") or {}
    if holder_alive(directory / "writer.lock"):
        status = "running"
    elif last_finish is not None:
        status = str(last_finish.get("status") or "finished")
    else:
        status = "crashed"
    uploaded = int(state.get("points") or 0) if isinstance(state, dict) else 0
    ended = isinstance(state, dict) and (
        (bool(state.get("finished")) and last_type == T_FINISH)
        # kaimei sync told Kaimei the run crashed, and nothing was written after
        or (state.get("crashed") == end and status == "crashed")
    )
    complete = bool(ended) and uploaded >= total
    create = manifest.get("create") or {}
    return {
        "run_id": manifest.get("run_id") or directory.name,
        "name": create.get("name") or (state.get("name") if isinstance(state, dict) else None),
        "sync": manifest.get("sync"),
        "status": status,
        "points": total,
        "uploaded": uploaded,
        "complete": complete,
        "dir": directory,
    }


def cmd_runs(args: argparse.Namespace) -> int:
    if args.local:
        journals = find_journals(journal_root(args.dir))
        if not journals:
            _print(f"No run journals under {journal_root(args.dir)}.")
            return 0
        rows = []
        for directory in journals:
            info = local_status(directory)
            uploaded = "all" if info["complete"] else f"{min(info['uploaded'], info['points']):,}"
            rows.append(
                [
                    str(info["run_id"]),
                    str(info["name"] or ""),
                    str(info["sync"] or ""),
                    info["status"],
                    f"{info['points']:,}",
                    uploaded,
                    str(directory),
                ]
            )
        _table(rows, ["RUN", "NAME", "SYNC", "STATUS", "POINTS", "UPLOADED", "JOURNAL"])
        return 0
    client = _client(args)
    page = client.runs.list(project=args.project, status=args.status, limit=args.limit)
    rows = []
    for run in page.items:
        data = run.to_dict()
        primary = data.get("primary_metric")
        summary = (data.get("summary") or {}).get(primary) or {}
        last = summary.get("last")
        rows.append(
            [
                str(data.get("id")),
                str(data.get("name") or ""),
                str(data.get("status") or ""),
                str((data.get("project") or {}).get("slug") or ""),
                str(data.get("steps") if data.get("steps") is not None else ""),
                f"{primary}={last:.4g}" if isinstance(last, (int, float)) and primary else "",
                str(data.get("updated_at") or "")[:19],
            ]
        )
    _table(rows, ["RUN", "NAME", "STATUS", "PROJECT", "STEPS", "PRIMARY", "UPDATED"])
    if getattr(page, "has_more", False):
        _print(f"… more runs; raise --limit (shown {len(rows)}).")
    return 0


# --- export -----------------------------------------------------------------------------------------------------------


def cmd_export(args: argparse.Namespace) -> int:
    from .export import export_local, export_zip

    out = Path(args.out or f"{Path(args.run).name}-export")
    local: List[Path] = []
    if not args.remote:
        target = Path(args.run).expanduser()
        if target.is_dir() and read_manifest(target):
            local = [target]
        else:
            local = [
                d for d in find_journals(journal_root(args.dir)) if d.name == args.run or d.name.startswith(args.run + ".")
            ]
    if local:
        if args.format == "zip":
            _print("--format zip is Kaimei's own export; for a local journal use jsonl, csv or parquet.")
            return 1
        export_local(local, out, args.format)
        _print(f"Wrote {args.format} for {args.run} (from its journal) to {out}")
        return 0
    client = _client(args)
    content = client.runs.export(args.run)
    if args.format == "zip":
        target = out if out.suffix == ".zip" else out.with_suffix(".zip")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        _print(f"Wrote {target}")
        return 0
    export_zip(content, out, args.format)
    _print(f"Wrote {args.format} for {args.run} to {out}")
    return 0


# --- gc ---------------------------------------------------------------------------------------------------------------


def _remove_tree(path: Path) -> None:
    def retry(func: Any, target: str, _info: Any) -> None:
        os.chmod(target, stat.S_IWRITE)
        func(target)

    shutil.rmtree(path, onerror=retry)


def cmd_gc(args: argparse.Namespace) -> int:
    journals = find_journals(journal_root(args.dir))
    cutoff = time.time() - args.older_than * 86400 if args.older_than else None
    freed = kept = 0
    for directory in journals:
        info = local_status(directory)
        busy = holder_alive(directory / "writer.lock") or lock_is_fresh(directory / "upload.lock")
        old_enough = cutoff is None or (directory / "manifest.json").stat().st_mtime <= cutoff
        if info["complete"] and not busy and old_enough:
            size = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
            _print(f"{'would delete' if args.dry_run else 'deleted'} {directory} ({size / 1e6:.1f} MB)")
            if not args.dry_run:
                _remove_tree(directory)
            freed += 1
        else:
            kept += 1
    _print(f"{freed} journal{'s' if freed != 1 else ''} {'to delete' if args.dry_run else 'deleted'}; {kept} kept.")
    return 0


# --- tensorboard -------------------------------------------------------------------------------------------------------


def cmd_tensorboard(args: argparse.Namespace) -> int:
    from .importers.tensorboard import mirror

    client = None if args.sync == "offline" else _client(args)
    mirror(
        args.logdir,
        follow=args.follow,
        project=args.project,
        sync=args.sync,
        client=client,
        dir=args.dir,
        poll=args.poll,
    )
    return 0


# --- import -----------------------------------------------------------------------------------------------------------


def cmd_import(args: argparse.Namespace) -> int:
    from .importers import import_runs, importer_for

    options = {
        "project": args.project,
        "rate": args.rate,
        "include_running": args.include_running or None,
        "source_key": args.source_key,
        "token": args.token,
        "experiments": args.experiment,
    }
    importer = importer_for(args.source, args.target, **{k: v for k, v in options.items() if v is not None})
    client = None
    if not args.offline:
        client = _client(args)
        if not client._transport.api_key:
            _print("No API key: set KAIMEI_API_KEY or run `kaimei login` first (or import --offline, then kaimei sync).")
            return 1
    results = import_runs(
        importer,
        project=args.project,
        client=client,
        dir=args.dir,
        offline=args.offline,
        limit=args.limit,
        progress=not args.quiet,
        say=_print,
    )
    failed = [r for r in results if r.outcome.startswith(("failed", "stopped"))]
    copied = [r for r in results if r.outcome == "imported" or r.outcome.startswith("written")]
    _print(f"{len(copied)} imported, {len(results) - len(copied) - len(failed)} skipped, {len(failed)} failed.")
    return 1 if failed else 0


# --- landscape ---------------------------------------------------------------------------------------------------------


def cmd_landscape(args: argparse.Namespace) -> int:
    from .landscape.cli import run_cli

    return run_cli(args)


# --- the parser ---------------------------------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="kaimei", description="Kaimei Training from the command line.")
    sub = top.add_subparsers(dest="command")

    def api(p: argparse.ArgumentParser) -> None:
        p.add_argument("--api-key", default=None, help="default: KAIMEI_API_KEY, then the key `kaimei login` stored")
        p.add_argument("--base-url", default=None, help="default: KAIMEI_BASE_URL, or https://api.kaimei.ai")

    def journals(p: argparse.ArgumentParser) -> None:
        p.add_argument("--dir", default=None, help="the journal root (default: KAIMEI_DIR, or ./kaimei-runs)")

    login = sub.add_parser("login", help="store an API key for this machine")
    login.add_argument("--key", default=None, help="the key (default: asked for, or read from stdin)")
    login.add_argument("--base-url", default=None)
    login.add_argument("--no-verify", action="store_true", help="store without checking the key with Kaimei")
    login.set_defaults(func=cmd_login)

    sync = sub.add_parser("sync", help="upload run journals (offline, unfinished or crashed runs)")
    sync.add_argument("targets", nargs="*", help="journal directories, journal roots or run ids (default: every journal)")
    sync.add_argument("--quiet", action="store_true", help="no progress bars")
    api(sync)
    journals(sync)
    sync.set_defaults(func=cmd_sync)

    runs = sub.add_parser("runs", help="list runs")
    runs_sub = runs.add_subparsers(dest="runs_command")
    ls = runs_sub.add_parser("ls", help="list runs in Kaimei (or --local journals)")
    ls.add_argument("--local", action="store_true", help="list the journals on this machine instead")
    ls.add_argument("--project", default=None)
    ls.add_argument("--status", default=None)
    ls.add_argument("--limit", type=int, default=50)
    api(ls)
    journals(ls)
    ls.set_defaults(func=cmd_runs)

    export = sub.add_parser("export", help="a run as JSON Lines, CSV or Parquet")
    export.add_argument("run", help="a run id, or a journal directory")
    export.add_argument("--format", choices=("jsonl", "csv", "parquet", "zip"), default="jsonl")
    export.add_argument("--out", default=None, help="output directory (default: <run>-export)")
    export.add_argument("--remote", action="store_true", help="export from Kaimei even when a local journal exists")
    api(export)
    journals(export)
    export.set_defaults(func=cmd_export)

    gc = sub.add_parser("gc", help="delete journals Kaimei already holds in full")
    gc.add_argument("--dry-run", action="store_true")
    gc.add_argument("--older-than", type=float, default=None, metavar="DAYS")
    journals(gc)
    gc.set_defaults(func=cmd_gc)

    tb = sub.add_parser("tensorboard", help="mirror TensorBoard event files into Kaimei runs")
    tb.add_argument("logdir")
    tb.add_argument("--follow", action="store_true", help="keep tailing new events until Ctrl+C")
    tb.add_argument("--project", default=None)
    tb.add_argument("--sync", choices=("live", "offline"), default="live")
    tb.add_argument("--poll", type=float, default=2.0, help="seconds between looks at the event files")
    api(tb)
    journals(tb)
    tb.set_defaults(func=cmd_tensorboard)

    from .importers import SOURCES

    imp = sub.add_parser("import", help="copy past runs from another tool, with their original timestamps")
    imp.add_argument("source", choices=SOURCES)
    imp.add_argument(
        "target",
        help="wandb: ENTITY/PROJECT[/RUN]; mlflow: an mlruns folder or a tracking server URL; tensorboard: a log "
        "folder; neptune: an export folder; comet: WORKSPACE/PROJECT; clearml: a project; aim: a repo folder; "
        "csv, jsonl: a file or folder",
    )
    imp.add_argument("--project", default=None, help="the Kaimei project (default: the source's project or experiment)")
    imp.add_argument("--offline", action="store_true", help="write journals only; `kaimei sync` uploads them later")
    imp.add_argument("--limit", type=int, default=None, help="import at most this many runs this time")
    imp.add_argument("--rate", type=float, default=None, help="requests a second to the source (default 10; 5 for Comet, ClearML)")
    imp.add_argument("--source-key", default=None, help="the source's API key (default: WANDB_API_KEY, COMET_API_KEY)")
    imp.add_argument("--token", default=None, help="an MLflow server's token (default: MLFLOW_TRACKING_TOKEN)")
    imp.add_argument("--experiment", action="append", default=None, help="MLflow: only this experiment (name or id; repeatable)")
    imp.add_argument("--include-running", action="store_true", help="import runs still going, as stopped")
    imp.add_argument("--quiet", action="store_true", help="no progress bars")
    api(imp)
    journals(imp)
    imp.set_defaults(func=cmd_import)

    land = sub.add_parser("landscape", help="compute a loss landscape from saved checkpoints and attach it to a run")
    land.add_argument("--run", required=True, help="the run to attach it to")
    land.add_argument("--checkpoints", required=True, help="a folder of checkpoints (the last is the centre)")
    land.add_argument("--loss", required=True, help="module:function, loss(params, batch) (or loss(model, batch) with --model)")
    land.add_argument("--data", required=True, help="module:name, the evaluation data (or a function returning it)")
    land.add_argument("--kind", choices=("pca-plane", "random-plane", "line", "hessian"), default="pca-plane")
    land.add_argument("--model", default=None, help="module:function returning the nn.Module the checkpoints load into")
    land.add_argument("--resolution", type=int, default=31, help="grid points per side (default 31)")
    land.add_argument("--range", type=float, default=1.0, help="random plane: from -RANGE to RANGE (default 1)")
    land.add_argument("--batches", type=int, default=4, help="fixed evaluation batches (default 4)")
    land.add_argument("--batch-size", type=int, default=None)
    land.add_argument("--seed", type=int, default=0)
    land.add_argument("--layers", action="append", default=None, help="glob of tensors to move (repeatable)")
    land.add_argument(
        "--batchnorm",
        choices=("batch", "running"),
        default="batch",
        help="with --model: batch-norm layers on each evaluation batch's own statistics (default), or their running ones",
    )
    land.add_argument(
        "--levels", type=int, default=None, help="zoom levels of a plane (default: 2 for pca-plane, 1 for random-plane)"
    )
    land.add_argument("--out", default=None, help="also write the landscape as JSON to this file")
    land.add_argument("--no-upload", action="store_true", help="compute (and --out) without sending")
    land.add_argument("--unsafe-load", action="store_true", help="read checkpoints with torch.load(weights_only=False)")
    api(land)
    land.set_defaults(func=cmd_landscape)
    return top


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parser().parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser().print_help()
        return 2
    try:
        return int(func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - a command line says what went wrong, without a traceback
        from ..errors import KaimeiError

        if isinstance(exc, (KaimeiError, OSError, ValueError, RuntimeError)):
            _print(f"kaimei: {exc}")
            return 1
        raise


__all__ = ["main", "parser", "local_status"]

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
