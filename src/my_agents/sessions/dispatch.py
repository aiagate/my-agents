"""Write a background task spec for the host to drain, no extra tool needed.

The CLI path must run inside the bare ``python:3.13-slim`` image, where the
``my_agents`` package is not installed, so module imports stay stdlib-only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn
from uuid import uuid4

if TYPE_CHECKING:
    from my_agents.result import AppError, Result

type DispatchKind = Literal["bash", "research", "cua"]

_KINDS: tuple[DispatchKind, ...] = ("bash", "research", "cua")
_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _validate_spec(kind: Any, prompt: Any, timeout_sec: Any) -> str | None:
    if not isinstance(kind, str) or kind not in _KINDS:
        return f"kind must be one of {', '.join(_KINDS)}"
    if not isinstance(prompt, str) or not prompt.strip():
        return "prompt must be a non-empty string"
    if (
        isinstance(timeout_sec, bool)
        or not isinstance(timeout_sec, int)
        or timeout_sec <= 0
    ):
        return "timeout_sec must be a positive integer"
    return None


def _resolve_task_id(task_id: Any) -> str | None:
    if task_id is None:
        return uuid4().hex
    if isinstance(task_id, str) and _TASK_ID_RE.fullmatch(task_id):
        return task_id
    return None


def _build_payload(
    task_id: str, kind: str, prompt: str, timeout_sec: int, metadata: dict[str, Any]
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "kind": kind,
        "prompt": prompt,
        "timeout_sec": timeout_sec,
        "metadata": metadata,
        "created_at": datetime.now(UTC).isoformat(),
    }


def _write_dispatch_file(
    dispatch_dir: Path, task_id: str, data: str
) -> tuple[Path | None, str]:
    """Atomically write JSON; returns (path, error) using only the stdlib."""
    directory = Path(dispatch_dir)
    if directory.is_symlink():
        return None, "dispatch directory must not be a symbolic link"
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return None, f"cannot create .dispatch: {exc}"
    if not directory.is_dir():
        return None, "dispatch directory is not a directory"

    target = directory / f"{task_id}.json"
    if target.is_symlink():
        return None, "refusing to replace a symbolic link"
    try:
        fd, temp_name = tempfile.mkstemp(
            dir=directory, prefix=f".{task_id}-", suffix=".tmp"
        )
    except OSError as exc:
        return None, f"cannot stage dispatch: {exc}"
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_name, 0o644)
        os.replace(temp_name, target)
    except OSError as exc:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        return None, f"cannot write dispatch: {exc}"
    return target, ""


def write_dispatch_spec(
    dispatch_dir: Path,
    kind: str,
    prompt: str,
    timeout_sec: int,
    metadata: dict[str, Any] | None = None,
    task_id: str | None = None,
) -> Result[Path, AppError]:
    """Validate and atomically write ``<dispatch_dir>/<task_id>.json``."""
    from my_agents.result import AppError, Err, Ok

    problem = _validate_spec(kind, prompt, timeout_sec)
    if problem is not None:
        return Err(AppError("invalid_dispatch", problem))
    resolved_id = _resolve_task_id(task_id)
    if resolved_id is None:
        return Err(AppError("invalid_dispatch", "task_id must match [A-Za-z0-9_-]+"))
    spec_metadata = {} if metadata is None else metadata
    if not isinstance(spec_metadata, dict):
        return Err(AppError("invalid_dispatch", "metadata must be a JSON object"))

    try:
        data = (
            json.dumps(
                _build_payload(resolved_id, kind, prompt, timeout_sec, spec_metadata),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
    except (TypeError, ValueError) as exc:
        return Err(
            AppError("invalid_dispatch", "metadata is not JSON serializable", str(exc))
        )

    written, error = _write_dispatch_file(Path(dispatch_dir), resolved_id, data)
    if written is None:
        return Err(AppError("dispatch_write_failed", error))
    return Ok(written)


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ValueError(message)


def _build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog="python -m my_agents.sessions.dispatch",
        description="Write a background task spec for the host to drain.",
    )
    parser.add_argument("--kind", required=True, choices=_KINDS)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--timeout-sec", required=True, type=int)
    parser.add_argument("--dispatch-dir", default=None)
    parser.add_argument("--metadata-json", default="{}")
    parser.add_argument("--task-id", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 0

    try:
        metadata = json.loads(args.metadata_json)
    except (TypeError, ValueError) as exc:
        print(f"error: --metadata-json is not valid JSON: {exc}", file=sys.stderr)
        return 1
    if not isinstance(metadata, dict):
        print("error: --metadata-json must be a JSON object", file=sys.stderr)
        return 1

    problem = _validate_spec(args.kind, args.prompt, args.timeout_sec)
    if problem is not None:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    resolved_id = _resolve_task_id(args.task_id)
    if resolved_id is None:
        print("error: task_id must match [A-Za-z0-9_-]+", file=sys.stderr)
        return 1

    raw_dir = args.dispatch_dir or os.environ.get("MY_AGENTS_DISPATCH_DIR", "").strip()
    dispatch_dir = Path(raw_dir) if raw_dir else Path.cwd() / ".dispatch"

    try:
        data = (
            json.dumps(
                _build_payload(
                    resolved_id, args.kind, args.prompt, args.timeout_sec, metadata
                ),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
    except (TypeError, ValueError) as exc:
        print(f"error: metadata is not JSON serializable: {exc}", file=sys.stderr)
        return 1

    written, error = _write_dispatch_file(dispatch_dir, resolved_id, data)
    if written is None:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
