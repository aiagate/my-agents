"""Observe the same Markdown notes exposed by the sandbox mounts."""

from os import stat_result
from pathlib import Path

from .container import _ContainerSandbox, mounted_vault_notes


def _note_version(info: stat_result) -> tuple[int, int, int]:
    return info.st_ino, info.st_mtime_ns, info.st_size


def vault_snapshot(root: Path) -> dict[str, tuple[int, int, int]]:
    notes = {}
    for path in mounted_vault_notes(root):
        try:
            notes[path.relative_to(root).as_posix()] = _note_version(path.lstat())
        except OSError:
            continue
    return notes


def observe_vault_writes(bash, root: Path, notify) -> None:
    if isinstance(bash, _ContainerSandbox):

        def record_write(path: Path, before: stat_result | None, after: stat_result) -> None:
            if path.suffix == ".md" and path.is_relative_to(root):
                notify(
                    path.relative_to(root).as_posix(),
                    _note_version(before) if before else None,
                    _note_version(after),
                )

        bash.on_vault_write = record_write
