"""Plain Markdown vault with safe relative I/O and deterministic conversation logging."""

import json
import logging
import os
import stat
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml

MEMORY_INDEX_NAME = "MEMORY.md"

_FOREGROUND_NOTES = (
    "SOUL.md",
    "IDENTITY.md",
    "AGENTS.md",
    "USER.md",
    "MEMORY.md",
    "PROACTIVE_PREFERENCES.md",
)
_WORKER_NOTES = ("AGENTS.md", "TOOLS.md", "USER.md", "MEMORY.md")
_SHARED_NOTES = frozenset({"USER.md", MEMORY_INDEX_NAME})
_PROMPT_TITLES = {
    "SOUL.md": "Personality",
    "IDENTITY.md": "Identity",
    "AGENTS.md": "Working conventions",
    "TOOLS.md": "Local tool notes",
    "USER.md": "User",
    MEMORY_INDEX_NAME: "Long-Term Memory Index",
    "PROACTIVE_PREFERENCES.md": "Proactive preferences",
}

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_GIT_TIMEOUT_SEC = 30.0
_GIT_CONFIG_ARGS = (
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "user.name=my-agents",
    "-c",
    "user.email=my-agents@local",
)

_LOG = logging.getLogger(__name__)

__all__ = [
    "MEMORY_INDEX_NAME",
    "Vault",
    "prompt_note_names",
    "prompt_note_title",
]


def prompt_note_title(name: str) -> str:
    return _PROMPT_TITLES[name]


def prompt_note_names(*, foreground: bool) -> tuple[str, ...]:
    return _FOREGROUND_NOTES if foreground else _WORKER_NOTES


def _yaml_value(value: Any) -> str:
    text = str(value)
    if (
        text
        and text == text.strip()
        and not text.startswith(
            ("-", "?", ":", ",", "[", "]", "{", "}", "#", "&", "*", "!", "|", ">", "'", '"', "%", "@", "`")
        )
        and ": " not in text
        and " #" not in text
        and "\n" not in text
        and "\t" not in text
    ):
        return text
    return json.dumps(text, ensure_ascii=False)


def render_frontmatter(fields: Mapping[str, Any]) -> str:
    lines = ["---"]
    for key, value in fields.items():
        if isinstance(value, Mapping):
            lines.append(f"{key}:")
            for child_key, child_value in value.items():
                lines.append(f"  {child_key}: {_yaml_value(child_value)}")
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            lines.append(f"{key}:")
            for item in value:
                lines.append(f"  - {_yaml_value(item)}")
        else:
            lines.append(f"{key}: {_yaml_value(value)}")
    lines.append("---")
    return "\n".join(lines) + "\n"


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str] | None:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != "---":
        return None
    for index in range(1, len(lines)):
        if lines[index].rstrip("\r\n") == "---":
            try:
                loaded = yaml.safe_load("".join(lines[1:index]))
            except yaml.YAMLError:
                return None
            if not isinstance(loaded, dict):
                return None
            return loaded, "".join(lines[index + 1 :])
    return None


def _one_line(text: str, limit: int | None = None) -> str:
    collapsed = " ".join(text.splitlines())
    return collapsed[:limit] if limit is not None else collapsed


def _user_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping):
                kind = part.get("type")
                if kind == "text":
                    text = part.get("text", part.get("content"))
                    if isinstance(text, str):
                        parts.append(text)
                elif kind is not None:
                    parts.append(f"[attachment: {kind}]")
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _tool_call_lines(tool_calls: Any) -> list[str]:
    lines: list[str] = []
    if not isinstance(tool_calls, list):
        return lines
    for call in tool_calls:
        if not isinstance(call, Mapping):
            continue
        function = call.get("function")
        if not isinstance(function, Mapping):
            continue
        name = str(function.get("name") or "tool")
        arguments = function.get("arguments", "")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        lines.append(f"- [tool_call] {name}({_one_line(arguments, 200)})")
    return lines


class Vault:
    """A directory of Markdown notes, addressed by vault-relative paths."""

    def __init__(
        self,
        root: Path | str,
        *,
        profile_dir: str = "agents/default",
        snapshot_git_dir: Path | None = None,
    ) -> None:
        # Keep the configured path as-is so ``root`` stays comparable; all
        # containment checks work on resolved paths.
        self._root = Path(root).expanduser()
        self._profile_dir = profile_dir.strip()
        self._snapshot_git_dir = Path(snapshot_git_dir).expanduser().resolve() if snapshot_git_dir is not None else None

    @property
    def root(self) -> Path:
        return self._root

    @property
    def profile_dir(self) -> str:
        return self._profile_dir

    def ensure_initialized(self) -> Path:
        """Create only the Vault root directory."""
        self._root.mkdir(parents=True, exist_ok=True)
        return self._root

    def _prompt_note_rel_path(self, name: str) -> Path:
        if name in _SHARED_NOTES or not self._profile_dir:
            return Path(name)
        return Path(self._profile_dir) / name

    def read_prompt_notes(self, *, foreground: bool) -> dict[str, str]:
        notes: dict[str, str] = {}
        for name in prompt_note_names(foreground=foreground):
            try:
                content = self.read_note(self._prompt_note_rel_path(name))
            except FileNotFoundError:
                continue
            if content.strip():
                notes[name] = content
        return notes

    def read_memory_index(self) -> str:
        """Return ``MEMORY.md``, or ``""`` when it does not exist yet."""
        try:
            return self.read_note(MEMORY_INDEX_NAME)
        except FileNotFoundError:
            return ""

    def write_memory_index(self, content: str) -> Path:
        return self.write_note(MEMORY_INDEX_NAME, content)

    def read_note(self, rel_path: str | Path) -> str:
        """Read a note. Raises ``FileNotFoundError`` when it does not exist."""
        return self._read_file(self._resolve(rel_path))

    def write_note(self, rel_path: str | Path, content: str) -> Path:
        """Write a note atomically."""
        path = self._resolve(rel_path)
        if path == self._root:
            raise ValueError("note path must not be the vault root")
        return self._atomic_write(path, content)

    def delete_note(self, rel_path: str | Path) -> None:
        """Delete a note if it exists."""
        path = self._resolve(rel_path)
        if path == self._root:
            raise ValueError("note path must not be the vault root")
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(info.st_mode):
            raise ValueError("symbolic links are not allowed in the vault")
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{path.name} is not a regular file")
        path.unlink(missing_ok=True)

    def list_files(self, subdir: str = "", *, suffixes: tuple[str, ...] = (".md",)) -> list[Path]:
        """List files under ``subdir`` as sorted root-relative paths."""
        base = self._root if not subdir else self._resolve(subdir)
        if not base.is_dir():
            return []
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            current = Path(dirpath)
            dirnames[:] = sorted(name for name in dirnames if not current.joinpath(name).is_symlink())
            files.extend(
                current / name
                for name in filenames
                if name.endswith(suffixes) and not current.joinpath(name).is_symlink()
            )
        return sorted((path.relative_to(self._root) for path in files), key=lambda path: path.as_posix())

    def append_raw_conversation(
        self,
        entries: Sequence[Mapping[str, Any]],
        *,
        when: datetime | None = None,
        turn_id: str | None = None,
    ) -> Path | None:
        """Deterministically append the turn's human-readable events to today's L0 log."""
        timestamp = when or datetime.now().astimezone()
        if timestamp.tzinfo is None:
            timestamp = timestamp.astimezone()
        generated_at = timestamp.isoformat(timespec="seconds")
        sections: list[str] = []
        for entry in entries:
            role = entry.get("role")
            if role == "user":
                text = _user_content(entry.get("content"))
                if not text.strip():
                    continue
                name = entry.get("name")
                heading = f"Event ({name})" if isinstance(name, str) and name else "User"
                sections.append(f"## {heading}\n\n{text.rstrip()}\n")
            elif role == "assistant":
                text = _user_content(entry.get("content"))
                call_lines = _tool_call_lines(entry.get("tool_calls"))
                if not text.strip() and not call_lines:
                    continue
                lines_body: list[str] = []
                if text.strip():
                    lines_body.append(text.rstrip())
                if call_lines:
                    lines_body.extend(call_lines)
                sections.append("## Assistant\n\n" + "\n".join(lines_body) + "\n")
            # Tool results (including huge execute_bash stdout) are deliberately omitted from L0.
        if not sections:
            return None
        rel_path = Path("raw") / "conversations" / f"{timestamp:%Y-%m-%d}.md"
        marker_tokens = (f"<!-- turn:{turn_id} ", f"<!-- turn:{turn_id} -->") if turn_id else ()
        if marker_tokens:
            for candidate in self.list_files("raw/conversations", suffixes=(".md",)):
                content = self._read_file(self._resolve(candidate))
                if any(token in content for token in marker_tokens):
                    return None
        turn_at = next(
            (value for entry in entries if isinstance((value := entry.get("timestamp")), str) and value),
            generated_at,
        )
        marker = f"<!-- turn:{turn_id} at:{turn_at} -->" if turn_id else f"<!-- at:{turn_at} -->"
        block_body = "\n\n".join(sections)
        block = f"{marker}\n\n{block_body}"
        path = self._resolve(rel_path)
        if path.exists():
            existing = self._read_file(path)
            parsed = _split_frontmatter(existing)
            if parsed is None:
                metadata: dict[str, Any] = {
                    "type": "conversation_log",
                    "date": f"{timestamp:%Y-%m-%d}",
                    "generated": {"by": "my-agents:l0", "at": generated_at},
                }
                body = "\n" + existing
            else:
                metadata, body = parsed
                metadata.setdefault("type", "conversation_log")
                metadata.setdefault("date", f"{timestamp:%Y-%m-%d}")
                generated = metadata.get("generated")
                if not isinstance(generated, dict):
                    generated = {}
                metadata["generated"] = {"by": "my-agents:l0", **generated, "at": generated_at}
        else:
            metadata = {
                "type": "conversation_log",
                "date": f"{timestamp:%Y-%m-%d}",
                "generated": {"by": "my-agents:l0", "at": generated_at},
            }
            body = "\n"
        if not body or body == "\n":
            separator = ""
        elif body.endswith("\n\n"):
            separator = ""
        elif body.endswith("\n"):
            separator = "\n"
        else:
            separator = "\n\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(path, render_frontmatter(metadata) + body + separator + block)
        return path

    def _snapshot_git_dir_outside_vault(self) -> Path | None:
        if self._snapshot_git_dir is None:
            return None
        git_dir = self._snapshot_git_dir.resolve()
        vault_root = self._resolved_root()
        if git_dir == vault_root or git_dir.is_relative_to(vault_root) or vault_root.is_relative_to(git_dir):
            _LOG.warning("vault snapshot git dir overlaps the vault: %s", git_dir)
            return None
        return git_dir

    def git_snapshot(self, message: str) -> bool:
        """Commit all Vault changes into the isolated host snapshot repository."""
        git_dir = self._snapshot_git_dir_outside_vault()
        if git_dir is None:
            return False
        try:
            if not (git_dir / "HEAD").exists():
                git_dir.parent.mkdir(parents=True, exist_ok=True)
                initialized = self._git(git_dir, ["init", "--bare", str(git_dir)], work_tree=False, cwd=git_dir.parent)
                if initialized is False or initialized.returncode != 0:
                    return False
            added = self._git(git_dir, ["add", "-A"])
            if added is False or added.returncode != 0:
                return False
            staged = self._git(git_dir, ["diff", "--cached", "--quiet"])
            if staged is False or staged.returncode != 1:
                return False
            committed = self._git(git_dir, ["commit", "-m", message])
        except (OSError, subprocess.SubprocessError) as exc:
            _LOG.warning("vault git snapshot failed: %s", exc)
            return False
        return committed is not False and committed.returncode == 0

    def _git(
        self,
        git_dir: Path,
        args: list[str],
        *,
        work_tree: bool = True,
        cwd: Path | None = None,
    ) -> subprocess.CompletedProcess[bytes] | Literal[False]:
        resolved_git_dir = git_dir.resolve()
        vault_root = self._resolved_root()
        if (
            resolved_git_dir == vault_root
            or resolved_git_dir.is_relative_to(vault_root)
            or vault_root.is_relative_to(resolved_git_dir)
        ):
            _LOG.warning("vault snapshot git dir overlaps the vault: %s", resolved_git_dir)
            return False
        argv = ["git", *_GIT_CONFIG_ARGS]
        if work_tree:
            argv.extend([f"--git-dir={resolved_git_dir}", f"--work-tree={vault_root}"])
        argv.extend(args)
        env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
        return subprocess.run(
            argv,
            cwd=cwd or vault_root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_GIT_TIMEOUT_SEC,
            check=False,
            env=env,
        )

    def _resolved_root(self) -> Path:
        return self._root.resolve()

    def _resolve(self, rel_path: str | Path) -> Path:
        """Map a vault-relative path, rejecting absolute paths, escapes and links."""
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise ValueError("note path must be vault-relative")
        current = self._root
        for part in candidate.parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise ValueError("note path escapes the vault root")
            current = current / part
            if current.is_symlink():
                raise ValueError("symbolic links are not allowed in the vault")
        root = self._resolved_root()
        resolved = (self._root / candidate).resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise ValueError("note path escapes the vault root")
        return self._root / candidate

    def _read_file(self, path: Path) -> str:
        self._require_regular_file(path)
        try:
            fd = os.open(path, os.O_RDONLY | _NOFOLLOW)
        except FileNotFoundError:
            raise FileNotFoundError(f"note not found: {path.name}") from None
        try:
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                return handle.read()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path.name} is not UTF-8 text") from exc

    def _require_regular_file(self, path: Path) -> None:
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            raise FileNotFoundError(f"note not found: {path.name}") from None
        if stat.S_ISLNK(info.st_mode):
            raise ValueError("symbolic links are not allowed in the vault")
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{path.name} is not a regular file")

    def _atomic_write(self, path: Path, content: str) -> Path:
        if path.is_symlink():
            raise ValueError("symbolic links are not allowed in the vault")
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_name = self._stage(path, content)
        try:
            os.replace(temp_name, path)
        except OSError:
            Path(temp_name).unlink(missing_ok=True)
            raise
        return path

    def _stage(self, path: Path, content: str) -> str:
        try:
            fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".md")
        except OSError as exc:
            raise OSError(f"cannot stage {path.name}: {exc}") from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp_name, 0o644)
        except (OSError, UnicodeEncodeError):
            Path(temp_name).unlink(missing_ok=True)
            raise
        return temp_name
