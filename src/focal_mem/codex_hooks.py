"""Project opt-in, read-only restore, and incremental capture for Codex hooks."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
from pathlib import Path
from typing import Any, BinaryIO

from focal_mem.db import FocalDatabase
from focal_mem.engine import FocalEngine
from focal_mem.models import DreamTaskRecord
from focal_mem.workspace import (
    _is_remote_windows_drive,
    assert_storage_path_safe,
    is_same_or_within,
    validate_workspace_dir,
)

logger = logging.getLogger(__name__)

_EVENT_NAMES = {
    "session-start": "SessionStart",
    "pre-compact": "PreCompact",
    "post-compact": "PostCompact",
    "stop": "Stop",
}
_MAX_RECORD_BYTES = 1024 * 1024
_SCAN_BYTES = 16 * _MAX_RECORD_BYTES
_OBSERVATION_CHARS = 4000
_USER_CONTEXT_PREFIXES = (
    "# AGENTS.md instructions",
    "<environment_context>",
    "<user_action>",
    "<user_instructions>",
)


def _opted_in(root: Path) -> bool:
    marker = root / ".focal" / "codex-hooks.json"
    assert_storage_path_safe(root, marker)
    if not marker.is_file():
        return False
    with marker.open("rb") as file:
        data = json.loads(file.read(4096))
    return (
        isinstance(data, dict)
        and type(data.get("version")) is int
        and data["version"] == 1
        and data.get("enabled") is True
    )


def _within_workspace(cwd: object, root: Path, *, historical: bool = False) -> bool:
    if not isinstance(cwd, str) or not Path(cwd).is_absolute():
        return False
    path = Path(cwd)
    try:
        try:
            target = path.resolve(strict=True)
        except FileNotFoundError:
            # A recorded cwd may have been renamed since the turn ran.
            return historical and is_same_or_within(path.resolve(), root)
        return target.is_dir() and is_same_or_within(target, root)
    except (OSError, RuntimeError, ValueError):
        return False


def _json_record(line: bytes) -> dict[str, Any]:
    try:
        data = json.loads(line)
    except (ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _dialogue_text(record: dict[str, Any]) -> str:
    item = record.get("payload")
    if record.get("type") != "response_item" or not isinstance(item, dict) or item.get("type") != "message":
        return ""
    role = item.get("role")
    content = item.get("content")
    if role not in ("user", "assistant") or not isinstance(content, list):
        return ""
    part_type = "input_text" if role == "user" else "output_text"
    parts = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != part_type or not isinstance(part.get("text"), str):
            continue
        text = part["text"].strip()
        if text and not (role == "user" and text.startswith(_USER_CONTEXT_PREFIXES)):
            parts.append(text)
    label = "User" if role == "user" else "Assistant"
    return f"{label}: " + "\n".join(parts) if parts else ""


def _scan_dialogue(file: BinaryIO, offset: int, root: Path, in_scope: bool) -> tuple[int, list[str], bool]:
    file.seek(offset)
    end = offset
    observations: list[str] = []
    observation = ""
    while end - offset < _SCAN_BYTES:
        line = file.readline(_MAX_RECORD_BYTES + 1)
        if len(line) > _MAX_RECORD_BYTES:
            while line and not line.endswith(b"\n"):
                line = file.readline(_MAX_RECORD_BYTES + 1)
            record = {}
        else:
            record = _json_record(line) if line.endswith(b"\n") else {}
        if not line.endswith(b"\n"):
            break
        end = file.tell()
        if record.get("type") == "turn_context":
            turn = record.get("payload")
            in_scope = isinstance(turn, dict) and _within_workspace(turn.get("cwd"), root, historical=True)
            continue
        if not in_scope:
            continue
        message = _dialogue_text(record)
        if not message:
            continue
        if observation and len(observation) + 1 + len(message) > _OBSERVATION_CHARS:
            observations.append(observation)
            observation = ""
        for start in range(0, len(message), _OBSERVATION_CHARS):
            part = message[start : start + _OBSERVATION_CHARS]
            if start + _OBSERVATION_CHARS < len(message):
                observations.append(part)
            else:
                observation = f"{observation}\n{part}" if observation else part
    if observation:
        observations.append(observation)
    return end, observations, in_scope


def _boundary_digest(file: BinaryIO, offset: int) -> str:
    file.seek(max(0, offset - 128))
    return hashlib.sha256(file.read(min(128, offset))).hexdigest()


def _capture(root: Path, db_path: Path, payload: dict[str, Any], project_id: str) -> None:
    session_id = payload.get("session_id")
    transcript_path = payload.get("transcript_path")
    if not isinstance(session_id, str) or not session_id.strip() or not isinstance(transcript_path, str):
        return
    transcript = Path(transcript_path)
    if not transcript.is_absolute() or transcript.suffix.lower() != ".jsonl" or _is_remote_windows_drive(transcript):
        return
    transcript = transcript.resolve(strict=True)
    if _is_remote_windows_drive(transcript) or not transcript.is_file():
        return

    with transcript.open("rb") as file:
        st = os.fstat(file.fileno())
        if not stat.S_ISREG(st.st_mode):
            return
        header = file.readline(_MAX_RECORD_BYTES + 1)
        if not header.endswith(b"\n") or len(header) > _MAX_RECORD_BYTES:
            return
        meta = _json_record(header)
        metadata = meta.get("payload")
        if (
            meta.get("type") != "session_meta"
            or not isinstance(metadata, dict)
            or session_id != (metadata.get("id") or metadata.get("session_id"))
            or not _within_workspace(metadata.get("cwd"), root, historical=True)
            or metadata.get("parent_thread_id") is not None
        ):
            return
        source = metadata.get("source")
        if isinstance(source, dict) and "subagent" in source:
            return

        first_offset = file.tell()
        db = FocalDatabase(db_path, create_if_missing=False)
        file_id = f"{st.st_dev}:{st.st_ino}:{hashlib.sha256(header).hexdigest()}"
        with db.connect() as conn:
            conn.execute("PRAGMA busy_timeout=250;")
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS codex_capture_offsets (
                    project_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    file_id TEXT NOT NULL,
                    byte_offset INTEGER NOT NULL,
                    boundary_digest TEXT NOT NULL,
                    in_scope INTEGER NOT NULL,
                    PRIMARY KEY (project_id, session_id, file_id)
                )
            """)
            if conn.execute("SELECT 1 FROM pragma_table_info('codex_capture_offsets') WHERE name = 'in_scope'").fetchone() is None:
                # Legacy offsets have no turn scope. Wait for the next explicit turn context.
                conn.execute("ALTER TABLE codex_capture_offsets ADD COLUMN in_scope INTEGER NOT NULL DEFAULT 0")
            key = (project_id, session_id, file_id)
            saved = conn.execute("""
                SELECT byte_offset, boundary_digest, in_scope FROM codex_capture_offsets
                WHERE project_id = ? AND session_id = ? AND file_id = ?
            """, key).fetchone()
            offset = first_offset
            in_scope = True
            if saved is not None and first_offset <= saved["byte_offset"] <= os.fstat(file.fileno()).st_size:
                if _boundary_digest(file, saved["byte_offset"]) == saved["boundary_digest"]:
                    offset = saved["byte_offset"]
                    in_scope = bool(saved["in_scope"])
            end, observations, in_scope = _scan_dialogue(file, offset, root, in_scope)
            if end == offset:
                return
            for text in observations:
                db.enqueue_dream_task(DreamTaskRecord(
                    project_id=project_id,
                    event_type="observation",
                    payload={"text": text, "title_hint": "Codex 会话增量"},
                ), conn=conn)
            conn.execute("""
                INSERT INTO codex_capture_offsets (project_id, session_id, file_id, byte_offset, boundary_digest, in_scope)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, session_id, file_id) DO UPDATE SET
                    byte_offset = excluded.byte_offset, boundary_digest = excluded.boundary_digest,
                    in_scope = excluded.in_scope
            """, (*key, end, _boundary_digest(file, end), in_scope))


def _restore_context(engine: FocalEngine, project_id: str, max_chars: int) -> str:
    pack = engine.bootstrap(project_id=project_id, max_chars=max_chars)
    sections = ("l1_pinned", "open_conflicts", "l2_gist", "superseded_guardrails")
    if any(pack[section] for section in sections):
        snapshot = engine.format_snapshot_from_pack(pack)
        if len(snapshot) <= max_chars:
            return snapshot

    # Reserve room in the source pack for metadata and titles that the compact
    # renderer may drop to retain the rule text.
    pack = engine.bootstrap(project_id=project_id, max_chars=2 * max_chars + 60)
    lines: list[str] = []
    remaining = max_chars
    for item in pack["l1_pinned"]:
        body = item["content"]
        line = f"L1 {item['title']}: {body}"
        if len(line) > remaining:
            line = f"L1: {body}"
        if len(line) > remaining:
            line = body[:remaining]
        lines.append(line)
        remaining -= len(line) + 1
        if remaining <= 0:
            return "\n".join(lines)

    other_lines = (
        *(f"冲突: {item['description']}" for item in pack["open_conflicts"]),
        *(f"L2 {item['title']}: {item['content']}" for item in pack["l2_gist"]),
        *(f"已废止: {item['title']}" for item in pack["superseded_guardrails"]),
    )
    for line in other_lines:
        if len(line) <= remaining:
            lines.append(line)
            remaining -= len(line) + 1
    return "\n".join(lines)


def run_codex_hook(
    workspace: Path,
    event: str,
    payload: dict[str, Any],
    *,
    project_id: str = "default",
    max_chars: int = 8000,
) -> dict[str, Any]:
    """Return only documented Codex hook output. Memory failures never block the host."""
    event = _EVENT_NAMES.get(event, event)
    if event not in _EVENT_NAMES.values() or payload.get("hook_event_name") != event or event == "PostCompact":
        # Codex delivers model-visible context via SessionStart with source=compact.
        return {}
    try:
        root = validate_workspace_dir(str(workspace))
        if not _opted_in(root) or not _within_workspace(payload.get("cwd"), root):
            return {}
        db_path = root / ".focal" / "focal.db"
        assert_storage_path_safe(root, db_path)
        if not db_path.is_file():
            return {}
        if event in ("PreCompact", "Stop"):
            _capture(root, db_path, payload, project_id)
        elif max_chars > 0:
            engine = FocalEngine(db_path, base_dir=root, create_if_missing=False, read_only=True)
            context = _restore_context(engine, project_id, max_chars)
            if context:
                return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": context}}
    except Exception as exc:
        logger.warning("FocalMem Codex %s skipped (%s)", event, type(exc).__name__)
    return {}
