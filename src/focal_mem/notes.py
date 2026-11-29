"""Export and apply editable Markdown copies of individual memories."""

from __future__ import annotations

import json
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from focal_mem.models import MemoryRecord, MemoryStatus, MemoryTier
from focal_mem.workspace import canonical_pool_key

if TYPE_CHECKING:
    from focal_mem.engine import FocalEngine


_NOTE_HEADER = "<!-- focal-mem-note-v1"
_EDITABLE_TIERS = {MemoryTier.L1_PINNED, MemoryTier.L2_GIST}
_METADATA_FIELDS = {"memory_id", "project_id", "revision", "workspace"}


def _workspace_key(engine: FocalEngine) -> str:
    return sha256(canonical_pool_key(engine.base_dir).encode("utf-8")).hexdigest()


def _revision(memory: MemoryRecord) -> str:
    serialized = json.dumps([memory.title, memory.content], ensure_ascii=False)
    return sha256(serialized.encode("utf-8")).hexdigest()


def _require_editable(memory: MemoryRecord | None, project_id: str) -> MemoryRecord:
    if memory is None or memory.status != MemoryStatus.ACTIVE or memory.tier not in _EDITABLE_TIERS:
        raise ValueError("找不到可编辑的活跃 L1 或 L2 记忆，请选择有效记忆并重新导出")
    if memory.project_id != project_id:
        raise ValueError("记忆不属于当前命名空间，请从对应命名空间重新导出")
    return memory


def export_note(
    engine: FocalEngine,
    memory_id: str,
    output: str | Path,
    *,
    project_id: str = "default",
) -> dict[str, str]:
    """Write a new Markdown note, preserving every character of the original body."""
    memory = _require_editable(engine.db.get_memory(memory_id), project_id)
    metadata = {
        "memory_id": memory.id,
        "project_id": memory.project_id,
        "revision": _revision(memory),
        "workspace": _workspace_key(engine),
    }
    path = Path(output)
    # Escape double hyphens in JSON strings so they cannot close the Markdown comment.
    header = json.dumps(metadata, ensure_ascii=False).replace("--", r"\u002d\u002d")
    with path.open("x", encoding="utf-8", newline="") as stream:
        stream.write(f"{_NOTE_HEADER}\n{header}\n-->\n\n{memory.content}")

    return {key: metadata[key] for key in ("memory_id", "project_id", "revision")} | {"path": str(path)}


def _read_note(path: Path) -> tuple[dict[str, str], str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        parts = stream.read().split("\n", 4)
    if len(parts) != 5:
        raise ValueError("笔记格式无效，请重新导出")
    opening, header, closing, separator, body = parts
    if (opening.rstrip("\r"), closing.rstrip("\r"), separator.rstrip("\r")) != (_NOTE_HEADER, "-->", ""):
        raise ValueError("笔记头损坏或版本不受支持，请重新导出")
    try:
        metadata = json.loads(header)
    except json.JSONDecodeError as exc:
        raise ValueError("笔记元数据无效，请重新导出") from exc
    if (
        not isinstance(metadata, dict)
        or set(metadata) != _METADATA_FIELDS
        or not all(isinstance(value, str) and value for value in metadata.values())
    ):
        raise ValueError("笔记元数据无效，请重新导出")
    if not body.strip():
        raise ValueError("笔记正文不可为空")
    return metadata, body


def _body_diff(current: str, edited: str) -> str:
    lines = unified_diff(
        current.splitlines(keepends=True),
        edited.splitlines(keepends=True),
        fromfile="数据库正文",
        tofile="笔记正文",
    )
    return "".join(line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n" for line in lines)


def apply_note(
    engine: FocalEngine,
    source: str | Path,
    *,
    project_id: str = "default",
    write: bool = False,
) -> dict[str, Any]:
    """Preview body changes or apply them and check conflicts in the same transaction."""
    metadata, body = _read_note(Path(source))
    if metadata["workspace"] != _workspace_key(engine):
        raise ValueError("笔记来自其他工作区，请在当前工作区重新导出")
    if metadata["project_id"] != project_id:
        raise ValueError("笔记来自其他命名空间，请在当前命名空间重新导出")

    memory_id = metadata["memory_id"]

    def compare(memory: MemoryRecord | None) -> dict[str, Any]:
        current = _require_editable(memory, project_id)
        if _revision(current) != metadata["revision"]:
            raise ValueError("记忆在导出后已变更，请重新导出后再应用编辑")
        changed = body != current.content
        return {
            "memory_id": memory_id,
            "project_id": project_id,
            "revision": metadata["revision"],
            "changed": changed,
            "written": False,
            "diff": _body_diff(current.content, body) if changed else "",
            "conflicts": [],
        }

    if not write:
        return compare(engine.db.get_memory(memory_id))

    with engine.db.transaction() as conn:
        result = compare(engine.db.get_memory(memory_id, conn=conn))
        if result["changed"]:
            updated = engine.db.update_memory(memory_id, content=body, conn=conn)
            assert updated is not None  # The row was validated in this transaction.
            result["conflicts"] = [
                conflict.model_dump() for conflict in engine._detect_edited_memory_conflicts(updated, conn=conn)
            ]
            result["revision"] = _revision(updated)
            result["written"] = True
    return result
