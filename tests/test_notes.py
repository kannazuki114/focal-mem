"""Markdown note round-trips through the local memory database."""

from pathlib import Path

import pytest

from focal_mem.engine import FocalEngine
from focal_mem.models import MemoryKind, MemoryRecord, MemoryTier
from focal_mem.notes import apply_note, export_note


def _replace_body(note: Path, previous: str, edited: str) -> None:
    markdown = note.read_bytes().decode("utf-8")
    assert markdown.endswith(previous)
    note.write_bytes((markdown.removesuffix(previous) + edited).encode("utf-8"))


def test_note_preview_and_write_preserve_fields_and_refresh_search(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    source = tmp_path / "draft.md"
    original = "Original search term walnut\r\n\r\n    keep indentation  "
    edited = "\nNew search term hazelnut\r\n\r\n    revised indentation  \r\n\r\n"
    source.write_text("Original draft line", encoding="utf-8")
    parent = engine.commit_memory(title="Source", content="Reference material")["memory"]
    before = engine.commit_memory(
        title="Editable memory", content=original, tags=["draft"],
        file_path=source.name, start_line=1, end_line=1, parent_id=parent["id"],
    )["memory"]
    memory_id = before["id"]
    # Set the exact original bytes, including trailing whitespace, through the normal update API.
    stored = engine.db.update_memory(memory_id, content=original)
    assert stored is not None
    edges = engine.db.get_edges_for_nodes([memory_id])
    note = tmp_path / "note.md"

    exported = export_note(engine, memory_id, note)
    assert exported["memory_id"] == memory_id
    assert apply_note(engine, note)["changed"] is False
    _replace_body(note, original, edited)

    preview = apply_note(engine, note)
    assert preview["changed"] is True and preview["written"] is False
    assert "-Original search term walnut" in preview["diff"]
    assert "+New search term hazelnut" in preview["diff"]
    assert engine.db.get_memory(memory_id) == stored

    applied = apply_note(engine, note, write=True)
    assert applied["written"] is True
    after = engine.db.get_memory(memory_id)
    assert after is not None and after.content == edited
    assert after.model_dump(exclude={"content", "updated_at"}) == stored.model_dump(
        exclude={"content", "updated_at"}
    )
    assert engine.db.get_edges_for_nodes([memory_id]) == edges
    assert [node.id for node in engine.db.search_memories_text("hazelnut")] == [memory_id]
    assert engine.db.search_memories_text("walnut") == []


def test_note_write_reuses_conflict_detection_and_rolls_back_on_failure(tmp_path: Path, monkeypatch) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    pinned = engine.commit_memory(
        title="铁律", content="世界观、微服务均须保留。",
        tier=MemoryTier.L1_PINNED, kind=MemoryKind.CONSTRAINT,
    )["memory"]
    original = "后续安排待定。"
    memory_id = engine.commit_memory(title="新提案", content=original)["memory"]["id"]
    note = tmp_path / "note.md"
    export_note(engine, memory_id, note)
    _replace_body(note, original, "世界观、微服务，改用其他方案。")

    def fail_conflict_write(*args, **kwargs):
        raise RuntimeError("simulated database failure")

    with monkeypatch.context() as patch:
        patch.setattr(engine.db, "add_conflict", fail_conflict_write)
        with pytest.raises(RuntimeError, match="simulated database failure"):
            apply_note(engine, note, write=True)
    assert engine.db.get_memory(memory_id).content == original
    assert engine.db.list_open_conflicts() == []

    applied = apply_note(engine, note, write=True)
    conflict, = engine.db.list_open_conflicts()
    assert conflict.pinned_memory_id == pinned["id"]
    assert conflict.candidate_memory_id == memory_id
    assert applied["conflicts"][0]["id"] == conflict.id


def test_editing_l1_checks_existing_active_l2_in_its_project(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    original = "后续安排待定。"
    pinned = engine.commit_memory(
        title="铁律", content=original, tier=MemoryTier.L1_PINNED, kind=MemoryKind.CONSTRAINT,
    )["memory"]
    proposed = "世界观、微服务，改用其他方案。"
    candidate = engine.commit_memory(title="活跃提案", content=proposed)["memory"]
    forgotten = engine.commit_memory(title="旧提案", content=proposed)["memory"]
    engine.forget_memory(forgotten["id"])
    engine.commit_memory(title="另一个项目的提案", content=proposed, project_id="other")
    assert engine.db.list_open_conflicts() == []

    note = tmp_path / "rule.md"
    edited = "世界观、微服务均须保留。"
    export_note(engine, pinned["id"], note)
    _replace_body(note, original, edited)
    assert apply_note(engine, note)["written"] is False
    assert engine.db.list_open_conflicts() == []

    written = apply_note(engine, note, write=True)
    conflict, = engine.db.list_open_conflicts()
    assert conflict.pinned_memory_id == pinned["id"]
    assert conflict.candidate_memory_id == candidate["id"]
    assert [item["id"] for item in written["conflicts"]] == [conflict.id]

    subsequent_note = tmp_path / "next-edit.md"
    export_note(engine, pinned["id"], subsequent_note)
    _replace_body(subsequent_note, edited, edited + "\n后续在周一确认。")
    assert apply_note(engine, subsequent_note, write=True)["conflicts"] == []
    assert engine.db.list_open_conflicts() == [conflict]


def test_notes_reject_stale_blank_foreign_and_inactive_edits(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    other_workspace = tmp_path / "other"
    engine = FocalEngine(workspace / "focal.db", base_dir=workspace)
    other = FocalEngine(other_workspace / "focal.db", base_dir=other_workspace)
    original = "Write only from the original workspace"
    row = engine.commit_memory(title="Source", content=original)["memory"]
    memory_id = row["id"]
    other.db.insert_memory(MemoryRecord.model_validate(row))
    note = tmp_path / "note.md"
    export_note(engine, memory_id, note)

    with pytest.raises(FileExistsError):
        export_note(engine, memory_id, note)
    with pytest.raises(ValueError, match="工作区"):
        apply_note(other, note, write=True)
    with pytest.raises(ValueError, match="命名空间"):
        apply_note(engine, note, project_id="other", write=True)
    with pytest.raises(ValueError, match="为空"):
        _replace_body(note, original, "  \n")
        apply_note(engine, note, write=True)

    _replace_body(note, "  \n", "Manual edit")
    engine.db.update_memory(memory_id, content="Concurrent edit")
    with pytest.raises(ValueError, match="重新导出"):
        apply_note(engine, note, write=True)
    assert engine.db.get_memory(memory_id).content == "Concurrent edit"

    engine.forget_memory(memory_id)
    with pytest.raises(ValueError, match="重新导出"):
        apply_note(engine, note)
    with pytest.raises(ValueError, match="L1"):
        export_note(engine, memory_id, tmp_path / "inactive.md")


def test_l1_note_revision_ignores_access_and_detects_title_changes(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    memory_id = engine.commit_memory(
        title="Pinned", content="Core requirement", tier=MemoryTier.L1_PINNED,
    )["memory"]["id"]
    note = tmp_path / "note.md"
    export_note(engine, memory_id, note)
    _replace_body(note, "Core requirement", "Core requirement\n")
    engine.db.update_memory(memory_id, touch_access=True)

    preview = apply_note(engine, note)
    assert preview["changed"] and "\\ No newline at end of file" in preview["diff"]
    engine.db.update_memory(memory_id, title="Renamed")
    with pytest.raises(ValueError, match="重新导出"):
        apply_note(engine, note, write=True)
