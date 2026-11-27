"""Regression coverage for schema upgrades and indexed mixed-term searches."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from focal_mem.db import FocalDatabase
from focal_mem.migration import migrate_legacy_project
from focal_mem.models import MemoryRecord, PointerRecord


def _make_legacy_v2(db: FocalDatabase, *, keep_tail_column: bool = False) -> None:
    with db.transaction() as conn:
        if not keep_tail_column:
            conn.execute("ALTER TABLE pointers DROP COLUMN tail_anchor")
        conn.execute("PRAGMA user_version = 2")


def _add_pointer(db: FocalDatabase) -> PointerRecord:
    memory = MemoryRecord(title="Document", content="A legacy section", project_id="legacy")
    pointer = PointerRecord(
        memory_id=memory.id,
        uri="section.md",
        start_line=3,
        end_line=7,
        anchor_text="Beginning",
        anchor_offset=1,
        tail_anchor="Ending",
        snippet_hash="original-hash",
    )
    memory.pointers.append(pointer)
    db.insert_memory(memory)
    return pointer


@pytest.mark.parametrize("keep_tail_column", [False, True])
def test_v2_pointer_reads_then_upgrades_idempotently(tmp_path: Path, keep_tail_column: bool) -> None:
    path = tmp_path / "focal.db"
    db = FocalDatabase(path)
    pointer = _add_pointer(db)
    _make_legacy_v2(db, keep_tail_column=keep_tail_column)
    original_bytes = path.read_bytes()
    expected_tail = pointer.tail_anchor if keep_tail_column else ""

    reader = FocalDatabase(path, create_if_missing=False, read_only=True)
    expected_pointer = pointer.model_copy(update={"tail_anchor": expected_tail})
    assert reader.get_pointer(pointer.id) == expected_pointer
    assert reader.get_memory(pointer.memory_id).pointers == [expected_pointer]
    assert reader.list_all_pointers("legacy") == [expected_pointer]
    with reader.connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
    assert path.read_bytes() == original_bytes

    writer = FocalDatabase(path, create_if_missing=False)
    with writer.connect(read_only=True) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        tail_columns = [row for row in conn.execute("PRAGMA table_info(pointers)") if row["name"] == "tail_anchor"]
        assert len(tail_columns) == 1
        assert tail_columns[0]["notnull"] == 1
    assert writer.get_pointer(pointer.id) == expected_pointer
    assert writer.update_pointer_location(pointer.id, 5, 11, "new-hash", tail_anchor="Updated ending")

    reopened = FocalDatabase(path, create_if_missing=False)
    saved = reopened.get_pointer(pointer.id)
    assert (saved.start_line, saved.end_line, saved.anchor_offset) == (5, 11, 1)
    assert (saved.snippet_hash, saved.tail_anchor) == ("new-hash", "Updated ending")


@pytest.mark.parametrize("schema_version, expected_tail", [(2, ""), (3, "Ending")])
def test_legacy_copy_migrates_pointer_tail_when_present(
    tmp_path: Path, schema_version: int, expected_tail: str
) -> None:
    source = FocalDatabase(tmp_path / "central.db")
    pointer = _add_pointer(source)
    if schema_version == 2:
        _make_legacy_v2(source)
    source_bytes = source.db_path.read_bytes()
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "section.md").write_text("Beginning\nEnding", encoding="utf-8")

    result = migrate_legacy_project(source.db_path, "legacy", workspace, legacy_base_dir=workspace)

    assert result["counts"]["pointers"] == result["counts"]["rebased_pointers"] == 1
    reader = FocalDatabase(workspace / ".focal" / "focal.db", create_if_missing=False, read_only=True)
    assert reader.get_pointer(pointer.id) == pointer.model_copy(update={"tail_anchor": expected_tail})
    with reader.connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
    assert source.db_path.read_bytes() == source_bytes


def test_access_count_can_be_set_incremented_and_reset(tmp_path: Path) -> None:
    db = FocalDatabase(tmp_path / "focal.db")
    memory = db.insert_memory(MemoryRecord(title="Counted", content="An indexed memory", access_count=3))

    with db.transaction() as conn:
        updated = db.update_memory(memory.id, access_count=12, conn=conn)
        assert updated.last_accessed_at == memory.last_accessed_at
        assert db.update_memory(memory.id, touch_access=True, conn=conn).access_count == 13
    with pytest.raises(ValidationError):
        db.update_memory(memory.id, access_count=-1)
    assert db.get_memory(memory.id).access_count == 13
    db.update_memory(memory.id, access_count=0)
    (hit,) = db.search_memories_text("indexed memory")
    assert hit.id == memory.id
    assert hit.access_count == 0


@pytest.mark.parametrize("short_term, in_tag", [("锁", False), ("%", True), ('"', False)])
def test_mixed_terms_use_the_fts_index_and_filter_short_literals_before_limit(
    tmp_path: Path, short_term: str, in_tag: bool
) -> None:
    db = FocalDatabase(tmp_path / "focal.db")
    db.insert_memory(MemoryRecord(title="部署计划", content="部署计划", tags=["deployment"], surprise_score=1.0))
    db.insert_memory(MemoryRecord(title=short_term, content="Only the short term"))
    correct = db.insert_memory(MemoryRecord(
        title="Details",
        content="部署计划" if in_tag else f"部署计划 {short_term}",
        tags=[short_term] if in_tag else [],
    ))

    with db.connect(read_only=True) as conn:
        queries: list[str] = []
        conn.set_trace_callback(queries.append)
        hits = db.search_memories_text(f"部署计划 {short_term}", limit=1, conn=conn)
        conn.set_trace_callback(None)
        (statement,) = [sql for sql in queries if "MATCH" in sql]
        assert "LIKE" in statement
        assert not any("SELECT m.id" in sql and "MATCH" not in sql for sql in queries)
        plan = conn.execute(f"EXPLAIN QUERY PLAN {statement}").fetchall()
        assert any("VIRTUAL TABLE INDEX" in row["detail"] for row in plan)

    assert [memory.id for memory in hits] == [correct.id]
