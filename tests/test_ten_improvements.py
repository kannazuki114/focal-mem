"""Cross-entry-point regressions for transcript ingestion and memory recall."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from focal_mem import cli
from focal_mem.dreamer import DreamerConfig, FocalDreamer
from focal_mem.engine import FocalEngine
from focal_mem.models import ConflictRecord, ConflictSeverity, MemoryKind, MemoryTier


@pytest.mark.parametrize("concept", ["世界观", "微服务", "角色原型", "分布式架构"])
def test_one_shared_chinese_concept_is_not_a_conflict(tmp_path: Path, concept: str) -> None:
    engine = FocalEngine(tmp_path / "memory.db", base_dir=tmp_path)
    engine.commit_memory(title="铁律", content=f"保留{concept}，沿用旧设定。", tier=MemoryTier.L1_PINNED)
    result = engine.commit_memory(title="新提案", content=f"关于{concept}，禁止引用草稿。")
    assert result["conflicts"] == []
    assert engine.db.list_open_conflicts() == []


@pytest.mark.parametrize(
    ("pinned", "candidate", "tags", "concepts"),
    [
        ("世界观、微服务均须保留。", "世界观、微服务，改用其他方案。", [], ["世界观", "微服务"]),
        ("允许逐步启用。", "立即禁用。", ["微服务"], ["微服务"]),
    ],
)
def test_distinct_concepts_or_shared_tag_with_reversed_polarity_trigger_conflicts(
    tmp_path: Path, pinned: str, candidate: str, tags: list[str], concepts: list[str],
) -> None:
    engine = FocalEngine(tmp_path / "memory.db", base_dir=tmp_path)
    old = engine.commit_memory(
        title="铁律", content=pinned, tags=tags, tier=MemoryTier.L1_PINNED, kind=MemoryKind.CONSTRAINT,
    )["memory"]
    proposed = engine.commit_memory(title="新提案", content=candidate, tags=tags)

    conflict, = engine.db.list_open_conflicts()
    assert conflict.pinned_memory_id == old["id"]
    assert conflict.candidate_memory_id == proposed["memory"]["id"]
    assert all(concept in conflict.description for concept in concepts)
    assert conflict.severity == (ConflictSeverity.CRITICAL if tags else ConflictSeverity.WARNING)


@pytest.mark.parametrize("max_chars", [550, 1200])
def test_bootstrap_prioritizes_l1_and_never_lets_first_conflict_bypass_quota(
    tmp_path: Path, max_chars: int,
) -> None:
    engine = FocalEngine(tmp_path / "memory.db", base_dir=tmp_path)
    pinned_ids = {
        engine.commit_memory(title=title, content="完整铁律。" * 12, tier=MemoryTier.L1_PINNED)["memory"]["id"]
        for title in ("甲", "乙", "丙")
    }
    gist = engine.commit_memory(title="余量摘要", content="简短的摘要。", check_conflicts=False)["memory"]
    for i in range(25):
        engine.db.add_conflict(ConflictRecord(
            pinned_memory_id=next(iter(pinned_ids)),
            description=f"告警 {i} " + "待确认细节。" * 70,
        ))

    pack = engine.bootstrap(max_chars=max_chars)

    assert {item["id"] for item in pack["l1_pinned"]} == pinned_ids
    assert all(item["content"] == "完整铁律。" * 12 for item in pack["l1_pinned"])
    assert pack["open_conflicts"]
    assert sum(len(item["description"]) + 40 for item in pack["open_conflicts"]) <= max_chars // 5
    assert [item["id"] for item in pack["l2_gist"]] == [gist["id"]]
    assert pack["budget"]["used_chars"] <= max_chars
    assert pack["budget"]["truncated"] is True

    # 超紧预算下依然必须保住全部 L1 铁律并严守冲突 20% 配额上限
    tight = engine.bootstrap(max_chars=500)
    assert {item["id"] for item in tight["l1_pinned"]} == pinned_ids
    assert sum(len(item["description"]) + 40 for item in tight["open_conflicts"]) <= 500 // 5
    assert tight["budget"]["used_chars"] <= 500
    assert tight["budget"]["truncated"] is True


def test_stop_hook_extracts_nested_client_messages_and_keeps_atomic_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    db_file = tmp_path / ".focal" / "focal.db"
    engine = FocalEngine(db_file, base_dir=tmp_path)
    cursor = db_file.parent / "hook_cursors.json"
    transcript = tmp_path / "messages.jsonl"
    records = [
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "thinking", "text": "PRIVATE_THINKING"},
            {"type": "text", "text": "Claude 回复"},
            {"type": "tool_use", "content": {"text": "PRIVATE_TOOL"}},
        ]}},
        {"role": "user", "content": {"parts": [{"text": "Cursor 提问"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": "Codex 回复"},
        ]}},
        {"type": "response_item", "payload": {"type": "message", "role": "developer", "content": [
            {"type": "input_text", "text": "PRIVATE_DEVELOPER"},
        ]}},
        {"type": "message", "role": "tool", "content": [{"type": "text", "text": "PRIVATE_RESULT"}]},
        {"type": "response_item", "payload": {"type": "reasoning", "content": {"text": "PRIVATE_REASON"}}},
    ]
    transcript.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")

    def stop() -> tuple[int, dict[str, str]]:
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({
            "transcriptPath": transcript.name, "conversationId": "shared",
        })))
        code = cli.main(["--workspace", str(tmp_path), "hook", "stop"])
        return code, json.loads(capsys.readouterr().out)

    assert stop() == (0, {"decision": "allow"})
    first, = engine.db.list_pending_dream_tasks()
    assert first.payload["text"].splitlines() == ["Claude 回复", "Cursor 提问", "Codex 回复"]
    original_cursor = cursor.read_bytes()
    assert list(json.loads(original_cursor).values()) == [transcript.stat().st_size]
    assert stop() == (0, {"decision": "allow"})
    assert len(engine.db.list_pending_dream_tasks()) == 1

    with transcript.open("a", encoding="utf-8") as out:
        out.write('{"role":"user","content":"new entry"}\n')

    def fail_replace(source: Path, destination: Path) -> None:
        assert destination == cursor
        assert list(json.loads(source.read_bytes()).values()) == [transcript.stat().st_size]
        assert cursor.read_bytes() == original_cursor
        raise OSError("cannot publish cursor")

    with monkeypatch.context() as patch:
        patch.setattr(cli.os, "replace", fail_replace)
        code, result = stop()
    assert code == 1
    assert "cannot publish cursor" in result["error"]
    assert cursor.read_bytes() == original_cursor
    assert not list(cursor.parent.glob(".hook_cursors.json.*.tmp"))


def _write_ingest_document(path: Path) -> list[str]:
    lines = [
        line
        for topic in ("地图初稿", "人物档案", "怪物规则")
        for line in (f"# {topic}", *(f"{topic}第{i}条，包含该节的独立原文。" for i in range(40)), "")
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return lines


def test_cli_file_ingest_builds_chunk_local_pointers(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lines = _write_ingest_document(tmp_path / "notes.md")
    args = ["--workspace", str(tmp_path), "ingest", "--file", "notes.md"]
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["chunks_enqueued"] == 3
    engine = FocalEngine(tmp_path / ".focal" / "focal.db", base_dir=tmp_path)
    assert FocalDreamer(engine, config=DreamerConfig()).run_cycle()["memories_ingested"] == 3

    pointers = sorted((mem.pointers[0] for mem in engine.db.list_memories()), key=lambda p: p.start_line)
    assert [(p.uri, p.start_line, p.end_line) for p in pointers] == [
        ("notes.md", 1, 41), ("notes.md", 43, 83), ("notes.md", 85, 125),
    ]
    for pointer in pointers:
        hydrated = engine.hydrate_pointer(pointer.id, context_lines=0, max_lines=2, max_chars=23)
        assert hydrated.truncated is True
        assert hydrated.context_start_line == pointer.start_line
        assert len(hydrated.content) <= 23
        assert hydrated.content.startswith(f"{pointer.start_line}: {lines[pointer.start_line - 1][:5]}")


def test_cli_file_ingest_rolls_back_chunks_on_queue_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _write_ingest_document(tmp_path / "notes.md")
    engine = FocalEngine(tmp_path / ".focal" / "focal.db", base_dir=tmp_path)
    with engine.db.connect() as conn:
        conn.execute("""
            CREATE TRIGGER fail_second_chunk BEFORE INSERT ON dream_queue
            WHEN json_extract(NEW.payload_json, '$.start_line') = 43
            BEGIN SELECT RAISE(ABORT, 'queue rejected second chunk'); END;
        """)

    assert cli.main(["--workspace", str(tmp_path), "ingest", "--file", "notes.md"]) == 1
    assert "queue rejected second chunk" in json.loads(capsys.readouterr().out)["error"]
    assert engine.db.list_pending_dream_tasks() == []


def test_cli_blank_file_does_not_create_storage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "empty.md").write_text("  \n\n", encoding="utf-8")
    assert cli.main(["--workspace", str(tmp_path), "ingest", "--file", "empty.md"]) == 1
    assert "目标文件为空" in json.loads(capsys.readouterr().out)["error"]
    assert not (tmp_path / ".focal").exists()
