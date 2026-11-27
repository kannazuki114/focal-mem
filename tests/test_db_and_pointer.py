"""Phase 1 测试：数据库 CRUD、中文/英文全文检索、原文指针构建与行号漂移自愈。"""

from __future__ import annotations

from pathlib import Path

from focal_mem.db import FocalDatabase
from focal_mem.models import MemoryKind, MemoryRecord, MemoryStatus, MemoryTier
from focal_mem.pointer import build_pointer, read_pointer


def test_db_crud_and_chinese_search(tmp_path: Path) -> None:
    db = FocalDatabase(tmp_path / "focal.db")

    m1 = MemoryRecord(
        project_id="novel",
        tier=MemoryTier.L1_PINNED,
        kind=MemoryKind.CONSTRAINT,
        title="主角核心弱点",
        content="角色如月严禁主动下水，设定上极度怕水且幼年有溺水阴影。",
        tags=["主角", "铁律"],
        surprise_score=1.0,
    )
    m2 = MemoryRecord(
        project_id="novel",
        tier=MemoryTier.L2_GIST,
        kind=MemoryKind.DECISION,
        title="早期废案",
        content="曾经打算让主角在第二章学会自由潜水，但已否决。",
        status=MemoryStatus.SUPERSEDED,
        surprise_score=0.2,
    )
    db.insert_memory(m1)
    db.insert_memory(m2)

    # 2字中文词回退检索应准确命中 active 节点且隔离 superseded 节点
    hits = db.search_memories_text("怕水", project_id="novel")
    assert len(hits) == 1
    assert hits[0].id == m1.id

    # 显式允许 include_superseded 时才能检索到废案
    hits_with_old = db.search_memories_text("潜水", project_id="novel", include_superseded=True)
    assert len(hits_with_old) == 1
    assert hits_with_old[0].id == m2.id


def test_pointer_self_healing_after_line_shift(tmp_path: Path) -> None:
    doc = tmp_path / "lore.md"
    original_lines = [
        "# 世界观总纲",
        "1. 第一区位于地下三层。",
        "2. 禁止任何未授权人员携带明火进入。",
        "3. 核心反应堆每 12 小时冷却一次。",
        "4. 出口密码每周一凌晨重置。",
    ]
    doc.write_text("\n".join(original_lines) + "\n", encoding="utf-8")

    db = FocalDatabase(tmp_path / "focal.db")
    mem = MemoryRecord(
        project_id="lore",
        tier=MemoryTier.L1_PINNED,
        title="反应堆冷却周期",
        content="每 12 小时冷却一次。",
    )
    ptr = build_pointer(mem.id, "lore.md", 3, 4, base_dir=tmp_path)
    mem.pointers.append(ptr)
    db.insert_memory(mem)

    # 在文件顶部插入 4 行新增设定，使原 3-4 行平移到 7-8 行
    shifted_lines = [
        "# 修订前言",
        "补充说明 A",
        "补充说明 B",
        "补充说明 C",
        *original_lines,
    ]
    doc.write_text("\n".join(shifted_lines) + "\n", encoding="utf-8")

    hydrated = read_pointer(db, ptr, context_lines=1, base_dir=tmp_path)
    assert hydrated.healed is True
    assert hydrated.start_line == 7
    assert hydrated.end_line == 8
    assert "每 12 小时冷却一次" in hydrated.content

    # 验证数据库内的指针坐标已被自愈写回
    updated_ptr = db.get_pointer(ptr.id)
    assert updated_ptr is not None
    assert updated_ptr.start_line == 7
    assert updated_ptr.end_line == 8
