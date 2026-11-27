"""回归测试：覆盖事务原子性、指针去重迁移、行偏移补偿、LIKE 转义与项目隔离。"""

from __future__ import annotations

from pathlib import Path

import pytest

from focal_mem.dreamer import DreamerConfig, FocalDreamer
from focal_mem.engine import FocalEngine
from focal_mem.models import EdgeRelation, MemoryKind, MemoryTier
from focal_mem.pointer import build_pointer, read_pointer


def test_dedup_reassigns_distinct_pointers_without_pk_conflict(tmp_path: Path) -> None:
    doc = tmp_path / "spec.md"
    doc.write_text("第一条：系统必须保持高内聚。\n第二条：系统必须保持高内聚。\n", encoding="utf-8")

    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))

    m1 = engine.commit_memory(
        title="高内聚约束",
        content="系统必须保持高内聚。",
        tier=MemoryTier.L2_GIST,
        surprise_score=0.9,
        file_path="spec.md",
        start_line=1,
        end_line=1,
    )
    m2 = engine.commit_memory(
        title="高内聚约束",
        content="系统必须保持高内聚。",
        tier=MemoryTier.L2_GIST,
        surprise_score=0.4,
        file_path="spec.md",
        start_line=2,
        end_line=2,
    )

    report = dreamer.run_cycle()
    assert report["duplicates_merged"] == 1

    keeper = engine.db.get_memory(m1["memory"]["id"])
    assert keeper is not None
    assert len(keeper.pointers) == 2
    assert {p.start_line for p in keeper.pointers} == {1, 2}

    dropped = engine.db.get_memory(m2["memory"]["id"])
    assert dropped is not None
    assert len(dropped.pointers) == 0


def test_commit_rolls_back_on_invalid_or_cross_project_parent(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    other = engine.commit_memory(title="外部项目设定", content="属于项目 B", project_id="proj_b")

    # 跨项目 parent 应抛错且事务全回滚，不留孤儿节点
    with pytest.raises(ValueError, match="跨项目"):
        engine.commit_memory(
            title="试图跨界引用",
            content="这条不应该落库",
            project_id="proj_a",
            parent_id=other["memory"]["id"],
        )

    assert engine.db.list_memories(project_id="proj_a") == []

    # 不存在的 parent 同样全回滚
    with pytest.raises(ValueError, match="不存在"):
        engine.commit_memory(
            title="无效父节点",
            content="同样不能落库",
            project_id="proj_a",
            parent_id="mem_nonexistent",
        )
    assert engine.db.list_memories(project_id="proj_a") == []


def test_forgotten_excluded_even_when_include_superseded_is_true(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    forgotten = engine.commit_memory(title="废弃噪音", content="噪音内容")
    active = engine.commit_memory(
        title="正式主节点",
        content="正式结论 KeywordAlpha",
        parent_id=forgotten["memory"]["id"],
        relation=EdgeRelation.RELATED_TO,
    )
    engine.forget_memory(forgotten["memory"]["id"])

    res = engine.query_graph(query="KeywordAlpha", depth=1, include_superseded=True)
    ids = {n["id"] for n in res["nodes"]}
    assert active["memory"]["id"] in ids
    assert forgotten["memory"]["id"] not in ids


def test_pointer_anchor_offset_and_no_short_line_hijack(tmp_path: Path) -> None:
    doc = tmp_path / "prose.txt"
    doc.write_text(
        "\n"
        "The quick brown fox jumps over the lazy dog\n"
        "tail line\n",
        encoding="utf-8",
    )
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    mem = engine.commit_memory(title="狐狸句子", content="跳过懒狗")
    # 切片 1-3 行，其中第 1 行为空行，锚点在第 2 行（offset=1）
    ptr = build_pointer(mem["memory"]["id"], "prose.txt", 1, 3, base_dir=tmp_path)
    assert ptr.anchor_offset == 1
    engine.db.add_pointer(ptr)

    # 插入前导干扰短行 "x"，并微调目标行末尾触发锚点重定位
    doc.write_text(
        "x\n"
        "extra header\n"
        "\n"
        "The quick brown fox jumps over the sleepy dog\n"
        "tail line\n",
        encoding="utf-8",
    )

    hydrated = read_pointer(engine.db, ptr, context_lines=0, base_dir=tmp_path)
    assert hydrated.healed is True
    # 不能误吸附到第 1 行的 "x"，并且需补偿 offset=1 回到第 3-5 行
    assert hydrated.start_line == 3
    assert hydrated.end_line == 5


def test_like_escape_and_atomic_dream_claim(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    engine.commit_memory(title="字段命名", content="主键统一命名为 user_id", kind=MemoryKind.FACT)
    engine.commit_memory(title="干扰项", content="包含 userXid 字符", kind=MemoryKind.FACT)

    hits = engine.db.search_memories_text("user_id")
    assert len(hits) == 1
    assert hits[0].title == "字段命名"

    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))
    dreamer.enqueue_observation(text="待原子认领的任务")
    first_claim = engine.db.claim_pending_dream_tasks()
    second_claim = engine.db.claim_pending_dream_tasks()
    assert len(first_claim) == 1
    assert second_claim == []
