"""Phase 2 测试：分层打包、因果废案隔离、热度衰减与快照导出。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from focal_mem.engine import FocalEngine
from focal_mem.models import EdgeRelation, MemoryKind, MemoryStatus, MemoryTier


def test_supersede_isolation_and_causal_trace(tmp_path: Path) -> None:
    spec = tmp_path / "arch.md"
    spec.write_text("line1: 最初决定使用 MongoDB\nline2: 后来改为 SQLite WAL\n", encoding="utf-8")

    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)

    pinned = engine.commit_memory(
        title="存储零外部依赖",
        content="本地工具必须支持单文件开箱即用，不依赖 Docker 服务。",
        tier=MemoryTier.L1_PINNED,
        kind=MemoryKind.CONSTRAINT,
        surprise_score=1.0,
    )
    old_res = engine.commit_memory(
        title="数据库选型草案",
        content="初步计划使用 MongoDB 存储图谱数据。",
        tier=MemoryTier.L2_GIST,
        kind=MemoryKind.DECISION,
        file_path="arch.md",
        start_line=1,
        end_line=1,
    )
    old_id = old_res["memory"]["id"]

    sup_res = engine.supersede_memory(
        old_memory_id=old_id,
        new_title="数据库选型定稿",
        new_content="改用内置 SQLite WAL + FTS5，零外部依赖。",
        reason="MongoDB 违背零外部依赖铁律",
        file_path="arch.md",
        start_line=2,
        end_line=2,
    )
    new_id = sup_res["replacement"]["id"]

    # 默认检索只召回新定稿，彻底隔离废案
    q_default = engine.query_graph(query="数据库选型", depth=1, include_superseded=False)
    returned_ids = {n["id"] for n in q_default["nodes"]}
    assert new_id in returned_ids
    assert old_id not in returned_ids

    # 显式开启历史追溯时，可看到因果替代边
    q_history = engine.query_graph(query="数据库选型", depth=1, include_superseded=True)
    assert any(
        e["from"] == new_id and e["to"] == old_id and e["relation"] == EdgeRelation.SUPERSEDES.value
        for e in q_history["edges"]
    )

    # 验证指针水合与交接快照
    ptr_id = sup_res["replacement"]["pointers"][0]["id"]
    snippet = engine.hydrate_pointer(ptr_id, context_lines=0)
    assert "SQLite WAL" in snippet.content

    snapshot = engine.export_snapshot()
    assert pinned["memory"]["title"] in snapshot
    assert "数据库选型定稿" in snapshot
    assert "~~数据库选型草案~~" in snapshot


def test_decay_demotion_and_conflict_detection(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)

    engine.commit_memory(
        title="核心认证方式",
        content="服务端接口必须强制校验 JWT Token 签名。",
        tier=MemoryTier.L1_PINNED,
        kind=MemoryKind.CONSTRAINT,
        surprise_score=1.0,
    )

    # 写入一条明显带有否定/改动且特征词重叠的新记忆，应触发冲突告警
    conflict_commit = engine.commit_memory(
        title="调整认证方式",
        content="测试阶段先取消接口校验 JWT Token 签名逻辑。",
        tier=MemoryTier.L2_GIST,
        kind=MemoryKind.DECISION,
        surprise_score=0.4,
    )
    assert len(conflict_commit["conflicts"]) == 1

    # 写入一条冷门低惊奇度记忆，模拟过去 30 天后触发衰减并降级到 L3
    cold_res = engine.commit_memory(
        title="临时调试记录",
        content="昨天测了一下端口 8080 连通性。",
        tier=MemoryTier.L2_GIST,
        kind=MemoryKind.EPISODIC,
        surprise_score=0.1,
    )
    cold_id = cold_res["memory"]["id"]

    future = datetime.now(timezone.utc) + timedelta(days=30)
    report = engine.apply_decay_and_tier_shift(now=future)
    assert report["demoted_to_l3"] >= 1

    cold_after = engine.db.get_memory(cold_id)
    assert cold_after is not None
    assert cold_after.tier == MemoryTier.L3_ARCHIVE
    assert cold_after.status == MemoryStatus.ACTIVE
