"""专项回归测试：验证工作流审计发现的所有关键 Bug 修复与工程优化。"""

from __future__ import annotations

import io
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from focal_mem.cli import main
from focal_mem.dreamer import DreamerConfig, FocalDreamer
from focal_mem.engine import FocalEngine
from focal_mem.models import (
    DreamTaskRecord,
    DreamTaskStatus,
    EdgeRelation,
    MemoryKind,
    MemoryStatus,
    MemoryTier,
)


@pytest.mark.skipif(os.name != "nt", reason="仅在 Windows cmd /c 环境下验证含空格/括号/中文路径 Hook 脚本")
def test_windows_cmd_c_hook_with_spaces_parens_and_cjk_path(tmp_path: Path) -> None:
    special_ws = tmp_path / "新建文件夹 (4) 测试"
    special_ws.mkdir(parents=True)

    rc = main(["--workspace", str(special_ws), "init", "--client", "antigravity"])
    assert rc == 0

    rc = main(
        [
            "--workspace",
            str(special_ws),
            "commit",
            "--title",
            "Windows路径铁律",
            "--content",
            "含空格括号中文路径必须稳定执行。",
            "--tier",
            "L1_PINNED",
            "--kind",
            "constraint",
        ]
    )
    assert rc == 0

    plugin_dir = special_ws / ".agents" / "plugins" / "focal-mem"
    hooks_cfg = json.loads((plugin_dir / "hooks.json").read_text(encoding="utf-8"))
    start_cmd = hooks_cfg["focal-mem-lifecycle"]["SessionStart"][0]["command"]
    stop_cmd = hooks_cfg["focal-mem-lifecycle"]["Stop"][0]["command"]

    # 真实通过 cmd /c 在插件目录下执行 hooks.json 中的命令
    p1 = subprocess.run(
        ["cmd", "/c", start_cmd],
        cwd=str(plugin_dir),
        input=json.dumps({"conversationId": "win_test"}),
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=15,
    )
    assert p1.returncode == 0, p1.stderr
    assert "Windows路径铁律" in p1.stdout

    p2 = subprocess.run(
        ["cmd", "/c", stop_cmd],
        cwd=str(plugin_dir),
        input=json.dumps({"conversationId": "win_test", "lastUserInput": "必须保持脚本稳定。"}),
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=15,
    )
    assert p2.returncode == 0, p2.stderr
    assert json.loads(p2.stdout.strip()) == {"decision": "allow"}


def test_dedup_guards_numbers_polarity_and_redirects_edges(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))

    # 1. 仅数字不同或极性相反的 L2 绝不能误合并
    p8080 = engine.commit_memory(title="服务端口", content="系统默认监听端口 8080。", kind=MemoryKind.DECISION)
    p8081 = engine.commit_memory(title="服务端口", content="系统默认监听端口 8081。", kind=MemoryKind.DECISION)
    en_c = engine.commit_memory(title="缓存策略", content="线上环境启用 Redis 缓存。", kind=MemoryKind.DECISION)
    dis_c = engine.commit_memory(title="缓存策略", content="线上环境禁用 Redis 缓存。", kind=MemoryKind.DECISION)

    # 2. 真重复节点且挂有因果边：合并后边必须重定向到保留节点
    parent = engine.commit_memory(title="基础框架", content="选定 Python 生态", kind=MemoryKind.FACT)
    dup_keep = engine.commit_memory(
        title="部署约定",
        content="生产环境必须使用单文件存储。",
        kind=MemoryKind.DECISION,
        surprise_score=0.9,
    )
    dup_drop = engine.commit_memory(
        title="部署约定",
        content="生产环境必须使用单文件存储。",
        kind=MemoryKind.DECISION,
        surprise_score=0.3,
        parent_id=parent["memory"]["id"],
        relation=EdgeRelation.DEPENDS_ON,
    )

    report = dreamer.run_cycle()
    assert report["duplicates_merged"] == 1

    # 四个互斥/数值不同节点均应保持 ACTIVE
    for res in (p8080, p8081, en_c, dis_c):
        m = engine.db.get_memory(res["memory"]["id"])
        assert m is not None and m.status == MemoryStatus.ACTIVE

    # 重复节点中的因果边已迁移到 keeper
    keeper_id = dup_keep["memory"]["id"]
    dropped_id = dup_drop["memory"]["id"]
    assert engine.db.get_memory(dropped_id).status == MemoryStatus.FORGOTTEN  # type: ignore[union-attr]
    edges = engine.db.get_edges_for_nodes([keeper_id], project_id="default")
    assert any(e.from_id == keeper_id and e.to_id == parent["memory"]["id"] for e in edges)


def test_stale_processing_task_recovery_and_max_attempts(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    stale_time = (datetime.now(timezone.utc) - timedelta(seconds=600)).isoformat(timespec="microseconds")

    # 插入一条卡在 processing 且超时的任务（attempts=1）与一条已超重试上限的任务（attempts=3）
    t_recover = DreamTaskRecord(
        project_id="default",
        event_type="observation",
        payload={"text": "必须保留的重要决定"},
        status=DreamTaskStatus.PROCESSING,
        attempts=1,
        claimed_at=stale_time,
    )
    t_exhausted = DreamTaskRecord(
        project_id="default",
        event_type="observation",
        payload={"text": "多次崩溃的任务"},
        status=DreamTaskStatus.PROCESSING,
        attempts=3,
        claimed_at=stale_time,
    )
    engine.db.enqueue_dream_task(t_recover)
    engine.db.enqueue_dream_task(t_exhausted)

    claimed = engine.db.claim_pending_dream_tasks(stale_after_seconds=300, max_attempts=3)
    assert [t.id for t in claimed] == [t_recover.id]
    assert claimed[0].attempts == 2

    with engine.db.connect() as conn:
        row = conn.execute("SELECT status, error_message FROM dream_queue WHERE id = ?;", (t_exhausted.id,)).fetchone()
        assert row["status"] == "failed"
        assert row["error_message"] == "max_attempts_exceeded"


def test_bidirectional_conflict_l3_repromotion_and_decay_preserves_updated_at(tmp_path: Path) -> None:
    doc = tmp_path / "guide.md"
    doc.write_text("L3冷知识原文内容\n", encoding="utf-8")

    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    # 1. L1 铁律含禁止词，候选不含否定词（双向极性冲突检测）
    engine.commit_memory(
        title="调试开关铁律",
        content="生产环境禁止开启 Debug 日志模式。",
        tier=MemoryTier.L1_PINNED,
        kind=MemoryKind.CONSTRAINT,
        tags=["Debug", "生产环境"],
    )
    res_cand = engine.commit_memory(
        title="调整日志级别",
        content="临时建议在生产环境开启 Debug 日志模式。",
        tier=MemoryTier.L2_GIST,
        kind=MemoryKind.DECISION,
        tags=["Debug"],
    )
    assert len(res_cand["conflicts"]) == 1

    # 2. 测试 decay 与 naive datetime 兼容，且不篡改 updated_at；再通过 hydrate 将 L3 升回 L2
    cold = engine.commit_memory(
        title="冷知识档案",
        content="一段很少查看的背景资料。",
        tier=MemoryTier.L2_GIST,
        surprise_score=0.1,
        file_path="guide.md",
        start_line=1,
        end_line=1,
    )
    cold_id = cold["memory"]["id"]
    ptr_id = cold["memory"]["pointers"][0]["id"]
    orig_updated_at = cold["memory"]["updated_at"]

    with pytest.raises(ValueError, match="half_life_hours"):
        engine.apply_decay_and_tier_shift(half_life_hours=0)

    naive_future = datetime.now() + timedelta(days=30)
    dec_res = engine.apply_decay_and_tier_shift(now=naive_future)
    assert dec_res["demoted_to_l3"] >= 1

    demoted = engine.db.get_memory(cold_id)
    assert demoted is not None
    assert demoted.tier == MemoryTier.L3_ARCHIVE
    assert demoted.updated_at == orig_updated_at

    # hydrate 成功读取后，应重新升回 L2_GIST 且恢复热度
    snippet = engine.hydrate_pointer(ptr_id, context_lines=0)
    assert "L3冷知识原文内容" in snippet.content
    promoted = engine.db.get_memory(cold_id)
    assert promoted is not None and promoted.tier == MemoryTier.L2_GIST


def test_transcript_cursor_filters_tool_noise_and_bootstrap_tier_isolation(tmp_path: Path, monkeypatch, capsys) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    # 塞满多个匹配 "核心" 的 L1 和 L3 节点，确保不会挤占 bootstrap(l2_limit=2) 中的 L2 检索
    for i in range(4):
        engine.commit_memory(title=f"核心L1_{i}", content="核心铁律内容", tier=MemoryTier.L1_PINNED)
        engine.commit_memory(title=f"核心L3_{i}", content="核心归档内容", tier=MemoryTier.L3_ARCHIVE)
    target_l2 = engine.commit_memory(title="核心目标L2", content="这是必须召回的核心L2结论", tier=MemoryTier.L2_GIST)

    pack = engine.bootstrap(task_hint="核心", l2_limit=2)
    l2_ids = {m["id"] for m in pack["l2_gist"]}
    assert target_l2["memory"]["id"] in l2_ids

    # 验证 depth=0 仍保留种子间诱导子图边
    child_l2 = engine.commit_memory(
        title="核心延伸L2",
        content="依赖核心目标L2的派生设定",
        tier=MemoryTier.L2_GIST,
        parent_id=target_l2["memory"]["id"],
        relation=EdgeRelation.DEPENDS_ON,
    )
    q0 = engine.query_graph(query="核心", depth=0)
    assert any(
        e["from"] == child_l2["memory"]["id"] and e["to"] == target_l2["memory"]["id"]
        for e in q0["edges"]
    )

    # 验证 stop Hook 对 JSONL 的游标增量抽取与工具日志屏蔽
    transcript = tmp_path / "transcript.jsonl"
    records = [
        {"type": "USER_INPUT", "text": "决定采用本地增量游标解析。"},
        {"type": "TOOL_OUTPUT", "text": "SECRET_KEY=sk-test-should-never-ingest"},
        {"type": "PLANNER_RESPONSE", "text": "已确认过滤工具日志，仅保留自然语言结论。"},
    ]
    transcript.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(json.dumps({"conversationId": "conv_cursor", "transcriptPath": str(transcript)})),
    )
    rc = main(["--workspace", str(tmp_path), "--db", str(tmp_path / "focal.db"), "hook", "stop"])
    assert rc == 0
    capsys.readouterr()

    pending1 = engine.db.list_pending_dream_tasks()
    assert len(pending1) == 1
    assert "决定采用本地增量游标解析" in pending1[0].payload["text"]
    assert "SECRET_KEY" not in pending1[0].payload["text"]

    # 无新写入再次触发 stop 时，不应重复入队相同内容
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(json.dumps({"conversationId": "conv_cursor", "transcriptPath": str(transcript)})),
    )
    rc = main(["--workspace", str(tmp_path), "--db", str(tmp_path / "focal.db"), "hook", "stop"])
    assert rc == 0
    capsys.readouterr()
    assert len(engine.db.list_pending_dream_tasks()) == 1
