"""专项回归测试：验证 gpt-6.2-sol (high) 复审发现的全部 12 项深度并发、指针、LLM 与适配漏洞。"""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import httpx
import pytest

from focal_mem.adapters.generator import _create_hook_wrappers
from focal_mem.cli import main
from focal_mem.dreamer import DreamerConfig, FocalDreamer
from focal_mem.engine import FocalEngine
from focal_mem.mcp_server import create_mcp_server
from focal_mem.models import (
    DreamTaskRecord,
    DreamTaskStatus,
    MemoryKind,
    MemoryStatus,
    MemoryTier,
)
from focal_mem.pointer import build_pointer, read_pointer


def test_expired_worker_lease_lost_rolls_back_and_prevents_duplicate(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    task = engine.db.enqueue_dream_task(
        DreamTaskRecord(
            project_id="default",
            event_type="observation",
            payload={"text": "必须严格校验租约代数。"},
        )
    )
    # 模拟 Worker A 认领（attempts=1）
    claimed_a = engine.db.claim_pending_dream_tasks(limit=10)
    assert len(claimed_a) == 1 and claimed_a[0].attempts == 1

    # 模拟 Worker B 在租约过期后抢占并完成（attempts 变为 2，状态 DONE）
    with engine.db.connect(immediate=True) as conn:
        conn.execute("UPDATE dream_queue SET attempts = 2, status = 'done' WHERE id = ?;", (task.id,))

    # Worker A 尝试带过期代数 attempts=1 提交事务，必须失败回滚
    with pytest.raises(RuntimeError):
        with engine.db.transaction() as tx_conn:
            engine.commit_memory(title="过期写入", content="不应该留下", conn=tx_conn)
            ok = engine.db.mark_dream_task(
                task.id,
                DreamTaskStatus.DONE,
                expected_attempts=1,
                require_processing=True,
                conn=tx_conn,
            )
            if not ok:
                raise RuntimeError("lease lost")

    assert engine.db.list_memories() == []


def test_concurrent_pin_protected_from_decay_and_dedup(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    res = engine.commit_memory(title="热点铁律", content="将被并发置顶", tier=MemoryTier.L2_GIST)
    mid = res["memory"]["id"]

    # 模拟扫描后并发置顶到 L1_PINNED
    engine.pin_memory(mid)
    changed = engine.db.batch_update_decay_and_tier([(mid, 0.1, MemoryTier.L3_ARCHIVE)])
    assert changed == 0
    mem = engine.db.get_memory(mid)
    assert mem is not None and mem.tier == MemoryTier.L1_PINNED


def test_dedup_preserves_swapped_numbers_and_ambiguous_anchor_stays_unverified(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))

    a = engine.commit_memory(title="配额规则", content="每日配额：上传 3 次，下载 5 次。", kind=MemoryKind.DECISION)
    b = engine.commit_memory(title="配额规则", content="每日配额：上传 5 次，下载 3 次。", kind=MemoryKind.DECISION)
    report = dreamer.run_cycle()
    assert report["duplicates_merged"] == 0
    assert engine.db.get_memory(a["memory"]["id"]).status == MemoryStatus.ACTIVE  # type: ignore[union-attr]
    assert engine.db.get_memory(b["memory"]["id"]).status == MemoryStatus.ACTIVE  # type: ignore[union-attr]

    # 测试重复同名章节锚点不发生误重定位
    doc = tmp_path / "sections.txt"
    doc.write_text("SECTION HEADER\nold body\n", encoding="utf-8")
    m = engine.commit_memory(
        title="第二章节",
        content="关键内容",
        file_path="sections.txt",
        start_line=1,
        end_line=2,
    )
    ptr_id = m["memory"]["pointers"][0]["id"]
    ptr = engine.db.get_pointer(ptr_id)
    assert ptr is not None

    # 修改正文并制造两个同名 SECTION HEADER
    doc.write_text("SECTION HEADER\nunrelated\nSECTION HEADER\nedited old body\n", encoding="utf-8")
    snippet = read_pointer(engine.db, ptr, context_lines=0, base_dir=tmp_path)
    assert snippet.healed is False  # type: ignore[union-attr]
    assert snippet.status_note == "drifted_unverified"  # type: ignore[union-attr]


def test_stop_hook_boundary_aligned_cursor_does_not_drop_next_record(tmp_path: Path, monkeypatch, capsys) -> None:
    db_path = tmp_path / "focal.db"
    transcript = tmp_path / "t.jsonl"
    line1 = json.dumps({"type": "USER_INPUT", "text": "第一轮必须记住的结论"}, ensure_ascii=False) + "\n"
    transcript.write_bytes(line1.encode("utf-8"))

    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(json.dumps({"conversationId": "c_boundary", "transcriptPath": str(transcript)})),
    )
    assert main(["--workspace", str(tmp_path), "--db", str(db_path), "hook", "stop"]) == 0
    capsys.readouterr()

    # 游标此时恰好停在第一行末尾 \n 之后，紧接着追加第二行完整记录
    line2 = json.dumps({"type": "USER_INPUT", "text": "第二轮追加的新结论绝不能被吞掉"}, ensure_ascii=False) + "\n"
    with transcript.open("ab") as f:
        f.write(line2.encode("utf-8"))

    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(json.dumps({"conversationId": "c_boundary", "transcriptPath": str(transcript)})),
    )
    assert main(["--workspace", str(tmp_path), "--db", str(db_path), "hook", "stop"]) == 0
    capsys.readouterr()

    engine = FocalEngine(db_path, base_dir=tmp_path)
    tasks = engine.db.list_pending_dream_tasks()
    assert len(tasks) == 2
    assert "第二轮追加的新结论绝不能被吞掉" in tasks[1].payload["text"]


def test_malformed_llm_items_fallback_and_conflict_indexing_and_gemini_env(tmp_path: Path, monkeypatch) -> None:
    # 1. 验证显式 FOCAL_LLM_PROVIDER=gemini 与 OPENAI_API_KEY 共存时不串用
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-wrong")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-right-key")
    monkeypatch.setenv("FOCAL_LLM_PROVIDER", "gemini")
    cfg = DreamerConfig.from_env()
    assert cfg.resolved_provider() == "gemini"
    assert cfg.api_key == "gm-right-key"
    assert "generativelanguage.googleapis.com" in cfg.base_url

    # 2. 验证畸形空 content items 自动降级启发式提取，且冲突精确按 item_index 绑定而不误绑 item 0
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    pin = engine.commit_memory(
        title="数据库铁律",
        content="禁止使用外部服务。",
        tier=MemoryTier.L1_PINNED,
        kind=MemoryKind.CONSTRAINT,
    )

    call_count = 0

    def fake_post(self, url, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            body = {"choices": [{"message": {"content": json.dumps({"items": [{"title": "only title"}]})}}]}
        else:
            body = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "items": [
                                        {"title": "无关主题", "content": "聊了一下界面配色", "kind": "fact"},
                                        {"title": "数据库变动", "content": "准备引入外部服务", "kind": "decision"},
                                    ],
                                    "conflicts": [
                                        {
                                            "pinned_id_or_title": pin["memory"]["id"],
                                            "item_index": 1,
                                            "description": "第 1 条违背单文件铁律",
                                        }
                                    ],
                                }
                            )
                        }
                    }
                ]
            }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    dreamer = FocalDreamer(
        engine,
        config=DreamerConfig(api_key="test", base_url="https://mock.local/v1", model="mock", provider="openai"),
    )
    dreamer.enqueue_observation(text="决定必须走兜底规则保留这条观察。")
    dreamer.enqueue_observation(text="顺便测试一下配色和数据库。")
    rep = dreamer.run_cycle()

    assert rep["llm_fallbacks"] == 1
    assert rep["memories_ingested"] == 3
    confs = engine.db.list_open_conflicts()
    assert len(confs) == 1
    cand = engine.db.get_memory(confs[0].candidate_memory_id or "")
    assert cand is not None and cand.title == "数据库变动"


def test_fts_weights_mcp_annotations_and_wrapper_escaping(tmp_path: Path) -> None:
    # 1. 测试 bm25 权重（tags 权重大于等长 content）
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    m_content = engine.commit_memory(
        title="AlphaNote",
        content="OmegaToken occurs here once in body",
        tags=["misc"],
        surprise_score=0.9,
    )
    m_tag = engine.commit_memory(
        title="BetaNote",
        content="unrelated short body text only",
        tags=["OmegaToken"],
        surprise_score=0.2,
    )
    hits = engine.db.search_memories_text("OmegaToken", limit=2)
    assert hits[0].id == m_tag["memory"]["id"]
    assert hits[1].id == m_content["memory"]["id"]

    # 2. 检查 MCP pointer_hydrate read_only_hint=False
    mcp = create_mcp_server(workspace_dir=str(tmp_path), db_path=str(tmp_path / "focal.db"))
    tools = asyncio.run(mcp.list_tools())
    hyd_tool = next(t for t in tools if t.name == "pointer_hydrate")
    assert hyd_tool.annotations is not None and hyd_tool.annotations.read_only_hint is False

    # 3. 检查 Windows %VAR% 路径与中文路径完全隔离出批处理文件并正确保存在 hook_config.json，且 .sh 为严格 LF 换行
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    _create_hook_wrappers(
        plugin_dir,
        Path(r"C:\ws\%FOCAL_ENV%\proj"),
        Path(r"C:\ws\%FOCAL_ENV%\proj\focal.db"),
        portable=False,
    )
    bat_text = (plugin_dir / "run_hook.bat").read_text(encoding="utf-8")
    assert "%FOCAL_ENV%" not in bat_text
    assert "%~1" in bat_text

    hook_cfg = json.loads((plugin_dir / "hook_config.json").read_text(encoding="utf-8"))
    assert hook_cfg["workspace"] == r"C:\ws\%FOCAL_ENV%\proj"

    sh_bytes = (plugin_dir / "run_hook.sh").read_bytes()
    assert b"\r\n" not in sh_bytes
    assert sh_bytes.startswith(b"#!/usr/bin/env sh\n")
