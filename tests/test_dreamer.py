"""Phase 3 测试：微睡眠整理引擎（Dreamer）去重、降级、矛盾嗅探与指针体检。"""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from focal_mem.dreamer import DreamerConfig, FocalDreamer
from focal_mem.engine import FocalEngine
from focal_mem.models import MemoryKind, MemoryStatus, MemoryTier


def test_dreamer_offline_heuristic_dedup_and_pointer_audit(tmp_path: Path) -> None:
    note = tmp_path / "design.md"
    note.write_text(
        "背景说明\n决定必须坚持单文件 SQLite 架构以保障跨平台可移植性。\n",
        encoding="utf-8",
    )

    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))

    # 插入 L1 核心铁律与一条重复的 L2 记忆
    engine.commit_memory(
        title="核心铁律：单文件存储",
        content="必须坚持单文件 SQLite 架构，不允许强制部署外部数据库。",
        tier=MemoryTier.L1_PINNED,
        kind=MemoryKind.CONSTRAINT,
        surprise_score=1.0,
    )
    engine.commit_memory(
        title="架构结论记录",
        content="决定必须坚持单文件 SQLite 架构以保障跨平台可移植性。",
        tier=MemoryTier.L2_GIST,
        kind=MemoryKind.DECISION,
        surprise_score=0.5,
        file_path="design.md",
        start_line=2,
        end_line=2,
    )

    # 再投递几乎相同的纯文本观察内容入队，并在整理前模拟外部编辑在文件顶部前插 2 行触发漂移
    note.write_text(
        "前置换行1\n前置换行2\n背景说明\n决定必须坚持单文件 SQLite 架构以保障跨平台可移植性。\n",
        encoding="utf-8",
    )
    dreamer.enqueue_observation(
        text="决定必须坚持单文件 SQLite 架构以保障跨平台可移植性。",
        title_hint="架构结论记录",
    )

    report = dreamer.run_cycle()
    assert report["tasks_processed"] == 1
    assert report["llm_used"] is False
    assert report["duplicates_merged"] >= 1
    assert report["pointers"]["healed"] >= 1

    active_l2 = engine.db.list_memories(tiers=[MemoryTier.L2_GIST], statuses=[MemoryStatus.ACTIVE])
    assert len(active_l2) == 1


def test_dreamer_maintains_distinct_facts_with_shared_wording(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))
    template = "For the current production release, the approved deployment region for all customer services is {}."
    facts = [
        ("Production deployment", template.format("Europe")),
        ("Production deployment", template.format("Asia")),
        ("Production deployment Europe", "Asia"),
        ("Production deployment", "Europe Asia"),
    ]
    ids = {
        engine.commit_memory(title=title, content=content)["memory"]["id"]
        for title, content in facts
    }

    assert dreamer.run_cycle()["duplicates_merged"] == 0
    active = engine.db.list_memories(tiers=[MemoryTier.L2_GIST], statuses=[MemoryStatus.ACTIVE])
    assert {record.id for record in active} == ids


def test_dreamer_with_mock_llm_endpoint(tmp_path: Path, monkeypatch) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    engine.commit_memory(
        title="主角发色设定",
        content="主角发色固定为银白色，绝对不可更改。",
        tier=MemoryTier.L1_PINNED,
        kind=MemoryKind.CONSTRAINT,
        surprise_score=1.0,
    )

    def fake_post(self, url, **kwargs):  # type: ignore[no-untyped-def]
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "items": [
                                    {
                                        "title": "草稿头发颜色修改",
                                        "content": "新章节草稿把主角头发写成了纯黑色。",
                                        "kind": "fact",
                                        "surprise": 0.8,
                                    }
                                ],
                                "conflicts": [
                                    {
                                        "pinned_title": "主角发色设定",
                                        "description": "草稿将主角发色改写为纯黑色，与 L1 铁律「银白色」冲突。",
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    dreamer = FocalDreamer(
        engine,
        config=DreamerConfig(api_key="test-key", base_url="https://mock.local/v1", model="mock-mini"),
    )
    dreamer.enqueue_observation(text="第四章草稿：主角一头纯黑短发走进雨夜。")
    report = dreamer.run_cycle()

    assert report["llm_used"] is True
    assert report["conflicts_detected"] == 1
    pack = engine.bootstrap()
    assert len(pack["open_conflicts"]) == 1
    assert "纯黑色" in pack["open_conflicts"][0]["description"]
