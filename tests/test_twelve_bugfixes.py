"""通过协议、命令行及 SQLite 事务验证十二项缺陷修复。"""

from __future__ import annotations

import asyncio
import io
import json
import os
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Event

import httpx
import pytest
from mcp import Client

from focal_mem import cli, db as db_module, engine as engine_module, workspace
from focal_mem.adapters import generate_client_adapter
from focal_mem.cli import main
from focal_mem.db import FocalDatabase
from focal_mem.dreamer import DreamerConfig, FocalDreamer
from focal_mem.engine import FocalEngine
from focal_mem.mcp_server import create_mcp_server
from focal_mem.migration import migrate_legacy_project
from focal_mem.models import ConflictRecord, DreamTaskRecord, EdgeRelation, MemoryKind, MemoryRecord, MemoryStatus, MemoryTier
from focal_mem.pointer import build_pointer, compute_snippet_hash
from test_dynamic_workspace_routing import _link_directory


_MCP_TOOLS = {
    "memory_bootstrap",
    "graph_query",
    "pointer_hydrate",
    "memory_commit",
    "memory_supersede",
    "memory_resolve_conflict",
    "dream_consolidate",
    "memory_pin",
    "memory_forget",
    "memory_ingest",
    "memory_export_snapshot",
}

_LLM_ENV = (
    "FOCAL_LLM_PROVIDER",
    "FOCAL_LLM_BASE_URL",
    "FOCAL_LLM_MODEL",
    "FOCAL_LLM_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
)


@pytest.mark.parametrize("dynamic", [True, False], ids=["routing", "fixed"])
def test_mcp_workspace_schema_and_all_tool_calls(tmp_path: Path, monkeypatch, dynamic: bool) -> None:
    """经 MCP JSON-RPC 检查每个工具的工作区 Schema、参数校验及业务结果。"""
    for key in _LLM_ENV:
        monkeypatch.delenv(key, raising=False)
    workspace = tmp_path / "项目"
    workspace.mkdir()
    (workspace / "source.md").write_text("Atlas 原文行\n", encoding="utf-8")
    path = workspace / ".focal" / "focal.db"
    server = create_mcp_server(
        workspace_dir=str(workspace),
        db_path=str(path),
        workspace_routing=dynamic,
        allowed_roots=[tmp_path],
        allow_outside_paths=False,
    )

    async def scenario() -> None:
        async with Client(server, mode="legacy", read_timeout_seconds=10) as client:
            listed = {tool.name: tool.input_schema for tool in (await client.list_tools()).tools}
            assert listed.keys() == _MCP_TOOLS
            for schema in listed.values():
                field = schema["properties"]["workspace_path"]
                assert field["type"] == "string"
                assert field["description"]
                assert ("workspace_path" in schema.get("required", [])) is dynamic
                if dynamic:
                    assert field["minLength"] == 1
                    assert "default" not in field
                else:
                    assert field["default"] == ""

            if dynamic:
                for args in ({}, {"workspace_path": ""}):
                    result = await client.call_tool("memory_bootstrap", args)
                    assert result.is_error
                    assert "workspace_path" in result.content[0].text

            route = {"workspace_path": str(workspace)} if dynamic else {}

            async def call(name: str, *, markdown: bool = False, **args):
                result = await client.call_tool(name, {**route, **args})
                assert not result.is_error, (name, result.content)
                (block,) = result.content
                return block.text if markdown else json.loads(block.text)

            assert (await call("memory_bootstrap"))["l1_pinned"] == []
            assert not path.exists()
            committed = await call(
                "memory_commit",
                title="Atlas 规则",
                content="Atlas 工程规则",
                file_path="source.md",
                start_line=1,
                end_line=1,
            )
            memory = committed["memory"]
            memory_id = memory["id"]
            pointer_id = memory["pointers"][0]["id"]
            hydrated = await call("pointer_hydrate", pointer_id=pointer_id, context_lines=0)
            assert hydrated["content"] == "1: Atlas 原文行"
            assert memory_id in {node["id"] for node in (await call("graph_query", query="Atlas"))["nodes"]}
            assert (await call("memory_pin", memory_id=memory_id))["tier"] == "L1_PINNED"
            assert (await call("memory_bootstrap"))["l1_pinned"][0]["id"] == memory_id
            assert "Atlas 规则" in await call("memory_export_snapshot", markdown=True)

            db = FocalDatabase(path, create_if_missing=False)
            conflict = db.add_conflict(ConflictRecord(pinned_memory_id=memory_id, description="待人工关闭"))
            resolved = await call("memory_resolve_conflict", conflict_id=conflict.id)
            assert resolved == {"ok": True, "conflict_id": conflict.id, "status": "resolved"}
            superseded = await call(
                "memory_supersede", old_memory_id=memory_id, new_title="变更", new_content="新工程规则"
            )
            assert superseded["superseded"]["status"] == "superseded"
            replacement_id = superseded["replacement"]["id"]
            assert (await call("memory_forget", memory_id=replacement_id))["status"] == "forgotten"
            assert (await call("memory_ingest", text="决策：将部署日志落盘。"))["chunks_enqueued"] == 1
            report = await call("dream_consolidate")
            assert (report["tasks_processed"], report["failed_tasks"]) == (1, 0)

    asyncio.run(scenario())
    assert path.is_file()


@pytest.mark.parametrize(
    ("base_url", "model", "provider", "resolved_url", "resolved"),
    [
        ("https://openrouter.ai/api/v1/", "gemini-2.5-flash", None, "https://openrouter.ai/api/v1", "openai"),
        (None, "gemini-2.5-flash", None, "https://generativelanguage.googleapis.com/v1beta", "gemini"),
        ("https://generativelanguage.googleapis.com/v1beta", None, None,
         "https://generativelanguage.googleapis.com/v1beta", "gemini"),
        ("https://example.invalid/gateway", "gemini-2.5-flash", "gemini",
         "https://example.invalid/gateway", "gemini"),
        (None, "gemini-2.5-flash", "openai", "https://api.openai.com/v1", "openai"),
        ("https://openrouter.ai/generativelanguage.googleapis.com", "gemini-2.5-flash", None,
         "https://openrouter.ai/generativelanguage.googleapis.com", "openai"),
        ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash", None,
         "https://generativelanguage.googleapis.com/v1beta/openai", "openai"),
    ],
    ids=["openrouter", "native-model", "native-url", "forced-gemini", "forced-openai", "host-only", "google-openai"],
)
def test_dreamer_provider_controls_url_auth_and_body(
    tmp_path: Path, monkeypatch, base_url, model, provider, resolved_url, resolved
) -> None:
    """验证环境变量选择的协议实际控制请求 URL、鉴权头和正文。"""
    for key in _LLM_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("FOCAL_LLM_API_KEY", "test-key")
    for key, value in (
        ("FOCAL_LLM_BASE_URL", base_url),
        ("FOCAL_LLM_MODEL", model),
        ("FOCAL_LLM_PROVIDER", provider),
    ):
        if value is not None:
            monkeypatch.setenv(key, value)
    config = DreamerConfig.from_env()
    assert config.resolved_provider() == resolved
    assert config.base_url == resolved_url
    if provider is None and base_url is not None:
        assert DreamerConfig(base_url=base_url, model=config.model).resolved_provider() == resolved
    if provider is None and base_url is None:
        direct = DreamerConfig(model=config.model)
        assert (direct.resolved_provider(), direct.base_url) == (resolved, resolved_url)

    result = {"items": [], "conflicts": []}
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        text = json.dumps(result)
        if resolved == "gemini":
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    dreamer = FocalDreamer(FocalEngine(tmp_path / "focal.db", base_dir=tmp_path), config=config)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert dreamer._call_light_llm("检查协议", [], client=client) == result
    (request,) = requests
    body = json.loads(request.content)
    if resolved == "gemini":
        assert str(request.url) == f"{resolved_url}/models/{config.model}:generateContent"
        assert request.headers["x-goog-api-key"] == "test-key"
        assert "authorization" not in request.headers
        assert "contents" in body
    else:
        assert str(request.url) == f"{resolved_url}/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        assert "x-goog-api-key" not in request.headers
        assert body["model"] == config.model
        assert "messages" in body


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf"), "Infinity", "NaN", 10**400])
def test_dreamer_replaces_non_finite_surprise(tmp_path: Path, monkeypatch, score) -> None:
    """模型返回非有限惊奇度时仍完成队列任务，并以有限默认值入库。"""
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key="test-key"))
    monkeypatch.setattr(
        dreamer,
        "_call_light_llm",
        lambda *args, **kwargs: {"items": [{"title": "测试", "content": "记录非有限数值", "surprise": score}]},
    )
    dreamer.enqueue_observation(text="观察内容")
    report = dreamer.run_cycle()
    assert (report["tasks_processed"], report["failed_tasks"], report["memories_ingested"]) == (1, 0, 1)
    assert report["llm_used"]
    (memory,) = engine.db.list_memories(project_id="default")
    assert memory.surprise_score == 0.5
    assert engine.db.list_pending_dream_tasks() == []


@pytest.mark.parametrize("version", [2, 3])
def test_tail_offset_schema_upgrade_preserves_read_only_legacy_data(tmp_path: Path, version: int) -> None:
    """旧版指针可无写入地读取，升级后偏移可保存且重复打开保持数据完整。"""
    path = tmp_path / "focal.db"
    engine = FocalEngine(path, base_dir=tmp_path)
    (tmp_path / "source.txt").write_text("前置长锚点内容\n末尾长锚点内容\n}\n", encoding="utf-8")
    result = engine.commit_memory(
        title="指针记录", content="历史数据", file_path="source.txt", start_line=1, end_line=3
    )
    pointer = result["memory"]["pointers"][0]
    assert pointer["tail_offset"] == 1
    with engine.db.transaction() as conn:
        conn.execute("ALTER TABLE pointers DROP COLUMN tail_offset")
        if version == 2:
            conn.execute("ALTER TABLE pointers DROP COLUMN tail_anchor")
        conn.execute(f"PRAGMA user_version = {version}")
    source_bytes = path.read_bytes()

    reader = FocalDatabase(path, create_if_missing=False, read_only=True)
    from_legacy = reader.get_pointer(pointer["id"])
    assert from_legacy.tail_offset is None
    assert from_legacy.tail_anchor == (pointer["tail_anchor"] if version == 3 else "")
    assert reader.get_memory(pointer["memory_id"]).pointers == [from_legacy]
    assert reader.list_all_pointers("default") == [from_legacy]
    read_only_engine = FocalEngine(path, base_dir=tmp_path, create_if_missing=False, read_only=True)
    assert read_only_engine.hydrate_pointer(pointer["id"], context_lines=0).status_note == "ok"
    assert reader.get_pointer(pointer["id"]) == from_legacy
    with reader.connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == version
    assert path.read_bytes() == source_bytes

    writer = FocalDatabase(path, create_if_missing=False)
    assert writer.get_pointer(pointer["id"]) == from_legacy
    assert writer.update_pointer_location(
        pointer["id"], 2, 5, "new-hash", tail_anchor="变更后的末尾锚点", tail_offset=2
    )
    reopened = FocalDatabase(path, create_if_missing=False)
    with reopened.connect(read_only=True) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
        (column,) = [row for row in conn.execute("PRAGMA table_info(pointers)") if row["name"] == "tail_offset"]
        assert (column["type"], column["notnull"], column["dflt_value"]) == ("INTEGER", 0, "0")
    assert reopened.get_pointer(pointer["id"]).tail_offset == 2


def test_first_database_publication_hides_uncommitted_schema(tmp_path: Path, monkeypatch) -> None:
    """首次建库进入写事务后，第二个连接在目标路径只能看见缺库或完整库。"""
    entered = Event()
    release = Event()
    path = tmp_path / ".focal" / "focal.db"
    connect = FocalDatabase.connect
    schema_connections = []

    @contextmanager
    def tracked_connect(self, *args, **kwargs):
        with connect(self, *args, **kwargs) as conn:
            if kwargs.get("enable_wal"):
                schema_connections.append((conn.in_transaction, conn.execute("PRAGMA journal_mode").fetchone()[0]))
                entered.set()
                assert release.wait(10)
            yield conn

    monkeypatch.setattr(FocalDatabase, "connect", tracked_connect)
    with ThreadPoolExecutor(max_workers=1) as pool:
        creating = pool.submit(FocalDatabase, path)
        try:
            assert entered.wait(10)
            assert not path.exists()
            with pytest.raises(FileNotFoundError):
                FocalDatabase(path, create_if_missing=False, read_only=True)
        finally:
            release.set()
        created = creating.result(timeout=10)
    assert created.db_path == path
    assert schema_connections == [(True, "wal")]
    reader = FocalDatabase(path, create_if_missing=False, read_only=True)
    with reader.connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"memories", "causal_edges", "pointers", "conflicts", "dream_queue", "memories_fts"} <= tables


@pytest.mark.parametrize("literal", ["[", "]", "[]", '"'])
def test_fts_short_search_ignores_json_tag_syntax(tmp_path: Path, literal: str) -> None:
    """索引中没有检索字符的记忆不能因标签序列化格式而匹配。"""
    db = FocalDatabase(tmp_path / "focal.db")
    db.insert_memory(MemoryRecord(title="空标签", content="测试正文"))
    db.insert_memory(MemoryRecord(title="普通标签", content="测试正文", tags=["ordinary"]))
    tag_hit = db.insert_memory(MemoryRecord(title="真实标签", content="测试正文", tags=[literal]))
    content_hit = db.insert_memory(MemoryRecord(title="真实正文", content=f"正文中的 {literal}"))
    with db.transaction() as conn:
        # 旧库可能缺少对应 FTS 行，正文仍须经 LEFT JOIN 的 LIKE 回退检出。
        conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (content_hit.id,))
    with db.connect(read_only=True) as conn:
        statements = []
        conn.set_trace_callback(statements.append)
        hits = db.search_memories_text(literal, conn=conn)
        conn.set_trace_callback(None)
    assert any("LEFT JOIN memories_fts" in statement for statement in statements)
    assert [hit.id for hit in hits] == [tag_hit.id, content_hit.id]


def test_cli_status_counts_full_project_with_lifecycle_filters(tmp_path: Path, capsys) -> None:
    """超过输出预览和召回上限的记录仍须计入准确统计。"""
    path = tmp_path / ".focal" / "focal.db"
    db = FocalDatabase(path)
    with db.transaction() as conn:
        for tier, count in ((MemoryTier.L1_PINNED, 105), (MemoryTier.L2_GIST, 55), (MemoryTier.L3_ARCHIVE, 205)):
            for index in range(count):
                db.insert_memory(
                    MemoryRecord(title=f"{tier.value}-{index}", content="长文" * 600, tier=tier), conn=conn
                )
        for status in (MemoryStatus.SUPERSEDED, MemoryStatus.FORGOTTEN):
            for index in range(7):
                db.insert_memory(
                    MemoryRecord(title=f"{status.value}-{index}", content="历史", tier=MemoryTier.L3_ARCHIVE, status=status),
                    conn=conn,
                )
        db.insert_memory(MemoryRecord(title="其他命名空间", content="历史", project_id="other"), conn=conn)
        pinned = db.list_memories(project_id="default", tiers=[MemoryTier.L1_PINNED], limit=55, conn=conn)
        for memory in pinned:
            db.add_conflict(ConflictRecord(pinned_memory_id=memory.id, description="待处理"), conn=conn)
        for index in range(105):
            db.enqueue_dream_task(DreamTaskRecord(event_type="test", payload={"index": index}), conn=conn)

    assert main(["--workspace", str(tmp_path), "--db", str(path), "status"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"] == {
        "l1_pinned": 105,
        "l2_gist": 55,
        "l3_archive": 205,
        "superseded_guardrails": 7,
        "open_conflicts": 55,
        "pending_dream_tasks": 105,
    }
    assert len(payload["l1_titles"]) == 100
    assert len(payload["open_conflicts"]) == 50
@pytest.mark.parametrize("consumer", ["hydrate", "audit"])
def test_pointer_relocation_keeps_short_closing_line(tmp_path: Path, consumer: str) -> None:
    """先进行精确重定位，再加减正文行并通过对应入口写回尾偏移。"""
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    source = tmp_path / "block.txt"
    original = "{\nopening anchor\noriginal body\nclosing anchor\n}"
    source.write_text(original, encoding="utf-8")
    result = engine.commit_memory(title="原文", content="代码块", file_path=source.name, start_line=1, end_line=5)
    ptr_id = result["memory"]["pointers"][0]["id"]
    first = engine.db.get_pointer(ptr_id)
    assert (first.anchor_text, first.anchor_offset, first.tail_anchor, first.tail_offset) == (
        "opening anchor", 1, "closing anchor", 1,
    )
    custom = build_pointer(first.memory_id, source, 1, 5, anchor_text="closing anchor")
    assert (custom.anchor_offset, custom.tail_anchor, custom.tail_offset) == (3, "", 0)

    def relocate(block: str, end: int) -> None:
        source.write_text(f"preamble\n{block}\nnext block", encoding="utf-8")
        if consumer == "audit":
            assert FocalDreamer(engine, config=DreamerConfig())._audit_pointers("default")["healed"] == 1
        else:
            moved = engine.hydrate_pointer(ptr_id, context_lines=0)
            assert moved.healed
            assert [line.split(": ", 1)[1] for line in moved.content.splitlines()] == block.splitlines()
        saved = engine.db.get_pointer(ptr_id)
        assert (saved.start_line, saved.end_line, saved.anchor_offset, saved.tail_offset) == (2, end, 1, 1)
        assert engine.hydrate_pointer(ptr_id, context_lines=0).content.splitlines()[-1] == f"{end}: }}"

    relocate(original, 6)
    relocate(original.replace("original body", "original body\ninserted body"), 7)
    relocate(original.replace("original body\n", ""), 5)


@pytest.mark.parametrize("already_drifted", [False, True])
def test_v3_pointer_only_learns_unknown_tail_from_verified_range(tmp_path: Path, already_drifted: bool) -> None:
    """旧库未知尾偏移只能从原始指纹命中的完整范围恢复。"""
    path = tmp_path / "focal.db"
    original = "{\nopening anchor\nclosing anchor\n}"
    shifted = original.replace("closing anchor", "inserted body\nclosing anchor")
    source = tmp_path / "source"
    source.write_text(original, encoding="utf-8")
    engine = FocalEngine(path, base_dir=tmp_path)
    result = engine.commit_memory(title="旧段落", content="源码", file_path=source.name, start_line=1, end_line=4)
    ptr_id = result["memory"]["pointers"][0]["id"]
    with engine.db.transaction() as conn:
        conn.execute("ALTER TABLE pointers DROP COLUMN tail_offset")
        conn.execute("PRAGMA user_version = 3")
    if already_drifted:
        source.write_text(shifted, encoding="utf-8")
    engine = FocalEngine(path, base_dir=tmp_path, create_if_missing=False)
    before = engine.db.get_pointer(ptr_id)
    assert before.tail_offset is None
    snippet = engine.hydrate_pointer(ptr_id, context_lines=0)
    if already_drifted:
        assert snippet.status_note == "drifted_unverified"
        assert engine.db.get_pointer(ptr_id) == before
    else:
        assert snippet.status_note == "ok"
        assert engine.db.get_pointer(ptr_id).tail_offset == 1
        source.write_text(shifted, encoding="utf-8")
        healed = engine.hydrate_pointer(ptr_id, context_lines=0)
        assert healed.healed
        assert [line.split(": ", 1)[1] for line in healed.content.splitlines()] == shifted.splitlines()
        assert engine.db.get_pointer(ptr_id).end_line == 5


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_engine_rejects_non_finite_commit_score(tmp_path: Path, score: float) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    with pytest.raises(ValueError, match="surprise_score"):
        engine.commit_memory(title="测试", content="非法评分", surprise_score=score)
    assert engine.db.list_memories() == []


def test_whitespace_paths_are_optional_but_valid_names_are_literal(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    first = engine.commit_memory(title="原方案", content="内容", file_path=" \t\n")["memory"]
    assert first["pointers"] == []
    next_memory = engine.supersede_memory(
        old_memory_id=first["id"], new_title="第二版", new_content="内容", file_path="\t "
    )["replacement"]
    assert next_memory["pointers"] == []
    source = tmp_path / " leading space.txt"
    source.write_text("literal filename", encoding="utf-8")
    committed = engine.commit_memory(
        title="原文件", content="内容", file_path=source.name, start_line=1, end_line=1,
    )["memory"]
    superseded = engine.supersede_memory(
        old_memory_id=next_memory["id"], new_title="附原文", new_content="内容",
        file_path=source.name, start_line=1, end_line=1,
    )["replacement"]
    assert committed["pointers"][0]["uri"] == superseded["pointers"][0]["uri"] == source.name


def test_supersede_keeps_metadata_written_after_its_snapshot(tmp_path: Path, monkeypatch) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    old = engine.commit_memory(title="原方案", content="旧约定")["memory"]
    original_get = engine.db.get_memory
    read_snapshot, resume = Event(), Event()

    def paused_get(memory_id, *, conn=None):
        result = original_get(memory_id, conn=conn)
        if memory_id == old["id"] and conn is None:
            read_snapshot.set()
            assert resume.wait(10)
        return result

    monkeypatch.setattr(engine.db, "get_memory", paused_get)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(engine.supersede_memory, old_memory_id=old["id"], new_title="新方案", new_content="新约定")
        try:
            assert read_snapshot.wait(10)
            assert engine.pin_memory(old["id"]).tier == MemoryTier.L1_PINNED
            with engine.db.transaction() as conn:
                engine.db.update_memory(old["id"], tags=["并发标签"], surprise_score=0.91, conn=conn)
                conn.execute("UPDATE memories SET kind = ? WHERE id = ?", (MemoryKind.DECISION.value, old["id"]))
        finally:
            resume.set()
        result = future.result(timeout=10)
    saved = original_get(result["replacement"]["id"])
    assert (saved.tier, saved.kind, saved.tags, saved.surprise_score) == (
        MemoryTier.L1_PINNED, MemoryKind.DECISION, ["并发标签"], 0.91,
    )
    assert original_get(old["id"]).status == MemoryStatus.SUPERSEDED


@pytest.mark.parametrize("concurrent_change", ["forget", "dedup", "heal"])
def test_hydrate_does_not_write_back_a_stale_pointer(tmp_path: Path, monkeypatch, concurrent_change: str) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    source = tmp_path / "source"
    source.write_text("opening evidence\nclosing evidence\n", encoding="utf-8")
    keeper = engine.commit_memory(title="同一记录", content="完全相同的内容", surprise_score=1)["memory"]
    old = engine.commit_memory(
        title="同一记录", content="完全相同的内容",
        tier=MemoryTier.L2_GIST if concurrent_change == "dedup" else MemoryTier.L3_ARCHIVE,
        file_path=source.name, start_line=1, end_line=2,
    )["memory"]
    ptr_id = old["pointers"][0]["id"]
    before = engine.db.get_pointer(ptr_id)
    source.write_text("header\nopening evidence\nclosing evidence\n", encoding="utf-8")
    original_read = engine_module.read_pointer
    read_file, resume = Event(), Event()

    def paused_read(*args, **kwargs):
        result = original_read(*args, **kwargs)
        read_file.set()
        assert resume.wait(10)
        return result

    monkeypatch.setattr(engine_module, "read_pointer", paused_read)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(engine.hydrate_pointer, ptr_id, context_lines=0)
        try:
            assert read_file.wait(10)
            if concurrent_change == "forget":
                engine.forget_memory(old["id"])
            elif concurrent_change == "dedup":
                assert FocalDreamer(engine, config=DreamerConfig())._deduplicate_l2("default") == 1
            else:
                assert engine.db.update_pointer_location(ptr_id, 3, 4, "newer verified hash")
        finally:
            resume.set()
        assert future.result(timeout=10).healed
    after = engine.db.get_pointer(ptr_id)
    if concurrent_change == "dedup":
        assert after.memory_id == keeper["id"]
        assert (after.start_line, after.end_line) == (before.start_line, before.end_line)
        assert engine.db.get_memory(keeper["id"]).access_count == 0
    elif concurrent_change == "forget":
        assert after == before
        forgotten = engine.db.get_memory(old["id"])
        assert (forgotten.status, forgotten.tier, forgotten.decay_score, forgotten.access_count) == (
            MemoryStatus.FORGOTTEN, MemoryTier.L3_ARCHIVE, 0, 0,
        )
    else:
        assert (after.start_line, after.end_line, after.snippet_hash) == (3, 4, "newer verified hash")
        assert engine.db.get_memory(old["id"]).tier == MemoryTier.L3_ARCHIVE


def test_dedup_redirects_unresolved_conflicts_without_duplicates_or_self_conflicts(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    db = engine.db

    def add(title: str, *, score: float = 0.5) -> str:
        return db.insert_memory(MemoryRecord(title=title, content=title, surprise_score=score)).id

    kept, removed = add("重复方案", score=0.95), add("重复方案", score=0.6)
    p1, p2, p3 = add("甲规则"), add("乙规则"), add("丙规则")
    pairs = [(p1, removed), (p2, removed), (p2, kept), (p3, removed), (kept, p3), (kept, removed), (removed, p1)]
    for pinned, candidate in pairs:
        db.add_conflict(ConflictRecord(pinned_memory_id=pinned, candidate_memory_id=candidate, description="待核查"))
    with db.transaction() as conn:
        conn.execute(
            "CREATE UNIQUE INDEX unique_open_conflict ON conflicts(project_id, pinned_memory_id, candidate_memory_id) "
            "WHERE status = 'open'"
        )
    assert FocalDreamer(engine, config=DreamerConfig())._deduplicate_l2("default") == 1
    remaining = {(c.pinned_memory_id, c.candidate_memory_id) for c in db.list_open_conflicts()}
    assert remaining == {(p1, kept), (p2, kept), (kept, p3)}
    with db.connect(read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conflicts WHERE status = 'dismissed'").fetchone()[0] == 4


def test_concurrent_conflict_redirections_keep_one_open_pair(tmp_path: Path) -> None:
    """两个写者并发重定向至同一节点时只保留一条未决告警。"""
    db = FocalDatabase(tmp_path / "focal.db")
    pinned, first, second, keeper = [
        db.insert_memory(MemoryRecord(title=title, content=title)).id
        for title in ("约束", "第一个重复项", "第二个重复项", "保留项")
    ]
    for duplicate in (first, second):
        db.add_conflict(ConflictRecord(
            pinned_memory_id=pinned, candidate_memory_id=duplicate, description="并发整理",
        ))
    with db.transaction() as conn:
        conn.execute(
            "CREATE UNIQUE INDEX unique_open_conflict ON conflicts(project_id, pinned_memory_id, candidate_memory_id) "
            "WHERE status = 'open'"
        )
    ready = Barrier(2)

    def redirect(duplicate: str) -> int:
        ready.wait(timeout=5)
        return db.redirect_conflicts(duplicate, keeper, project_id="default")

    with ThreadPoolExecutor(max_workers=2) as pool:
        moves = list(pool.map(redirect, (first, second)))
    assert sorted(moves) == [0, 1]
    (remaining,) = db.list_open_conflicts()
    assert (remaining.pinned_memory_id, remaining.candidate_memory_id) == (pinned, keeper)


def test_hydrate_promotes_archived_memory_and_refreshes_heat(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    source = tmp_path / "evidence.md"
    source.write_text("verified evidence\n", encoding="utf-8")
    memory = engine.commit_memory(
        title="冷档", content="已归档", tier=MemoryTier.L3_ARCHIVE,
        file_path=source.name, start_line=1, end_line=1,
    )["memory"]
    engine.db.update_memory(memory["id"], decay_score=0.2)
    assert engine.hydrate_pointer(memory["pointers"][0]["id"], context_lines=0).status_note == "ok"
    warmed = engine.db.get_memory(memory["id"])
    assert (warmed.tier, warmed.decay_score, warmed.access_count) == (MemoryTier.L2_GIST, 1, 1)


def test_pin_checks_older_reversed_conflict_beyond_project_window(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    a = engine.commit_memory(
        title="Atlas routing", content="禁止删除 Atlas routing 路由", tier=MemoryTier.L1_PINNED,
    )["memory"]["id"]
    b = engine.commit_memory(title="Atlas routing", content="允许删除 Atlas routing 路由")["memory"]["id"]
    actual_conflicts = engine.db.list_open_conflicts()
    assert [(c.pinned_memory_id, c.candidate_memory_id) for c in actual_conflicts] == [(a, b)]
    engine.pin_memory(b)
    unrelated = engine.db.insert_memory(MemoryRecord(title="无关记录", content="噪声")).id
    with engine.db.transaction() as conn:
        for _ in range(501):
            engine.db.add_conflict(ConflictRecord(
                pinned_memory_id=unrelated, description="较晚的其他告警", created_at="2099-01-01T00:00:00+00:00",
            ), conn=conn)
    engine.pin_memory(a)
    linked = engine.db.list_open_conflicts(memory_id=a, limit=None)
    assert [(c.pinned_memory_id, c.candidate_memory_id) for c in linked] == [(a, b)]


@pytest.mark.parametrize(
    "arguments",
    [
        ["commit", "--title", " ", "--content", "内容"],
        ["commit", "--title", "标题", "--content", " "],
        ["commit", "--title", "标题", "--content", "内容", "--surprise", "NaN"],
        ["commit", "--title", "标题", "--content", "内容", "--lines", "9-2"],
        ["commit", "--title", "标题", "--content", "内容", "--file", "missing", "--lines", "1"],
        ["commit", "--title", "标题", "--content", "内容", "--parent", "missing"],
        ["pin", "missing"],
        ["forget", "missing"],
        ["supersede", "missing", "--title", "新标题", "--content", "新内容"],
    ],
    ids=["title", "content", "score", "lines", "pointer", "parent", "pin", "forget", "supersede"],
)
def test_cli_invalid_mutation_does_not_create_storage(tmp_path: Path, capsys, arguments) -> None:
    path = tmp_path / ".focal" / "focal.db"
    assert main(["--workspace", str(tmp_path), "--db", str(path), *arguments]) == 1
    assert "error" in json.loads(capsys.readouterr().out)
    assert list(tmp_path.iterdir()) == []


def test_constructor_recognizes_database_published_during_identity_check(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "focal.db"
    identity = db_module.get_file_identity
    winner = None

    def publish_after_absent_stat(candidate):
        nonlocal winner
        result = identity(candidate)
        if candidate == path and winner is None:
            with monkeypatch.context() as patch:
                patch.setattr(db_module, "get_file_identity", identity)
                winner = FocalDatabase(path)
            assert result is None
        return result

    monkeypatch.setattr(db_module, "get_file_identity", publish_after_absent_stat)
    opened = FocalDatabase(path, create_if_missing=False)
    assert opened.file_identity == winner.file_identity


def test_hook_tool_only_increment_advances_without_observation(tmp_path: Path, monkeypatch, capsys) -> None:
    path = tmp_path / ".focal" / "focal.db"
    engine = FocalEngine(path, base_dir=tmp_path)
    cursor = path.parent / "hook_cursors.json"
    transcript = tmp_path / "session.jsonl"
    transcript.write_bytes(b'{"role":"assistant","content":[{"type":"tool_use","input":{"text":"ignored"}}]}\n')
    payload = json.dumps({"conversationId": "session", "transcriptPath": transcript.name})
    args = ["--workspace", str(tmp_path), "--db", str(path), "hook", "stop"]

    def stop() -> None:
        monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
        assert main(args) == 0
        assert json.loads(capsys.readouterr().out) == {"decision": "allow"}

    stop()
    assert list(json.loads(cursor.read_bytes()).values()) == [transcript.stat().st_size]
    assert engine.db.list_pending_dream_tasks() == []
    with transcript.open("ab") as out:
        out.write(b'{"role":"user","text":"retain this message"}\n')
    stop()
    assert [task.payload["text"] for task in engine.db.list_pending_dream_tasks()] == ["retain this message"]
    assert list(json.loads(cursor.read_bytes()).values()) == [transcript.stat().st_size]


def test_cursor_lock_serializes_empty_file_and_releases_after_error(tmp_path: Path) -> None:
    lock = tmp_path / "cursor.lock"
    contender_started, contender_acquired = Event(), Event()

    def enter_lock() -> None:
        contender_started.set()
        with cli._cursor_file_lock(lock):
            contender_acquired.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="锁内异常"):
            with cli._cursor_file_lock(lock):
                assert lock.stat().st_size == 0
                contender = pool.submit(enter_lock)
                assert contender_started.wait(5)
                assert not contender_acquired.wait(0.1)
                raise RuntimeError("锁内异常")
        contender.result(timeout=5)
    assert contender_acquired.is_set()
    lock.unlink()


def test_cursor_commits_in_reverse_order_and_resets_after_truncation(tmp_path: Path) -> None:
    cursor = tmp_path / "hook_cursors.json"
    transcript = tmp_path / "session.jsonl"
    transcript.write_bytes(b'{"role":"user","text":"first"}\n')
    _, commit_earlier, _ = cli._prepare_transcript_dialogue(str(transcript), cursor, "session")
    with transcript.open("ab") as out:
        out.write(b'{"role":"user","text":"substantially longer entry"}\n')
    _, commit_later, _ = cli._prepare_transcript_dialogue(str(transcript), cursor, "session")
    _, commit_other, _ = cli._prepare_transcript_dialogue(str(transcript), cursor, "other")
    largest = transcript.stat().st_size
    commit_later()
    with ThreadPoolExecutor(max_workers=2) as pool:
        earlier, other = pool.submit(commit_earlier), pool.submit(commit_other)
        earlier.result(timeout=5)
        other.result(timeout=5)
    assert list(json.loads(cursor.read_bytes()).values()) == [largest, largest]

    with transcript.open("ab") as out:
        out.write(b'{"role":"user","text":"an uncommitted old record"}\n')
    _, commit_stale, _ = cli._prepare_transcript_dialogue(str(transcript), cursor, "session")
    transcript.write_bytes(b'{"role":"user","text":"replacement"}\n')
    text, commit_replacement, advanced = cli._prepare_transcript_dialogue(str(transcript), cursor, "session")
    assert (text, advanced) == ("replacement", True)
    commit_replacement()
    commit_stale()
    assert list(json.loads(cursor.read_bytes()).values()) == [transcript.stat().st_size, largest]
    text, _, advanced = cli._prepare_transcript_dialogue(str(transcript), cursor, "session")
    assert (text, advanced) == ("", False)


def test_stale_reset_cannot_roll_back_the_same_offset_in_a_new_snapshot(tmp_path: Path) -> None:
    """日志截短并重新增长到相同字节数后，旧重置回调必须保留最新进度。"""
    cursor = tmp_path / "hook_cursors.json"
    transcript = tmp_path / "session.jsonl"
    replacement = b'{"role":"user","text":"replacement"}\n'
    added = b'{"role":"user","text":"already consumed"}\n'
    prefix, suffix = b'{"role":"user","text":"', b'"}\n'
    old = prefix + b"x" * (len(replacement) + len(added) - len(prefix) - len(suffix)) + suffix
    # 两个版本长度必须完全相同，才能复现游标的同值竞争。
    assert len(old) == len(replacement) + len(added)
    transcript.write_bytes(old)
    _, original_commit, _ = cli._prepare_transcript_dialogue(str(transcript), cursor, "session")
    original_commit()
    transcript.write_bytes(replacement)
    _, stale_reset, _ = cli._prepare_transcript_dialogue(str(transcript), cursor, "session")
    _, active_reset, _ = cli._prepare_transcript_dialogue(str(transcript), cursor, "session")
    active_reset()

    with transcript.open("ab") as out:
        out.write(added)
    text, progress, advanced = cli._prepare_transcript_dialogue(str(transcript), cursor, "session")
    assert (text, advanced) == ("already consumed", True)
    progress()
    stale_reset()
    assert list(json.loads(cursor.read_bytes()).values()) == [len(old)]
    text, _, advanced = cli._prepare_transcript_dialogue(str(transcript), cursor, "session")
    assert (text, advanced) == ("", False)


@pytest.mark.parametrize("plugin_file_exists", [True, False])
def test_migration_defaults_relative_paths_to_target_and_rebases_queue(
    tmp_path: Path, plugin_file_exists: bool,
) -> None:
    plugin = tmp_path / "global-plugin"
    workspace = tmp_path / "relocated-project"
    for root in (plugin, workspace):
        (root / "docs").mkdir(parents=True)
    old_file = plugin / "docs" / "spec.md"
    new_file = workspace / "docs" / "spec.md"
    old_file.write_text("original project specification\n", encoding="utf-8")
    new_file.write_text("updated project specification\n", encoding="utf-8")
    central = FocalEngine(plugin / "data" / "focal.db", base_dir=plugin, allow_outside_paths=True)
    parent = central.commit_memory(
        title="历史条目", content="项目相对路径", project_id="old-project",
        file_path="docs/./spec.md", start_line=1, end_line=1,
    )["memory"]
    child = central.commit_memory(
        title="依赖条目", content="项目依赖", project_id="old-project", parent_id=parent["id"],
        relation=EdgeRelation.DEPENDS_ON,
    )["memory"]
    dreamer = FocalDreamer(central, config=DreamerConfig())
    pending = dreamer.enqueue_observation(
        project_id="old-project", text="等待整理", source_uri=str(new_file), start_line=1, end_line=1,
    )
    with central.db.transaction() as conn:
        # 重建历史边表，模拟该版本尚未限制自环的结构。
        conn.execute("ALTER TABLE causal_edges RENAME TO old_edges")
        conn.execute("CREATE TABLE causal_edges AS SELECT * FROM old_edges")
        conn.execute("DROP TABLE old_edges")
        conn.execute(
            "INSERT INTO causal_edges (id, project_id, from_id, to_id, relation, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("legacy-loop", "old-project", parent["id"], parent["id"], "related_to", "2024-01-01"),
        )
    if not plugin_file_exists:
        old_file.unlink()
    original_bytes = central.db.db_path.read_bytes()
    report = migrate_legacy_project(central.db.db_path, "old-project", workspace)
    assert report["counts"]["unowned_pointers"] == 0
    assert report["counts"]["rebased_pointers"] == report["counts"]["causal_edges"] == 1
    dst = FocalEngine(workspace / ".focal" / "focal.db", base_dir=workspace, create_if_missing=False)
    pointer = dst.db.get_pointer(parent["pointers"][0]["id"])
    assert pointer.uri == "docs/spec.md"
    assert dst.hydrate_pointer(pointer.id, context_lines=0).content == "1: updated project specification"
    (saved,) = dst.db.list_pending_dream_tasks()
    assert (saved.id, saved.payload["source_uri"]) == (pending.id, "docs/spec.md")
    with dst.db.connect(read_only=True) as conn:
        assert [set(row) for row in conn.execute("SELECT from_id, to_id FROM causal_edges")] == [
            {parent["id"], child["id"]},
        ]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert central.db.db_path.read_bytes() == original_bytes


@pytest.mark.parametrize("use_relative", [True, False])
def test_migration_preserves_declared_external_pointer_and_queue_source(tmp_path: Path, use_relative: bool) -> None:
    plugin = tmp_path / "legacy"
    workspace = tmp_path / "project"
    plugin.mkdir()
    workspace.mkdir()
    outside = plugin / "same % #.md"
    outside.write_text("external evidence\n", encoding="utf-8")
    (workspace / outside.name).write_text("unrelated local evidence\n", encoding="utf-8")
    source_uri = outside.name if use_relative else str(outside)
    central = FocalEngine(plugin / "data" / "focal.db", base_dir=plugin)
    result = central.commit_memory(
        title="外部来源", content="原归属", file_path=source_uri, start_line=1, end_line=1,
    )
    ptr_id = result["memory"]["pointers"][0]["id"]
    FocalDreamer(central, config=DreamerConfig()).enqueue_observation(
        text="外部任务", source_uri=source_uri, start_line=1, end_line=1,
    )
    outside.unlink()
    report = migrate_legacy_project(
        central.db.db_path, "default", workspace, legacy_base_dir=plugin if use_relative else None,
    )
    assert report["counts"]["unowned_pointers"] == 1
    assert report["unowned_pointers"] == [{"pointer_id": ptr_id, "uri": source_uri}]
    dst = FocalEngine(workspace / ".focal" / "focal.db", base_dir=workspace, create_if_missing=False)
    assert Path(dst.db.get_pointer(ptr_id).uri) == outside
    with pytest.raises(ValueError, match="越界"):
        dst.hydrate_pointer(ptr_id)
    (saved,) = dst.db.list_pending_dream_tasks()
    assert Path(saved.payload["source_uri"]) == outside


@pytest.mark.parametrize(
    "version,original",
    [
        pytest.param(2, "opening anchor", id="v2-single"),
        pytest.param(3, "opening anchor", id="v3-single"),
        pytest.param(2, "{\nopening anchor\nother line\n}", id="v2-block"),
        pytest.param(3, "{\nopening anchor\nother line\n}", id="v3-block"),
    ],
)
def test_turn5_migrated_pointer_relocation_preserves_range(tmp_path: Path, version: int, original: str) -> None:
    """单行旧指针可用 Stage 2，未知尾偏移的多行块必须先通过原指纹校验。"""
    db_path = tmp_path / "focal.db"
    source = tmp_path / "source.txt"
    source.write_text(original, encoding="utf-8")
    engine = FocalEngine(db_path, base_dir=tmp_path)
    span = len(original.splitlines())
    result = engine.commit_memory(
        title="旧指针", content="原文", file_path=source.name, start_line=1, end_line=span,
    )
    pointer_id = result["memory"]["pointers"][0]["id"]
    with engine.db.transaction() as conn:
        conn.execute("ALTER TABLE pointers DROP COLUMN tail_offset")
        if version == 2:
            conn.execute("ALTER TABLE pointers DROP COLUMN tail_anchor")
        conn.execute(f"PRAGMA user_version = {version}")
    engine = FocalEngine(db_path, base_dir=tmp_path, create_if_missing=False)
    before = engine.db.get_pointer(pointer_id)
    assert before.tail_offset is None
    assert before.tail_anchor == ("other line" if version == 3 and span > 1 else "")

    edited = "opening anchor revised" if span == 1 else original.replace("other line", "inserted line\nother line")
    source.write_text(f"preamble\n{edited}", encoding="utf-8")
    moved = engine.hydrate_pointer(pointer_id, context_lines=0)
    saved = engine.db.get_pointer(pointer_id)
    if span == 1:
        assert moved.healed and moved.content == f"2: {edited}"
        assert (saved.start_line, saved.end_line, saved.anchor_offset, saved.tail_anchor, saved.tail_offset) == (
            2, 2, 0, "", 0,
        )
        assert saved.snippet_hash == compute_snippet_hash(edited)
        assert engine.hydrate_pointer(pointer_id, context_lines=0).status_note == "ok"
        return

    assert not moved.healed and moved.status_note == "drifted_unverified"
    assert saved == before
    source.write_text(f"preamble\n{original}", encoding="utf-8")
    moved = engine.hydrate_pointer(pointer_id, context_lines=0)
    saved = engine.db.get_pointer(pointer_id)
    assert moved.healed and moved.content.splitlines()[-1] == "5: }"
    assert (saved.start_line, saved.end_line, saved.tail_anchor, saved.tail_offset) == (2, 5, "other line", 1)
    assert saved.snippet_hash == before.snippet_hash


def test_turn5_database_accepts_link_above_storage(tmp_path: Path, capsys) -> None:
    """允许存储边界之外的目录别名，并通过直接建库和外置 CLI 建库验证。"""
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    _link_directory(alias, real, tmp_path)
    project = tmp_path / "project"
    project.mkdir()

    db = FocalDatabase(alias / "direct" / "focal.db")
    assert db.db_path.samefile(real / "direct" / "focal.db")
    assert main([
        "--workspace", str(project), "--db", str(alias / "external" / "custom.db"),
        "commit", "--title", "外置数据库", "--content", "通过目录别名建库",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["memory"]["title"] == "外置数据库"
    assert (real / "external" / "custom.db").is_file()
    assert not (project / ".focal").exists()


@pytest.mark.parametrize("route", ["default", "nested", "alias", "subdirectory-alias", "case", "external"])
def test_turn5_cli_blocks_linked_storage_components(tmp_path: Path, capsys, route: str) -> None:
    """CLI 识别工作区路径别名，逐级检查内部存储目录，并拦截外置库的直接父目录链接。"""
    real = tmp_path / "real"
    project = real / "project"
    project.mkdir(parents=True)
    outside = tmp_path / "outside"
    (outside / "storage").mkdir(parents=True)
    pivot = project / (".focal" if route == "default" else "pivot")
    if route == "external":
        pivot = tmp_path / "external"
    if route == "subdirectory-alias":
        pivot = project / "subdirectory" / "pivot"
        pivot.parent.mkdir()
    _link_directory(pivot, outside, tmp_path)

    args = ["--workspace", str(project)]
    if route != "default":
        custom = pivot / "storage" / "custom.db"
        if route == "alias":
            alias = tmp_path / "alias"
            _link_directory(alias, real, tmp_path)
            custom = alias / "project" / "pivot" / "storage" / "custom.db"
        elif route == "subdirectory-alias":
            alias = tmp_path / "alias"
            _link_directory(alias, pivot.parent, tmp_path)
            custom = alias / "pivot" / "storage" / "custom.db"
        elif route == "case" and os.name == "nt":
            custom = real / "PROJECT" / "pivot" / "storage" / "custom.db"
        elif route == "external":
            custom = pivot / "custom.db"
        args.extend(["--db", str(custom)])
    assert main([*args, "commit", "--title", "拦截", "--content", "不得写入链接目标"]) == 1
    assert "符号链接或 Junction" in json.loads(capsys.readouterr().out)["error"]
    assert list(outside.iterdir()) == [outside / "storage"]
    assert not list((outside / "storage").iterdir())


@pytest.mark.parametrize("existing", [False, True], ids=["dangling", "existing"])
def test_turn5_direct_database_rejects_linked_parent(tmp_path: Path, existing: bool) -> None:
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    _link_directory(alias, real, tmp_path)
    if existing:
        FocalDatabase(real / "focal.db")
    else:
        real.rmdir()

    with pytest.raises(ValueError, match="符号链接或 Junction"):
        FocalDatabase(alias / "focal.db")
    assert real.exists() == existing


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"], ids=["database", "wal", "shm", "journal"])
def test_turn5_storage_rejects_linked_database_and_sidecars(tmp_path: Path, suffix: str) -> None:
    project = tmp_path / "project"
    project.mkdir()
    db_path = project / "focal.db"
    link = db_path.with_name(db_path.name + suffix)
    target = tmp_path / "missing"
    try:
        link.symlink_to(target)
    except OSError as exc:
        if os.name != "nt" or getattr(exc, "winerror", None) != 1314:
            raise
        # 无创建文件符号链接权限时，以同一 SQLite 文件名上的真实 Junction 验证重解析点拦截。
        target.mkdir()
        _link_directory(link, target, tmp_path)
        target.rmdir()

    with pytest.raises(ValueError, match="符号链接或 Junction"):
        workspace.assert_storage_path_safe(project, db_path)
    assert not target.exists()


def test_turn5_portable_hook_keeps_storage_path_for_cli_validation(tmp_path: Path, monkeypatch, capsys) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    target = FocalEngine(outside / "focal.db", base_dir=outside)
    _link_directory(project / ".focal", outside, tmp_path)
    files = generate_client_adapter("antigravity", project, project / ".focal" / "focal.db", portable=True)
    runner = next(path for path in files if path.name == "run_hook.py")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(runner), "stop"])
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"lastUserInput":"不得写入外部库"}'))
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(runner), run_name="__main__")
    assert exit_info.value.code == 1
    assert "符号链接或 Junction" in json.loads(capsys.readouterr().out)["error"]
    assert target.db.list_pending_dream_tasks() == []


@pytest.fixture
def isolated_hook_cwd(tmp_path: Path, monkeypatch) -> Path:
    cwd = tmp_path / "launcher"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.delenv("FOCAL_MEM_WORKSPACE", raising=False)
    monkeypatch.delenv("FOCAL_MEM_DB", raising=False)
    monkeypatch.setenv("FOCAL_MEM_ALLOWED_ROOTS", str(tmp_path))
    return cwd


@pytest.mark.parametrize("event,expected", [("session-start", {}), ("stop", {"decision": "allow"})])
@pytest.mark.parametrize("payload_kind", ["ambiguous", "missing", "disallowed"])
def test_turn5_cli_hook_skips_unroutable_payload_without_storage(
    tmp_path: Path, isolated_hook_cwd: Path, monkeypatch, capsys, event: str, expected: dict, payload_kind: str,
) -> None:
    project = tmp_path / "project"
    fresh = tmp_path / "fresh"
    project.mkdir()
    fresh.mkdir()
    launcher = FocalEngine(isolated_hook_cwd / ".focal" / "focal.db", base_dir=isolated_hook_cwd)
    launcher.commit_memory(title="启动目录哨兵", content="不得注入", tier=MemoryTier.L1_PINNED)
    engine = FocalEngine(project / ".focal" / "focal.db", base_dir=project)
    engine.commit_memory(title="项目哨兵", content="不得注入", tier=MemoryTier.L1_PINNED)
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text('{"role":"user","text":"不得收录"}\n', encoding="utf-8")
    payload = {"lastUserInput": "不得入队", "transcriptPath": str(transcript)}
    if payload_kind == "ambiguous":
        payload["workspacePaths"] = [str(project), str(fresh)]
    elif payload_kind == "disallowed":
        monkeypatch.setenv("FOCAL_MEM_ALLOWED_ROOTS", str(fresh))
        payload["workspacePaths"] = [str(project)]
        payload["cwd"] = str(project)

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert main(["hook", event]) == 0
    assert json.loads(capsys.readouterr().out) == expected
    for candidate in (engine, launcher):
        # 必须在调用只读 SQLite 查询前检查目录干净，避免 ro 连接打开 WAL 时生成 -wal/-shm 侧车文件。
        assert set(candidate.db.db_path.parent.iterdir()) == {candidate.db.db_path}
        assert candidate.db.list_pending_dream_tasks() == []
    assert not list(fresh.iterdir())


@pytest.mark.parametrize("absolute", [True, False], ids=["absolute", "relative"])
def test_turn5_cli_hooks_route_by_nested_cwd_and_trim_transcript(
    tmp_path: Path, isolated_hook_cwd: Path, monkeypatch, capsys, absolute: bool,
) -> None:
    selected = tmp_path / "selected"
    other = tmp_path / "other"
    nested = selected / "src"
    nested.mkdir(parents=True)
    other.mkdir()
    selected_engine = FocalEngine(selected / ".focal" / "focal.db", base_dir=selected)
    other_engine = FocalEngine(other / ".focal" / "focal.db", base_dir=other)
    selected_engine.commit_memory(title="所选项目哨兵", content="应当注入", tier=MemoryTier.L1_PINNED)
    other_engine.commit_memory(title="另一项目哨兵", content="不得注入", tier=MemoryTier.L1_PINNED)
    transcript = selected / "logs" / "会话 空格.jsonl"
    transcript.parent.mkdir()
    transcript.write_text('{"role":"user","text":"从所选项目读取转录"}\n', encoding="utf-8")
    transcript_arg = transcript if absolute else transcript.relative_to(selected)
    payload = {
        "workspacePaths": [str(other), str(selected)], "cwd": str(nested),
        "transcriptPath": f"\t {transcript_arg} \n", "conversationId": "turn5",
    }

    def hook(event: str) -> dict:
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        assert main(["hook", event]) == 0
        return json.loads(capsys.readouterr().out)

    snapshot = hook("session-start")["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "所选项目哨兵" in snapshot and "另一项目哨兵" not in snapshot
    assert hook("stop") == hook("stop") == {"decision": "allow"}
    (task,) = selected_engine.db.list_pending_dream_tasks()
    assert task.payload["text"] == "从所选项目读取转录"
    cursor = selected_engine.db.db_path.parent / "hook_cursors.json"
    assert list(json.loads(cursor.read_bytes()).values()) == [transcript.stat().st_size]
    assert other_engine.db.list_pending_dream_tasks() == []
    assert not (other_engine.db.db_path.parent / cursor.name).exists()
    assert not (isolated_hook_cwd / ".focal").exists()


def test_cli_hook_accepts_utf8_bom_stdin_payload(
    tmp_path: Path, isolated_hook_cwd: Path, monkeypatch, capsys,
) -> None:
    """Windows 终端管道传入带 UTF-8 BOM 的 Hook JSON 时仍可正确路由并注入快照。"""
    project = tmp_path / "bom-project"
    project.mkdir()
    engine = FocalEngine(project / ".focal" / "focal.db", base_dir=project)
    engine.commit_memory(title="BOM 兼容铁律", content="解析 Hook JSON 时需自动剥离 UTF-8 BOM", tier=MemoryTier.L1_PINNED)

    bom_payload = "\ufeff" + json.dumps({"workspacePaths": [str(project)]})
    monkeypatch.setattr(sys, "stdin", io.StringIO(bom_payload))
    assert main(["hook", "session-start"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "BOM 兼容铁律" in out["injectSteps"][0]["systemMessage"]["systemMessage"]
