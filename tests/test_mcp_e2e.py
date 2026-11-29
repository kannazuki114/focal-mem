"""Phase 2/3 端到端测试：标准 MCPServer v2 工具、Resource 模板、ToolError 与路径守卫验证。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from focal_mem.db import SCHEMA_VERSION
from focal_mem.engine import FocalEngine
from focal_mem.mcp_server import create_mcp_server
from focal_mem.models import MemoryTier


def _extract_result_text(call_result: object) -> str:
    """从 MCP v2 CallToolResult 中提取文本负载。"""
    content = getattr(call_result, "content", None)
    if isinstance(content, list) and content:
        first = content[0]
        if hasattr(first, "text"):
            return str(first.text)
    if isinstance(call_result, tuple) and call_result:
        blocks = call_result[0]
        if isinstance(blocks, list) and blocks and hasattr(blocks[0], "text"):
            return str(blocks[0].text)
    return str(call_result)


def test_mcp_server_tools_resources_and_errors_e2e(tmp_path: Path) -> None:
    doc = tmp_path / "notes.md"
    doc.write_text("第一行：项目代号 Atlas\n第二行：采用标准 MCP 通信\n", encoding="utf-8")

    mcp = create_mcp_server(workspace_dir=str(tmp_path), db_path=str(tmp_path / "focal.db"))

    async def scenario() -> None:
        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}
        assert {
            "memory_bootstrap",
            "graph_query",
            "pointer_hydrate",
            "memory_commit",
            "memory_supersede",
            "memory_resolve_conflict",
            "dream_consolidate",
            "memory_export_snapshot",
        }.issubset(tool_names)

        # 1. 写入 L1 铁律并挂接原文指针（structured_output=False 应返回干净 JSON，不再套 {"result": ...}）
        commit_res = await mcp.call_tool(
            "memory_commit",
            {
                "title": "项目核心代号",
                "content": "项目对外统一代号为 Atlas。",
                "tier": "L1_PINNED",
                "kind": "constraint",
                "file_path": "notes.md",
                "start_line": 1,
                "end_line": 1,
            },
        )
        commit_data = json.loads(_extract_result_text(commit_res))
        assert "memory" in commit_data
        ptr_id = commit_data["memory"]["pointers"][0]["id"]

        # 2. 按指针拉回原文
        hyd_res = await mcp.call_tool("pointer_hydrate", {"pointer_id": ptr_id, "context_lines": 0})
        assert "项目代号 Atlas" in _extract_result_text(hyd_res)

        # 3. 检索与对焦
        boot_res = await mcp.call_tool("memory_bootstrap", {"task_hint": "Atlas"})
        assert "项目核心代号" in _extract_result_text(boot_res)

        # 4. 验证 MCP Resource 与多项目模板
        res_contents = await mcp.read_resource("focal://l1-pinned")
        assert any("项目核心代号" in getattr(item, "content", str(item)) for item in res_contents)

        res_proj = await mcp.read_resource("focal://snapshot/default")
        assert any("Atlas" in getattr(item, "content", str(item)) for item in res_proj)

        # 5. 验证业务异常与路径穿越均转换为明确的 ToolError（不被吞没）
        with pytest.raises(ToolError, match="未找到指针"):
            await mcp.call_tool("pointer_hydrate", {"pointer_id": "ptr_missing"})

        with pytest.raises(ToolError, match="路径越界被拒绝"):
            await mcp.call_tool(
                "memory_commit",
                {
                    "title": "越界测试",
                    "content": "试图读取工作区外文件",
                    "file_path": "../../outside_secret.txt",
                    "start_line": 1,
                    "end_line": 1,
                },
            )

    asyncio.run(scenario())


def test_mcp_read_tools_and_resources_leave_legacy_schema_until_first_write(tmp_path: Path) -> None:
    path = tmp_path / "focal.db"
    engine = FocalEngine(path, base_dir=tmp_path)
    title = "Legacy project decision"
    engine.commit_memory(title=title, content="Retain the published decision.", tier=MemoryTier.L1_PINNED)
    with engine.db.transaction() as conn:
        conn.execute("ALTER TABLE pointers DROP COLUMN tail_anchor")
        conn.execute("PRAGMA user_version = 2")
    original = path.read_bytes()
    server = create_mcp_server(workspace_dir=str(tmp_path), db_path=str(path))

    async def scenario() -> None:
        for name, args in (
            ("memory_bootstrap", {}),
            ("graph_query", {"query": title}),
            ("memory_export_snapshot", {}),
        ):
            assert title in _extract_result_text(await server.call_tool(name, args))
        for uri in ("focal://l1-pinned", "focal://snapshot/default"):
            assert any(title in item.content for item in await server.read_resource(uri))
        with engine.db.connect(read_only=True) as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        assert path.read_bytes() == original

        write = await server.call_tool("memory_commit", {"title": "New entry", "content": "Write succeeds."})
        assert "New entry" in _extract_result_text(write)
        with engine.db.connect(read_only=True) as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        read_again = await server.call_tool("graph_query", {"query": "New entry"})
        assert "New entry" in _extract_result_text(read_again)

    asyncio.run(scenario())


def test_mcp_output_limits_can_be_adjusted_per_call(tmp_path: Path) -> None:
    path = tmp_path / "focal.db"
    note = tmp_path / "notes.md"
    note.write_text("".join(f"Line {n} has some original material.\n" for n in range(530)), encoding="utf-8")
    engine = FocalEngine(path, base_dir=tmp_path)
    source = "Preserve the complete pinned rule. " * 40
    pinned = engine.commit_memory(
        title="Pinned",
        content=source,
        tier=MemoryTier.L1_PINNED,
        file_path=note.name,
        start_line=1,
        end_line=530,
    )["memory"]
    server = create_mcp_server(workspace_dir=str(tmp_path), db_path=str(path))

    async def scenario() -> None:
        async def call(name: str, args: dict) -> str:
            return _extract_result_text(await server.call_tool(name, args))

        default = json.loads(await call("memory_bootstrap", {}))
        assert default["budget"]["max_chars"] == 8000
        assert default["l1_pinned"][0]["content"] == source.rstrip()

        for limit in (1, 250, 500, 40000):
            pack = json.loads(await call("memory_bootstrap", {"max_chars": limit}))
            assert pack["budget"]["max_chars"] == limit
            assert pack["budget"]["used_chars"] <= limit
            if 1 < limit < 600:
                assert pack["budget"]["truncated"]
                assert pack["l1_pinned"][0]["content"].startswith("Preserve")
                assert len(pack["l1_pinned"][0]["content"]) < len(source.rstrip())
        assert "Pinned" in await call("memory_export_snapshot", {"max_chars": 250})

        pointer = {"pointer_id": pinned["pointers"][0]["id"], "context_lines": 0}
        short = json.loads(await call("pointer_hydrate", {**pointer, "max_lines": 1, "max_chars": 25}))
        long = json.loads(await call("pointer_hydrate", {**pointer, "max_lines": 530, "max_chars": 40000}))
        assert len(short["content"]) <= 25 and short["truncated"]
        assert long["content"].count("\n") == 529 and not long["truncated"]

    asyncio.run(scenario())


def test_mcp_allow_outside_paths_env_override(tmp_path: Path, monkeypatch) -> None:
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()
    outside_file = tmp_path / "external_lore.md"
    outside_file.write_text("全局跨工作区设定行1\n", encoding="utf-8")

    monkeypatch.setenv("FOCAL_MEM_ALLOW_OUTSIDE_PATHS", "1")
    mcp = create_mcp_server(workspace_dir=str(ws_dir), db_path=str(ws_dir / "focal.db"))

    async def scenario() -> None:
        commit_res = await mcp.call_tool(
            "memory_commit",
            {
                "title": "外部绝对路径设定",
                "content": "验证全局模式可读取任意工作区绝对路径。",
                "file_path": str(outside_file),
                "start_line": 1,
                "end_line": 1,
            },
        )
        data = json.loads(_extract_result_text(commit_res))
        ptr_id = data["memory"]["pointers"][0]["id"]
        hyd_res = await mcp.call_tool("pointer_hydrate", {"pointer_id": ptr_id, "context_lines": 0})
        assert "全局跨工作区设定行1" in _extract_result_text(hyd_res)

    asyncio.run(scenario())
