"""FocalMem 标准 MCP Server（stdio 协议），严格遵循 MCP v2 Schema 与 ToolError 契约。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from focal_mem.dreamer import FocalDreamer
from focal_mem.engine import FocalEngine
from focal_mem.models import ConflictStatus, EdgeRelation, MemoryKind, MemoryTier


def resolve_workspace_paths(
    workspace_dir: str | None = None,
    db_path: str | None = None,
) -> tuple[Path, Path]:
    """统一解析工作区根目录与 SQLite 数据库路径（相对 db 路径相对于工作区根目录解析）。"""
    raw_ws = workspace_dir or os.environ.get("FOCAL_MEM_WORKSPACE") or os.getcwd()
    base = Path(raw_ws).resolve()
    raw_db = db_path or os.environ.get("FOCAL_MEM_DB")
    if raw_db:
        p = Path(raw_db)
        resolved_db = p.resolve() if p.is_absolute() else (base / p).resolve()
    else:
        resolved_db = (base / ".focal" / "focal.db").resolve()
    return base, resolved_db


def create_mcp_server(
    *,
    workspace_dir: str | None = None,
    db_path: str | None = None,
    allow_outside_paths: bool | None = None,
) -> MCPServer:
    """构建并返回配置好严格 Schema、只读注解与异常转换的 MCPServer 实例。"""
    base_dir, resolved_db = resolve_workspace_paths(workspace_dir, db_path)
    resolved_allow = (
        allow_outside_paths
        if allow_outside_paths is not None
        else (os.environ.get("FOCAL_MEM_ALLOW_OUTSIDE_PATHS", "").strip().lower() in {"1", "true", "yes"})
    )
    engine = FocalEngine(resolved_db, base_dir=base_dir, allow_outside_paths=resolved_allow)
    dreamer = FocalDreamer(engine)

    mcp = MCPServer(
        "focal-mem",
        instructions=(
            "开局优先调用 memory_bootstrap 获取 L1 铁律与冲突告警；"
            "需要回忆详情先调用 graph_query 拿指针，再按需调用 pointer_hydrate 拉回原文。"
        ),
    )

    @mcp.resource("focal://l1-pinned", mime_type="text/markdown")
    def get_l1_pinned_resource() -> str:
        """暴露默认项目工作区的 L1 核心铁律与交接快照。"""
        try:
            return engine.export_snapshot()
        except Exception as exc:
            raise ResourceError(str(exc)) from exc

    @mcp.resource("focal://snapshot/{project_id}", mime_type="text/markdown")
    def get_project_snapshot_resource(project_id: str) -> str:
        """按项目命名空间暴露 L1 核心铁律与活跃记忆交接快照。"""
        try:
            return engine.export_snapshot(project_id=project_id)
        except Exception as exc:
            raise ResourceError(str(exc)) from exc

    @mcp.tool(
        structured_output=False,
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def memory_bootstrap(
        project_id: str = "default",
        task_hint: str = "",
        l2_limit: Annotated[int, Field(ge=0, le=50)] = 8,
        max_chars: Annotated[int, Field(ge=500, le=32000)] = 8000,
    ) -> str:
        """开局对焦：获取 L1 核心铁律、未解决冲突警报、相关 L2 摘要卡及已废止禁区列表。"""
        try:
            pack = engine.bootstrap(
                project_id=project_id,
                task_hint=task_hint,
                l2_limit=l2_limit,
                max_chars=max_chars,
            )
            return json.dumps(pack, ensure_ascii=False, indent=2)
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(
        structured_output=False,
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def graph_query(
        query: str,
        project_id: str = "default",
        depth: Annotated[int, Field(ge=0, le=2)] = 1,
        include_superseded: bool = False,
        limit: Annotated[int, Field(ge=1, le=50)] = 8,
    ) -> str:
        """因果图谱检索：仅返回节点精简摘要与原文指针，默认隔离已被废止的旧方案。"""
        try:
            res = engine.query_graph(
                query=query,
                project_id=project_id,
                depth=depth,
                include_superseded=include_superseded,
                limit=limit,
            )
            return json.dumps(res, ensure_ascii=False, indent=2)
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(
        structured_output=False,
        annotations=ToolAnnotations(readOnlyHint=False),
    )
    def pointer_hydrate(
        pointer_id: str,
        context_lines: Annotated[int, Field(ge=0, le=50)] = 5,
    ) -> str:
        """按原文指针拉回高清片段（支持行号漂移自愈），并刷新对应记忆的活跃热度。"""
        try:
            snippet = engine.hydrate_pointer(pointer_id, context_lines=context_lines)
            return snippet.model_dump_json(indent=2)
        except (ValueError, FileNotFoundError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(structured_output=False)
    def memory_commit(
        title: str,
        content: str,
        project_id: str = "default",
        tier: Literal["L1_PINNED", "L2_GIST", "L3_ARCHIVE"] = "L2_GIST",
        kind: Literal["constraint", "decision", "fact", "entity", "episodic"] = "fact",
        tags: list[str] | None = None,
        surprise_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.6,
        file_path: str | None = None,
        start_line: Annotated[int | None, Field(ge=1)] = None,
        end_line: Annotated[int | None, Field(ge=1)] = None,
        parent_id: str | None = None,
        relation: Literal["causes", "depends_on", "supersedes", "contradicts", "related_to"] = "related_to",
        rationale: str = "",
    ) -> str:
        """写入新记忆节点（支持挂接原文指针与因果边，并自动检测与 L1 铁律的潜在冲突）。"""
        try:
            res = engine.commit_memory(
                title=title,
                content=content,
                project_id=project_id,
                tier=MemoryTier(tier),
                kind=MemoryKind(kind),
                tags=tags,
                surprise_score=surprise_score,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                parent_id=parent_id,
                relation=EdgeRelation(relation),
                rationale=rationale,
            )
            return json.dumps(res, ensure_ascii=False, indent=2)
        except (ValueError, FileNotFoundError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(structured_output=False)
    def memory_supersede(
        old_memory_id: str,
        new_title: str,
        new_content: str,
        reason: str = "",
        file_path: str | None = None,
        start_line: Annotated[int | None, Field(ge=1)] = None,
        end_line: Annotated[int | None, Field(ge=1)] = None,
    ) -> str:
        """主动遗忘阀：废止过时/错误的旧方案并建立因果替代链，立即将其踢出默认检索。"""
        try:
            res = engine.supersede_memory(
                old_memory_id=old_memory_id,
                new_title=new_title,
                new_content=new_content,
                reason=reason,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
            )
            return json.dumps(res, ensure_ascii=False, indent=2)
        except (ValueError, FileNotFoundError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(structured_output=False)
    def memory_resolve_conflict(
        conflict_id: str,
        action: Literal["resolved", "dismissed"] = "resolved",
    ) -> str:
        """处理或关闭一条核心铁律冲突告警（action: resolved | dismissed）。"""
        if action not in {"resolved", "dismissed"}:
            raise ToolError(f"非法操作类型 action={action!r}，仅支持 'resolved' 或 'dismissed'")
        status = ConflictStatus.DISMISSED if action == "dismissed" else ConflictStatus.RESOLVED
        ok = engine.db.resolve_conflict(conflict_id, status=status)
        if not ok:
            raise ToolError(f"未找到冲突告警记录: {conflict_id}")
        return json.dumps({"ok": True, "conflict_id": conflict_id, "status": status.value}, ensure_ascii=False)

    @mcp.tool(structured_output=False)
    def dream_consolidate(project_id: str = "default") -> str:
        """执行微睡眠整理周期：消化队列、合并重复记忆、衰减降级冷门节点并修复漂移指针。"""
        try:
            report = dreamer.run_cycle(project_id=project_id)
            return json.dumps(report, ensure_ascii=False, indent=2)
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(
        structured_output=False,
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def memory_export_snapshot(
        project_id: str = "default",
        task_hint: str = "",
        max_chars: Annotated[int, Field(ge=500, le=32000)] = 8000,
    ) -> str:
        """导出一份纯净的跨会话交接快照 Markdown，方便粘贴至任意 AI 界面继续工作。"""
        try:
            return engine.export_snapshot(project_id=project_id, task_hint=task_hint, max_chars=max_chars)
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    return mcp


def run_stdio_server(
    workspace_dir: str | None = None,
    db_path: str | None = None,
    *,
    allow_outside_paths: bool | None = None,
) -> None:
    """以标准 stdio 模式启动 FocalMem MCP Server。"""
    server = create_mcp_server(
        workspace_dir=workspace_dir,
        db_path=db_path,
        allow_outside_paths=allow_outside_paths,
    )
    server.run(transport="stdio")
