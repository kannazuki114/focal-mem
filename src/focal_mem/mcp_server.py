"""FocalMem 标准 MCP Server（stdio 协议），支持固定工作区模式与按 workspace_path 动态路由的 LRU 引擎池。"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Iterator, Literal, Sequence

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from focal_mem.db import get_file_identity, publish_staged_database, staged_database_path
from focal_mem.dreamer import FocalDreamer, chunk_file_for_ingest, empty_dream_report
from focal_mem.engine import (
    FocalEngine,
    empty_bootstrap_pack,
    empty_graph_result,
    prepare_commit_payload,
)
from focal_mem.models import ConflictStatus, EdgeRelation, MemoryKind, MemoryTier
from focal_mem.pointer import resolve_uri
from focal_mem.workspace import (
    assert_storage_path_safe,
    canonical_pool_key,
    is_same_directory,
    parse_allowed_roots_env,
    validate_workspace_dir,
)

_TOOL_ERRORS = (ValueError, OSError, RuntimeError, sqlite3.Error)
_WORKSPACE_DESC = "当前项目绝对根目录。全局动态模式必填，固定模式可省略。"


def _workspace_field(*, required: bool) -> Any:
    if required:
        return Field(min_length=1, description=_WORKSPACE_DESC)
    return Field(default="", description=_WORKSPACE_DESC)


def resolve_workspace_paths(
    workspace_dir: str | None = None,
    db_path: str | None = None,
) -> tuple[Path, Path]:
    """统一解析固定模式下的工作区根目录与 SQLite 数据库路径（相对 db 路径相对于工作区根目录解析）。"""
    raw_ws = workspace_dir or os.environ.get("FOCAL_MEM_WORKSPACE") or os.getcwd()
    base = Path(raw_ws).resolve()
    raw_db = db_path or os.environ.get("FOCAL_MEM_DB")
    if raw_db:
        p = Path(raw_db)
        resolved_db = Path(os.path.abspath(base / p))
    else:
        resolved_db = base / ".focal" / "focal.db"
    return base, resolved_db


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


@dataclass
class _PoolEntry:
    key: str
    workspace_dir: Path
    db_path: Path
    engine: FocalEngine
    dreamer: FocalDreamer
    in_use: int = 0
    retired: bool = False


class _WorkspaceEnginePool:
    """线程安全的按项目工作区动态路由引擎池（支持 LRU 淘汰、懒建库与外部删库自动驱逐）。"""

    def __init__(
        self,
        *,
        fixed_workspace: Path | None,
        fixed_db: Path | None,
        workspace_routing: bool,
        allow_outside_paths: bool,
        allowed_roots: list[Path] | None,
        max_pool_size: int = 64,
    ) -> None:
        self.fixed_workspace = fixed_workspace
        self.fixed_db = fixed_db
        self.workspace_routing = workspace_routing
        self.allow_outside_paths = allow_outside_paths
        self.allowed_roots = allowed_roots
        self.max_pool_size = max(1, max_pool_size)
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _PoolEntry] = OrderedDict()
        self._path_locks: dict[str, tuple[threading.RLock, int]] = {}

    def resolve_target(self, workspace_path: str = "") -> tuple[Path, Path]:
        """解析工具调用最终应指向的 (工作区根目录, SQLite 数据库路径)。"""
        if not isinstance(workspace_path, str):
            raise ValueError("workspace_path 必须为字符串类型")
        supplied = bool(workspace_path.strip())

        if not self.workspace_routing:
            assert self.fixed_workspace is not None and self.fixed_db is not None
            if not supplied:
                return self.fixed_workspace, self.fixed_db
            candidate = validate_workspace_dir(workspace_path, allowed_roots=self.allowed_roots)
            if not is_same_directory(candidate, self.fixed_workspace):
                raise ValueError(
                    f"当前处于固定工作区模式（{self.fixed_workspace}），禁止跨工作区路由至: {candidate}"
                )
            return self.fixed_workspace, self.fixed_db

        if not supplied:
            raise ValueError(
                "当前为全局动态路由模式，调用工具时必须传入当前项目绝对根目录作为 workspace_path"
            )
        target_ws = validate_workspace_dir(workspace_path, allowed_roots=self.allowed_roots)
        return target_ws, target_ws / ".focal" / "focal.db"

    @contextmanager
    def _lock_path(self, key: str) -> Iterator[None]:
        with self._lock:
            current = self._path_locks.get(key)
            lock, users = current if current is not None else (threading.RLock(), 0)
            self._path_locks[key] = lock, users + 1
        try:
            with lock:
                yield
        finally:
            with self._lock:
                _, users = self._path_locks[key]
                if users == 1:
                    del self._path_locks[key]
                else:
                    self._path_locks[key] = lock, users - 1

    def _evict_if_needed(self) -> None:
        while len(self._entries) >= self.max_pool_size:
            evict_key: str | None = None
            for k, entry in self._entries.items():
                if entry.in_use <= 0:
                    evict_key = k
                    break
            if evict_key is None:
                evict_key, _ = next(iter(self._entries.items()))
            old = self._entries.pop(evict_key)
            old.retired = True

    def _open_existing_entry(
        self, target_ws: Path, target_db: Path, key: str, *, read_only: bool
    ) -> _PoolEntry | None:
        with self._lock_path(key):
            assert_storage_path_safe(target_ws, target_db)
            disk_id = get_file_identity(target_db)
            with self._lock:
                cached = self._entries.get(key)
                if (
                    cached is not None
                    and disk_id is not None
                    and cached.engine.db_identity == disk_id
                    and (read_only or not cached.engine.db.read_only)
                ):
                    self._entries.move_to_end(key)
                    cached.in_use += 1
                    return cached
                if cached is not None:
                    self._entries.pop(key)
                    cached.retired = True
            if disk_id is None:
                return None

            engine = FocalEngine(
                target_db,
                base_dir=target_ws,
                allow_outside_paths=self.allow_outside_paths,
                create_if_missing=False,
                read_only=read_only,
            )
            dreamer = FocalDreamer(engine)
            with self._lock:
                self._evict_if_needed()
                entry = _PoolEntry(
                    key=key,
                    workspace_dir=target_ws,
                    db_path=target_db,
                    engine=engine,
                    dreamer=dreamer,
                    in_use=1,
                )
                self._entries[key] = entry
                return entry

    @contextmanager
    def borrow_existing(self, workspace_path: str = "", *, read_only: bool = False) -> Iterator[_PoolEntry | None]:
        """借用已存在的目标工作区引擎；若库文件不存在则不建库并直接产出 None。"""
        target_ws, target_db = self.resolve_target(workspace_path)
        with self._borrow_target(target_ws, target_db, canonical_pool_key(target_ws), read_only=read_only) as entry:
            yield entry

    @contextmanager
    def _borrow_target(
        self, target_ws: Path, target_db: Path, key: str, *, read_only: bool = False
    ) -> Iterator[_PoolEntry | None]:
        entry = self._open_existing_entry(target_ws, target_db, key, read_only=read_only)
        if entry is None:
            yield None
            return
        try:
            yield entry
        finally:
            current = get_file_identity(target_db)
            with self._lock:
                entry.in_use -= 1
                if entry.engine.db_identity != current:
                    entry.retired = True
                    if self._entries.get(key) is entry:
                        self._entries.pop(key, None)

    def _run_with_lazy_init(
        self,
        workspace_path: str,
        *,
        preflight_fn: Callable[[Path], Any],
        execute_fn: Callable[[FocalEngine, FocalDreamer], dict[str, object]],
    ) -> dict[str, object]:
        """复用“先校验 -> 库存在直接写入 -> 缺库则同卷暂存并原子硬链接发布”的统一懒建库写通道。"""
        target_ws, target_db = self.resolve_target(workspace_path)
        key = canonical_pool_key(target_ws)

        with self._borrow_target(target_ws, target_db, key) as entry:
            if entry is not None:
                return execute_fn(entry.engine, entry.dreamer)

        preflight_fn(target_ws)

        with self._lock_path(key):
            with self._borrow_target(target_ws, target_db, key) as existing:
                if existing is not None:
                    return execute_fn(existing.engine, existing.dreamer)

            with staged_database_path(target_ws, target_db) as stage_db:
                stage_engine = FocalEngine(
                    stage_db,
                    base_dir=target_ws,
                    allow_outside_paths=self.allow_outside_paths,
                    create_if_missing=True,
                )
                stage_dreamer = FocalDreamer(stage_engine)
                result = execute_fn(stage_engine, stage_dreamer)
                try:
                    publish_staged_database(stage_engine.db, target_ws, target_db)
                    return result
                except FileExistsError:
                    pass

            with self._borrow_target(target_ws, target_db, key) as winner:
                if winner is None:
                    raise RuntimeError(f"并发发布后未检测到目标记忆库: {target_db}")
                return execute_fn(winner.engine, winner.dreamer)

    def commit_lazy(
        self,
        *,
        workspace_path: str = "",
        title: str,
        content: str,
        project_id: str = "default",
        tier: MemoryTier = MemoryTier.L2_GIST,
        kind: MemoryKind = MemoryKind.FACT,
        tags: list[str] | None = None,
        surprise_score: float = 0.6,
        file_path: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        parent_id: str | None = None,
        relation: EdgeRelation = EdgeRelation.RELATED_TO,
        rationale: str = "",
    ) -> dict[str, object]:
        """提交记忆：库已存在时直接写入；库缺失时先预检输入并通过同卷暂存与原子硬链接首建发布。"""
        commit_kwargs: dict[str, object] = {
            "title": title,
            "content": content,
            "project_id": project_id,
            "tier": tier,
            "kind": kind,
            "tags": tags,
            "surprise_score": surprise_score,
            "file_path": file_path,
            "start_line": start_line,
            "end_line": end_line,
            "parent_id": parent_id,
            "relation": relation,
            "rationale": rationale,
        }

        def _preflight(target_ws: Path) -> None:
            prepare_commit_payload(
                title=title,
                content=content,
                project_id=project_id,
                tier=tier,
                kind=kind,
                tags=tags,
                surprise_score=surprise_score,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                base_dir=target_ws,
                allow_outside_paths=self.allow_outside_paths,
            )
            if parent_id:
                raise ValueError(f"父记忆节点不存在: {parent_id}")

        return self._run_with_lazy_init(
            workspace_path,
            preflight_fn=_preflight,
            execute_fn=lambda eng, _drm: eng.commit_memory(**commit_kwargs),  # type: ignore[arg-type]
        )

    def ingest_lazy(
        self,
        *,
        workspace_path: str = "",
        text: str = "",
        file_path: str | None = None,
        project_id: str = "default",
        run_immediately: bool = False,
        max_tasks: int = 10,
    ) -> dict[str, object]:
        """投递观察文本或分段文件至微睡眠队列（支持严格前置工作区边界校验与懒建库）。"""
        prepared_chunks: list[dict[str, Any]] = []
        clean_text = text.strip()

        def _prepare(target_ws: Path) -> list[dict[str, Any]]:
            if prepared_chunks:
                return prepared_chunks
            if file_path is not None and file_path.strip():
                target_file = resolve_uri(
                    file_path.strip(),
                    target_ws,
                    allow_outside_base=self.allow_outside_paths,
                )
                if not target_file.is_file():
                    raise FileNotFoundError(f"目标文件不存在: {target_file}")
                prepared_chunks.extend(chunk_file_for_ingest(target_file, target_ws))
            elif clean_text:
                prepared_chunks.append(
                    {
                        "text": clean_text,
                        "source_uri": None,
                        "start_line": None,
                        "end_line": None,
                        "title_hint": clean_text[:24],
                    }
                )
            else:
                raise ValueError("必须提供非空的 text 或 file_path")
            return prepared_chunks

        def _execute(eng: FocalEngine, drm: FocalDreamer) -> dict[str, object]:
            items = _prepare(eng.base_dir)
            enqueued: list[dict[str, object]] = []
            with eng.db.transaction() as conn:
                for item in items:
                    task = drm.enqueue_observation(
                        text=item["text"],
                        project_id=project_id,
                        source_uri=item["source_uri"],
                        start_line=item["start_line"],
                        end_line=item["end_line"],
                        title_hint=item["title_hint"],
                        conn=conn,
                    )
                    enqueued.append(task.model_dump())
            out: dict[str, object] = {
                "chunks_enqueued": len(enqueued),
                "enqueued": enqueued[0] if len(enqueued) == 1 else enqueued,
            }
            if run_immediately:
                out["dream_report"] = drm.run_cycle(project_id=project_id, max_tasks=max_tasks)
            return out

        return self._run_with_lazy_init(
            workspace_path,
            preflight_fn=lambda ws: _prepare(ws),
            execute_fn=_execute,
        )


def create_mcp_server(
    *,
    workspace_dir: str | None = None,
    db_path: str | None = None,
    allow_outside_paths: bool | None = None,
    workspace_routing: bool | None = None,
    allowed_roots: Sequence[str | Path] | None = None,
    max_pool_size: int = 64,
) -> MCPServer:
    """构建并返回配置好严格 Schema、只读注解、动态工作区路由与懒建库语义的 MCPServer 实例。"""
    resolved_routing = (
        workspace_routing if workspace_routing is not None else _env_flag("FOCAL_MEM_WORKSPACE_ROUTING")
    )
    resolved_allow = (
        allow_outside_paths
        if allow_outside_paths is not None
        else _env_flag("FOCAL_MEM_ALLOW_OUTSIDE_PATHS")
    )
    resolved_allowed_roots = (
        [Path(r).expanduser().resolve() for r in allowed_roots]
        if allowed_roots is not None
        else parse_allowed_roots_env()
    )

    fixed_ws: Path | None = None
    fixed_db: Path | None = None
    if not resolved_routing:
        fixed_ws, fixed_db = resolve_workspace_paths(workspace_dir, db_path)

    pool = _WorkspaceEnginePool(
        fixed_workspace=fixed_ws,
        fixed_db=fixed_db,
        workspace_routing=resolved_routing,
        allow_outside_paths=resolved_allow,
        allowed_roots=resolved_allowed_roots,
        max_pool_size=max_pool_size,
    )

    mcp = MCPServer(
        name="focal-mem",
        instructions=(
            "FocalMem 分层记忆引擎：L1 钉死核心铁律，L2 保持精简摘要卡，L3 归档冷门内容。"
            "在全局动态路由模式下调用任意工具时，请始终传入当前项目的绝对根目录作为 workspace_path（默认命名空间 default）；"
            "开局优先调用 memory_bootstrap，需要回忆详情先调用 graph_query 拿指针，再按需调用 pointer_hydrate 拉回原文。"
        ),
    )

    @mcp.resource("focal://l1-pinned", mime_type="text/markdown")
    def get_l1_pinned_resource() -> str:
        """暴露固定项目工作区的 L1 核心铁律与交接快照。"""
        if resolved_routing:
            raise ResourceError(
                "全局动态路由模式下未绑定单一工作区；请调用传入 workspace_path 的 memory_export_snapshot 工具。"
            )
        try:
            with pool.borrow_existing(read_only=True) as entry:
                if entry is None:
                    return FocalEngine.format_snapshot_from_pack(empty_bootstrap_pack(project_id="default"))
                return entry.engine.export_snapshot()
        except Exception as exc:
            raise ResourceError(str(exc)) from exc

    @mcp.resource("focal://snapshot/{project_id}", mime_type="text/markdown")
    def get_project_snapshot_resource(project_id: str) -> str:
        """按项目命名空间暴露固定工作区下的 L1 核心铁律与活跃记忆交接快照。"""
        if resolved_routing:
            raise ResourceError(
                "全局动态路由模式下未绑定单一工作区；请调用传入 workspace_path 的 memory_export_snapshot 工具。"
            )
        try:
            with pool.borrow_existing(read_only=True) as entry:
                if entry is None:
                    return FocalEngine.format_snapshot_from_pack(empty_bootstrap_pack(project_id=project_id))
                return entry.engine.export_snapshot(project_id=project_id)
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
        max_chars: Annotated[int, Field(ge=1, description="记忆条目字符预算，可按次调整。")] = 8000,
        workspace_path: str = _workspace_field(required=resolved_routing),
    ) -> str:
        """开局对焦：获取 L1 核心铁律、未解决冲突警报、相关 L2 摘要卡及已废止禁区列表（目标缺库时只读返回空结构）。"""
        try:
            with pool.borrow_existing(workspace_path, read_only=True) as entry:
                if entry is None:
                    pack = empty_bootstrap_pack(project_id=project_id, max_chars=max_chars)
                else:
                    pack = entry.engine.bootstrap(
                        project_id=project_id,
                        task_hint=task_hint,
                        l2_limit=l2_limit,
                        max_chars=max_chars,
                    )
                return json.dumps(pack, ensure_ascii=False, indent=2)
        except _TOOL_ERRORS as exc:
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
        workspace_path: str = _workspace_field(required=resolved_routing),
    ) -> str:
        """因果图谱检索：仅返回节点精简摘要与原文指针，默认隔离已被废止的旧方案。"""
        try:
            with pool.borrow_existing(workspace_path, read_only=True) as entry:
                if entry is None:
                    res = empty_graph_result(
                        query=query,
                        depth=depth,
                        include_superseded=include_superseded,
                    )
                else:
                    res = entry.engine.query_graph(
                        query=query,
                        project_id=project_id,
                        depth=depth,
                        include_superseded=include_superseded,
                        limit=limit,
                    )
                return json.dumps(res, ensure_ascii=False, indent=2)
        except _TOOL_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(
        structured_output=False,
        annotations=ToolAnnotations(readOnlyHint=False),
    )
    def pointer_hydrate(
        pointer_id: str,
        context_lines: Annotated[int, Field(ge=0, le=50)] = 5,
        max_lines: Annotated[int, Field(ge=1)] = 200,
        max_chars: Annotated[int, Field(ge=1)] = 12000,
        workspace_path: str = _workspace_field(required=resolved_routing),
    ) -> str:
        """按原文指针拉回高清片段（支持行号漂移与伸缩自愈、单次输出上限防护），并刷新对应记忆活跃热度。"""
        try:
            with pool.borrow_existing(workspace_path) as entry:
                if entry is None:
                    raise ValueError(f"未找到指针: {pointer_id}")
                snippet = entry.engine.hydrate_pointer(
                    pointer_id,
                    context_lines=context_lines,
                    max_lines=max_lines,
                    max_chars=max_chars,
                )
                return snippet.model_dump_json(indent=2)
        except _TOOL_ERRORS as exc:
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
        workspace_path: str = _workspace_field(required=resolved_routing),
    ) -> str:
        """写入新记忆节点（支持挂接原文指针与因果边，首次写入时自动在项目目录懒建 .focal/focal.db）。"""
        try:
            res = pool.commit_lazy(
                workspace_path=workspace_path,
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
        except _TOOL_ERRORS as exc:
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
        workspace_path: str = _workspace_field(required=resolved_routing),
    ) -> str:
        """主动遗忘阀：废止过时/错误的旧方案并建立因果替代链，立即将其踢出默认检索。"""
        try:
            with pool.borrow_existing(workspace_path) as entry:
                if entry is None:
                    if not new_title.strip() or not new_content.strip():
                        raise ValueError("替代记忆的 title 与 content 不可为空")
                    raise ValueError(f"未找到待废止记忆: {old_memory_id}")
                res = entry.engine.supersede_memory(
                    old_memory_id=old_memory_id,
                    new_title=new_title,
                    new_content=new_content,
                    reason=reason,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                )
                return json.dumps(res, ensure_ascii=False, indent=2)
        except _TOOL_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(structured_output=False)
    def memory_resolve_conflict(
        conflict_id: str,
        action: Literal["resolved", "dismissed"] = "resolved",
        workspace_path: str = _workspace_field(required=resolved_routing),
    ) -> str:
        """处理或关闭一条核心铁律冲突告警（action: resolved | dismissed）。"""
        if action not in {"resolved", "dismissed"}:
            raise ToolError(f"非法操作类型 action={action!r}，仅支持 'resolved' 或 'dismissed'")
        try:
            with pool.borrow_existing(workspace_path) as entry:
                if entry is None:
                    raise ToolError(f"未找到冲突告警记录: {conflict_id}")
                status = ConflictStatus.DISMISSED if action == "dismissed" else ConflictStatus.RESOLVED
                ok = entry.engine.db.resolve_conflict(conflict_id, status=status)
                if not ok:
                    raise ToolError(f"未找到冲突告警记录: {conflict_id}")
                return json.dumps({"ok": True, "conflict_id": conflict_id, "status": status.value}, ensure_ascii=False)
        except ToolError:
            raise
        except _TOOL_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(structured_output=False)
    def dream_consolidate(
        project_id: str = "default",
        max_tasks: Annotated[int, Field(ge=1, le=50)] = 10,
        workspace_path: str = _workspace_field(required=resolved_routing),
    ) -> str:
        """执行微睡眠整理周期（默认单批最多处理 10 个队列任务防超时）：合并重复记忆、衰减降级并修复漂移指针。"""
        try:
            with pool.borrow_existing(workspace_path) as entry:
                if entry is None:
                    report = empty_dream_report(project_id=project_id)
                else:
                    report = entry.dreamer.run_cycle(project_id=project_id, max_tasks=max_tasks)
                return json.dumps(report, ensure_ascii=False, indent=2)
        except _TOOL_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(structured_output=False)
    def memory_pin(
        memory_id: str,
        workspace_path: str = _workspace_field(required=resolved_routing),
    ) -> str:
        """将已有记忆升级并钉死到 L1_PINNED 核心铁律层（自动检查与其他 L1 铁律冲突）。"""
        try:
            with pool.borrow_existing(workspace_path) as entry:
                if entry is None:
                    raise ValueError(f"未找到待置顶记忆: {memory_id}")
                updated = entry.engine.pin_memory(memory_id)
                if updated is None:
                    raise ValueError(f"未找到待置顶记忆: {memory_id}")
                return updated.model_dump_json(indent=2)
        except _TOOL_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(structured_output=False)
    def memory_forget(
        memory_id: str,
        reason: str = "",
        workspace_path: str = _workspace_field(required=resolved_routing),
    ) -> str:
        """主动遗忘无效噪音或废弃记忆（移出默认召回并自动关闭关联残留冲突）。"""
        try:
            with pool.borrow_existing(workspace_path) as entry:
                if entry is None:
                    raise ValueError(f"未找到待遗忘记忆: {memory_id}")
                updated = entry.engine.forget_memory(memory_id, reason=reason)
                if updated is None:
                    raise ValueError(f"未找到待遗忘记忆: {memory_id}")
                return updated.model_dump_json(indent=2)
        except _TOOL_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(structured_output=False)
    def memory_ingest(
        text: str = "",
        file_path: str | None = None,
        project_id: str = "default",
        run_immediately: bool = False,
        max_tasks: Annotated[int, Field(ge=1, le=50)] = 10,
        workspace_path: str = _workspace_field(required=resolved_routing),
    ) -> str:
        """将原始观察文本或项目文件（自动按标题段落分块）投递至微睡眠整理队列。"""
        try:
            res = pool.ingest_lazy(
                workspace_path=workspace_path,
                text=text,
                file_path=file_path,
                project_id=project_id,
                run_immediately=run_immediately,
                max_tasks=max_tasks,
            )
            return json.dumps(res, ensure_ascii=False, indent=2)
        except _TOOL_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(
        structured_output=False,
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def memory_export_snapshot(
        project_id: str = "default",
        task_hint: str = "",
        max_chars: Annotated[int, Field(ge=1, description="记忆条目字符预算，可按次调整。")] = 8000,
        workspace_path: str = _workspace_field(required=resolved_routing),
    ) -> str:
        """导出一份纯净的跨会话交接快照 Markdown，方便粘贴至任意 AI 界面继续工作。"""
        try:
            with pool.borrow_existing(workspace_path, read_only=True) as entry:
                if entry is None:
                    return FocalEngine.format_snapshot_from_pack(
                        empty_bootstrap_pack(project_id=project_id, max_chars=max_chars)
                    )
                return entry.engine.export_snapshot(
                    project_id=project_id,
                    task_hint=task_hint,
                    max_chars=max_chars,
                )
        except _TOOL_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    return mcp


def run_stdio_server(
    workspace_dir: str | None = None,
    db_path: str | None = None,
    *,
    allow_outside_paths: bool | None = None,
    workspace_routing: bool | None = None,
    allowed_roots: Sequence[str | Path] | None = None,
) -> None:
    """以标准 stdio 模式启动 FocalMem MCP Server。"""
    server = create_mcp_server(
        workspace_dir=workspace_dir,
        db_path=db_path,
        allow_outside_paths=allow_outside_paths,
        workspace_routing=workspace_routing,
        allowed_roots=allowed_roots,
    )
    server.run(transport="stdio")
