"""FocalMem 跨平台 CLI 命令行工具与 Hook 生命周期胶水（按需延迟加载重型模块）。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from focal_mem.models import EdgeRelation, MemoryKind, MemoryTier


def _ensure_utf8_stdio() -> None:
    """在中文 Windows 等非 UTF-8 控制台环境下强制管道走 UTF-8 编码，防止乱码崩溃。"""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _resolve_paths(workspace: str | None, db: str | None) -> tuple[Path, Path]:
    raw_ws = workspace or os.environ.get("FOCAL_MEM_WORKSPACE") or "."
    base_dir = Path(raw_ws).resolve()
    raw_db = db or os.environ.get("FOCAL_MEM_DB")
    if raw_db:
        p = Path(raw_db)
        db_path = p.resolve() if p.is_absolute() else (base_dir / p).resolve()
    else:
        db_path = (base_dir / ".focal" / "focal.db").resolve()
    return base_dir, db_path


def _get_engine(workspace: str | None, db: str | None):
    from focal_mem.engine import FocalEngine

    base_dir, db_path = _resolve_paths(workspace, db)
    return base_dir, db_path, FocalEngine(db_path, base_dir=base_dir)


def _parse_line_range(raw: str | None) -> tuple[int | None, int | None]:
    if not raw:
        return None, None
    try:
        if "-" in raw:
            left, right = raw.split("-", 1)
            s, e = int(left.strip()), int(right.strip())
        else:
            s = e = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"非法行号格式 {raw!r}，应为 '10' 或 '10-25'") from exc
    if s < 1 or e < s:
        raise ValueError(f"非法行号范围 {s}-{e}（需满足 1 <= 起始行 <= 结束行）")
    return s, e


def _read_stdin_json() -> dict[str, Any]:
    try:
        if sys.stdin is None or sys.stdin.isatty():
            return {}
        raw = sys.stdin.read().strip()
        if not raw:
            return {}
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _extract_transcript_dialogue(transcript_path: str, cursor_file: Path, conv_id: str) -> str:
    """逆向分块读取 JSONL 对话日志并结合游标增量抽取出自然语言对话文本，屏蔽工具源码与密钥噪音。"""
    tpath = Path(transcript_path)
    if not tpath.is_file():
        return ""

    cursors: dict[str, int] = {}
    if cursor_file.is_file():
        try:
            loaded = json.loads(cursor_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cursors = {str(k): int(v) for k, v in loaded.items() if isinstance(v, int)}
        except Exception:
            cursors = {}

    file_size = tpath.stat().st_size
    last_offset = cursors.get(conv_id, 0)
    if last_offset < 0 or last_offset > file_size:
        last_offset = 0
    if last_offset == file_size:
        return ""

    # 限制单次最大回溯窗口为 64KB，避免超大文件阻塞 Hook 10s 超时
    start_offset = max(last_offset, file_size - 65536)
    with tpath.open("rb") as f:
        if start_offset > 0:
            f.seek(start_offset - 1)
            # 仅当切入点前一个字节不是换行符（确实落在了某行中间）时才跳过首段残行
            if f.read(1) != b"\n":
                f.readline()
        else:
            f.seek(0)
        chunk = f.read()
        new_offset = f.tell()

    extracted_lines: list[str] = []
    for raw_line in chunk.decode("utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue

        # 兼容常见对话记录格式：跳过 tool 执行输出，只提炼用户/助手自然语言消息
        step_type = str(obj.get("type") or obj.get("role") or "").upper()
        if any(skip in step_type for skip in ("TOOL", "FUNCTION", "SYSTEM", "CALL")):
            continue
        for key in ("text", "content", "message", "userInput", "response"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                extracted_lines.append(val.strip()[:500])
                break

    if conv_id:
        cursors[conv_id] = new_offset
        cursor_file.parent.mkdir(parents=True, exist_ok=True)
        cursor_file.write_text(json.dumps(cursors, ensure_ascii=False, indent=2), encoding="utf-8")

    return "\n".join(extracted_lines[-12:])


def build_parser() -> argparse.ArgumentParser:
    # 顶层与子解析器分离默认值（子解析器使用 SUPPRESS，避免覆盖写在子命令之前的全局参数）
    top_parent = argparse.ArgumentParser(add_help=False)
    top_parent.add_argument("--workspace", default=None, help="项目工作区路径（默认当前目录或 FOCAL_MEM_WORKSPACE）")
    top_parent.add_argument("--db", default=None, help="SQLite 数据库路径（默认 <workspace>/.focal/focal.db 或 FOCAL_MEM_DB）")
    top_parent.add_argument("--project", default="default", help="项目命名空间 ID（默认 default）")

    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--workspace", default=argparse.SUPPRESS, help="项目工作区路径")
    parent.add_argument("--db", default=argparse.SUPPRESS, help="SQLite 数据库路径")
    parent.add_argument("--project", default=argparse.SUPPRESS, help="项目命名空间 ID")

    parser = argparse.ArgumentParser(
        prog="focal",
        description="FocalMem 跨平台分层记忆命令行工具",
        parents=[top_parent],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", parents=[parent], help="初始化本地记忆库并生成客户端适配配置")
    p_init.add_argument(
        "--client",
        choices=["antigravity", "claude", "cursor", "generic", "all"],
        default="generic",
        help="目标 AI 客户端配置类型",
    )
    p_init.add_argument("--portable", action="store_true", help="生成不含本机绝对路径的可移植配置")

    sub.add_parser("status", parents=[parent], help="查看 L1/L2/L3 分布、待处理队列与冲突告警")

    p_commit = sub.add_parser("commit", parents=[parent], help="写入一条记忆节点（可选挂接原文指针）")
    p_commit.add_argument("--title", required=True, help="记忆标题")
    p_commit.add_argument("--content", required=True, help="记忆内容")
    p_commit.add_argument("--tier", choices=[t.value for t in MemoryTier], default=MemoryTier.L2_GIST.value)
    p_commit.add_argument("--kind", choices=[k.value for k in MemoryKind], default=MemoryKind.FACT.value)
    p_commit.add_argument("--tags", default="", help="逗号分隔标签")
    p_commit.add_argument("--surprise", type=float, default=0.6, help="惊奇度/重要度 0~1")
    p_commit.add_argument("--file", default=None, help="关联原文件路径")
    p_commit.add_argument("--lines", default=None, help="行号范围，例如 10-25 或 12")
    p_commit.add_argument("--parent", default=None, help="关联父记忆 ID")
    p_commit.add_argument("--relation", choices=[r.value for r in EdgeRelation], default=EdgeRelation.RELATED_TO.value)

    p_pin = sub.add_parser("pin", parents=[parent], help="将记忆升级并钉死到 L1 核心层")
    p_pin.add_argument("memory_id")

    p_forget = sub.add_parser("forget", parents=[parent], help="主动遗忘指定记忆（移出默认召回）")
    p_forget.add_argument("memory_id")
    p_forget.add_argument("--reason", default="", help="可选遗忘原因留痕")

    p_sup = sub.add_parser("supersede", parents=[parent], help="废止旧记忆并用新结论替代")
    p_sup.add_argument("old_memory_id")
    p_sup.add_argument("--title", required=True)
    p_sup.add_argument("--content", required=True)
    p_sup.add_argument("--reason", default="")

    p_search = sub.add_parser("search", parents=[parent], help="执行因果图谱轻量检索")
    p_search.add_argument("query")
    p_search.add_argument("--depth", type=int, default=1)
    p_search.add_argument("--include-superseded", action="store_true")

    p_hyd = sub.add_parser("hydrate", parents=[parent], help="按指针 ID 拉取原文切片并触发自愈")
    p_hyd.add_argument("pointer_id")
    p_hyd.add_argument("--context", type=int, default=5)

    p_ingest = sub.add_parser("ingest", parents=[parent], help="将文件或文本投递到微睡眠队列")
    p_ingest.add_argument("--file", default=None, help="要入队的文本文件")
    p_ingest.add_argument("--text", default=None, help="直接传入观察文本")
    p_ingest.add_argument("--run", action="store_true", help="入队后立即执行一次微睡眠整理")

    sub.add_parser("dream", parents=[parent], help="立即执行一次微睡眠离线整理周期")

    p_exp = sub.add_parser("export", parents=[parent], help="导出纯净交接快照 Markdown")
    p_exp.add_argument("--format", choices=["markdown", "json"], default="markdown", help="导出格式")
    p_exp.add_argument("--snapshot", action="store_true", help="兼容参数：导出交接快照")
    p_exp.add_argument("--task", default="", help="可选当前任务聚焦提示")

    p_mcp = sub.add_parser("mcp", parents=[parent], help="启动标准 stdio MCP Server")
    p_mcp.add_argument(
        "--allow-outside-paths",
        action="store_true",
        help="允许通过绝对路径读写工作区外的原文指针（供全局跨项目插件使用）",
    )

    p_hook = sub.add_parser("hook", parents=[parent], help="处理客户端生命周期 Hook（从 stdin 读 JSON）")
    p_hook.add_argument("event", choices=["session-start", "stop"])

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    # mcp 分支优先于 _get_engine，保证环境变量兜底生效且不副作用建库
    if args.command == "mcp":
        from focal_mem.mcp_server import run_stdio_server

        run_stdio_server(
            workspace_dir=args.workspace,
            db_path=args.db,
            allow_outside_paths=True if args.allow_outside_paths else None,
        )
        return 0

    try:
        base_dir, db_path, engine = _get_engine(args.workspace, args.db)

        if args.command == "init":
            from focal_mem.adapters import generate_client_adapter

            clients = ["antigravity", "claude", "cursor", "generic"] if args.client == "all" else [args.client]
            generated: list[str] = []
            for client in clients:
                paths = generate_client_adapter(client, base_dir, db_path, portable=args.portable)
                generated.extend(str(p) for p in paths)
            print(json.dumps({"db_path": str(db_path), "generated_files": generated}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "status":
            pack = engine.bootstrap(project_id=args.project, l2_limit=50)
            l3_nodes = engine.db.list_memories(project_id=args.project, tiers=[MemoryTier.L3_ARCHIVE], limit=200)
            pending = engine.db.list_pending_dream_tasks(project_id=args.project, limit=100)
            print(
                json.dumps(
                    {
                        "project_id": args.project,
                        "db_path": str(db_path),
                        "counts": {
                            "l1_pinned": len(pack["l1_pinned"]),
                            "l2_gist": len(pack["l2_gist"]),
                            "l3_archive": len(l3_nodes),
                            "superseded_guardrails": len(pack["superseded_guardrails"]),
                            "open_conflicts": len(pack["open_conflicts"]),
                            "pending_dream_tasks": len(pending),
                        },
                        "open_conflicts": pack["open_conflicts"],
                        "l1_titles": [m["title"] for m in pack["l1_pinned"]],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command == "commit":
            s_line, e_line = _parse_line_range(args.lines)
            tags = [t.strip() for t in args.tags.split(",") if t.strip()]
            res = engine.commit_memory(
                title=args.title,
                content=args.content,
                project_id=args.project,
                tier=MemoryTier(args.tier),
                kind=MemoryKind(args.kind),
                tags=tags,
                surprise_score=args.surprise,
                file_path=args.file,
                start_line=s_line,
                end_line=e_line,
                parent_id=args.parent,
                relation=EdgeRelation(args.relation),
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0

        if args.command == "pin":
            res = engine.pin_memory(args.memory_id)
            if not res:
                print(json.dumps({"error": "not_found", "memory_id": args.memory_id}, ensure_ascii=False))
                return 1
            print(res.model_dump_json(indent=2))
            return 0

        if args.command == "forget":
            res = engine.forget_memory(args.memory_id, reason=args.reason)
            if not res:
                print(json.dumps({"error": "not_found", "memory_id": args.memory_id}, ensure_ascii=False))
                return 1
            print(res.model_dump_json(indent=2))
            return 0

        if args.command == "supersede":
            res = engine.supersede_memory(
                old_memory_id=args.old_memory_id,
                new_title=args.title,
                new_content=args.content,
                reason=args.reason,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0

        if args.command == "search":
            res = engine.query_graph(
                query=args.query,
                project_id=args.project,
                depth=args.depth,
                include_superseded=args.include_superseded,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0

        if args.command == "hydrate":
            res = engine.hydrate_pointer(args.pointer_id, context_lines=args.context)
            print(res.model_dump_json(indent=2))
            return 0

        if args.command == "ingest":
            from focal_mem.dreamer import FocalDreamer

            dreamer = FocalDreamer(engine)
            text = (args.text or "").strip()
            source_uri: str | None = None
            start_line: int | None = None
            end_line: int | None = None
            title_hint = ""

            if args.file:
                raw_f = Path(args.file)
                target = raw_f.resolve() if raw_f.is_absolute() else (base_dir / raw_f).resolve()
                if not target.is_file():
                    print(json.dumps({"error": f"目标文件不存在: {target}"}, ensure_ascii=False))
                    return 1
                content_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                text = "\n".join(content_lines).strip()
                if not text:
                    print(json.dumps({"error": f"目标文件为空，未入队: {target}"}, ensure_ascii=False))
                    return 1
                try:
                    source_uri = target.relative_to(base_dir).as_posix()
                except ValueError:
                    source_uri = str(target)
                start_line = 1
                end_line = max(1, len(content_lines))
                title_hint = target.stem

            if not text:
                print(json.dumps({"error": "必须提供非空的 --file 或 --text"}, ensure_ascii=False))
                return 1

            task = dreamer.enqueue_observation(
                text=text,
                project_id=args.project,
                source_uri=source_uri,
                start_line=start_line,
                end_line=end_line,
                title_hint=title_hint,
            )
            out: dict[str, object] = {"enqueued": task.model_dump()}
            if args.run:
                out["dream_report"] = dreamer.run_cycle(project_id=args.project)
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0

        if args.command == "dream":
            from focal_mem.dreamer import FocalDreamer

            dreamer = FocalDreamer(engine)
            report = dreamer.run_cycle(project_id=args.project)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

        if args.command == "export":
            if args.format == "json":
                pack = engine.bootstrap(project_id=args.project, task_hint=args.task, l2_limit=15)
                print(json.dumps(pack, ensure_ascii=False, indent=2))
            else:
                print(engine.export_snapshot(project_id=args.project, task_hint=args.task))
            return 0

        if args.command == "hook":
            payload = _read_stdin_json()
            if args.event == "session-start":
                pack = engine.bootstrap(project_id=args.project, l2_limit=8)
                has_data = any(
                    pack.get(k)
                    for k in ("l1_pinned", "open_conflicts", "l2_gist", "superseded_guardrails")
                )
                if not has_data:
                    print("{}")
                    return 0
                snapshot = engine.format_snapshot_from_pack(pack)
                print(
                    json.dumps(
                        {"injectSteps": [{"systemMessage": {"systemMessage": snapshot}}]},
                        ensure_ascii=False,
                    )
                )
                return 0

            if args.event == "stop":
                from focal_mem.dreamer import FocalDreamer

                term_reason = str(payload.get("terminationReason") or "").upper()
                if term_reason in {"USER_CANCELED", "ERROR"}:
                    print(json.dumps({"decision": "allow"}))
                    return 0

                raw_input = payload.get("lastUserInput")
                last_input = raw_input.strip() if isinstance(raw_input, str) else ""
                transcript_path = payload.get("transcriptPath")
                conv_id = str(payload.get("conversationId") or "default")

                dialogue_slice = ""
                if isinstance(transcript_path, str) and transcript_path.strip():
                    cursor_file = db_path.parent / "hook_cursors.json"
                    dialogue_slice = _extract_transcript_dialogue(transcript_path, cursor_file, conv_id)

                snippet = "\n".join(part for part in (last_input, dialogue_slice) if part).strip()
                if snippet:
                    dreamer = FocalDreamer(engine)
                    dreamer.enqueue_observation(
                        text=snippet,
                        project_id=args.project,
                        title_hint=f"会话切片: {last_input[:24]}" if last_input else "会话增量切片",
                    )
                print(json.dumps({"decision": "allow"}))
                return 0

    except (ValueError, FileNotFoundError, OSError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 1

    return 1
