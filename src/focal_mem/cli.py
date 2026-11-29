"""FocalMem 跨平台 CLI 命令行工具与 Hook 生命周期胶水（按需延迟加载重型模块）。"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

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
    from focal_mem.workspace import assert_storage_path_safe

    raw_ws = workspace or os.environ.get("FOCAL_MEM_WORKSPACE") or "."
    base_dir = Path(raw_ws).resolve()
    raw_db = db or os.environ.get("FOCAL_MEM_DB")
    db_path = Path(os.path.abspath(base_dir / (raw_db or ".focal/focal.db")))
    assert_storage_path_safe(base_dir, db_path)
    return base_dir, db_path


def _get_engine(workspace: str | None, db: str | None):
    from focal_mem.engine import FocalEngine

    base_dir, db_path = _resolve_paths(workspace, db)
    return base_dir, db_path, FocalEngine(db_path, base_dir=base_dir)


def _try_get_existing_engine(
    workspace: str | None, db: str | None, *, read_only: bool = False, upgrade_on_open: bool = True
):
    from focal_mem.engine import FocalEngine

    base_dir, db_path = _resolve_paths(workspace, db)
    if not db_path.is_file():
        return base_dir, db_path, None
    return base_dir, db_path, FocalEngine(
        db_path, base_dir=base_dir, create_if_missing=False, read_only=read_only, upgrade_on_open=upgrade_on_open
    )


def _default_global_legacy_db() -> Path:
    return Path.home() / ".gemini" / "config" / "plugins" / "focal-mem" / "data" / "focal.db"


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError("请输入正整数") from None
    if value < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return value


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
        raw = sys.stdin.read().lstrip("\ufeff").strip()
        if not raw:
            return {}
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


_SKIP_STEP_MARKERS = (
    "TOOL",
    "FUNCTION",
    "SYSTEM",
    "DEVELOPER",
    "CALL",
    "THINKING",
    "SIGNATURE",
    "REASONING",
)
_TEXT_CONTAINER_KEYS = ("text", "content", "message", "userInput", "response", "parts", "delta", "payload")


def _extract_nested_texts(node: Any, *, depth: int = 0) -> list[str]:
    """递归提取嵌套 JSONL 消息树中的自然语言片段，自动忽略工具调用与推理签名块。"""
    if depth > 8:
        return []
    if isinstance(node, str):
        cleaned = node.strip()
        return [cleaned[:500]] if cleaned else []
    if isinstance(node, list):
        out: list[str] = []
        for item in node:
            out.extend(_extract_nested_texts(item, depth=depth + 1))
        return out
    if isinstance(node, dict):
        step_meta = f"{node.get('type') or ''} {node.get('role') or ''}".upper()
        if any(skip in step_meta for skip in _SKIP_STEP_MARKERS):
            return []
        collected: list[str] = []
        for key in _TEXT_CONTAINER_KEYS:
            if key in node:
                collected.extend(_extract_nested_texts(node[key], depth=depth + 1))
        return collected
    return []


@contextmanager
def _cursor_file_lock(lock_path: Path) -> Iterator[None]:
    """为 hook_cursors.json 的读-改-写提供跨平台排他文件锁，防止多会话并发覆盖。"""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_fh:
        if os.name == "nt":
            import msvcrt

            deadline = time.monotonic() + 5.0
            # CRT 允许锁定 EOF 之后的字节，因此锁文件可以保持为空。
            while True:
                lock_fh.seek(0)
                try:
                    msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.02)
            try:
                yield
            finally:
                lock_fh.seek(0)
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _load_transcript_cursors(cursor_file: Path) -> tuple[dict[str, int], tuple[int, int, int, int] | None]:
    """读取现有游标。该读取和原子替换使用同一把锁。"""
    try:
        with cursor_file.open(encoding="utf-8") as source:
            stat = os.fstat(source.fileno())
            identity = (stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns)
            try:
                loaded = json.load(source)
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {}, identity
    except FileNotFoundError:
        return {}, None
    if not isinstance(loaded, dict):
        return {}, identity
    return {key: value for key, value in loaded.items() if type(value) is int}, identity


def _prepare_transcript_dialogue(
    transcript_path: str,
    cursor_file: Path,
    conv_id: str,
) -> tuple[str, Callable[[], None], bool]:
    """增量抽取对话自然语言片段并返回延迟游标提交闭包与前进标志。"""
    tpath = Path(transcript_path)
    if not tpath.is_file():
        return "", (lambda: None), False

    lock_path = cursor_file.with_name(f".{cursor_file.name}.lock")
    cursors: dict[str, int] = {}
    cursor_identity = None
    if conv_id:
        with _cursor_file_lock(lock_path):
            cursors, cursor_identity = _load_transcript_cursors(cursor_file)

    resolved_transcript = os.path.normcase(str(tpath.resolve()))
    path_digest = hashlib.sha1(resolved_transcript.encode("utf-8")).hexdigest()[:8]
    cursor_key = f"{conv_id}|{path_digest}" if conv_id else ""
    recorded_offset = cursors.get(cursor_key, 0)

    with tpath.open("rb") as f:
        snapshot = os.fstat(f.fileno())
        file_size = snapshot.st_size
        reset_offset = recorded_offset < 0 or recorded_offset > file_size
        last_offset = 0 if reset_offset else recorded_offset
        if last_offset == file_size and not reset_offset:
            return "", (lambda: None), False

        # 限制单次最大回溯窗口为 64KB，避免超大文件阻塞 Hook。
        start_offset = max(last_offset, file_size - 65536)
        if start_offset > 0:
            f.seek(start_offset - 1)
            # 仅当切入点前一个字节不是换行符（确实落在了某行中间）时才跳过首段残行
            if f.read(1) != b"\n":
                f.readline(file_size - start_offset)
        else:
            f.seek(0)
        chunk_start = f.tell()
        chunk = f.read(max(0, file_size - chunk_start))
        new_offset = f.tell()

    extracted_lines: list[str] = []
    raw_lines = chunk.split(b"\n")
    for index, raw_line in enumerate(raw_lines):
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            if index == len(raw_lines) - 1:
                # 最后一行可能仍在写入，下次从该行开头重新解析。
                new_offset -= len(raw_line)
            continue
        if not isinstance(obj, dict):
            continue

        # 兼容 Claude Code / Cursor / Codex 等嵌套对话格式：屏蔽工具与推理签名块，递归收集自然语言消息
        fragments = _extract_nested_texts(obj)
        if fragments:
            extracted_lines.append(" ".join(dict.fromkeys(fragments))[:500])

    advanced = new_offset > last_offset or reset_offset
    sample_end = new_offset - chunk_start
    sample = chunk[max(0, sample_end - 128):sample_end]

    def _commit_cursor() -> None:
        if not conv_id or not advanced:
            return
        with _cursor_file_lock(lock_path):
            try:
                with tpath.open("rb") as f:
                    current = os.fstat(f.fileno())
                    if not os.path.samestat(snapshot, current) or current.st_size < new_offset:
                        return
                    f.seek(new_offset - len(sample))
                    if f.read(len(sample)) != sample:
                        return
            except FileNotFoundError:
                return

            latest, latest_identity = _load_transcript_cursors(cursor_file)
            latest_offset = latest.get(cursor_key, 0)
            # 同值偏移可能来自不同批次。仅对仍为原快照或已越过 EOF 的偏移执行重置。
            if (reset_offset and latest_identity == cursor_identity) or latest_offset > current.st_size:
                latest_offset = 0
            next_offset = max(latest_offset, new_offset)
            if latest.get(cursor_key) == next_offset:
                return
            latest[cursor_key] = next_offset
            tmp_file: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=cursor_file.parent,
                    prefix=f".{cursor_file.name}.", suffix=".tmp", delete=False,
                ) as staged:
                    tmp_file = Path(staged.name)
                    json.dump(latest, staged, ensure_ascii=False, indent=2)
                os.replace(tmp_file, cursor_file)
            finally:
                if tmp_file is not None:
                    tmp_file.unlink(missing_ok=True)

    return "\n".join(extracted_lines[-12:]), _commit_cursor, advanced


def _extract_transcript_dialogue(transcript_path: str, cursor_file: Path, conv_id: str) -> str:
    """兼容旧调用签名：立即提交游标并返回抽取片段。"""
    text, commit_cb, _ = _prepare_transcript_dialogue(transcript_path, cursor_file, conv_id)
    commit_cb()
    return text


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
        choices=["antigravity", "claude", "cursor", "generic", "codex", "all"],
        default="generic",
        help="目标 AI 客户端配置类型",
    )
    p_init.add_argument("--portable", action="store_true", help="生成不含本机绝对路径的可移植配置")
    codex_init_mode = p_init.add_mutually_exclusive_group()
    codex_init_mode.add_argument("--preview", action="store_true", help="预览 Codex Hook 配置")
    codex_init_mode.add_argument("--uninstall", action="store_true", help="移除 FocalMem 的 Codex Hook")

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
    p_hyd.add_argument("--max-lines", type=_positive_int, default=200, help="原文输出行数上限")
    p_hyd.add_argument("--max-chars", type=_positive_int, default=12000, help="原文输出字符上限")

    p_ingest = sub.add_parser("ingest", parents=[parent], help="将文件或文本投递到微睡眠队列")
    p_ingest.add_argument("--file", default=None, help="要入队的文本文件")
    p_ingest.add_argument("--text", default=None, help="直接传入观察文本")
    p_ingest.add_argument("--run", action="store_true", help="入队后立即执行一次微睡眠整理")

    sub.add_parser("dream", parents=[parent], help="立即执行一次微睡眠离线整理周期")

    p_exp = sub.add_parser("export", parents=[parent], help="导出纯净交接快照 Markdown")
    p_exp.add_argument("--format", choices=["markdown", "json"], default="markdown", help="导出格式")
    p_exp.add_argument("--snapshot", action="store_true", help="兼容参数：导出交接快照")
    p_exp.add_argument("--task", default="", help="可选当前任务聚焦提示")
    p_exp.add_argument("--max-chars", type=_positive_int, default=8000, help="记忆条目字符预算")

    p_note = sub.add_parser("note", parents=[parent], help="离线编辑单条记忆的 Markdown 正文")
    note_commands = p_note.add_subparsers(dest="note_command", required=True)
    p_note_export = note_commands.add_parser("export", parents=[parent], help="导出活跃记忆")
    p_note_export.add_argument("memory_id")
    p_note_export.add_argument("--output", required=True, type=Path)
    p_note_apply = note_commands.add_parser("apply", parents=[parent], help="预览或应用 Markdown 的正文修改")
    p_note_apply.add_argument("source", type=Path)
    p_note_apply.add_argument("--write", action="store_true", help="校验版本后写回数据库")

    p_mcp = sub.add_parser("mcp", parents=[parent], help="启动标准 stdio MCP Server")
    p_mcp.add_argument(
        "--allow-outside-paths",
        action="store_true",
        help="允许通过绝对路径读写工作区外的原文指针（兼容旧全局模式）",
    )
    p_mcp.add_argument(
        "--workspace-routing",
        action="store_true",
        help="开启全局动态工作区路由（按调用参数 workspace_path 将库自动落盘到各自项目 .focal/focal.db）",
    )
    p_mcp.add_argument(
        "--allowed-roots",
        default=None,
        help="可选：以系统路径分隔符分隔的允许项目父目录白名单",
    )

    p_list_legacy = sub.add_parser("list-legacy", parents=[parent], help="只读查看旧版全局中央库中的历史项目清单")
    p_list_legacy.add_argument("--from-db", default=None, help="旧全局数据库路径（默认探测全球插件 data/focal.db）")

    p_mig = sub.add_parser("migrate-legacy", parents=[parent], help="将旧全局库中的单项目完整迁回该项目私有 .focal/focal.db")
    p_mig.add_argument("--from-db", default=None, help="旧全局数据库路径（默认探测全局插件 data/focal.db）")
    p_mig.add_argument("--legacy-project", default=None, help="旧库中的 project_id（留空时按当前 --workspace 自动推导）")
    p_mig.add_argument("--legacy-base-dir", default=None, help="旧相对指针的根目录（省略时按目标工作区解析）")
    p_mig.add_argument("--target-project", default="default", help="迁入本地库后的命名空间（默认 default）")

    p_hook = sub.add_parser("hook", parents=[parent], help="处理客户端生命周期 Hook（从 stdin 读 JSON）")
    p_hook.add_argument("event", choices=["session-start", "pre-compact", "post-compact", "stop"])
    p_hook.add_argument("--client", choices=["antigravity", "codex"], default="antigravity")
    p_hook.add_argument("--max-chars", type=_positive_int, default=8000, help="恢复记忆时的字符预算")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "init" and (args.preview or args.uninstall) and args.client != "codex":
        parser.error("--preview 和 --uninstall 仅适用于 init --client codex")
    if args.command == "hook" and args.client != "codex" and args.event in {"pre-compact", "post-compact"}:
        parser.error("压缩事件需要 hook --client codex")

    # mcp 与 legacy 分支优先于 _get_engine，保证环境变量生效且不副作用建库
    if args.command == "mcp":
        from focal_mem.mcp_server import run_stdio_server

        roots = (
            [r.strip() for r in str(args.allowed_roots).split(os.pathsep) if r.strip()]
            if args.allowed_roots
            else None
        )
        run_stdio_server(
            workspace_dir=args.workspace,
            db_path=args.db,
            allow_outside_paths=True if args.allow_outside_paths else None,
            workspace_routing=True if args.workspace_routing else None,
            allowed_roots=roots,
        )
        return 0

    try:
        if args.command == "init" and args.client == "codex":
            from focal_mem.adapters.codex import install_codex_hooks

            base_dir, db_path = _resolve_paths(args.workspace, args.db)
            if db_path != base_dir / ".focal" / "focal.db":
                raise ValueError("Codex Hook 使用项目内的 .focal/focal.db")
            options = {"portable": args.portable, "project_id": args.project}
            if args.uninstall:
                result = install_codex_hooks(base_dir, uninstall=True, **options)
            else:
                result = install_codex_hooks(base_dir, preview=True, **options)
                if not args.preview:
                    _get_engine(str(base_dir), str(db_path))
                    result = install_codex_hooks(base_dir, **options)
            print(json.dumps({"db_path": str(db_path), **result}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "hook" and args.client == "codex":
            from focal_mem.codex_hooks import run_codex_hook

            payload = _read_stdin_json()
            result = run_codex_hook(
                Path(args.workspace), args.event, payload, project_id=args.project, max_chars=args.max_chars
            ) if args.workspace else {}
            print(json.dumps(result, ensure_ascii=False))
            return 0

        if args.command == "note":
            from focal_mem.notes import apply_note, export_note

            writing = args.note_command == "apply" and args.write
            # 正文编辑兼容旧表，失败或无变更时也不触发独立的 schema 升级。
            base_dir, db_path, engine = _try_get_existing_engine(
                args.workspace, args.db, read_only=not writing, upgrade_on_open=False
            )
            if engine is None:
                raise ValueError(f"项目记忆库不存在: {db_path}")
            if args.note_command == "export":
                result = export_note(engine, args.memory_id, base_dir / args.output, project_id=args.project)
            else:
                result = apply_note(engine, base_dir / args.source, project_id=args.project, write=writing)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "list-legacy":
            from focal_mem.migration import list_legacy_projects

            src_db = Path(args.from_db or args.db or _default_global_legacy_db())
            projects = list_legacy_projects(src_db)
            print(json.dumps({"from_db": str(src_db), "projects": projects}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "migrate-legacy":
            from focal_mem.migration import derive_legacy_project_id, migrate_legacy_project

            ws_raw = args.workspace or os.environ.get("FOCAL_MEM_WORKSPACE") or "."
            ws_dir = Path(ws_raw).resolve()
            src_db = Path(args.from_db or args.db or _default_global_legacy_db())
            legacy_pid = args.legacy_project or derive_legacy_project_id(ws_dir)
            rep = migrate_legacy_project(
                src_db,
                legacy_pid,
                ws_dir,
                target_project_id=args.target_project,
                legacy_base_dir=args.legacy_base_dir,
            )
            print(json.dumps(rep, ensure_ascii=False, indent=2))
            return 0

        if args.command == "commit":
            from focal_mem.db import publish_staged_database, staged_database_path
            from focal_mem.engine import FocalEngine, prepare_commit_payload

            base_dir, db_path = _resolve_paths(args.workspace, args.db)
            s_line, e_line = _parse_line_range(args.lines)
            tags = [t.strip() for t in args.tags.split(",") if t.strip()]
            commit_kwargs: dict[str, Any] = {
                "title": args.title,
                "content": args.content,
                "project_id": args.project,
                "tier": MemoryTier(args.tier),
                "kind": MemoryKind(args.kind),
                "tags": tags,
                "surprise_score": args.surprise,
                "file_path": args.file,
                "start_line": s_line,
                "end_line": e_line,
                "parent_id": args.parent,
                "relation": EdgeRelation(args.relation),
            }

            if db_path.is_file():
                res = FocalEngine(db_path, base_dir=base_dir, create_if_missing=False).commit_memory(**commit_kwargs)
            else:
                prepare_commit_payload(
                    title=commit_kwargs["title"],
                    content=commit_kwargs["content"],
                    project_id=commit_kwargs["project_id"],
                    tier=commit_kwargs["tier"],
                    kind=commit_kwargs["kind"],
                    tags=commit_kwargs["tags"],
                    surprise_score=commit_kwargs["surprise_score"],
                    file_path=commit_kwargs["file_path"],
                    start_line=commit_kwargs["start_line"],
                    end_line=commit_kwargs["end_line"],
                    base_dir=base_dir,
                )
                if args.parent:
                    raise ValueError(f"父记忆节点不存在: {args.parent}")
                published = False
                with staged_database_path(base_dir, db_path) as stage_db:
                    stage_engine = FocalEngine(stage_db, base_dir=base_dir, create_if_missing=True)
                    res = stage_engine.commit_memory(**commit_kwargs)
                    try:
                        publish_staged_database(stage_engine.db, base_dir, db_path)
                        published = True
                    except FileExistsError:
                        published = False
                if not published:
                    res = FocalEngine(db_path, base_dir=base_dir, create_if_missing=False).commit_memory(
                        **commit_kwargs
                    )

            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0

        if args.command == "ingest":
            from focal_mem.db import publish_staged_database, staged_database_path
            from focal_mem.dreamer import FocalDreamer, chunk_file_for_ingest
            from focal_mem.engine import FocalEngine

            base_dir, db_path = _resolve_paths(args.workspace, args.db)
            items_to_enqueue: list[dict[str, Any]] = []
            if args.file:
                raw_f = Path(args.file)
                target = raw_f.resolve() if raw_f.is_absolute() else (base_dir / raw_f).resolve()
                if not target.is_file():
                    print(json.dumps({"error": f"目标文件不存在: {target}"}, ensure_ascii=False))
                    return 1
                items_to_enqueue = chunk_file_for_ingest(target, base_dir)
            else:
                text = (args.text or "").strip()
                if not text:
                    print(json.dumps({"error": "必须提供非空的 --file 或 --text"}, ensure_ascii=False))
                    return 1
                items_to_enqueue = [
                    {
                        "text": text,
                        "source_uri": None,
                        "start_line": None,
                        "end_line": None,
                        "title_hint": "",
                    }
                ]

            def _run_ingest(target_engine: FocalEngine) -> dict[str, object]:
                dreamer = FocalDreamer(target_engine)
                tasks_enqueued: list[dict[str, Any]] = []
                with target_engine.db.transaction() as tx_conn:
                    for item in items_to_enqueue:
                        task = dreamer.enqueue_observation(
                            text=item["text"],
                            project_id=args.project,
                            source_uri=item["source_uri"],
                            start_line=item["start_line"],
                            end_line=item["end_line"],
                            title_hint=item["title_hint"],
                            conn=tx_conn,
                        )
                        tasks_enqueued.append(task.model_dump())
                payload_out: dict[str, object] = {
                    "enqueued": tasks_enqueued[0] if len(tasks_enqueued) == 1 else tasks_enqueued,
                    "chunks_enqueued": len(tasks_enqueued),
                }
                if args.run:
                    payload_out["dream_report"] = dreamer.run_cycle(project_id=args.project)
                return payload_out

            if db_path.is_file():
                out = _run_ingest(FocalEngine(db_path, base_dir=base_dir, create_if_missing=False))
            else:
                published = False
                with staged_database_path(base_dir, db_path) as stage_db:
                    stage_engine = FocalEngine(stage_db, base_dir=base_dir, create_if_missing=True)
                    out = _run_ingest(stage_engine)
                    try:
                        publish_staged_database(stage_engine.db, base_dir, db_path)
                        published = True
                    except FileExistsError:
                        published = False
                if not published:
                    out = _run_ingest(FocalEngine(db_path, base_dir=base_dir, create_if_missing=False))

            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0

        # 纯读、整理及依赖既有记录的变更命令若目标库尚不存在，绝不副作用建空库
        if args.command in {
            "status",
            "search",
            "hydrate",
            "dream",
            "export",
            "hook",
            "pin",
            "forget",
            "supersede",
        }:
            hook_payload: dict[str, Any] | None = None
            target_workspace = args.workspace
            if args.command == "hook":
                hook_payload = _read_stdin_json()
                has_explicit_target = bool(
                    args.workspace
                    or args.db
                    or os.environ.get("FOCAL_MEM_WORKSPACE")
                    or os.environ.get("FOCAL_MEM_DB")
                )
                if not has_explicit_target:
                    from focal_mem.workspace import parse_allowed_roots_env, select_hook_workspace

                    selected_ws, _ = select_hook_workspace(
                        hook_payload, allowed_roots=parse_allowed_roots_env()
                    )
                    if selected_ws is None:
                        print(json.dumps({"decision": "allow"}) if args.event == "stop" else "{}")
                        return 0
                    target_workspace = str(selected_ws)

            read_only = args.command in {"export", "search", "status"} or (
                args.command == "hook" and args.event == "session-start"
            )
            base_dir, db_path, existing_engine = _try_get_existing_engine(target_workspace, args.db, read_only=read_only)
            if existing_engine is None:
                from focal_mem.dreamer import empty_dream_report
                from focal_mem.engine import FocalEngine, empty_bootstrap_pack, empty_graph_result

                if args.command == "status":
                    print(
                        json.dumps(
                            {
                                "project_id": args.project,
                                "db_path": str(db_path),
                                "counts": {
                                    "l1_pinned": 0,
                                    "l2_gist": 0,
                                    "l3_archive": 0,
                                    "superseded_guardrails": 0,
                                    "open_conflicts": 0,
                                    "pending_dream_tasks": 0,
                                },
                                "open_conflicts": [],
                                "l1_titles": [],
                            },
                            ensure_ascii=False,
                            indent=2,
                        )
                    )
                    return 0
                if args.command == "search":
                    print(
                        json.dumps(
                            empty_graph_result(
                                args.query,
                                depth=args.depth,
                                include_superseded=args.include_superseded,
                            ),
                            ensure_ascii=False,
                            indent=2,
                        )
                    )
                    return 0
                if args.command == "hydrate":
                    print(json.dumps({"error": f"未找到指针: {args.pointer_id}"}, ensure_ascii=False))
                    return 1
                if args.command == "dream":
                    print(json.dumps(empty_dream_report(project_id=args.project), ensure_ascii=False, indent=2))
                    return 0
                if args.command == "export":
                    pack = empty_bootstrap_pack(project_id=args.project, max_chars=args.max_chars)
                    if args.format == "json":
                        print(json.dumps(pack, ensure_ascii=False, indent=2))
                    else:
                        print(FocalEngine.format_snapshot_from_pack(pack))
                    return 0
                if args.command == "hook":
                    print(json.dumps({"decision": "allow"}) if args.event == "stop" else "{}")
                    return 0
                if args.command in {"pin", "forget"}:
                    print(json.dumps({"error": "not_found", "memory_id": args.memory_id}, ensure_ascii=False))
                    return 1
                if args.command == "supersede":
                    if not args.title.strip() or not args.content.strip():
                        raise ValueError("替代记忆的 title 与 content 不可为空")
                    print(json.dumps({"error": f"未找到待废止记忆: {args.old_memory_id}"}, ensure_ascii=False))
                    return 1
            engine = existing_engine
        else:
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
            stat = engine.db.get_project_status(project_id=args.project)
            print(
                json.dumps(
                    {
                        "project_id": args.project,
                        "db_path": str(db_path),
                        "counts": stat["counts"],
                        "open_conflicts": stat["open_conflicts"],
                        "l1_titles": stat["l1_titles"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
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
            res = engine.hydrate_pointer(
                args.pointer_id, context_lines=args.context, max_lines=args.max_lines, max_chars=args.max_chars
            )
            print(res.model_dump_json(indent=2))
            return 0

        if args.command == "dream":
            from focal_mem.dreamer import FocalDreamer

            dreamer = FocalDreamer(engine)
            report = dreamer.run_cycle(project_id=args.project)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

        if args.command == "export":
            if args.format == "json":
                pack = engine.bootstrap(
                    project_id=args.project, task_hint=args.task, l2_limit=15, max_chars=args.max_chars
                )
                print(json.dumps(pack, ensure_ascii=False, indent=2))
            else:
                print(engine.export_snapshot(project_id=args.project, task_hint=args.task, max_chars=args.max_chars))
            return 0

        if args.command == "hook":
            assert hook_payload is not None
            payload = hook_payload
            if args.event == "session-start":
                pack = engine.bootstrap(project_id=args.project, l2_limit=8, max_chars=args.max_chars)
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
                raw_transcript = payload.get("transcriptPath")
                transcript_path = raw_transcript.strip() if isinstance(raw_transcript, str) else ""
                conv_id = str(payload.get("conversationId") or "default")

                dialogue_slice = ""
                commit_cursor: Callable[[], None] = lambda: None
                dialogue_advanced = False
                if transcript_path:
                    transcript_file = Path(transcript_path)
                    # Windows 的仅根路径或盘符相对路径无法相对于所选工作区解释。
                    if transcript_file.is_absolute() or not transcript_file.anchor:
                        resolved_transcript = base_dir / transcript_file
                        cursor_file = db_path.parent / "hook_cursors.json"
                        dialogue_slice, commit_cursor, dialogue_advanced = _prepare_transcript_dialogue(
                            str(resolved_transcript), cursor_file, conv_id
                        )

                snippet = "\n".join(part for part in (last_input, dialogue_slice) if part).strip()
                if snippet:
                    dreamer = FocalDreamer(engine)
                    dreamer.enqueue_observation(
                        text=snippet,
                        project_id=args.project,
                        title_hint=f"会话切片: {last_input[:24]}" if last_input else "会话增量切片",
                    )
                    engine.verify_db_identity()
                    commit_cursor()
                elif dialogue_advanced:
                    # 增量片段全为工具调用或推理块时也推进游标，避免下次重复扫描
                    engine.verify_db_identity()
                    commit_cursor()
                print(json.dumps({"decision": "allow"}))
                return 0

    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 1

    return 1
