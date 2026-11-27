"""多客户端适配生成器：支持非破坏性配置合并、跨平台安全 Hook 包装器与可移植模式。"""

from __future__ import annotations

import json
import os
import shlex
import stat
import sys
from pathlib import Path
from typing import Any

SUPPORTED_CLIENTS = {"antigravity", "claude", "claude-code", "cursor", "generic"}

COMMON_AGENT_GUIDE = """# FocalMem 分层上下文协同规范

本工作区启用了 **FocalMem** 跨平台记忆系统（L1 铁律 / L2 摘要 / L3 原文指针）。请按以下轻量流程配合工作：

1. **开局对焦**：进入新任务或发现上下文缺失时，优先调用 `memory_bootstrap` 拉取 L1 核心铁律、冲突告警与相关 L2 摘要。
2. **先图谱后原文**：需要回忆历史细节时，先调 `graph_query` 获取轻量关系网和指针列表；只有必须核对精确字句或代码行时，才调 `pointer_hydrate` 将原文局部拉回当前上下文。
3. **铁律更新与废案隔离**：当方案被推翻或修改核心设定时，禁止只靠口头覆盖——务必调用 `memory_supersede` 将旧结论标记为废案，防止后续翻旧账。
4. **矛盾告警优先确认**：若 `memory_bootstrap` 顶部出现 `open_conflicts`，在动手修改前先向用户确认真实意图。
"""

CURSOR_MDC_HEADER = """---
description: FocalMem hierarchical context memory workflow rules
alwaysApply: true
---

"""


def _focal_mcp_entry(workspace_dir: Path, db_path: Path, *, portable: bool = False) -> dict[str, Any]:
    """构建标准 MCP 启动条目，保证全局选项位于 mcp 子命令之前。"""
    if portable:
        ws_val = "."
        try:
            db_val = str(db_path.relative_to(workspace_dir).as_posix())
        except ValueError:
            db_val = ".focal/focal.db"
        return {
            "command": "uv",
            "args": ["run", "focal", "--workspace", ws_val, "--db", db_val, "mcp"],
            "env": {
                "FOCAL_MEM_WORKSPACE": ws_val,
                "FOCAL_MEM_DB": db_val,
            },
        }

    return {
        "command": sys.executable,
        "args": [
            "-m",
            "focal_mem",
            "--workspace",
            str(workspace_dir),
            "--db",
            str(db_path),
            "mcp",
        ],
        "env": {
            "FOCAL_MEM_WORKSPACE": str(workspace_dir),
            "FOCAL_MEM_DB": str(db_path),
        },
    }


def _merge_json_file(path: Path, patch: dict[str, Any]) -> Path:
    """非破坏性合并 JSON 配置文件，保留用户原有其他 MCP Server 或 Hook 条目。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if path.exists():
        raw = path.read_text(encoding="utf-8").strip()
        if raw:
            try:
                loaded = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"目标配置文件 {path} 不是合法 JSON，已拒绝覆写以保护原有配置: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ValueError(f"目标配置文件 {path} 根节点必须是 JSON 对象")
            existing = loaded

    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(existing.get(key), dict):
            existing[key] = {**existing[key], **val}
        else:
            existing[key] = val

    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


def _escape_bat_literal(val: str) -> str:
    """在批处理文件中将字面量 % 转义为 %%，防止 cmd.exe 把含 %VAR% 的路径错误展开。"""
    return val.replace("%", "%%")


_HOOK_RUNNER_PY = '''"""Cross-platform FocalMem hook runner (isolates arbitrary UTF-8/% paths from cmd.exe)."""

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print("{}")
        return 0
    event = sys.argv[1]
    here = Path(__file__).resolve().parent
    cfg = json.loads((here / "hook_config.json").read_text(encoding="utf-8"))
    for p in reversed(cfg.get("sys_paths", [])):
        if p and p not in sys.path:
            sys.path.insert(0, p)

    from focal_mem.cli import main as focal_main

    ws = cfg["workspace"]
    db = cfg["db"]
    if cfg.get("portable"):
        ws = str((here / "../../..").resolve())
        db_p = Path(db)
        if not db_p.is_absolute():
            db = str((Path(ws) / db_p).resolve())
    return focal_main(["--workspace", ws, "--db", db, "hook", event])


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _resolve_ascii_python() -> str:
    """优先返回纯 ASCII 的基础 Python 解释器路径，防止 cmd.exe 按系统代码页解析 .bat 乱码。"""
    candidates = [getattr(sys, "_base_executable", ""), sys.executable]
    for cand in candidates:
        if cand and cand.isascii() and Path(cand).exists():
            return cand
    return sys.executable


def _create_hook_wrappers(plugin_dir: Path, workspace_dir: Path, db_path: Path, *, portable: bool) -> list[Path]:
    """生成平台独立启动脚本与 JSON 配置，彻底隔离 cmd.exe 引号剥离、%VAR% 展开及编码代码页问题。"""
    ws_arg = "../../.." if portable else str(workspace_dir)
    if portable:
        try:
            db_arg = str(db_path.relative_to(workspace_dir).as_posix())
        except ValueError:
            db_arg = ".focal/focal.db"
        py_cmd = "python"
        sys_paths: list[str] = []
    else:
        db_arg = str(db_path)
        py_cmd = _resolve_ascii_python()
        pkg_root = str(Path(__file__).resolve().parents[2])
        venv_site = str(Path(sys.prefix) / "Lib" / "site-packages")
        posix_site = str(Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")
        sys_paths = [p for p in (pkg_root, venv_site, posix_site) if Path(p).exists()]

    created: list[Path] = []
    # 0. 纯 ASCII JSON 编码的配置文件与轻量 Python 引导脚本（安全承载任意中文/%/空格路径）
    cfg_path = plugin_dir / "hook_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "portable": portable,
                "workspace": ws_arg,
                "db": db_arg,
                "sys_paths": sys_paths,
            },
            ensure_ascii=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    created.append(cfg_path)

    runner_path = plugin_dir / "run_hook.py"
    runner_path.write_text(_HOOK_RUNNER_PY, encoding="utf-8", newline="\n")
    created.append(runner_path)

    # 1. Windows .bat 脚本（路径参数已放入 hook_config.json，自身保持纯 ASCII 并转义 %）
    bat_path = plugin_dir / "run_hook.bat"
    if portable:
        bat_content = (
            "@echo off\r\n"
            "setlocal\r\n"
            "set \"SCRIPT_DIR=%~dp0\"\r\n"
            f"uv run focal --workspace \"%SCRIPT_DIR%\\..\\..\\..\" --db \"{_escape_bat_literal(db_arg)}\" hook %~1\r\n"
        )
    else:
        bat_content = (
            "@echo off\r\n"
            f"\"{_escape_bat_literal(py_cmd)}\" \"%~dp0run_hook.py\" %~1\r\n"
        )
    bat_path.write_text(bat_content, encoding="utf-8", newline="\n")
    created.append(bat_path)

    # 2. POSIX .sh 脚本（显式 newline='\n' 防止 Windows 下写入 \r\n 破坏 #!/usr/bin/env sh）
    sh_path = plugin_dir / "run_hook.sh"
    if portable:
        sh_content = (
            "#!/usr/bin/env sh\n"
            "SCRIPT_DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
            f"exec uv run focal --workspace \"$SCRIPT_DIR/../../..\" --db {shlex.quote(db_arg)} hook \"$1\"\n"
        )
    else:
        sh_content = (
            "#!/usr/bin/env sh\n"
            "SCRIPT_DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
            f"exec {shlex.quote(py_cmd)} \"$SCRIPT_DIR/run_hook.py\" \"$1\"\n"
        )
    sh_path.write_text(sh_content, encoding="utf-8", newline="\n")
    try:
        mode = sh_path.stat().st_mode
        sh_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass
    created.append(sh_path)
    return created


def generate_client_adapter(
    client: str,
    workspace_dir: Path,
    db_path: Path,
    *,
    portable: bool = False,
) -> list[Path]:
    """根据目标客户端类型生成（或非破坏性合并）配置文件与协同规范。"""
    target = client.lower().strip()
    if target not in SUPPORTED_CLIENTS:
        raise ValueError(f"不支持的客户端类型 {client!r}，可选值: {sorted(SUPPORTED_CLIENTS)}")

    created: list[Path] = []
    mcp_entry = _focal_mcp_entry(workspace_dir, db_path, portable=portable)

    if target == "antigravity":
        plugin_dir = workspace_dir / ".agents" / "plugins" / "focal-mem"
        created.append(
            _merge_json_file(
                plugin_dir / "plugin.json",
                {
                    "name": "focal-mem",
                    "description": "Cross-platform hierarchical context and causal pointer memory plugin.",
                },
            )
        )
        created.append(
            _merge_json_file(
                plugin_dir / "mcp_config.json",
                {"mcpServers": {"focal-mem": mcp_entry}},
            )
        )
        created.extend(_create_hook_wrappers(plugin_dir, workspace_dir, db_path, portable=portable))

        # hooks.json 使用插件目录相对路径，零空格零引号，避开 cmd /c 引号剥离与 sh 注入问题
        hook_cmd_prefix = "run_hook.bat" if os.name == "nt" else "./run_hook.sh"
        created.append(
            _merge_json_file(
                plugin_dir / "hooks.json",
                {
                    "focal-mem-lifecycle": {
                        "SessionStart": [
                            {
                                "type": "command",
                                "command": f"{hook_cmd_prefix} session-start",
                                "timeout": 10,
                            }
                        ],
                        "Stop": [
                            {
                                "type": "command",
                                "command": f"{hook_cmd_prefix} stop",
                                "timeout": 10,
                            }
                        ],
                    }
                },
            )
        )
        created.append(_write_text(plugin_dir / "rules" / "AGENTS.md", COMMON_AGENT_GUIDE))
        return created

    if target in ("claude", "claude-code"):
        created.append(_merge_json_file(workspace_dir / ".mcp.json", {"mcpServers": {"focal-mem": mcp_entry}}))
        created.append(_write_text(workspace_dir / ".focal" / "CLAUDE.focal.md", COMMON_AGENT_GUIDE))
        return created

    if target == "cursor":
        created.append(_merge_json_file(workspace_dir / ".cursor" / "mcp.json", {"mcpServers": {"focal-mem": mcp_entry}}))
        created.append(
            _write_text(workspace_dir / ".cursor" / "rules" / "focal-mem.mdc", CURSOR_MDC_HEADER + COMMON_AGENT_GUIDE)
        )
        return created

    created.append(_merge_json_file(workspace_dir / ".focal" / "mcp.json", {"mcpServers": {"focal-mem": mcp_entry}}))
    created.append(_write_text(workspace_dir / ".focal" / "AGENTS.focal.md", COMMON_AGENT_GUIDE))
    return created
