"""Project-local Codex Hook configuration."""

from __future__ import annotations

import base64
import json
import os
import shlex
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

from focal_mem.workspace import _storage_stat

_EVENTS = {
    "SessionStart": "session-start",
    "PostCompact": "post-compact",
    "PreCompact": "pre-compact",
    "Stop": "stop",
}
_MARKER_PATH = Path(".focal/codex-hooks.json")
_MARKER = {"version": 1, "enabled": True}


def _read_project_json(path: Path) -> dict[str, Any] | None:
    parent = _storage_stat(path.parent)
    if parent is None:
        return None
    if not stat.S_ISDIR(parent.st_mode):
        raise ValueError(f"配置文件的父路径不是目录: {path}")
    info = _storage_stat(path)
    if info is None:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"配置路径不是普通文件: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"配置文件不是有效 JSON，已保留: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"配置文件根节点必须是 JSON 对象: {path}")
    return data


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(exist_ok=True)
    info = _storage_stat(path)
    staging_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as temporary:
            staging_path = Path(temporary.name)
            json.dump(data, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        if info is not None:
            staging_path.chmod(stat.S_IMODE(info.st_mode))
        os.replace(staging_path, path)
    finally:
        if staging_path is not None:
            staging_path.unlink(missing_ok=True)


def _run_hook(encoded_args: str) -> None:
    """Invoke the CLI with the original JSON input on stdin."""
    root, args = json.loads(base64.b64decode(encoded_args))
    if root is None:
        cwd = Path.cwd().resolve()
        root = next((str(p) for p in (cwd, *cwd.parents) if (p / _MARKER_PATH).is_file()), None)
        if root is None:
            print("{}")
            return

    from focal_mem.cli import main

    raise SystemExit(main(["--workspace", root, *args]))


def _hook_entry(event: str, workspace: Path, project_id: str, portable: bool) -> dict[str, Any]:
    args = ["--project", project_id, "hook", _EVENTS[event], "--client", "codex"]
    root = None if portable else str(workspace)
    encoded_args = base64.b64encode(json.dumps([root, args]).encode()).decode("ascii")
    runner = f"from focal_mem.adapters.codex import _run_hook; _run_hook('{encoded_args}')"
    posix_args = (
        ["python3", "-c", runner]
        if portable else [sys.executable, "-m", "focal_mem", "--workspace", str(workspace), *args]
    )

    # Codex may launch through cmd.exe. Encode the PowerShell program so shell expansion
    # cannot change workspace paths containing spaces, Unicode or % signs.
    python = ("python" if portable else sys.executable).replace("'", "''")
    windows_runner = runner.replace("'", "''")
    powershell = (
        "$ProgressPreference = 'SilentlyContinue'; "
        "$utf8 = New-Object System.Text.UTF8Encoding($false); "
        "[Console]::InputEncoding = $utf8; [Console]::OutputEncoding = $utf8; $OutputEncoding = $utf8; "
        "$env:PYTHONUTF8 = '1'; "
        f"$inputJson = [Console]::In.ReadToEnd(); $inputJson | & '{python}' -c '{windows_runner}'; "
        "exit $LASTEXITCODE"
    )
    windows_command = base64.b64encode(powershell.encode("utf-16le")).decode("ascii")
    return {
        "type": "command",
        "command": shlex.join(posix_args),
        "commandWindows": f"powershell.exe -NoLogo -NoProfile -NonInteractive -EncodedCommand {windows_command}",
        "timeout": 10,
        "statusMessage": f"FocalMem · {event}",
    }


def _is_managed(hook: dict[str, Any], event: str) -> bool:
    command = hook.get("command")
    return (
        hook.get("type") == "command"
        and hook.get("statusMessage") == f"FocalMem · {event}"
        and isinstance(command, str)
        and (
            ("-m focal_mem" in command and " --client codex" in command)
            or "from focal_mem.adapters.codex import _run_hook" in command
        )
    )


def install_codex_hooks(
    workspace: Path, *, portable: bool = False, preview: bool = False, uninstall: bool = False,
    project_id: str = "default",
) -> dict[str, Any]:
    """Preview, merge or remove this project's managed Codex Hook entries."""
    workspace = workspace.resolve(strict=True)
    hook_path = workspace / ".codex" / "hooks.json"
    marker_path = workspace / _MARKER_PATH
    original = _read_project_json(hook_path)
    config = dict(original or {})
    hooks = config.get("hooks", {})
    if not isinstance(hooks, dict):
        raise ValueError(f"配置中的 hooks 必须是 JSON 对象: {hook_path}")
    hook_events = dict(hooks)

    try:
        marker = _read_project_json(marker_path)
    except ValueError:
        if not uninstall:
            raise
        marker = None
    marker_owned = (
        marker is not None and marker.keys() == _MARKER.keys()
        and type(marker["version"]) is int and marker["version"] == _MARKER["version"]
        and isinstance(marker["enabled"], bool)
    )
    if marker is not None and not marker_owned and not uninstall:
        raise ValueError(f"标记文件由其他配置占用，已保留: {marker_path}")

    generated: dict[str, Any] = {}
    for event in _EVENTS:
        groups = hooks.get(event, [])
        if not isinstance(groups, list):
            raise ValueError(f"{event} Hook 配置必须是数组: {hook_path}")
        kept_groups = []
        for group in groups:
            entries = group.get("hooks") if isinstance(group, dict) else None
            if not isinstance(entries, list) or any(not isinstance(hook, dict) for hook in entries):
                raise ValueError(f"{event} Hook 分组格式无效: {hook_path}")
            remaining = [hook for hook in entries if not _is_managed(hook, event)]
            if remaining == entries:
                kept_groups.append(group)
            elif remaining:
                kept_groups.append({**group, "hooks": remaining})

        if not uninstall:
            generated[event] = _hook_entry(event, workspace, project_id, portable)
            kept_groups.append({"hooks": [generated[event]]})
        if kept_groups != groups:
            if kept_groups:
                hook_events[event] = kept_groups
            else:
                hook_events.pop(event, None)

    changes = []
    if hook_events != hooks:
        config["hooks"] = hook_events
        changes.append({"path": str(hook_path), "action": "write"})
    if uninstall and marker_owned:
        changes.append({"path": str(marker_path), "action": "remove"})
    elif not uninstall and marker != _MARKER:
        changes.append({"path": str(marker_path), "action": "write"})

    if not preview:
        if uninstall and marker_owned:
            marker_path.unlink()
        if hook_events != hooks:
            _write_json(hook_path, config)
        if not uninstall and marker != _MARKER:
            _write_json(marker_path, _MARKER)

    result = {
        "generated_files": [] if uninstall else [str(hook_path), str(marker_path)],
        "preview": preview,
        "uninstall": uninstall,
        "changes": changes,
    }
    if preview:
        result["hook_entries"] = generated
    return result
