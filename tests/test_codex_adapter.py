"""Project-local Codex Hook installation regressions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from focal_mem.adapters.codex import install_codex_hooks
from focal_mem.engine import FocalEngine
from focal_mem.models import MemoryTier


def test_codex_preview_install_and_uninstall_preserve_other_hooks(tmp_path: Path) -> None:
    target = tmp_path / ".codex" / "hooks.json"
    marker = tmp_path / ".focal" / "codex-hooks.json"
    existing = {
        "description": "Existing project hooks",
        "hooks": {
            "SessionStart": [{"matcher": "startup", "hooks": [{"type": "command", "command": "echo original"}]}],
            "PostToolUse": [{"hooks": [{"type": "command", "command": "echo existing"}]}],
        },
    }
    target.parent.mkdir()
    target.write_text(json.dumps(existing), encoding="utf-8")
    original_bytes = target.read_bytes()
    proposed = install_codex_hooks(tmp_path, preview=True)
    assert proposed["preview"]
    assert {change["path"] for change in proposed["changes"]} == {str(target), str(marker)}
    assert target.read_bytes() == original_bytes
    assert not marker.parent.exists()
    assert set(proposed["hook_entries"]) == {"SessionStart", "PostCompact", "PreCompact", "Stop"}

    install_codex_hooks(tmp_path)
    first = target.read_bytes()
    installed = json.loads(first)
    assert installed["description"] == existing["description"]
    assert installed["hooks"]["PostToolUse"] == existing["hooks"]["PostToolUse"]
    assert installed["hooks"]["SessionStart"][0] == existing["hooks"]["SessionStart"][0]
    assert "matcher" not in installed["hooks"]["SessionStart"][1]
    assert json.loads(marker.read_bytes()) == {"version": 1, "enabled": True}
    assert install_codex_hooks(tmp_path)["changes"] == []
    assert target.read_bytes() == first

    preview_removal = install_codex_hooks(tmp_path, preview=True, uninstall=True)
    assert preview_removal["uninstall"] and marker.exists()
    install_codex_hooks(tmp_path, uninstall=True)
    assert json.loads(target.read_bytes()) == existing
    assert not marker.exists()
    assert install_codex_hooks(tmp_path, uninstall=True)["changes"] == []


@pytest.mark.parametrize("bad_config", ["invalid JSON", '{"hooks":{"Stop":{}}}', "[]"])
def test_codex_invalid_config_stays_untouched(tmp_path: Path, bad_config: str) -> None:
    target = tmp_path / ".codex" / "hooks.json"
    target.parent.mkdir()
    target.write_text(bad_config, encoding="utf-8")
    with pytest.raises(ValueError, match="hooks.json"):
        install_codex_hooks(tmp_path)
    assert target.read_text(encoding="utf-8") == bad_config
    assert not (tmp_path / ".focal").exists()


def test_codex_uninstall_preserves_unowned_marker(tmp_path: Path) -> None:
    marker = tmp_path / ".focal" / "codex-hooks.json"
    install_codex_hooks(tmp_path)
    marker.write_text('{"version":2,"enabled":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="codex-hooks.json"):
        install_codex_hooks(tmp_path)
    install_codex_hooks(tmp_path, uninstall=True)
    assert marker.read_text(encoding="utf-8") == '{"version":2,"enabled":true}'
    assert json.loads((tmp_path / ".codex" / "hooks.json").read_bytes()) == {"hooks": {}}


@pytest.mark.parametrize("portable", [False, True])
def test_codex_generated_session_start_handles_unicode_stdio_and_nested_cwd(tmp_path: Path, portable: bool) -> None:
    workspace = tmp_path / "项目 ' %LOCALAPPDATA% with spaces"
    nested = workspace / "nested"
    nested.mkdir(parents=True)
    engine = FocalEngine(workspace / ".focal" / "focal.db", base_dir=workspace)
    engine.commit_memory(title="中文约定", content="保留这条测试记忆", tier=MemoryTier.L1_PINNED)
    config = install_codex_hooks(workspace, preview=True, portable=portable)
    handler = config["hook_entries"]["SessionStart"]
    install_codex_hooks(workspace, portable=portable)
    command = handler["commandWindows"] if os.name == "nt" else handler["command"]
    result = subprocess.run(
        command, cwd=nested, shell=True,
        input=json.dumps({
            "hook_event_name": "SessionStart", "session_id": "test",
            "source": "compact", "cwd": str(nested), "transcript_path": None,
        }, ensure_ascii=False).encode("utf-8"),
        env={**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")},
        capture_output=True, check=False, timeout=15,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "保留这条测试记忆" in json.dumps(json.loads(result.stdout), ensure_ascii=False)
