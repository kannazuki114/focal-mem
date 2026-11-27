"""Phase 3/4 测试：CLI 命令、多客户端非破坏性配置合并与 Hook 契约验证。"""

from __future__ import annotations

import io
import json
from pathlib import Path

from focal_mem.cli import build_parser, main


def test_cli_init_adapters_and_lifecycle_hooks(tmp_path: Path, monkeypatch, capsys) -> None:
    # 预置既有第三方 MCP 配置，验证非破坏性合并不会覆盖原有配置
    existing_mcp = tmp_path / ".mcp.json"
    existing_mcp.write_text(
        json.dumps({"mcpServers": {"third-party": {"command": "echo", "args": ["ok"]}}}, indent=2),
        encoding="utf-8",
    )

    # 1. 一键生成全部客户端适配配置
    rc = main(["--workspace", str(tmp_path), "init", "--client", "all"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert any("plugin.json" in p for p in out["generated_files"])
    assert (tmp_path / ".agents" / "plugins" / "focal-mem" / "hooks.json").exists()
    assert (tmp_path / ".cursor" / "mcp.json").exists()

    merged_mcp = json.loads(existing_mcp.read_text(encoding="utf-8"))
    assert "third-party" in merged_mcp["mcpServers"]
    assert "focal-mem" in merged_mcp["mcpServers"]

    # 验证生成的 MCP 启动参数能被 CLI parser 无错解析（顶层参数在子命令前）
    focal_args = merged_mcp["mcpServers"]["focal-mem"]["args"]
    parsed = build_parser().parse_args(focal_args[2:])
    assert parsed.command == "mcp"

    # 2. 写入一条 L1 铁律（测试参数放在子命令之后也能兼容）
    rc = main(
        [
            "commit",
            "--workspace",
            str(tmp_path),
            "--title",
            "CLI铁律",
            "--content",
            "必须保持跨平台兼容。",
            "--tier",
            "L1_PINNED",
            "--kind",
            "constraint",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    # 3. 验证 session-start hook 输出规范的 injectSteps
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"conversationId": "c1"})))
    rc = main(["--workspace", str(tmp_path), "hook", "session-start"])
    assert rc == 0
    hook_out = json.loads(capsys.readouterr().out)
    assert "injectSteps" in hook_out
    assert "CLI铁律" in hook_out["injectSteps"][0]["systemMessage"]["systemMessage"]

    # 4. 验证 stop hook 极速投递微睡眠队列并返回含 decision 的合法契约
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(json.dumps({"conversationId": "c1", "lastUserInput": "决定后续必须补充中文文档。"})),
    )
    rc = main(["--workspace", str(tmp_path), "hook", "stop"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}

    # 5. 验证 dream 命令成功消化刚入队的观察事件
    rc = main(["--workspace", str(tmp_path), "dream"])
    assert rc == 0
    dream_out = json.loads(capsys.readouterr().out)
    assert dream_out["tasks_processed"] == 1
    assert dream_out["memories_ingested"] == 1
