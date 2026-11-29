"""Phase 3/4 测试：CLI 命令、多客户端非破坏性配置合并与 Hook 契约验证。"""

from __future__ import annotations

import io
import json
from pathlib import Path

from focal_mem.cli import build_parser, main
from focal_mem.engine import FocalEngine


def test_cli_codex_hook_install_preview_runtime_and_uninstall(tmp_path: Path, monkeypatch, capsys) -> None:
    project = tmp_path / "Codex 项目"
    project.mkdir()
    workspace = ["--workspace", str(project)]
    init = [*workspace, "init", "--client", "codex"]
    assert main([*init, "--preview"]) == 0
    capsys.readouterr()
    assert not list(project.iterdir())

    assert main(init) == 0
    capsys.readouterr()
    assert (project / ".codex" / "hooks.json").is_file()
    assert (project / ".focal" / "focal.db").is_file()
    assert main([
        *workspace, "commit", "--title", "Pilot rule", "--content", "Keep the deployment note.",
        "--tier", "L1_PINNED",
    ]) == 0
    capsys.readouterr()

    payload = {"session_id": "pilot", "cwd": str(project), "hook_event_name": "SessionStart", "source": "startup"}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main([*workspace, "hook", "session-start", "--client", "codex"]) == 0
    assert "Pilot rule" in capsys.readouterr().out

    assert main([*init, "--uninstall"]) == 0
    capsys.readouterr()
    assert (project / ".focal" / "focal.db").is_file()
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main([*workspace, "hook", "session-start", "--client", "codex"]) == 0
    assert json.loads(capsys.readouterr().out) == {}


def test_cli_note_export_and_apply(tmp_path: Path, capsys) -> None:
    workspace = ["--workspace", str(tmp_path)]
    notes_file = tmp_path / "edited.md"
    assert main([
        *workspace, "commit", "--title", "Design notes", "--content", "Original pilot body",
    ]) == 0
    memory = json.loads(capsys.readouterr().out)["memory"]
    assert main([*workspace, "note", "export", memory["id"], "--output", str(notes_file)]) == 0
    capsys.readouterr()
    notes_file.write_text(
        notes_file.read_text(encoding="utf-8").replace("Original pilot body", "Updated pilot body"), encoding="utf-8"
    )

    args = [*workspace, "note", "apply", str(notes_file)]
    assert main(args) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["changed"] and not preview["written"]
    assert main([*args, "--write"]) == 0
    assert json.loads(capsys.readouterr().out)["written"]
    assert main([*workspace, "search", "Updated pilot body"]) == 0
    assert json.loads(capsys.readouterr().out)["nodes"][0]["id"] == memory["id"]


def test_cli_note_apply_keeps_existing_schema(tmp_path: Path, capsys) -> None:
    workspace = ["--workspace", str(tmp_path)]
    path = tmp_path / ".focal" / "focal.db"
    engine = FocalEngine(path, base_dir=tmp_path)
    memory = engine.commit_memory(title="Legacy note", content="Original body")["memory"]
    with engine.db.transaction() as conn:
        conn.execute("ALTER TABLE pointers DROP COLUMN tail_anchor")
        conn.execute("PRAGMA user_version = 2")
    original_db = path.read_bytes()

    wrong_file = tmp_path / "invalid.md"
    wrong_file.write_text("Unmanaged Markdown", encoding="utf-8")
    assert main([*workspace, "note", "apply", str(wrong_file), "--write"]) == 1
    assert "error" in json.loads(capsys.readouterr().out)
    assert path.read_bytes() == original_db

    target = tmp_path / "note.md"
    assert main([*workspace, "note", "export", memory["id"], "--output", str(target)]) == 0
    capsys.readouterr()
    target.write_text(target.read_text(encoding="utf-8").replace("Original body", "Updated legacy body"), encoding="utf-8")
    assert main([*workspace, "note", "apply", str(target), "--write"]) == 0
    assert json.loads(capsys.readouterr().out)["written"]
    assert engine.db.get_memory(memory["id"]).content == "Updated legacy body"
    with engine.db.connect(read_only=True) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2


def test_cli_hydrate_and_export_accept_output_limits(tmp_path: Path, capsys) -> None:
    workspace = ["--workspace", str(tmp_path)]
    note = tmp_path / "notes.md"
    note.write_text("Before\nTarget source text\nAfter\n", encoding="utf-8")
    assert main([
        *workspace, "commit", "--title", "Output budget", "--content", "A pinned rule. " * 60,
        "--tier", "L1_PINNED", "--file", note.name, "--lines", "2",
    ]) == 0
    memory = json.loads(capsys.readouterr().out)["memory"]

    assert main([
        *workspace, "hydrate", memory["pointers"][0]["id"], "--max-lines", "1", "--max-chars", "20",
    ]) == 0
    excerpt = json.loads(capsys.readouterr().out)
    assert excerpt["content"] == "2: Target source tex"
    assert excerpt["truncated"]

    assert main([*workspace, "export", "--format", "json", "--max-chars", "100"]) == 0
    pack = json.loads(capsys.readouterr().out)
    assert pack["budget"]["max_chars"] == 100
    assert pack["budget"]["used_chars"] <= 100
    assert pack["l1_pinned"][0]["content"].startswith("A pinned rule.")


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
