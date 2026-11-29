"""Workspace routing regressions. All databases and subprocess workspaces are local to tmp_path."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from pathlib import Path

import mcp
import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver.exceptions import ResourceError, ToolError

import focal_mem.mcp_server as routing
from focal_mem import workspace
from focal_mem.cli import main as focal_cli
from focal_mem.db import FocalDatabase
from focal_mem.dreamer import DreamerConfig, FocalDreamer, empty_dream_report
from focal_mem.engine import FocalEngine, empty_bootstrap_pack, empty_graph_result
from focal_mem.mcp_server import _WorkspaceEnginePool, create_mcp_server
from focal_mem.migration import derive_legacy_project_id, migrate_legacy_project
from focal_mem.models import ConflictRecord, EdgeRelation, MemoryTier
from focal_mem.pointer import resolve_uri


def _workspace(parent: Path, name: str) -> Path:
    path = parent / name
    path.mkdir()
    return path


def _db_path(workspace: Path) -> Path:
    return workspace / ".focal" / "focal.db"


def _pool(root: Path, *, size: int = 64) -> _WorkspaceEnginePool:
    return _WorkspaceEnginePool(
        fixed_workspace=None,
        fixed_db=None,
        workspace_routing=True,
        allow_outside_paths=False,
        allowed_roots=[root],
        max_pool_size=size,
    )


def _tool_text(result) -> str:
    return result.content[0].text


NON_COMMIT_CALLS = {
    "memory_bootstrap": {"project_id": "other", "task_hint": "Atlas", "l2_limit": 0, "max_chars": 510},
    "graph_query": {"query": "", "project_id": "other", "depth": 2, "include_superseded": True},
    "pointer_hydrate": {"pointer_id": "missing"},
    "memory_supersede": {"old_memory_id": "missing", "new_title": "updated", "new_content": "new content"},
    "memory_resolve_conflict": {"conflict_id": "missing", "action": "dismissed"},
    "memory_pin": {"memory_id": "missing"},
    "memory_forget": {"memory_id": "missing"},
    "dream_consolidate": {"project_id": "other"},
    "memory_export_snapshot": {"project_id": "other", "task_hint": "Atlas", "max_chars": 501},
}


def test_mcp_workspace_contract_and_exact_empty_results(tmp_path: Path) -> None:
    missing = _workspace(tmp_path, "missing")
    empty = _workspace(tmp_path, "真实 空库 %#")
    fixed = create_mcp_server(workspace_dir=str(missing), workspace_routing=False)
    dynamic = create_mcp_server(workspace_routing=True, allowed_roots=[tmp_path])
    assert list(missing.iterdir()) == list(empty.iterdir()) == []
    FocalEngine(_db_path(empty), base_dir=empty)

    async def outcome(server, name, args):
        try:
            return "ok", _tool_text(await server.call_tool(name, args))
        except ToolError as exc:
            return "error", str(exc)

    async def scenario() -> None:
        calls = {
            **NON_COMMIT_CALLS,
            "memory_commit": {"title": "one", "content": "text"},
            "memory_ingest": {"text": "observation"},
        }
        for server in (fixed, dynamic):
            schemas = {tool.name: tool.input_schema for tool in await server.list_tools()}
            assert set(schemas) == set(calls)
            for schema in schemas.values():
                assert schema["properties"]["workspace_path"]["type"] == "string"
                assert ("workspace_path" in schema.get("required", [])) == (server is dynamic)
        for name, args in calls.items():
            for invalid in ({}, {"workspace_path": "  "}):
                with pytest.raises(ToolError, match="workspace_path"):
                    await dynamic.call_tool(name, {**args, **invalid})
            with pytest.raises(ToolError, match="固定工作区模式"):
                await fixed.call_tool(name, {**args, "workspace_path": str(empty)})

        for name, args in NON_COMMIT_CALLS.items():
            absent = await outcome(dynamic, name, {**args, "workspace_path": str(missing)})
            initialized = await outcome(dynamic, name, {**args, "workspace_path": str(empty)})
            assert absent == initialized, name
            assert await outcome(fixed, name, args) == absent
            if name in {"memory_pin", "memory_forget"}:
                assert absent[0] == "error"
                assert "missing" in absent[1]
            assert list(missing.iterdir()) == []

        for resource in ("focal://l1-pinned", "focal://snapshot/other"):
            assert await fixed.read_resource(resource)
            with pytest.raises(ResourceError, match="workspace_path"):
                await dynamic.read_resource(resource)
        assert list(missing.iterdir()) == []

    asyncio.run(scenario())


@pytest.mark.parametrize("source", ["text", "file"])
def test_memory_ingest_initializes_only_its_target_workspace(tmp_path: Path, source: str) -> None:
    ws = _workspace(tmp_path, "ingest")
    neighbor = _workspace(tmp_path, "untouched")
    if source == "file":
        text = "# Local notes\nKeep each project isolated."
        (ws / "notes.md").write_text(text, encoding="utf-8")
        args = {"file_path": "notes.md"}
        expected_source = {"source_uri": "notes.md", "start_line": 1, "end_line": 2}
    else:
        text = "Keep each project isolated."
        args = {"text": f"\n{text} "}
        expected_source = {"source_uri": None, "start_line": None, "end_line": None}

    server = create_mcp_server(workspace_routing=True, allowed_roots=[tmp_path])
    assert not _db_path(ws).parent.exists()
    result = asyncio.run(server.call_tool("memory_ingest", {"workspace_path": str(ws), **args}))
    report = json.loads(_tool_text(result))
    assert report["chunks_enqueued"] == 1
    db = FocalDatabase(_db_path(ws), create_if_missing=False)
    task, = db.list_pending_dream_tasks()
    assert task.id == report["enqueued"]["id"]
    assert task.payload["text"] == text
    for field, value in expected_source.items():
        assert task.payload[field] == value
    assert not list(neighbor.iterdir())


@pytest.mark.parametrize(
    "source", ["missing", "blank", "absent", "empty_file", "outside", "outside_workspace", "invalid_limit"],
)
def test_invalid_memory_ingest_never_creates_db(tmp_path: Path, source: str) -> None:
    allowed = _workspace(tmp_path, "allowed")
    ws = _workspace(allowed, "project")
    outside = _workspace(tmp_path, "outside")
    outside_file = outside / "notes.md"
    outside_file.write_text("unrelated file", encoding="utf-8")
    (ws / "empty.md").write_text("\n  \n", encoding="utf-8")
    args = {
        "missing": {},
        "blank": {"text": "  ", "file_path": "  "},
        "absent": {"file_path": "absent.md"},
        "empty_file": {"file_path": "empty.md"},
        "outside": {"file_path": str(outside_file), "text": "valid text cannot override the file"},
        "outside_workspace": {"workspace_path": str(outside), "text": "valid observation"},
        "invalid_limit": {"text": "valid observation", "max_tasks": 51},
    }
    server = create_mcp_server(workspace_routing=True, allowed_roots=[allowed], allow_outside_paths=False)
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("memory_ingest", {"workspace_path": str(ws), **args[source]}))
    assert not _db_path(ws).parent.exists()
    assert not _db_path(outside).parent.exists()


@pytest.mark.parametrize("initialized", [False, True])
def test_memory_ingest_rolls_back_partial_file_enqueue(tmp_path: Path, monkeypatch, initialized: bool) -> None:
    ws = _workspace(tmp_path, "project")
    (ws / "notes.md").write_text("# First\n" + "first\n" * 85 + "# Second\nsecond\n", encoding="utf-8")
    db = FocalDatabase(_db_path(ws)) if initialized else None
    original_enqueue = FocalDatabase.enqueue_dream_task
    attempts = 0

    def fail_second(self, task, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise sqlite3.OperationalError("second enqueue failed")
        return original_enqueue(self, task, **kwargs)

    monkeypatch.setattr(FocalDatabase, "enqueue_dream_task", fail_second)
    server = create_mcp_server(workspace_routing=True, allowed_roots=[tmp_path])
    with pytest.raises(ToolError, match="second enqueue failed"):
        asyncio.run(server.call_tool("memory_ingest", {"workspace_path": str(ws), "file_path": "notes.md"}))
    if db is None:
        assert not _db_path(ws).parent.exists()
    else:
        assert db.list_pending_dream_tasks() == []


def test_mcp_ingest_pin_hydrate_forget_and_consolidation_limit(tmp_path: Path, monkeypatch) -> None:
    for key in ("FOCAL_LLM_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    ws = _workspace(tmp_path, "project")
    doc = ws / "notes.md"
    first_section = "\n".join(f"Atlas decision {i} " + "evidence " * 80 for i in range(1, 5))
    doc.write_text(
        f"{first_section}\n\n# Routing\n{'routing ' * 100}\n\n# Indexing\n{'indexing ' * 100}\n",
        encoding="utf-8",
    )
    server = create_mcp_server(workspace_routing=True, allowed_roots=[tmp_path])

    async def call(name, **args):
        result = await server.call_tool(name, {"workspace_path": str(ws), **args})
        return json.loads(_tool_text(result))

    async def scenario() -> None:
        queued = await call("memory_ingest", file_path=doc.name, run_immediately=True, max_tasks=1)
        assert queued["chunks_enqueued"] == 3
        assert queued["dream_report"]["tasks_processed"] == 1
        assert queued["dream_report"]["failed_tasks"] == 0
        db = FocalDatabase(_db_path(ws), create_if_missing=False)
        assert len(db.list_pending_dream_tasks()) == 2
        record, = db.list_memories()
        pointer, = record.pointers
        pinned = await call("memory_pin", memory_id=record.id)
        assert pinned["tier"] == "L1_PINNED"
        assert {item["id"] for item in (await call("memory_bootstrap"))["l1_pinned"]} == {record.id}
        by_lines = await call("pointer_hydrate", pointer_id=pointer.id, context_lines=0, max_lines=2)
        assert by_lines["truncated"] is True
        assert "Atlas decision 2" in by_lines["content"] and "Atlas decision 3" not in by_lines["content"]
        by_chars = await call("pointer_hydrate", pointer_id=pointer.id, context_lines=0, max_chars=60)
        assert by_chars["truncated"] is True
        assert 0 < len(by_chars["content"]) <= 60
        forgotten = await call("memory_forget", memory_id=record.id, reason="superseded notes")
        assert forgotten["status"] == "forgotten"
        assert "superseded notes" in forgotten["content"]
        assert (await call("memory_bootstrap"))["l1_pinned"] == []

        for i in range(13):
            await call("memory_ingest", text=f"Observation number {i} remains for consolidation.")
        for kwargs, expected in [({}, 10), ({"max_tasks": 2}, 2), ({}, 3), ({}, 0)]:
            report = await call("dream_consolidate", **kwargs)
            assert report["tasks_processed"] == expected
            assert report["failed_tasks"] == 0

    asyncio.run(scenario())


def test_mcp_isolates_default_namespace_and_foreign_ids(tmp_path: Path) -> None:
    a = _workspace(tmp_path, "项目 A 100% #")
    b = _workspace(tmp_path, "项目 B")
    for ws, marker in ((a, "Atlas"), (b, "Boreal")):
        (ws / "notes.md").write_text(f"{marker} source", encoding="utf-8")
    server = create_mcp_server(workspace_routing=True, allowed_roots=[tmp_path])

    async def call(name, ws, **args):
        return json.loads(_tool_text(await server.call_tool(name, {"workspace_path": str(ws), **args})))

    async def scenario() -> None:
        common = {"tier": "L1_PINNED", "file_path": "notes.md", "start_line": 1, "end_line": 1}
        atlas = (await call("memory_commit", a, title="Atlas", content="Atlas project", **common))["memory"]
        boreal = (await call("memory_commit", b, title="Boreal", content="Boreal project", **common))["memory"]
        assert atlas["project_id"] == boreal["project_id"] == "default"
        assert atlas["id"] != boreal["id"]
        pointer = atlas["pointers"][0]["id"]
        assert "Atlas source" in str(await call("pointer_hydrate", a, pointer_id=pointer))
        with pytest.raises(ToolError, match="未找到指针"):
            await call("pointer_hydrate", b, pointer_id=pointer)
        with pytest.raises(ToolError, match="未找到待废止记忆"):
            await call("memory_supersede", b, old_memory_id=atlas["id"], new_title="new", new_content="text")
        with pytest.raises(ToolError, match="父记忆节点不存在"):
            await call("memory_commit", b, title="child", content="text", parent_id=atlas["id"])
        db_a = FocalDatabase(_db_path(a), create_if_missing=False)
        conflict = ConflictRecord(project_id="default", pinned_memory_id=atlas["id"], description="test conflict")
        db_a.add_conflict(conflict)
        with pytest.raises(ToolError, match="未找到冲突告警记录"):
            await call("memory_resolve_conflict", b, conflict_id=conflict.id)
        assert (await call("memory_resolve_conflict", a, conflict_id=conflict.id))["ok"] is True
        for ws, own, foreign in ((a, "Atlas", "Boreal"), (b, "Boreal", "Atlas")):
            pack = await call("memory_bootstrap", ws)
            assert own in str(pack) and foreign not in str(pack)
            assert (await call("graph_query", ws, query=foreign))["nodes"] == []
        if os.name == "nt":
            alias = str(a).swapcase().replace("\\", "/") + "/."
            assert (await call("memory_bootstrap", alias)) == (await call("memory_bootstrap", a))

    asyncio.run(scenario())
    assert _db_path(a).is_file() and _db_path(b).is_file()


@pytest.mark.parametrize("failure", ["blank", "pointer", "parent", "transaction", "publish"])
def test_first_commit_failure_leaves_no_db_or_stage(tmp_path: Path, monkeypatch, failure: str) -> None:
    ws = _workspace(tmp_path, "project")
    outside = tmp_path / "outside.md"
    outside.write_text("outside", encoding="utf-8")
    params = {"title": "record", "content": "text", "workspace_path": str(ws)}

    if failure == "blank":
        params["title"] = "  "
    elif failure == "pointer":
        params.update(file_path=str(outside), start_line=1, end_line=1)
    elif failure == "parent":
        params["parent_id"] = "missing"
    elif failure == "transaction":
        insert_memory = FocalDatabase.insert_memory

        def fail_insert(self, memory, *, conn):
            insert_memory(self, memory, conn=conn)
            raise sqlite3.OperationalError("simulated transaction error")

        monkeypatch.setattr(FocalDatabase, "insert_memory", fail_insert)
    elif failure == "publish":
        def fail_link(*args, **kwargs):
            raise PermissionError("simulated publish error")

        monkeypatch.setattr(routing.os, "link", fail_link)

    server = create_mcp_server(workspace_routing=True, allowed_roots=[tmp_path])
    expected = {"blank": "不可为空", "pointer": "路径越界", "parent": "父记忆节点不存在",
                "transaction": "simulated transaction error", "publish": "simulated publish error"}
    with pytest.raises(ToolError, match=expected[failure]):
        asyncio.run(server.call_tool("memory_commit", params))
    assert list(ws.iterdir()) == []


def test_first_publication_is_final_success_boundary(tmp_path: Path, monkeypatch) -> None:
    ws = _workspace(tmp_path, "project")
    original_engine = routing.FocalEngine

    def engine(path, *args, **kwargs):
        if path == _db_path(ws):
            raise RuntimeError("post-publication cache inspection failed")
        return original_engine(path, *args, **kwargs)

    monkeypatch.setattr(routing, "FocalEngine", engine)
    result = _pool(tmp_path).commit_lazy(workspace_path=str(ws), title="first", content="saved once")
    db = original_engine(_db_path(ws), base_dir=ws, create_if_missing=False).db
    assert [record.id for record in db.list_memories()] == [result["memory"]["id"]]
    with db.connect() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_concurrent_thread_first_commits(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, "threads")
    pool = _pool(tmp_path)
    ready = threading.Barrier(2)

    def write(title: str):
        ready.wait(timeout=10)
        return pool.commit_lazy(workspace_path=str(ws), title=title, content=title)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(write, ("thread one", "thread two")))
    with pool.borrow_existing(str(ws)) as entry:
        assert entry is not None
        assert {record.id for record in entry.engine.db.list_memories()} == {r["memory"]["id"] for r in results}
    assert {p.name for p in _db_path(ws).parent.iterdir()} <= {"focal.db", "focal.db-wal", "focal.db-shm"}
    assert pool._path_locks == {}


def test_concurrent_process_first_publication(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, "并发 workspace %#")
    workers = ("writer one", "writer two")
    program = """
import json, os, site, sys, time
from pathlib import Path
for directory in json.loads(os.environ['FOCAL_TEST_SITE_DIRS']):
    site.addsitedir(directory)
from focal_mem.mcp_server import _WorkspaceEnginePool
sync, workspace, title = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
original_link = os.link
def competing_link(src, dst):
    (sync / title).touch()
    deadline = time.monotonic() + 15
    while len(list(sync.glob('writer *'))) != 2:
        if time.monotonic() >= deadline:
            raise RuntimeError('both processes must reach link with independent staged databases')
        time.sleep(0.01)
    original_link(src, dst)
os.link = competing_link
pool = _WorkspaceEnginePool(fixed_workspace=None, fixed_db=None, workspace_routing=True,
    allow_outside_paths=False, allowed_roots=[sync.parent])
print(json.dumps(pool.commit_lazy(workspace_path=workspace, title=title, content=title)))
"""
    sync = _workspace(tmp_path, "sync")
    script = tmp_path / "writer.py"
    script.write_text(program, encoding="utf-8")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
           "TMP": str(tmp_path), "TEMP": str(tmp_path), "TMPDIR": str(tmp_path),
           "PYTHONPATH": str(Path(routing.__file__).resolve().parents[1]),
           "FOCAL_TEST_SITE_DIRS": json.dumps([p for p in sys.path if Path(p).name == "site-packages"
                                              and Path(p).is_dir()])}
    processes = []
    try:
        for title in workers:
            processes.append(subprocess.Popen(
                [sys.executable, "-B", str(script), str(sync), str(ws), title], cwd=tmp_path,
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
            ))
        for process in processes:
            out, err = process.communicate(timeout=35)
            assert process.returncode == 0, err
            assert json.loads(out)["memory"]["title"] in workers
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=5)

    db = FocalEngine(_db_path(ws), base_dir=ws, create_if_missing=False).db
    assert {record.title for record in db.list_memories()} == set(workers)
    with db.connect() as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert list(_db_path(ws).parent.iterdir()) == [_db_path(ws)]


def test_lru_evicts_and_reopens_replaced_db_then_never_recreates_deleted_db(tmp_path: Path) -> None:
    a, b, c = (_workspace(tmp_path, name) for name in ("a", "b", "c"))
    pool = _pool(tmp_path, size=2)
    for ws in (a, b, c):
        pool.commit_lazy(workspace_path=str(ws), title=ws.name, content="original")
    with pool.borrow_existing(str(a)) as a_entry:
        assert a_entry is not None
    with pool.borrow_existing(str(b)) as b_entry:
        assert b_entry is not None
    with pool.borrow_existing(str(a)) as recent_a:
        assert recent_a is a_entry
    with pool.borrow_existing(str(c)) as _:
        assert b_entry.retired and not a_entry.retired
    assert len(pool._entries) == 2

    replacement = tmp_path / "replacement.db"
    FocalEngine(replacement, base_dir=a).commit_memory(title="replacement", content="new database")
    # Close SQLite handles and their WAL sidecars before replacing on Windows.
    with a_entry.engine.db.connect() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    replacement.replace(_db_path(a))
    with pool.borrow_existing(str(a)) as new_entry:
        assert new_entry is not None and new_entry is not a_entry
        assert [record.title for record in new_entry.engine.db.list_memories()] == ["replacement"]
    assert a_entry.retired
    with new_entry.engine.db.connect() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    _db_path(a).unlink()
    with pool.borrow_existing(str(a)) as absent:
        assert absent is None
    assert new_entry.retired and not _db_path(a).exists()
    assert pool._path_locks == {}


def test_first_commit_refuses_orphaned_sqlite_sidecars(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path, "orphan")
    db = _db_path(workspace)
    db.parent.mkdir()
    wal = db.with_name("focal.db-wal")
    wal.write_bytes(b"orphan from earlier DB")
    pool = _pool(tmp_path)
    with pool.borrow_existing(str(workspace)) as entry:
        assert entry is None
    with pytest.raises(ValueError, match="SQLite"):
        pool.commit_lazy(workspace_path=str(workspace), title="first", content="separate database")
    assert list(db.parent.iterdir()) == [wal]
    assert wal.read_bytes() == b"orphan from earlier DB"



@pytest.mark.parametrize(
    "raw_path",
    ["", "  ", "relative", "C:drive-relative", r"\\server\share", "//server/share", "\x00"],
)
def test_workspace_rejects_malformed_path(tmp_path, raw_path):
    with pytest.raises(ValueError):
        workspace.validate_workspace_dir(raw_path, allowed_roots=[tmp_path])


@pytest.mark.parametrize("raw_path", [r"/\server\share", r"\/server\share", r"/\?\C:\local"])
def test_workspace_rejects_mixed_slash_network_and_device_prefix(tmp_path, monkeypatch, raw_path):
    def no_resolve(*args, **kwargs):
        pytest.fail("network/device path reached filesystem resolution")

    monkeypatch.setattr(type(tmp_path), "resolve", no_resolve)
    with pytest.raises(ValueError, match="UNC"):
        workspace.validate_workspace_dir(raw_path, allowed_roots=[tmp_path])


def test_workspace_rejects_forbidden_existing_paths(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    sibling = tmp_path / "allowed-sibling"
    home = allowed / "home"
    credentials = home / ".aws" / "credentials-project"
    system = allowed / "Windows"
    for directory in (sibling, credentials, system):
        directory.mkdir(parents=True)
    project_file = allowed / "file.txt"
    project_file.touch()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("SystemRoot", str(system))
    monkeypatch.setattr(workspace, "_FORBIDDEN_UNIX_DIRS", (str(system),))

    rejected = (home, credentials, system, project_file, allowed / "missing", allowed / ".." / sibling.name)
    for path in rejected:
        with pytest.raises(ValueError):
            workspace.validate_workspace_dir(str(path), allowed_roots=[allowed])
    with pytest.raises(ValueError):
        workspace.validate_workspace_dir(str(allowed), allowed_roots=[])


def test_workspace_aliases_keep_canonical_identity(tmp_path):
    name = "项目 空格%#"
    project = tmp_path / (name if os.name == "nt" else name + " ")
    project.mkdir()
    (project / "inside").mkdir()
    raw = str(project / "inside" / "..")
    if os.name == "nt":
        raw = raw.swapcase().replace("\\", "/")
    resolved = workspace.validate_workspace_dir(raw, allowed_roots=[tmp_path])
    assert workspace.is_same_directory(resolved, project)
    assert workspace.canonical_pool_key(resolved) == workspace.canonical_pool_key(project)
    assert workspace.validate_workspace_dir(str(project), allowed_roots=[tmp_path]) == project.resolve()


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows path comparison semantics")
def test_workspace_case_sensitive_siblings_use_filesystem_identity(tmp_path, monkeypatch):
    lower, upper = tmp_path / "project", tmp_path / "PROJECT"
    lower.mkdir()
    assert lower == upper
    monkeypatch.setattr(os.path, "samefile", lambda a, b: False)
    assert not workspace.is_same_directory(lower, upper)
    assert not workspace.is_same_or_within(lower / "nested", upper)


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows path comparison semantics")
def test_pointer_does_not_cross_case_sensitive_sibling(tmp_path, monkeypatch):
    target = tmp_path / "project" / "note.txt"
    base = tmp_path / "PROJECT"
    # Emulate two existing NTFS directories with distinct case and file IDs.
    monkeypatch.setattr(type(tmp_path), "resolve", lambda path: path)
    monkeypatch.setattr(os.path, "samefile", lambda a, b: False)
    with pytest.raises(ValueError, match="路径越界"):
        resolve_uri(str(target), base)


def test_workspace_checks_network_mount_before_resolution(tmp_path, monkeypatch):
    remote = tmp_path / "network"

    def should_not_stat(*args, **kwargs):
        pytest.fail("network workspace path was resolved before drive screening")

    monkeypatch.setattr(workspace, "_is_remote_windows_drive", lambda path: path == remote)
    monkeypatch.setattr(type(remote), "resolve", should_not_stat)
    with pytest.raises(ValueError):
        workspace.validate_workspace_dir(str(remote), allowed_roots=[tmp_path])


def _link_directory(link, target, tmp_path):
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        result = subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)],
            cwd=tmp_path,
            capture_output=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr


def test_workspace_rejects_storage_links_and_non_directories(tmp_path):
    project = tmp_path / "project"
    target = tmp_path / "other"
    project.mkdir()
    target.mkdir()
    focal = project / ".focal"
    db = focal / "focal.db"
    focal.touch()
    with pytest.raises(ValueError):
        workspace.assert_storage_path_safe(project, db)
    focal.unlink()
    _link_directory(focal, target, tmp_path)
    with pytest.raises(ValueError):
        workspace.assert_storage_path_safe(project, db)
    assert list(target.iterdir()) == []


@pytest.mark.parametrize("dynamic", [True, False])
def test_mcp_refuses_linked_storage_in_both_modes(tmp_path, dynamic):
    project, other = (_workspace(tmp_path, name) for name in ("project", "other"))
    _link_directory(project / ".focal", other, tmp_path)
    server = create_mcp_server(
        workspace_dir=str(project), workspace_routing=dynamic, allowed_roots=[tmp_path],
    )
    args = {"workspace_path": str(project)} if dynamic else {}
    with pytest.raises(ToolError, match="符号链接|Junction|重解析点"):
        asyncio.run(server.call_tool("memory_bootstrap", args))
    with pytest.raises(ToolError, match="符号链接|Junction|重解析点"):
        asyncio.run(server.call_tool("memory_commit", {**args, "title": "record", "content": "text"}))
    assert list(other.iterdir()) == []


def test_workspace_rejects_custom_db_with_linked_ancestor(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    other = tmp_path / "other"
    (other / "storage").mkdir(parents=True)
    pivot = project / "pivot"
    _link_directory(pivot, other, tmp_path)
    with pytest.raises(ValueError):
        workspace.assert_storage_path_safe(project, pivot / "storage" / "custom.db")


def test_workspace_checks_allowlist_after_resolving_directory_alias(tmp_path):
    allowed = tmp_path / "allowed"
    project = allowed / "project"
    other = tmp_path / "other"
    project.mkdir(parents=True)
    other.mkdir()
    alias_inside = tmp_path / "alias-inside"
    alias_outside = allowed / "alias-outside"
    _link_directory(alias_inside, project, tmp_path)
    _link_directory(alias_outside, other, tmp_path)
    assert workspace.validate_workspace_dir(str(alias_inside), allowed_roots=[allowed]) == project.resolve()
    with pytest.raises(ValueError, match="不在允许"):
        workspace.validate_workspace_dir(str(alias_outside), allowed_roots=[allowed])


def test_workspace_rejects_redirected_sensitive_home_directory(tmp_path, monkeypatch):
    home = tmp_path / "home"
    credentials = tmp_path / "credentials"
    home.mkdir()
    credentials.mkdir()
    sensitive = home / ".ssh"
    _link_directory(sensitive, credentials, tmp_path)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    for path in (sensitive, credentials):
        with pytest.raises(ValueError, match="敏感"):
            workspace.validate_workspace_dir(str(path), allowed_roots=[tmp_path])


def test_workspace_storage_fails_closed_on_sidecar_lstat_error(tmp_path, monkeypatch):
    project = tmp_path / "project"
    focal = project / ".focal"
    focal.mkdir(parents=True)
    db = focal / "focal.db"
    real_lstat = os.lstat

    def deny_shm(path, *args, **kwargs):
        if Path(path) == focal / "focal.db-shm":
            raise PermissionError("cannot inspect sidecar")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", deny_shm)
    with pytest.raises(ValueError):
        workspace.assert_storage_path_safe(project, db)


def test_hook_workspace_requires_unambiguous_declared_root(tmp_path):
    project, other, outside = (tmp_path / name for name in ("parent", "other", "outside"))
    nested = project / "nested"
    deep = nested / "deep"
    for path in (deep, other, outside):
        path.mkdir(parents=True)

    def select(roots, cwd=None):
        payload = {"workspacePaths": [str(root) for root in roots]}
        if cwd is not None:
            payload["cwd"] = str(cwd)
        return workspace.select_hook_workspace(payload, allowed_roots=[tmp_path])[0]

    assert select([project]) == project.resolve()
    assert select([], deep) == deep.resolve()
    assert select([project, other], deep) == project.resolve()
    assert select([project, nested], nested) == nested.resolve()
    assert select([project, nested], deep) is None
    assert select([project, other]) is None
    assert select([project], outside) is None
    assert select([project], "relative") is None
    assert select([project, tmp_path / "missing"]) is None
    assert select([project, tmp_path / "missing"], project) == project.resolve()
    assert select([project, tmp_path / "missing"], deep) is None
    assert select([tmp_path / "missing"], deep) is None


@pytest.mark.parametrize("initial_bytes", [b"", b"this is not sqlite"])
@pytest.mark.parametrize("create_if_missing", [True, False])
def test_refuse_to_initialize_invalid_existing_database(
    tmp_path: Path, initial_bytes: bytes, create_if_missing: bool
) -> None:
    database_path = tmp_path / "focal.db"
    database_path.write_bytes(initial_bytes)

    with pytest.raises(ValueError):
        FocalDatabase(database_path, create_if_missing=create_if_missing)

    assert database_path.read_bytes() == initial_bytes
    assert sorted(tmp_path.iterdir()) == [database_path]


def test_missing_database_and_read_only_legacy_open_do_not_initialize(tmp_path: Path) -> None:
    missing = tmp_path / "missing" / "focal.db"
    with pytest.raises(FileNotFoundError):
        FocalDatabase(missing, create_if_missing=False)
    assert not missing.parent.exists()

    path = tmp_path / "legacy.db"
    original = FocalDatabase(path)
    with original.connect() as connection:
        connection.execute("PRAGMA user_version=1;")
    before = path.read_bytes()

    engine = FocalEngine(path, create_if_missing=False, read_only=True)
    assert engine.bootstrap() == empty_bootstrap_pack()
    with pytest.raises((sqlite3.OperationalError, ValueError)):
        engine.commit_memory(title="Denied", content="Read-only legacy database")
    assert path.read_bytes() == before
    with engine.db.connect(read_only=True) as connection:
        assert connection.execute("PRAGMA user_version;").fetchone()[0] == 1


def test_sqlite_uri_special_characters_and_live_wal(tmp_path: Path) -> None:
    path = tmp_path / "中文 空格 %# %20 %23" / "记忆 %#.db"
    writer = FocalEngine(path, base_dir=tmp_path)
    with writer.db.connect() as writer_connection:
        assert writer_connection.execute("PRAGMA journal_mode;").fetchone()[0] == "wal"
        writer_connection.execute("PRAGMA wal_autocheckpoint=0;")
        with writer.db.transaction() as txn:
            writer.commit_memory(title="Committed", content="Visible via WAL", conn=txn)
        assert path.with_name(path.name + "-wal").stat().st_size > 0

        reader = FocalEngine(path, base_dir=tmp_path, create_if_missing=False)
        with reader.db.connect(read_only=True) as snapshot:
            snapshot.execute("BEGIN;")
            assert snapshot.execute("SELECT title FROM memories;").fetchone()[0] == "Committed"
            writer.commit_memory(title="Next", content="Writer remains live")
            assert snapshot.execute("SELECT count(*) FROM memories;").fetchone()[0] == 1
        assert {item.title for item in reader.db.list_memories(project_id="default")} == {"Committed", "Next"}
        reader.commit_memory(title="URI write", content="Opened with mode=rw")
        assert len(writer.db.list_memories(project_id="default")) == 3


def test_missing_helpers_match_real_empty_engine_and_dreamer(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "empty.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))

    for max_chars in (-1, 500, 8000):
        assert engine.bootstrap(project_id="other", max_chars=max_chars, task_hint="未命中") == empty_bootstrap_pack(
            "other", max_chars=max_chars
        )
    for depth in (-1, 0, 1, 2, 3):
        assert engine.query_graph(query="未命中", depth=depth, include_superseded=True) == empty_graph_result(
            "未命中", depth=depth, include_superseded=True
        )
    assert dreamer.run_cycle(project_id="other") == empty_dream_report("other")


def test_dreamer_does_not_write_replacement_after_extraction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "focal.db"
    displaced = tmp_path / "displaced.db"
    replacement = tmp_path / "replacement.db"
    engine = FocalEngine(path, base_dir=tmp_path, create_if_missing=True)
    replacement_engine = FocalEngine(replacement, base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))
    task = dreamer.enqueue_observation(text="Always preserve the original database", project_id="default")
    replacement_engine.db.enqueue_dream_task(task)
    replacement_engine.db.claim_pending_dream_tasks(project_id="default")

    def extract_and_replace(_payload):
        path.rename(displaced)
        replacement.rename(path)
        return [{"title": "Old task", "content": "This belongs to the displaced database"}]

    monkeypatch.setattr(dreamer, "_heuristic_extract", extract_and_replace)
    with pytest.raises(RuntimeError, match="替换"):
        dreamer.run_cycle()

    reopened = FocalEngine(path, base_dir=tmp_path, create_if_missing=False)
    assert reopened.db.list_memories(project_id="default") == []
    with reopened.db.connect(read_only=True) as conn:
        assert conn.execute("SELECT status FROM dream_queue WHERE id=?;", (task.id,)).fetchone()[0] == "processing"


def test_existing_database_handle_rejects_deleted_database(tmp_path: Path) -> None:
    path = tmp_path / "focal.db"
    FocalDatabase(path)
    db = FocalDatabase(path, create_if_missing=False)
    path.unlink()
    with pytest.raises((FileNotFoundError, sqlite3.OperationalError)):
        with db.connect() as connection:
            connection.execute("PRAGMA user_version;")
    assert not path.exists()


_INSTALLED_PLUGIN = Path(r"C:\Users\lenovo\.gemini\config\plugins\focal-mem")
_PROJECT_SRC = Path(__file__).resolve().parent.parent / "src"


def _dynamic_subprocess_env(tmp_path):
    env = {key: val for key, val in os.environ.items() if not key.startswith("FOCAL_MEM_")}
    env.update(
        FOCAL_MEM_ALLOWED_ROOTS=str(tmp_path),
        PYTHONPATH=os.pathsep.join((str(_PROJECT_SRC), str(Path(mcp.__file__).resolve().parent.parent))),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        TMP=str(tmp_path),
        TEMP=str(tmp_path),
        TMPDIR=str(tmp_path),
    )
    return env


def _run_dynamic_cli(tmp_path, *args, payload=None):
    return subprocess.run(
        [sys.executable, "-m", "focal_mem", *map(str, args)],
        cwd=tmp_path,
        env=_dynamic_subprocess_env(tmp_path),
        text=True,
        encoding="utf-8",
        input=json.dumps(payload or {}, ensure_ascii=False),
        capture_output=True,
        timeout=20,
    )


def _legacy_snapshot(db_path):
    return db_path.read_bytes()


def _set_legacy_schema(engine):
    with engine.db.connect() as conn:
        conn.execute("ALTER TABLE pointers DROP COLUMN anchor_offset;")
        conn.execute("ALTER TABLE dream_queue DROP COLUMN attempts;")
        conn.execute("ALTER TABLE dream_queue DROP COLUMN claimed_at;")
        conn.execute("PRAGMA user_version=1;")


def test_dynamic_cli_missing_database_does_not_write(tmp_path):
    ws = tmp_path / "空 项目 % #"
    ws.mkdir()
    transcript = tmp_path / "events.jsonl"
    transcript.write_text('{"role":"user","text":"remember this"}\n', encoding="utf-8")
    calls = (
        (("status",), 0),
        (("search", "missing"), 0),
        (("hydrate", "missing"), 1),
        (("dream",), 0),
        (("export", "--format", "json"), 0),
        (("export",), 0),
        (("hook", "session-start"), 0),
        (("hook", "stop"), 0),
        (("list-legacy", "--from-db", ws / "old" / "focal.db"), 0),
    )
    absent_outputs = []
    for args, expected_status in calls:
        result = _run_dynamic_cli(
            tmp_path, "--workspace", ws, *args,
            payload={"transcriptPath": str(transcript), "lastUserInput": "remember this"},
        )
        assert result.returncode == expected_status, result.stderr or result.stdout
        assert list(ws.iterdir()) == [], (args, result.stdout)
        absent_outputs.append(result.stdout)

    FocalEngine(_db_path(ws), base_dir=ws)
    for (args, expected_status), absent in zip(calls, absent_outputs, strict=True):
        result = _run_dynamic_cli(tmp_path, "--workspace", ws, *args)
        assert result.returncode == expected_status, result.stderr or result.stdout
        assert result.stdout == absent, args


def test_dynamic_stop_cursor_after_queue_success_and_per_transcript(tmp_path, monkeypatch, capsys):
    db = tmp_path / ".focal" / "focal.db"
    engine = FocalEngine(db, base_dir=tmp_path)
    cursor = db.parent / "hook_cursors.json"
    first = tmp_path / "one.jsonl"
    second = tmp_path / "two.jsonl"
    first.write_text('{"role":"user","text":"first text"}\n', encoding="utf-8")
    second.write_text('{"role":"user","text":"second text that is greater in length"}\n', encoding="utf-8")
    focal_args = ["--workspace", str(tmp_path), "hook", "stop"]

    def stop(transcript):
        monkeypatch.setattr(
            sys, "stdin", io.StringIO(json.dumps({"conversationId": "same", "transcriptPath": str(transcript)}))
        )
        rc = focal_cli(focal_args)
        out = json.loads(capsys.readouterr().out)
        return rc, out

    def fail_enqueue(*args, **kwargs):
        raise sqlite3.OperationalError("simulated unavailable queue")

    with monkeypatch.context() as patch:
        patch.setattr(FocalDreamer, "enqueue_observation", fail_enqueue)
        rc, out = stop(first)
        assert rc == 1
        assert "simulated unavailable queue" in out["error"]
    assert not cursor.exists()
    assert engine.db.list_pending_dream_tasks() == []
    assert stop(first) == (0, {"decision": "allow"})
    assert cursor.is_file()
    assert stop(first) == (0, {"decision": "allow"})
    assert stop(second) == (0, {"decision": "allow"})
    assert [task.payload["text"] for task in engine.db.list_pending_dream_tasks()] == [
        "first text", "second text that is greater in length",
    ]


def test_dynamic_stop_cursor_preserves_incomplete_tail(tmp_path, monkeypatch, capsys):
    db = tmp_path / ".focal" / "focal.db"
    engine = FocalEngine(db, base_dir=tmp_path)
    transcript = tmp_path / "partial.jsonl"
    transcript.write_bytes(b'{"role":"user","text":"complete"}\n{"role":"user",')

    def stop():
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"transcriptPath": str(transcript)})))
        assert focal_cli(["--workspace", str(tmp_path), "hook", "stop"]) == 0
        assert json.loads(capsys.readouterr().out) == {"decision": "allow"}

    stop()
    with transcript.open("ab") as out:
        out.write(b'"text":"appended"}\n')
    stop()
    assert [task.payload["text"] for task in engine.db.list_pending_dream_tasks()] == ["complete", "appended"]


@pytest.mark.skipif(not _INSTALLED_PLUGIN.is_dir(), reason="FocalMem 全局插件未安装")
def test_dynamic_global_mcp_real_stdio(tmp_path):
    a = tmp_path / "项目 A % #"
    b = tmp_path / "B"
    a.mkdir()
    b.mkdir()
    config = json.loads((_INSTALLED_PLUGIN / "mcp_config.json").read_text(encoding="utf-8"))
    config_entry = config["mcpServers"]["focal-mem"]
    configured_entry = Path(config_entry["args"][0])
    assert configured_entry.samefile(_INSTALLED_PLUGIN / "global_mcp.py")
    env = _dynamic_subprocess_env(tmp_path) | config_entry["env"]
    env["FOCAL_MEM_DB"] = str(tmp_path / "must-not-use" / "focal.db")

    async def scenario():
        params = StdioServerParameters(
            command=sys.executable, args=[str(configured_entry)], cwd=tmp_path, env=env,
        )
        async with stdio_client(params) as streams:
            async with ClientSession(*streams, read_timeout_seconds=15) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                assert len(tools) == 11
                assert all("workspace_path" in tool.input_schema["required"] for tool in tools)
                assert (await session.call_tool("memory_bootstrap", {})).is_error
                result = await session.call_tool("memory_bootstrap", {"workspace_path": str(a)})
                assert not result.is_error
                assert json.loads(result.content[0].text)["l1_pinned"] == []
                assert not list(a.iterdir()) and not list(b.iterdir())
                committed = await session.call_tool(
                    "memory_commit",
                    {"workspace_path": str(a), "title": "私有记忆", "content": "项目 A 的约束", "tier": "L1_PINNED"},
                )
                assert not committed.is_error, committed
                assert "私有记忆" in (await session.call_tool(
                    "memory_export_snapshot", {"workspace_path": str(a)}
                )).content[0].text
                assert "私有记忆" not in (await session.call_tool(
                    "memory_export_snapshot", {"workspace_path": str(b)}
                )).content[0].text

    asyncio.run(scenario())
    assert (a / ".focal" / "focal.db").is_file()
    assert not list(b.iterdir())
    assert not (tmp_path / "must-not-use").exists()


def test_three_stdio_clients_share_notes_and_pointers_across_processes(tmp_path: Path) -> None:
    project = _workspace(tmp_path, "共享项目 # A")
    isolated = _workspace(tmp_path, "独立项目 B")
    (project / "来源.md").write_text("Cross-client source.\n", encoding="utf-8")
    env = _dynamic_subprocess_env(tmp_path)
    env["FOCAL_MEM_ALLOWED_ROOTS"] = os.pathsep.join(map(str, (project, isolated)))

    async def scenario() -> None:
        async with AsyncExitStack() as stack:
            sessions = []
            for _ in range(3):
                transport = StdioServerParameters(
                    command=sys.executable, args=["-m", "focal_mem", "mcp", "--workspace-routing"],
                    cwd=tmp_path, env=env,
                )
                streams = await stack.enter_async_context(stdio_client(transport))
                session = await stack.enter_async_context(ClientSession(*streams, read_timeout_seconds=15))
                await session.initialize()
                sessions.append(session)

            async def call(session, workspace, name, **args):
                result = await session.call_tool(name, {"workspace_path": str(workspace), **args})
                assert not result.is_error, result.content
                return json.loads(result.content[0].text)

            for number, writer in enumerate(sessions, start=1):
                title = f"Shared decision {number}"
                record = (await call(
                    writer, project, "memory_commit", title=title, content=f"Cross-client rule {number}.",
                    file_path="来源.md", start_line=1, end_line=1,
                ))["memory"]
                pointer_id = record["pointers"][0]["id"]
                for reader in sessions:
                    if reader is writer:
                        continue
                    search = await call(reader, project, "graph_query", query=title)
                    assert any(node["id"] == record["id"] for node in search["nodes"])
                    snippet = await call(
                        reader, project, "pointer_hydrate", pointer_id=pointer_id,
                        context_lines=0, max_lines=1, max_chars=80,
                    )
                    assert snippet["pointer_id"] == pointer_id and "Cross-client source" in snippet["content"]

            unrelated = await call(sessions[0], isolated, "graph_query", query="Shared decision")
            assert unrelated["nodes"] == []
            assert not list(isolated.iterdir())

    asyncio.run(scenario())


@pytest.mark.skipif(os.name != "nt" or not _INSTALLED_PLUGIN.is_dir(), reason="需要 Windows 全局插件")
def test_dynamic_global_bat_read_only_fallback_private_stop_and_ambiguity(tmp_path):
    plugin = tmp_path / "插件 sandbox"
    plugin.mkdir()
    for launcher in ("global_hook.bat", "global_hook.py"):
        shutil.copyfile(_INSTALLED_PLUGIN / launcher, plugin / launcher)
    private = tmp_path / "private"
    fresh = tmp_path / "fresh"
    other = tmp_path / "other"
    for ws in (private, fresh, other):
        ws.mkdir()
    nested = private / "src"
    nested.mkdir()
    local = FocalEngine(private / ".focal" / "focal.db", base_dir=private)
    local.commit_memory(title="私库铁律", content="private", tier=MemoryTier.L1_PINNED)
    central_db = plugin / "data" / "focal.db"
    central = FocalEngine(central_db, base_dir=plugin)
    central.commit_memory(
        title="旧中央库铁律", content="legacy", tier=MemoryTier.L1_PINNED,
        project_id=derive_legacy_project_id(fresh),
    )
    _set_legacy_schema(central)
    original_legacy = _legacy_snapshot(central_db)
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text('{"role":"user","text":"private queue text"}\n', encoding="utf-8")
    env = _dynamic_subprocess_env(tmp_path)
    env["FOCAL_MEM_PYTHON"] = sys.executable

    def hook(event, roots, cwd=None):
        payload = {"workspacePaths": list(map(str, roots)), "transcriptPath": str(transcript)}
        if cwd is not None:
            payload["cwd"] = str(cwd)
        result = subprocess.run(
            [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", "global_hook.bat", event],
            cwd=plugin, env=env, input=json.dumps(payload), text=True,
            encoding="utf-8", capture_output=True, timeout=20,
        )
        assert result.returncode == 0, result.stderr or result.stdout
        return json.loads(result.stdout)

    assert hook("session-start", [private, other]) == {}
    assert hook("stop", [private, other]) == {"decision": "allow"}
    assert local.db.list_pending_dream_tasks() == []
    assert hook("session-start", [private], other) == {}
    assert "私库铁律" in json.dumps(hook("session-start", [private, other], nested), ensure_ascii=False)
    assert hook("stop", [private, other], nested) == {"decision": "allow"}
    assert [task.payload["text"] for task in local.db.list_pending_dream_tasks()] == ["private queue text"]
    assert "旧中央库铁律" in json.dumps(hook("session-start", [fresh]), ensure_ascii=False)
    assert hook("stop", [fresh]) == {"decision": "allow"}
    assert _legacy_snapshot(central_db) == original_legacy
    assert list(fresh.iterdir()) == list(other.iterdir()) == []

    corrupt = _db_path(other)
    corrupt.parent.mkdir()
    corrupt.touch()
    assert hook("session-start", [other]) == {}
    assert hook("stop", [other]) == {"decision": "allow"}
    assert list(corrupt.parent.iterdir()) == [corrupt]
    assert corrupt.stat().st_size == 0


def test_dynamic_cli_legacy_migration_contents_and_refusal(tmp_path):
    ws = tmp_path / "项目 % #"
    ws.mkdir()
    plugin = tmp_path / "legacy"
    central_db = plugin / "data" / "focal.db"
    legacy_id = derive_legacy_project_id(ws)
    inside = ws / "资料 % #.md"
    inside.write_text("project-local evidence\n", encoding="utf-8")
    outside = plugin / inside.name
    outside.parent.mkdir()
    outside.write_text("external evidence\n", encoding="utf-8")
    central = FocalEngine(central_db, base_dir=plugin, allow_outside_paths=True)
    parent = central.commit_memory(
        title="迁移核心", content="legacy migration",
        tier=MemoryTier.L1_PINNED, project_id=legacy_id, file_path=str(inside), start_line=1, end_line=1,
    )["memory"]
    child = central.commit_memory(
        title="迁移依赖", content="legacy dependency", project_id=legacy_id,
        parent_id=parent["id"], relation=EdgeRelation.DEPENDS_ON,
        file_path=outside.name, start_line=1, end_line=1,
    )["memory"]
    # 已明确旧根目录时，已删除的原文件不能重绑到目标工作区的同名文件。
    outside.unlink()
    central.commit_memory(title="排除其他空间", content="exclude this", project_id="unrelated")
    central.db.add_conflict(ConflictRecord(
        project_id=legacy_id, pinned_memory_id=parent["id"], candidate_memory_id=child["id"],
        description="migrate this conflict",
    ))
    task = FocalDreamer(central).enqueue_observation(project_id=legacy_id, text="legacy task")
    _set_legacy_schema(central)
    original = _legacy_snapshot(central_db)

    listed = _run_dynamic_cli(tmp_path, "list-legacy", "--from-db", central_db)
    assert listed.returncode == 0, listed.stderr or listed.stdout
    projects = {p["project_id"]: p for p in json.loads(listed.stdout)["projects"]}
    assert set(projects) == {legacy_id, "unrelated"}
    assert projects[legacy_id]["total_memories"] == 2
    assert projects[legacy_id]["causal_edges"] == projects[legacy_id]["conflicts"] == 1
    assert projects[legacy_id]["dream_queue_tasks"] == 1
    assert _legacy_snapshot(central_db) == original
    assert not (ws / ".focal").exists()

    args = ("--workspace", ws, "migrate-legacy", "--from-db", central_db, "--legacy-base-dir", plugin)
    migrated = _run_dynamic_cli(tmp_path, *args)
    assert migrated.returncode == 0, migrated.stderr or migrated.stdout
    report = json.loads(migrated.stdout)
    assert report["ok"]
    assert report["target_project_id"] == "default"
    assert report["counts"] == {
        "memories": 2, "pointers": 2, "rebased_pointers": 1, "unowned_pointers": 1,
        "causal_edges": 1, "conflicts": 1, "dream_queue_tasks": 1, "fts_indexed": 2,
    }
    assert report["unowned_pointers"][0]["pointer_id"] == child["pointers"][0]["id"]
    target = ws / ".focal" / "focal.db"
    assert list(target.parent.iterdir()) == [target]
    dst = FocalEngine(target, base_dir=ws, create_if_missing=False)
    ptr = dst.db.get_pointer(parent["pointers"][0]["id"])
    assert ptr.uri == inside.name
    assert ptr.anchor_offset == 0
    assert "project-local evidence" in dst.hydrate_pointer(ptr.id).content
    external = dst.db.get_pointer(child["pointers"][0]["id"])
    assert Path(external.uri) == outside
    with pytest.raises(ValueError, match="越界"):
        dst.hydrate_pointer(external.id)
    assert [(q.id, q.attempts, q.claimed_at) for q in dst.db.list_pending_dream_tasks()] == [(task.id, 0, None)]
    with dst.db.connect(read_only=True) as conn:
        for table in ("memories", "conflicts", "causal_edges", "dream_queue"):
            assert [row[0] for row in conn.execute(f"SELECT DISTINCT project_id FROM {table}")] == ["default"]
        assert conn.execute("PRAGMA foreign_key_check;").fetchall() == []
    assert {n["id"] for n in dst.query_graph(query="legacy")["nodes"]} == {parent["id"], child["id"]}
    before_refusal = target.read_bytes()
    refusal = _run_dynamic_cli(tmp_path, *args)
    assert refusal.returncode == 1
    assert "已存在" in json.loads(refusal.stdout)["error"]
    assert target.read_bytes() == before_refusal
    assert _legacy_snapshot(central_db) == original


def test_dynamic_legacy_publish_failure_removes_stage(tmp_path, monkeypatch):
    central = FocalEngine(tmp_path / "legacy.db", base_dir=tmp_path)
    central.commit_memory(title="legacy", content="migration attempt", project_id="project")
    ws = tmp_path / "target"
    ws.mkdir()

    def fail_link(*args):
        raise OSError("simulated publish failure")

    monkeypatch.setattr(os, "link", fail_link)
    with pytest.raises(OSError, match="simulated publish failure"):
        migrate_legacy_project(central.db.db_path, "project", ws)
    assert not list(ws.iterdir())
