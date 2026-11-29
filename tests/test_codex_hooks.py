"""Codex lifecycle hooks with synthetic rollout records and local project databases."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from focal_mem.codex_hooks import run_codex_hook
from focal_mem.db import FocalDatabase
from focal_mem.engine import FocalEngine
from focal_mem.models import MemoryTier


def _opt_in(workspace: Path) -> None:
    marker = workspace / ".focal" / "codex-hooks.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text('{"version":1,"enabled":true}', encoding="utf-8")


def _event(workspace: Path, event: str, transcript: Path | None = None) -> dict:
    return {
        "hook_event_name": event,
        "session_id": "session-a",
        "cwd": str(workspace),
        "transcript_path": str(transcript) if transcript else None,
    }


def _record(record_type: str, **payload: object) -> bytes:
    return (json.dumps({"type": record_type, "payload": payload}, ensure_ascii=False) + "\n").encode("utf-8")


def _dialogue(role: str, message: str) -> bytes:
    part_type = "input_text" if role == "user" else "output_text"
    return _record("response_item", type="message", role=role, content=[{"type": part_type, "text": message}])


def test_session_start_restores_only_selected_project_and_leaves_missing_db_uncreated(tmp_path: Path) -> None:
    _opt_in(tmp_path)
    db_path = tmp_path / ".focal" / "focal.db"
    event = dict(_event(tmp_path, "SessionStart"), source="compact")
    assert run_codex_hook(tmp_path, "SessionStart", event) == {}
    assert not db_path.exists()

    engine = FocalEngine(db_path, base_dir=tmp_path)
    engine.commit_memory(title="Selected", content="Selected memory", project_id="one", tier=MemoryTier.L1_PINNED)
    engine.commit_memory(title="Other", content="Other memory", project_id="two", tier=MemoryTier.L1_PINNED)

    restored = run_codex_hook(tmp_path, "SessionStart", event, project_id="one", max_chars=400)
    output = restored["hookSpecificOutput"]
    assert output["hookEventName"] == "SessionStart"
    assert "Selected memory" in output["additionalContext"]
    assert "Other memory" not in output["additionalContext"]
    assert len(output["additionalContext"]) <= 400
    assert run_codex_hook(tmp_path, "PostCompact", _event(tmp_path, "PostCompact"), project_id="one") == {}


def test_capture_requires_opt_in_and_project_bound_transcript(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    sibling = tmp_path / "sibling"
    workspace.mkdir()
    sibling.mkdir()
    transcript = tmp_path / "rollout.jsonl"
    transcript.write_bytes(_record("session_meta", id="session-a", cwd=str(sibling)) + _dialogue("user", "Private elsewhere"))
    db = FocalDatabase(workspace / ".focal" / "focal.db")
    event = _event(workspace, "Stop", transcript)

    assert run_codex_hook(workspace, "Stop", event) == {}
    assert db.list_pending_dream_tasks() == []
    _opt_in(workspace)
    assert run_codex_hook(workspace, "Stop", event) == {}
    assert db.list_pending_dream_tasks() == []

    transcript.write_bytes(
        _record("session_meta", id="session-a", session_id="different", cwd=str(workspace))
        + _dialogue("user", "Local only")
    )
    assert run_codex_hook(workspace, "Stop", dict(event, cwd=str(sibling))) == {}
    assert run_codex_hook(workspace, "Stop", dict(event, session_id="different")) == {}
    assert db.list_pending_dream_tasks() == []


@pytest.mark.parametrize("max_chars", [25, 100])
def test_session_start_keeps_pinned_body_in_tight_budget(tmp_path: Path, max_chars: int) -> None:
    _opt_in(tmp_path)
    engine = FocalEngine(tmp_path / ".focal" / "focal.db", base_dir=tmp_path)
    body = "Keep notes accurately."
    engine.commit_memory(title="PinnedRule", content=body, tier=MemoryTier.L1_PINNED)

    result = run_codex_hook(tmp_path, "SessionStart", _event(tmp_path, "SessionStart"), max_chars=max_chars)
    context = result["hookSpecificOutput"]["additionalContext"]
    assert body in context
    assert len(context) <= max_chars


def test_capture_accepts_removed_historical_directory_but_checks_current_cwd(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    original_cwd = workspace / "old-subdir"
    original_cwd.mkdir()
    original_cwd.rmdir()
    _opt_in(workspace)
    db = FocalDatabase(workspace / ".focal" / "focal.db")
    transcript = tmp_path / "rollout.jsonl"
    transcript.write_bytes(
        _record("session_meta", id="session-a", cwd=str(original_cwd))
        + _record("turn_context", cwd=str(original_cwd))
        + _dialogue("user", "Historical in-project message.")
        + _record("turn_context", cwd=str(workspace))
        + _dialogue("user", "Current in-project message.")
    )

    assert run_codex_hook(workspace, "Stop", _event(original_cwd, "Stop", transcript)) == {}
    assert db.list_pending_dream_tasks() == []
    assert run_codex_hook(workspace, "Stop", _event(workspace, "Stop", transcript)) == {}
    tasks = db.list_pending_dream_tasks()
    assert len(tasks) == 1
    assert "Historical in-project message." in tasks[0].payload["text"]
    assert "Current in-project message." in tasks[0].payload["text"]


def test_capture_does_not_recreate_missing_storage(tmp_path: Path) -> None:
    _opt_in(tmp_path)
    transcript = tmp_path / "rollout.jsonl"
    transcript.write_bytes(_record("session_meta", id="session-a", cwd=str(tmp_path)) + _dialogue("user", "Project note"))
    for event in ("PreCompact", "Stop"):
        assert run_codex_hook(tmp_path, event, _event(tmp_path, event, transcript)) == {}
    assert not (tmp_path / ".focal" / "focal.db").exists()


def test_precompact_and_stop_capture_new_dialogue_once_and_retry_partial_row(tmp_path: Path) -> None:
    _opt_in(tmp_path)
    db = FocalDatabase(tmp_path / ".focal" / "focal.db")
    transcript = tmp_path / "rollout.jsonl"
    next_message = _dialogue("user", "继续整理")
    transcript.write_bytes(
        _record("session_meta", id="session-a", cwd=str(tmp_path))
        + _dialogue("user", "First question")
        + _record("event_msg", type="user_message", message="First question")
        + _dialogue("developer", "Hidden developer context")
        + _dialogue("user", "<environment_context>Private environment</environment_context>")
        + _record("response_item", type="reasoning", content=[{"type": "output_text", "text": "Hidden reasoning"}])
        + _record("response_item", type="function_call_output", output="Hidden tool result")
        + _dialogue("assistant", "First answer")
        + next_message[:-3]
    )

    assert run_codex_hook(tmp_path, "PreCompact", _event(tmp_path, "PreCompact", transcript), project_id="one") == {}
    assert run_codex_hook(tmp_path, "Stop", _event(tmp_path, "Stop", transcript), project_id="one") == {}
    tasks = db.list_pending_dream_tasks("one")
    assert len(tasks) == 1
    assert tasks[0].payload["text"] == "User: First question\nAssistant: First answer"
    assert db.list_pending_dream_tasks("default") == []

    with transcript.open("ab") as file:
        file.write(next_message[-3:])
    run_codex_hook(tmp_path, "Stop", _event(tmp_path, "Stop", transcript), project_id="one")
    tasks = db.list_pending_dream_tasks("one")
    assert len(tasks) == 2
    assert {task.payload["text"] for task in tasks} == {"User: First question\nAssistant: First answer", "User: 继续整理"}


def test_capture_enqueue_failure_rolls_back_cursor_and_concurrent_retry_enqueues_once(
    tmp_path: Path, monkeypatch,
) -> None:
    _opt_in(tmp_path)
    transcript = tmp_path / "rollout.jsonl"
    transcript.write_bytes(_record("session_meta", id="session-a", cwd=str(tmp_path)) + _dialogue("user", "Retry me"))
    db = FocalDatabase(tmp_path / ".focal" / "focal.db")
    enqueue = FocalDatabase.enqueue_dream_task

    def fail_after_insert(self, task, *, conn=None):
        enqueue(self, task, conn=conn)
        raise RuntimeError("forced test failure")

    with monkeypatch.context() as patch:
        patch.setattr(FocalDatabase, "enqueue_dream_task", fail_after_insert)
        assert run_codex_hook(tmp_path, "Stop", _event(tmp_path, "Stop", transcript)) == {}
    assert db.list_pending_dream_tasks() == []

    def capture(event: str) -> None:
        run_codex_hook(tmp_path, event, _event(tmp_path, event, transcript))

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(capture, ["Stop", "PreCompact"]))
    assert [task.payload["text"] for task in db.list_pending_dream_tasks()] == ["User: Retry me"]


@pytest.mark.parametrize("legacy_cursor", [False, True])
def test_capture_keeps_workspace_scope_across_hooks(tmp_path: Path, legacy_cursor: bool) -> None:
    workspace = tmp_path / "project"
    _opt_in(workspace)
    nested = workspace / "nested"
    nested.mkdir()
    external = tmp_path / "another-project"
    external.mkdir()
    transcript = tmp_path / "rollout.jsonl"
    db = FocalDatabase(workspace / ".focal" / "focal.db")
    transcript.write_bytes(
        _record("session_meta", id="session-a", cwd=str(workspace))
        + _record("turn_context", turn_id="one", cwd=str(nested))
        + _dialogue("user", "Project question")
        + _record("turn_context", turn_id="two", cwd=str(external))
        + _dialogue("user", "Other project question")
    )
    run_codex_hook(workspace, "PreCompact", _event(workspace, "PreCompact", transcript))
    assert [task.payload["text"] for task in db.list_pending_dream_tasks()] == ["User: Project question"]
    if legacy_cursor:
        with db.transaction() as conn:
            conn.execute("ALTER TABLE codex_capture_offsets DROP COLUMN in_scope")

    with transcript.open("ab") as file:
        file.write(_dialogue("assistant", "Other project answer"))
    run_codex_hook(workspace, "Stop", _event(workspace, "Stop", transcript))

    with transcript.open("ab") as file:
        file.write(_record("turn_context", turn_id="three", cwd=str(workspace)) + _dialogue("user", "Welcome back"))
    for event in ("Stop", "PreCompact"):
        run_codex_hook(workspace, event, _event(workspace, event, transcript))
    assert [task.payload["text"] for task in db.list_pending_dream_tasks()] == [
        "User: Project question", "User: Welcome back",
    ]
