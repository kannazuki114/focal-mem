"""Regression coverage for Dreamer ingest and pointer repair."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from focal_mem import pointer
from focal_mem.dreamer import DreamerConfig, FocalDreamer, chunk_file_for_ingest
from focal_mem.engine import FocalEngine
from focal_mem.models import MemoryStatus, MemoryTier


def test_dreamer_prebuilds_one_pointer_per_task_outside_transaction(tmp_path: Path, monkeypatch) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key="test"))
    source = tmp_path / "source.md"
    source.write_text("The original observation.\nThe end of the observation.\n", encoding="utf-8")
    dreamer.enqueue_observation(text="Observation", source_uri=source.name, start_line=1, end_line=2)
    dreamer.enqueue_observation(text="Missing", source_uri="missing.md", start_line=1, end_line=2)
    monkeypatch.setattr(
        dreamer,
        "_call_light_llm",
        lambda text, *_args, **_kwargs: {
            "items": [
                {"title": f"{text} routes", "content": "The North platform closed for repairs.", "kind": "fact"},
                {"title": f"{text} policy", "content": "Students keep their equipment in the lab.", "kind": "decision"},
            ]
        },
    )
    original_transaction = engine.db.transaction
    in_transaction = False

    @contextmanager
    def track_transaction():
        nonlocal in_transaction
        with original_transaction() as conn:
            in_transaction = True
            try:
                yield conn
            finally:
                in_transaction = False

    original_build = pointer.build_pointer
    builds: list[tuple[str, bool]] = []

    def track_build(memory_id, uri, *args, **kwargs):
        builds.append((uri, in_transaction))
        return original_build(memory_id, uri, *args, **kwargs)

    monkeypatch.setattr(engine.db, "transaction", track_transaction)
    monkeypatch.setattr(pointer, "build_pointer", track_build)

    report = dreamer.run_cycle()

    assert builds == [(source.name, False), ("missing.md", False)]
    assert report["memories_ingested"] == 4
    assert report["failed_tasks"] == 0
    memories = engine.db.list_memories(statuses=[MemoryStatus.ACTIVE])
    pointers = [p for mem in memories for p in mem.pointers]
    assert len(pointers) == len({p.id for p in pointers}) == 2
    missing_memories = [mem for mem in memories if mem.title.startswith("Missing")]
    assert len(missing_memories) == 2
    assert all(not mem.pointers and "missing.md" in mem.content for mem in missing_memories)


def test_llm_prompt_and_conflicts_keep_original_item_positions(tmp_path: Path, monkeypatch) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    pinned = engine.commit_memory(title="Code review rule", content="Requires a second reviewer.", tier=MemoryTier.L1_PINNED)
    pinned_id = pinned["memory"]["id"]

    def fake_post(self, url, *, json, **_kwargs):
        prompt = json["messages"][0]["content"]
        assert "item_index" in prompt
        assert "candidate_title" in prompt
        body = {
            "items": [
                {"title": "Malformed"},
                {"title": "Review exception", "content": "One reviewer approved the exception."},
                {"title": "Timing issue", "content": "The checklist arrived after the deadline."},
            ],
            "conflicts": [
                {"pinned_id_or_title": pinned_id, "item_index": 1, "description": "By index"},
                {"pinned_id_or_title": pinned_id, "candidate_title": "Review exception", "description": "By title"},
                {"pinned_id_or_title": pinned_id, "item_index": True, "description": "Invalid boolean"},
            ],
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": serialize(body)}}]},
            request=httpx.Request("POST", url),
        )

    serialize = json.dumps
    monkeypatch.setattr(httpx.Client, "post", fake_post)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key="test", base_url="https://mock.local/v1", provider="openai"))
    dreamer.enqueue_observation(text="The review changed.")

    report = dreamer.run_cycle()

    assert report["memories_ingested"] == 2
    conflicts = {record.description: record for record in engine.db.list_open_conflicts()}
    candidate = engine.db.get_memory(conflicts["By index"].candidate_memory_id or "")
    assert candidate is not None and candidate.title == "Review exception"
    assert conflicts["By title"].candidate_memory_id == candidate.id
    assert conflicts["Invalid boolean"].candidate_memory_id is None

    engine.forget_memory(candidate.id)

    remaining = engine.db.list_open_conflicts()
    assert [record.description for record in remaining] == ["Invalid boolean"]


@pytest.mark.parametrize("max_chars", [12, 60, 240])
def test_hydrate_char_cap_includes_truncation_notice(tmp_path: Path, max_chars: int) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    note = tmp_path / "story.txt"
    note.write_text(f"{'a' * (max_chars - 5)}\n{'b' * 400}\n", encoding="utf-8")
    committed = engine.commit_memory(title="Story", content="Draft", file_path=note.name, start_line=1, end_line=2)
    pointer_id = committed["memory"]["pointers"][0]["id"]

    hydrated = engine.hydrate_pointer(pointer_id, max_lines=2, max_chars=max_chars)

    assert hydrated is not None and hydrated.truncated
    assert hydrated.content.startswith("1: a")
    assert len(hydrated.content) <= max_chars
    assert hydrated.context_start_line == hydrated.context_end_line == 1


def test_ingest_chunks_keep_local_spans_and_hydrate_line_cap(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    note = tmp_path / "design.md"
    lines = [
        line
        for section in range(7)
        for line in [
            f"# Section {section}",
            *(f"Detail {section}-{row} " + ("draft text " * 8) for row in range(35)),
            "",
        ]
    ]
    note.write_text("\n".join(lines), encoding="utf-8")
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))
    chunks = chunk_file_for_ingest(note, tmp_path)
    assert len(chunks) >= 7
    assert len({chunk["title_hint"] for chunk in chunks}) == len(chunks)
    expected_spans = []
    for chunk in chunks:
        start, end = chunk["start_line"], chunk["end_line"]
        assert chunk["text"] == "\n".join(lines[start - 1 : end]).strip()
        assert end - start + 1 <= 80
        assert len(chunk["text"]) <= 3200
        expected_spans.append((start, end))
        dreamer.enqueue_observation(**chunk)

    report = dreamer.run_cycle()

    assert report["memories_ingested"] == len(chunks)
    pointers = engine.db.list_all_pointers()
    assert sorted((p.start_line, p.end_line) for p in pointers) == expected_spans
    assert all(p.uri == note.name for p in pointers)
    ptr = min(pointers, key=lambda p: p.start_line)
    hydrated = engine.hydrate_pointer(ptr.id, context_lines=0, max_lines=2)
    assert hydrated is not None and hydrated.truncated
    assert (hydrated.context_start_line, hydrated.context_end_line) == (1, 2)
    assert "Detail 0-1" not in hydrated.content


def test_audit_heals_internal_insertions_and_deletions_and_persists_tail(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))
    note = tmp_path / "source.md"
    prefix, start, inner, tail, after = "Preface here", "Chapter start marker", "Original middle text", "Final chapter marker", "Unrelated next chapter"
    note.write_text("\n".join([prefix, start, inner, tail, after]), encoding="utf-8")
    result = engine.commit_memory(title="Chapter", content="Summary", file_path=note.name, start_line=2, end_line=4)
    original = result["memory"]["pointers"][0]
    assert original["tail_anchor"] == tail

    updated_tail = tail + " — revised"
    note.write_text("\n".join([prefix, start, "Inserted paragraph", inner, updated_tail, after]), encoding="utf-8")
    assert dreamer.run_cycle()["pointers"]["healed"] == 1
    resized = engine.db.get_pointer(original["id"])
    assert resized is not None
    assert (resized.start_line, resized.end_line, resized.tail_anchor) == (2, 5, updated_tail)

    note.write_text("\n".join([prefix, start, updated_tail, after]), encoding="utf-8")
    hydrated = engine.hydrate_pointer(original["id"], context_lines=0)
    assert hydrated is not None and hydrated.healed
    assert (hydrated.start_line, hydrated.end_line) == (2, 3)
    assert after not in hydrated.content
    assert dreamer.run_cycle()["pointers"]["healed"] == 0


def test_exact_hash_relocation_handles_short_anchor_after_leading_blank(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    note = tmp_path / "fragment.txt"
    note.write_text("intro\n\n短句\nending\n", encoding="utf-8")
    result = engine.commit_memory(title="Fragment", content="Summary", file_path=note.name, start_line=2, end_line=3)
    pointer_id = result["memory"]["pointers"][0]["id"]
    note.write_text("intro\nextra\n\n短句\nending\n", encoding="utf-8")

    hydrated = engine.hydrate_pointer(pointer_id, context_lines=0)

    assert hydrated is not None and hydrated.healed
    assert (hydrated.start_line, hydrated.end_line) == (3, 4)


def test_dreamer_dedup_retains_combined_usage_and_strongest_scores(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))
    keeper_id = engine.commit_memory(title="Lab schedule", content="The laboratory opens every weekday.\nThe lab closes on holidays.", surprise_score=0.93)["memory"]["id"]
    duplicate_id = engine.commit_memory(title="Lab schedule", content="The laboratory opens every weekday.\r\nThe lab closes on holidays.", surprise_score=0.74)["memory"]["id"]
    engine.db.update_memory(keeper_id, access_count=4, decay_score=0.42, tags=["keeper"])
    engine.db.update_memory(duplicate_id, access_count=7, decay_score=0.87, tags=["dup"])

    assert dreamer._deduplicate_l2("default") == 1

    keeper = engine.db.get_memory(keeper_id)
    assert keeper is not None and keeper.status == MemoryStatus.ACTIVE
    assert keeper.access_count == 11
    assert keeper.surprise_score == pytest.approx(0.93)
    assert keeper.decay_score == pytest.approx(0.87)
    assert keeper.tags == ["keeper", "dup"]
    duplicate = engine.db.get_memory(duplicate_id)
    assert duplicate is not None and duplicate.status == MemoryStatus.FORGOTTEN


def test_dedup_does_not_forget_memory_edited_after_comparison(tmp_path: Path, monkeypatch) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))
    engine.commit_memory(title="Lab schedule", content="The laboratory opens every weekday.", surprise_score=0.93)
    duplicate_id = engine.commit_memory(title="Lab schedule", content="The laboratory opens every weekday.", surprise_score=0.74)["memory"]["id"]
    original_transaction = engine.db.transaction
    updated_content = "The laboratory closed indefinitely after a burst pipe."

    @contextmanager
    def transaction_after_edit():
        with original_transaction() as conn:
            engine.db.update_memory(duplicate_id, content=updated_content, conn=conn)
            yield conn

    monkeypatch.setattr(engine.db, "transaction", transaction_after_edit)

    assert dreamer._deduplicate_l2("default") == 0
    edited = engine.db.get_memory(duplicate_id)
    assert edited is not None and edited.status == MemoryStatus.ACTIVE
    assert edited.content == updated_content


def test_dreamer_default_cycle_claims_only_fifty_tasks(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    dreamer = FocalDreamer(engine, config=DreamerConfig(api_key=None))
    for _ in range(52):
        dreamer.enqueue_observation(text="")

    assert dreamer.run_cycle()["tasks_processed"] == 50
    assert dreamer.run_cycle(max_tasks=1)["tasks_processed"] == 1
    assert dreamer.run_cycle()["tasks_processed"] == 1


def test_hydrate_does_not_replace_missing_tail_with_next_section(tmp_path: Path) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    note = tmp_path / "release.md"
    note.write_text(
        "## Deployment procedure\nPrepare the staging environment\nRun the signed rollout\n\n"
        "## Undo rollout\nRestore the previous release\n",
        encoding="utf-8",
    )
    record = engine.commit_memory(
        title="Rollout", content="Deployment procedure", file_path=note.name, start_line=1, end_line=3,
    )
    pointer_id = record["memory"]["pointers"][0]["id"]
    original = engine.db.get_pointer(pointer_id)
    note.write_text(
        "## Deployment procedure\n\n## Undo rollout\nRestore the previous release\n",
        encoding="utf-8",
    )

    hydrated = engine.hydrate_pointer(pointer_id, context_lines=0)

    assert hydrated.status_note == "drifted_unverified"
    assert not hydrated.healed
    assert engine.db.get_pointer(pointer_id) == original


@pytest.mark.parametrize(
    "max_lines,max_chars,expected_text", [(1, 12000, "3: Target text"), (200, 15, "3: Target text"), (200, 1, "T")],
)
def test_hydrate_prioritizes_target_over_preceding_context(
    tmp_path: Path, max_lines: int, max_chars: int, expected_text: str,
) -> None:
    engine = FocalEngine(tmp_path / "focal.db", base_dir=tmp_path)
    note = tmp_path / "source.txt"
    note.write_text("Long preceding context\nAnother long preceding line\nTarget text\nAfterward\n", encoding="utf-8")
    record = engine.commit_memory(
        title="Excerpt", content="Source summary", file_path=note.name, start_line=3, end_line=3,
    )
    pointer_id = record["memory"]["pointers"][0]["id"]

    hydrated = engine.hydrate_pointer(pointer_id, context_lines=2, max_lines=max_lines, max_chars=max_chars)

    assert hydrated.status_note == "ok"
    assert hydrated.truncated
    assert (hydrated.context_start_line, hydrated.context_end_line) == (3, 3)
    assert hydrated.content.startswith(expected_text)
    assert len(hydrated.content) <= max_chars
