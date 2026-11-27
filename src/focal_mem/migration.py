"""旧版全局中央库只读探测与逐项目本地化迁移工具。"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from focal_mem.db import FocalDatabase, _chunks, publish_staged_database, staged_database_path
from focal_mem.pointer import resolve_uri
from focal_mem.workspace import assert_storage_path_safe, is_same_or_within, validate_workspace_dir


def derive_legacy_project_id(workspace_path: str | Path) -> str:
    """复现旧版全局插件从工作区路径推导出的默认 project_id（<目录名>_<6位hash>）。"""
    resolved = str(Path(workspace_path).resolve())
    folder = Path(resolved).name or "root"
    safe_folder = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "_", folder).strip("_")[:24] or "proj"
    digest = hashlib.sha1(resolved.lower().encode("utf-8")).hexdigest()[:6]
    return f"{safe_folder}_{digest}"


def list_legacy_projects(legacy_db_path: str | Path) -> list[dict[str, Any]]:
    """只读扫描旧全局库中各项目命名空间的记忆统计信息（不建库、不写磁盘）。"""
    src = Path(legacy_db_path)
    if not src.is_file():
        return []

    db = FocalDatabase(src, create_if_missing=False, read_only=True)
    with db.connect(read_only=True) as conn:
        conn.execute("BEGIN;")
        mem_rows = conn.execute(
            """
            SELECT
                project_id,
                COUNT(*) AS total_memories,
                SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END) AS active_memories,
                SUM(CASE WHEN status = 'active' AND tier = 'L1_PINNED' THEN 1 ELSE 0 END) AS l1_pinned,
                SUM(CASE WHEN status = 'active' AND tier = 'L2_GIST' THEN 1 ELSE 0 END) AS l2_gist,
                SUM(CASE WHEN status = 'active' AND tier = 'L3_ARCHIVE' THEN 1 ELSE 0 END) AS l3_archive,
                SUM(CASE WHEN status = 'superseded' THEN 1 ELSE 0 END) AS superseded_memories,
                MAX(updated_at) AS last_updated_at
            FROM memories
            GROUP BY project_id
            ORDER BY last_updated_at DESC;
            """
        ).fetchall()

        edge_counts = {
            r["project_id"]: int(r["cnt"])
            for r in conn.execute("SELECT project_id, COUNT(*) AS cnt FROM causal_edges GROUP BY project_id;").fetchall()
        }
        conf_counts = {
            r["project_id"]: int(r["cnt"])
            for r in conn.execute("SELECT project_id, COUNT(*) AS cnt FROM conflicts GROUP BY project_id;").fetchall()
        }
        dq_counts = {
            r["project_id"]: int(r["cnt"])
            for r in conn.execute("SELECT project_id, COUNT(*) AS cnt FROM dream_queue GROUP BY project_id;").fetchall()
        }

    all_ids = list(
        dict.fromkeys(
            [r["project_id"] for r in mem_rows]
            + list(dq_counts.keys())
        )
    )
    mem_map = {r["project_id"]: r for r in mem_rows}

    projects: list[dict[str, Any]] = []
    for pid in all_ids:
        mr = mem_map.get(pid)
        projects.append(
            {
                "project_id": pid,
                "total_memories": int(mr["total_memories"]) if mr else 0,
                "active_memories": int(mr["active_memories"] or 0) if mr else 0,
                "l1_pinned": int(mr["l1_pinned"] or 0) if mr else 0,
                "l2_gist": int(mr["l2_gist"] or 0) if mr else 0,
                "l3_archive": int(mr["l3_archive"] or 0) if mr else 0,
                "superseded_memories": int(mr["superseded_memories"] or 0) if mr else 0,
                "causal_edges": edge_counts.get(pid, 0),
                "conflicts": conf_counts.get(pid, 0),
                "dream_queue_tasks": dq_counts.get(pid, 0),
                "last_updated_at": mr["last_updated_at"] if mr else None,
            }
        )
    return projects


def _rebase_pointer_uri(
    raw_uri: str,
    target_ws: Path,
    legacy_base_dir: Path | None,
) -> tuple[str, bool]:
    """按已声明的旧根目录解析相对 URI。缺少旧根目录时以目标工作区为根。"""
    actual = resolve_uri(raw_uri, legacy_base_dir or target_ws, allow_outside_base=True)
    if is_same_or_within(actual, target_ws):
        return actual.relative_to(target_ws).as_posix(), True
    return str(actual), False


def migrate_legacy_project(
    legacy_db_path: str | Path,
    legacy_project_id: str,
    target_workspace: str | Path,
    *,
    target_project_id: str = "default",
    legacy_base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """将旧全局库中的单个项目完整原子迁移至 <target_workspace>/.focal/focal.db。"""
    src_db_path = Path(legacy_db_path)
    if not src_db_path.is_file():
        raise FileNotFoundError(f"旧版全局记忆库不存在: {src_db_path}")

    ws_dir = validate_workspace_dir(str(target_workspace))
    target_db = ws_dir / ".focal" / "focal.db"
    assert_storage_path_safe(ws_dir, target_db)
    if target_db.exists():
        raise FileExistsError(f"目标项目记忆库已存在，为防意外覆盖已拒绝迁移: {target_db}")

    src_db = FocalDatabase(src_db_path, create_if_missing=False, read_only=True)
    resolved_legacy_base = Path(legacy_base_dir).resolve() if legacy_base_dir else None

    with src_db.connect(read_only=True) as conn:
        conn.execute("BEGIN;")
        memories = conn.execute(
            "SELECT * FROM memories WHERE project_id = ?;",
            (legacy_project_id,),
        ).fetchall()
        mem_ids = [r["id"] for r in memories]

        pointers: list[sqlite3.Row] = []
        for chunk in _chunks(mem_ids):
            placeholders = ",".join("?" for _ in chunk)
            pointers.extend(
                conn.execute(
                    f"SELECT * FROM pointers WHERE memory_id IN ({placeholders});",
                    chunk,
                ).fetchall()
            )

        edges = conn.execute(
            "SELECT * FROM causal_edges WHERE project_id = ?;",
            (legacy_project_id,),
        ).fetchall()
        conflicts = conn.execute(
            "SELECT * FROM conflicts WHERE project_id = ?;",
            (legacy_project_id,),
        ).fetchall()
        dream_tasks = conn.execute(
            "SELECT * FROM dream_queue WHERE project_id = ?;",
            (legacy_project_id,),
        ).fetchall()

    if not memories and not dream_tasks:
        raise ValueError(f"在旧库 {src_db_path} 中未找到项目 '{legacy_project_id}' 的任何记录")

    mem_id_set = set(mem_ids)
    edges = [
        e
        for e in edges
        if e["from_id"] in mem_id_set and e["to_id"] in mem_id_set and e["from_id"] != e["to_id"]
    ]
    conflicts = [c for c in conflicts if c["pinned_memory_id"] in mem_id_set]
    rebased_pointers = 0
    unowned_pointers: list[dict[str, str]] = []

    with staged_database_path(ws_dir, target_db) as stage_db:
        dst_db = FocalDatabase(stage_db, create_if_missing=True)
        with dst_db.transaction() as tx:
            for r in memories:
                tx.execute(
                    """
                    INSERT INTO memories (
                        id, project_id, tier, kind, title, content, tags, status,
                        surprise_score, decay_score, access_count, valid_from, valid_to,
                        last_accessed_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        r["id"],
                        target_project_id,
                        r["tier"],
                        r["kind"],
                        r["title"],
                        r["content"],
                        r["tags"],
                        r["status"],
                        r["surprise_score"],
                        r["decay_score"],
                        r["access_count"],
                        r["valid_from"],
                        r["valid_to"],
                        r["last_accessed_at"],
                        r["created_at"],
                        r["updated_at"],
                    ),
                )

            for p in pointers:
                new_uri = p["uri"]
                if p["source_type"] == "file":
                    new_uri, owned = _rebase_pointer_uri(new_uri, ws_dir, resolved_legacy_base)
                    if owned:
                        rebased_pointers += 1
                    else:
                        unowned_pointers.append({"pointer_id": p["id"], "uri": p["uri"]})
                tx.execute(
                    """
                    INSERT INTO pointers (
                        id, memory_id, source_type, uri, start_line, end_line,
                        anchor_text, anchor_offset, tail_anchor, tail_offset, snippet_hash, verified_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        p["id"],
                        p["memory_id"],
                        p["source_type"],
                        new_uri,
                        p["start_line"],
                        p["end_line"],
                        p["anchor_text"],
                        p["anchor_offset"] if "anchor_offset" in p.keys() else 0,
                        p["tail_anchor"] if "tail_anchor" in p.keys() else "",
                        p["tail_offset"] if "tail_offset" in p.keys() else None,
                        p["snippet_hash"],
                        p["verified_at"],
                    ),
                )

            for e in edges:
                tx.execute(
                    """
                    INSERT INTO causal_edges (id, project_id, from_id, to_id, relation, rationale, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        e["id"],
                        target_project_id,
                        e["from_id"],
                        e["to_id"],
                        e["relation"],
                        e["rationale"],
                        e["created_at"],
                    ),
                )

            for c in conflicts:
                cand_id = c["candidate_memory_id"] if c["candidate_memory_id"] in mem_id_set else None
                tx.execute(
                    """
                    INSERT INTO conflicts (
                        id, project_id, pinned_memory_id, candidate_memory_id,
                        description, severity, status, created_at, resolved_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        c["id"],
                        target_project_id,
                        c["pinned_memory_id"],
                        cand_id,
                        c["description"],
                        c["severity"],
                        c["status"],
                        c["created_at"],
                        c["resolved_at"],
                    ),
                )

            for dq in dream_tasks:
                payload_json = dq["payload_json"]
                try:
                    payload_obj = json.loads(payload_json)
                except json.JSONDecodeError:
                    payload_obj = None
                if (
                    isinstance(payload_obj, dict)
                    and isinstance(payload_obj.get("source_uri"), str)
                    and payload_obj["source_uri"].strip()
                ):
                    rebased_src, _ = _rebase_pointer_uri(
                        payload_obj["source_uri"], ws_dir, resolved_legacy_base
                    )
                    if rebased_src != payload_obj["source_uri"]:
                        payload_obj["source_uri"] = rebased_src
                        payload_json = json.dumps(payload_obj, ensure_ascii=False)
                tx.execute(
                    """
                    INSERT INTO dream_queue (
                        id, project_id, event_type, payload_json, status,
                        attempts, claimed_at, error_message, created_at, processed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        dq["id"],
                        target_project_id,
                        dq["event_type"],
                        payload_json,
                        dq["status"],
                        dq["attempts"] if "attempts" in dq.keys() else 0,
                        dq["claimed_at"] if "claimed_at" in dq.keys() else None,
                        dq["error_message"],
                        dq["created_at"],
                        dq["processed_at"],
                    ),
                )

            fk_violations = tx.execute("PRAGMA foreign_key_check;").fetchall()
            if fk_violations:
                raise RuntimeError(f"迁移外键完整性校验失败: {len(fk_violations)} 条异常")

        indexed_rows = dst_db.rebuild_fts_index()
        with dst_db.connect(read_only=True) as ver_conn:
            dst_mem_cnt = int(ver_conn.execute("SELECT COUNT(*) FROM memories;").fetchone()[0])
            dst_ptr_cnt = int(ver_conn.execute("SELECT COUNT(*) FROM pointers;").fetchone()[0])
            if dst_mem_cnt != len(memories) or dst_ptr_cnt != len(pointers):
                raise RuntimeError("迁移前后记录数不一致，已中止发布")

        publish_staged_database(dst_db, ws_dir, target_db)

    return {
        "ok": True,
        "legacy_db": str(src_db_path),
        "legacy_project_id": legacy_project_id,
        "target_workspace": str(ws_dir),
        "target_db": str(target_db),
        "target_project_id": target_project_id,
        "counts": {
            "memories": len(memories),
            "pointers": len(pointers),
            "rebased_pointers": rebased_pointers,
            "unowned_pointers": len(unowned_pointers),
            "causal_edges": len(edges),
            "conflicts": len(conflicts),
            "dream_queue_tasks": len(dream_tasks),
            "fts_indexed": indexed_rows,
        },
        "unowned_pointers": unowned_pointers,
    }
