"""SQLite (WAL + FTS5) 本地记忆存储内核。"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import stat
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from focal_mem.models import (
    CausalEdgeRecord,
    ConflictRecord,
    ConflictSeverity,
    ConflictStatus,
    DreamTaskRecord,
    DreamTaskStatus,
    EdgeRelation,
    MemoryKind,
    MemoryRecord,
    MemoryStatus,
    MemoryTier,
    PointerRecord,
    utc_now_iso,
)
from focal_mem.workspace import assert_storage_path_safe

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 4
_UNSET: Any = object()
_SQL_CHUNK_SIZE = 400
_QUERY_SPLIT_RE = re.compile(r"[\s,，。、；;：:|/]+")


def _escape_like(token: str) -> str:
    """转义 SQLite LIKE 通配符，防止 %、_、\\ 被当作模式匹配。"""
    return token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _chunks(items: list[str], size: int = _SQL_CHUNK_SIZE) -> Iterator[list[str]]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def _safe_json_loads(raw: str | None, fallback: Any, context: str) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception as exc:
        logger.warning("反序列化 JSON 失败 (%s): %s", context, exc)
        return fallback


def get_file_identity(path: str | Path) -> tuple[int, int] | None:
    """获取普通文件在操作系统上的设备与索引节点标识，用于监测删库或同路径换库。"""
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return st.st_dev, st.st_ino


@contextmanager
def staged_database_path(workspace_dir: Path, target: Path) -> Iterator[Path]:
    """在目标卷分配独占暂存目录，并清除暂存库及其日志文件。"""
    assert_storage_path_safe(workspace_dir, target)
    directory = target.parent
    try:
        directory.mkdir(parents=True)
        created_dir = True
    except FileExistsError:
        created_dir = False
    stage_dir: Path | None = None
    try:
        try:
            stage_dir = Path(tempfile.mkdtemp(prefix=".focal-stage-", dir=directory))
        except FileNotFoundError:
            # 另一进程的失败清理可能在暂存目录建立前移除空父目录。
            directory.mkdir(parents=True, exist_ok=True)
            created_dir = True
            stage_dir = Path(tempfile.mkdtemp(prefix=".focal-stage-", dir=directory))
        yield stage_dir / "stage.db"
    finally:
        if stage_dir is not None:
            try:
                shutil.rmtree(stage_dir)
            except OSError:
                logger.exception("无法清理暂存记忆库目录: %s", stage_dir)
        if created_dir:
            try:
                directory.rmdir()
            except OSError:
                pass


def publish_staged_database(db: FocalDatabase, workspace_dir: Path, target: Path) -> None:
    """先将 WAL 全部写回，再原子发布主库文件。已存在的目标不被覆盖。"""
    with db.connect() as conn:
        busy, log_pages, checkpointed = conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
        if busy or log_pages != checkpointed:
            raise RuntimeError(f"暂存记忆库 WAL 未完成检查点: {db.db_path}")

    assert_storage_path_safe(workspace_dir, target)
    if any(Path(f"{target}{suffix}").exists() for suffix in ("-wal", "-shm", "-journal")):
        if not target.exists():
            raise ValueError(f"目标记忆库缺失但仍有 SQLite 日志文件: {target}")
    os.link(db.db_path, target)


class FocalDatabase:
    """单文件 SQLite 记忆数据库封装，负责 Schema 版本管理、WAL 调优与事务化读写。"""

    def __init__(
        self, db_path: str | Path, *, create_if_missing: bool = True, read_only: bool = False,
        upgrade_on_open: bool = True,
    ) -> None:
        if read_only and create_if_missing:
            raise ValueError("只读数据库必须使用 create_if_missing=False")
        self.db_path = Path(db_path).absolute()
        self.create_if_missing = create_if_missing
        self.read_only = read_only
        self.upgrade_on_open = upgrade_on_open
        self._fts_tokenizer = "trigram"
        self.file_identity = get_file_identity(self.db_path)
        if self.file_identity is None and (self.db_path.exists() or self.db_path.is_symlink()):
            # 检查路径类型期间，另一连接可能刚发布完整的新库。
            self.file_identity = get_file_identity(self.db_path)
            if self.file_identity is None:
                raise ValueError(f"记忆库路径不是普通文件: {self.db_path}")
        if self.file_identity is not None:
            self._open_existing_schema()
        elif create_if_missing:
            self._create_new_database()
        else:
            raise FileNotFoundError(f"记忆库文件不存在: {self.db_path}")

    def _create_new_database(self) -> None:
        """在目标卷完成建表后原子发布。并发落败时打开已发布的库。"""
        target = self.db_path
        owned_identity = None
        with staged_database_path(target.parent, target) as stage_path:
            self.db_path = stage_path
            try:
                self._init_schema()
                try:
                    publish_staged_database(self, target.parent, target)
                except FileExistsError:
                    pass
                else:
                    owned_identity = self.file_identity
            finally:
                self.db_path = target
                self.file_identity = owned_identity
        if owned_identity is None:
            self.file_identity = get_file_identity(target)
            self._open_existing_schema()
        else:
            self.verify_file_identity()

    def verify_file_identity(self) -> None:
        """拒绝在文件被删除或替换后继续使用绑定到旧库的对象。"""
        current = get_file_identity(self.db_path)
        if current is None:
            raise FileNotFoundError(f"记忆库文件已在操作途中被删除: {self.db_path}")
        if current != self.file_identity:
            raise RuntimeError(f"记忆库文件已在操作途中被替换: {self.db_path}")

    def _sqlite_uri(self, mode: str) -> str:
        """将本地数据库路径编码为带访问模式的 SQLite URI（安全转义空格、中文与 %/#）。"""
        return f"{self.db_path.as_uri()}?mode={mode}"

    @contextmanager
    def connect(
        self,
        *,
        immediate: bool = False,
        read_only: bool = False,
        enable_wal: bool = False,
    ) -> Iterator[sqlite3.Connection]:
        """获取启用了 WAL 参数与外键约束的数据库连接；支持纯只读 URI 打开以防止意外建库。"""
        read_only = read_only or self.read_only
        if read_only and immediate:
            raise ValueError("read_only 连接不可与 immediate=True 写事务混用")

        creating = self.file_identity is None and self.create_if_missing and not read_only
        if not creating:
            self.verify_file_identity()
        mode = "ro" if read_only else "rwc" if creating else "rw"
        conn = sqlite3.connect(
            self._sqlite_uri(mode),
            uri=True,
            timeout=10.0,
            isolation_level=None if immediate or read_only else "",
        )
        try:
            if creating:
                self.file_identity = get_file_identity(self.db_path)
            self.verify_file_identity()
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=10000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            if not read_only:
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA temp_store=MEMORY;")
                if enable_wal:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA wal_autocheckpoint=1000;")
                if immediate:
                    conn.execute("BEGIN IMMEDIATE;")
            self.verify_file_identity()
            yield conn
            self.verify_file_identity()
            if read_only:
                if conn.in_transaction:
                    conn.rollback()
            elif immediate:
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            else:
                conn.commit()
        except Exception:
            if conn.in_transaction:
                try:
                    if immediate and not read_only:
                        conn.execute("ROLLBACK;")
                    else:
                        conn.rollback()
                except sqlite3.Error:
                    pass
            raise
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """开启一个独占写锁（BEGIN IMMEDIATE）的显式原子事务，供上层组合多步操作。"""
        with self.connect(immediate=True) as conn:
            yield conn

    @contextmanager
    def _use_conn(
        self,
        conn: sqlite3.Connection | None,
        *,
        immediate: bool = False,
        read_only: bool = False,
    ) -> Iterator[sqlite3.Connection]:
        if conn is not None:
            if immediate and not conn.in_transaction:
                raise RuntimeError("复用外部连接执行写操作时必须处于活跃事务（请通过 transaction() 获取连接）")
            yield conn
        else:
            with self.connect(immediate=immediate, read_only=read_only) as local_conn:
                yield local_conn

    def _open_existing_schema(self) -> None:
        """校验既有数据库表结构完整性，仅在 schema 版本落后时升级，绝不创建新库或覆写异构文件。"""
        assert_storage_path_safe(self.db_path.parent, self.db_path)
        required_tables = {"memories", "causal_edges", "pointers", "conflicts", "dream_queue", "memories_fts"}
        try:
            with self.connect(read_only=True) as conn:
                rows = conn.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type='table';"
                ).fetchall()
                existing_tables = {r["name"]: (r["sql"] or "") for r in rows}
                missing = required_tables - existing_tables.keys()
                if missing:
                    raise ValueError(f"现有文件缺少 FocalMem 核心表 {sorted(missing)}: {self.db_path}")
                check = conn.execute("PRAGMA quick_check(1);").fetchone()
                if not check or check[0] != "ok":
                    raise ValueError(f"现有记忆库完整性检查失败: {self.db_path}")
                current_ver = int(conn.execute("PRAGMA user_version;").fetchone()[0])
        except sqlite3.DatabaseError as exc:
            raise ValueError(f"无法打开现有记忆库（文件可能已损坏或无权访问） {self.db_path}: {exc}") from exc

        fts_sql = existing_tables["memories_fts"]
        self._fts_tokenizer = "trigram" if "trigram" in fts_sql.lower() else "unicode61"

        if current_ver < SCHEMA_VERSION and not self.read_only and self.upgrade_on_open:
            self._init_schema()

    def _init_schema(self) -> None:
        """在单次连接与原子写事务中初始化并幂等升级核心表结构、索引与 FTS5 检索索引。"""
        ddl_statements = [
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                tier TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'active',
                surprise_score REAL NOT NULL DEFAULT 0.5,
                decay_score REAL NOT NULL DEFAULT 1.0,
                access_count INTEGER NOT NULL DEFAULT 0,
                valid_from TEXT NOT NULL,
                valid_to TEXT,
                last_accessed_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """,
            "CREATE INDEX IF NOT EXISTS idx_memories_proj_tier_status ON memories (project_id, tier, status);",
            "CREATE INDEX IF NOT EXISTS idx_memories_proj_status_rank ON memories (project_id, status, surprise_score DESC, updated_at DESC);",
            """
            CREATE TABLE IF NOT EXISTS causal_edges (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                from_id TEXT NOT NULL,
                to_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                rationale TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                CHECK (from_id != to_id),
                FOREIGN KEY (from_id) REFERENCES memories(id) ON DELETE CASCADE,
                FOREIGN KEY (to_id) REFERENCES memories(id) ON DELETE CASCADE
            );
            """,
            "CREATE INDEX IF NOT EXISTS idx_edges_from ON causal_edges (from_id);",
            "CREATE INDEX IF NOT EXISTS idx_edges_to ON causal_edges (to_id);",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_edges_unique_rel ON causal_edges (project_id, from_id, to_id, relation);",
            """
            CREATE TABLE IF NOT EXISTS pointers (
                id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                source_type TEXT NOT NULL DEFAULT 'file',
                uri TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                anchor_text TEXT NOT NULL DEFAULT '',
                anchor_offset INTEGER NOT NULL DEFAULT 0,
                tail_anchor TEXT NOT NULL DEFAULT '',
                tail_offset INTEGER DEFAULT 0,
                snippet_hash TEXT NOT NULL DEFAULT '',
                verified_at TEXT NOT NULL,
                FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
            );
            """,
            "CREATE INDEX IF NOT EXISTS idx_pointers_mem ON pointers (memory_id);",
            """
            CREATE TABLE IF NOT EXISTS conflicts (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                pinned_memory_id TEXT NOT NULL,
                candidate_memory_id TEXT,
                description TEXT NOT NULL,
                severity TEXT NOT NULL DEFAULT 'warning',
                status TEXT NOT NULL DEFAULT 'open',
                created_at TEXT NOT NULL,
                resolved_at TEXT,
                FOREIGN KEY (pinned_memory_id) REFERENCES memories(id) ON DELETE CASCADE,
                FOREIGN KEY (candidate_memory_id) REFERENCES memories(id) ON DELETE SET NULL
            );
            """,
            "CREATE INDEX IF NOT EXISTS idx_conflicts_proj_status ON conflicts (project_id, status, created_at DESC);",
            "CREATE INDEX IF NOT EXISTS idx_conflicts_pinned ON conflicts (pinned_memory_id);",
            "CREATE INDEX IF NOT EXISTS idx_conflicts_cand ON conflicts (candidate_memory_id);",
            """
            CREATE TABLE IF NOT EXISTS dream_queue (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0,
                claimed_at TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                processed_at TEXT
            );
            """,
            "CREATE INDEX IF NOT EXISTS idx_dream_queue_claim ON dream_queue (project_id, status, created_at ASC);",
        ]

        # WAL 切换必须发生在写事务之前。新库在事务提交后才发布。
        with self.connect(immediate=True, enable_wal=True) as conn:
            for stmt in ddl_statements:
                conn.execute(stmt)

            current_ver = int(conn.execute("PRAGMA user_version;").fetchone()[0])
            if current_ver < SCHEMA_VERSION:
                ptr_cols = {r["name"] for r in conn.execute("PRAGMA table_info(pointers);").fetchall()}
                if "anchor_offset" not in ptr_cols:
                    conn.execute("ALTER TABLE pointers ADD COLUMN anchor_offset INTEGER NOT NULL DEFAULT 0;")
                if "tail_anchor" not in ptr_cols:
                    conn.execute("ALTER TABLE pointers ADD COLUMN tail_anchor TEXT NOT NULL DEFAULT '';")
                if "tail_offset" not in ptr_cols:
                    conn.execute("ALTER TABLE pointers ADD COLUMN tail_offset INTEGER DEFAULT 0;")
                    conn.execute("UPDATE pointers SET tail_offset = NULL;")

                dq_cols = {r["name"] for r in conn.execute("PRAGMA table_info(dream_queue);").fetchall()}
                if "attempts" not in dq_cols:
                    conn.execute("ALTER TABLE dream_queue ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0;")
                if "claimed_at" not in dq_cols:
                    conn.execute("ALTER TABLE dream_queue ADD COLUMN claimed_at TEXT;")

                # 为历史表补齐 conflicts.candidate_memory_id 外键约束
                fk_cols = {r["from"] for r in conn.execute("PRAGMA foreign_key_list(conflicts);").fetchall()}
                if "candidate_memory_id" not in fk_cols:
                    conn.execute(
                        """
                        CREATE TABLE conflicts_v2 (
                            id TEXT PRIMARY KEY,
                            project_id TEXT NOT NULL,
                            pinned_memory_id TEXT NOT NULL,
                            candidate_memory_id TEXT,
                            description TEXT NOT NULL,
                            severity TEXT NOT NULL DEFAULT 'warning',
                            status TEXT NOT NULL DEFAULT 'open',
                            created_at TEXT NOT NULL,
                            resolved_at TEXT,
                            FOREIGN KEY (pinned_memory_id) REFERENCES memories(id) ON DELETE CASCADE,
                            FOREIGN KEY (candidate_memory_id) REFERENCES memories(id) ON DELETE SET NULL
                        );
                        """
                    )
                    conn.execute(
                        """
                        INSERT INTO conflicts_v2
                        SELECT id, project_id, pinned_memory_id,
                               CASE WHEN candidate_memory_id IN (SELECT id FROM memories) THEN candidate_memory_id ELSE NULL END,
                               description, severity, status, created_at, resolved_at
                        FROM conflicts;
                        """
                    )
                    conn.execute("DROP TABLE conflicts;")
                    conn.execute("ALTER TABLE conflicts_v2 RENAME TO conflicts;")
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_conflicts_proj_status ON conflicts (project_id, status, created_at DESC);"
                    )
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_conflicts_pinned ON conflicts (pinned_memory_id);")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_conflicts_cand ON conflicts (candidate_memory_id);")

                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")

            # 根据 sqlite_master 真实建表定义判断 FTS5 分词器，避免历史库被误判
            fts_meta = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='memories_fts';"
            ).fetchone()
            if fts_meta and fts_meta["sql"]:
                self._fts_tokenizer = "trigram" if "trigram" in fts_meta["sql"].lower() else "unicode61"
            else:
                try:
                    conn.execute(
                        """
                        CREATE VIRTUAL TABLE memories_fts USING fts5(
                            memory_id UNINDEXED,
                            project_id UNINDEXED,
                            title,
                            content,
                            tags,
                            tokenize='trigram'
                        );
                        """
                    )
                    self._fts_tokenizer = "trigram"
                except sqlite3.OperationalError:
                    conn.execute(
                        """
                        CREATE VIRTUAL TABLE memories_fts USING fts5(
                            memory_id UNINDEXED,
                            project_id UNINDEXED,
                            title,
                            content,
                            tags,
                            tokenize='unicode61'
                        );
                        """
                    )
                    self._fts_tokenizer = "unicode61"

    def wal_checkpoint(self, mode: str = "PASSIVE") -> tuple[int, int, int]:
        """主动触发 WAL 检查点，防止高频长读场景下 -wal 文件持续膨胀。"""
        safe_mode = mode.upper() if mode.upper() in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"} else "PASSIVE"
        with self.connect() as conn:
            row = conn.execute(f"PRAGMA wal_checkpoint({safe_mode});").fetchone()
            return (int(row[0]), int(row[1]), int(row[2])) if row else (0, 0, 0)

    def rebuild_fts_index(self) -> int:
        """重建 FTS5 全文索引与主表的映射一致性（以 memories.rowid 作为 FTS rowid）。"""
        with self.connect(immediate=True) as conn:
            conn.execute("DELETE FROM memories_fts;")
            rows = conn.execute("SELECT rowid, * FROM memories;").fetchall()
            for r in rows:
                tags = _safe_json_loads(r["tags"], [], f"rebuild_fts:{r['id']}")
                conn.execute(
                    "INSERT INTO memories_fts (rowid, memory_id, project_id, title, content, tags) VALUES (?, ?, ?, ?, ?, ?);",
                    (r["rowid"], r["id"], r["project_id"], r["title"], r["content"], " ".join(tags)),
                )
            return len(rows)

    @staticmethod
    def _row_to_memory(row: sqlite3.Row, pointers: list[PointerRecord] | None = None) -> MemoryRecord:
        tags = _safe_json_loads(row["tags"], [], f"memory:{row['id']}")
        if not isinstance(tags, list):
            tags = []
        return MemoryRecord(
            id=row["id"],
            project_id=row["project_id"],
            tier=MemoryTier(row["tier"]),
            kind=MemoryKind(row["kind"]),
            title=row["title"],
            content=row["content"],
            tags=[str(t) for t in tags],
            status=MemoryStatus(row["status"]),
            surprise_score=float(row["surprise_score"]),
            decay_score=float(row["decay_score"]),
            access_count=int(row["access_count"]),
            valid_from=row["valid_from"],
            valid_to=row["valid_to"],
            last_accessed_at=row["last_accessed_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            pointers=pointers or [],
        )

    @staticmethod
    def _row_to_pointer(row: sqlite3.Row) -> PointerRecord:
        return PointerRecord(
            id=row["id"],
            memory_id=row["memory_id"],
            source_type=row["source_type"],
            uri=row["uri"],
            start_line=int(row["start_line"]),
            end_line=int(row["end_line"]),
            anchor_text=row["anchor_text"],
            anchor_offset=int(row["anchor_offset"]) if "anchor_offset" in row.keys() else 0,
            tail_anchor=row["tail_anchor"] if "tail_anchor" in row.keys() else "",
            tail_offset=row["tail_offset"] if "tail_offset" in row.keys() else None,
            snippet_hash=row["snippet_hash"],
            verified_at=row["verified_at"],
        )

    @staticmethod
    def _row_to_edge(row: sqlite3.Row) -> CausalEdgeRecord:
        return CausalEdgeRecord(
            id=row["id"],
            project_id=row["project_id"],
            from_id=row["from_id"],
            to_id=row["to_id"],
            relation=EdgeRelation(row["relation"]),
            rationale=row["rationale"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_conflict(row: sqlite3.Row) -> ConflictRecord:
        sev_raw = row["severity"]
        severity = (
            ConflictSeverity(sev_raw)
            if sev_raw in {s.value for s in ConflictSeverity}
            else ConflictSeverity.WARNING
        )
        return ConflictRecord(
            id=row["id"],
            project_id=row["project_id"],
            pinned_memory_id=row["pinned_memory_id"],
            candidate_memory_id=row["candidate_memory_id"],
            description=row["description"],
            severity=severity,
            status=ConflictStatus(row["status"]),
            created_at=row["created_at"],
            resolved_at=row["resolved_at"],
        )

    @staticmethod
    def _row_to_dream_task(row: sqlite3.Row) -> DreamTaskRecord:
        payload = _safe_json_loads(row["payload_json"], {}, f"dream_task:{row['id']}")
        if not isinstance(payload, dict):
            payload = {}
        st_raw = row["status"]
        status = (
            DreamTaskStatus(st_raw)
            if st_raw in {s.value for s in DreamTaskStatus}
            else DreamTaskStatus.PENDING
        )
        return DreamTaskRecord(
            id=row["id"],
            project_id=row["project_id"],
            event_type=row["event_type"],
            payload=payload,
            status=status,
            attempts=int(row["attempts"]) if "attempts" in row.keys() else 0,
            claimed_at=row["claimed_at"] if "claimed_at" in row.keys() else None,
            error_message=row["error_message"],
            created_at=row["created_at"],
            processed_at=row["processed_at"],
        )

    def _sync_fts(
        self,
        conn: sqlite3.Connection,
        mem: MemoryRecord,
        *,
        mem_rowid: int | None = None,
        is_new: bool = False,
    ) -> None:
        if mem_rowid is None:
            r = conn.execute("SELECT rowid FROM memories WHERE id = ?;", (mem.id,)).fetchone()
            if r is None:
                return
            mem_rowid = int(r["rowid"])

        if not is_new:
            conn.execute("DELETE FROM memories_fts WHERE rowid = ?;", (mem_rowid,))
        conn.execute(
            "INSERT INTO memories_fts (rowid, memory_id, project_id, title, content, tags) VALUES (?, ?, ?, ?, ?, ?);",
            (mem_rowid, mem.id, mem.project_id, mem.title, mem.content, " ".join(mem.tags)),
        )

    def _fetch_pointers_map(self, conn: sqlite3.Connection, memory_ids: list[str]) -> dict[str, list[PointerRecord]]:
        """分块 IN 批量加载多个记忆的关联指针，消除 N+1 查询。"""
        result: dict[str, list[PointerRecord]] = {mid: [] for mid in memory_ids}
        if not memory_ids:
            return result
        for chunk in _chunks(list(dict.fromkeys(memory_ids))):
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT * FROM pointers WHERE memory_id IN ({placeholders}) ORDER BY start_line ASC;",
                chunk,
            ).fetchall()
            for r in rows:
                ptr = self._row_to_pointer(r)
                result.setdefault(ptr.memory_id, []).append(ptr)
        return result

    def insert_memory(self, mem: MemoryRecord, *, conn: sqlite3.Connection | None = None) -> MemoryRecord:
        """插入新记忆节点及其关联指针，并按主表 rowid 同步更新 FTS5 索引。"""
        with self._use_conn(conn, immediate=True) as c:
            cur = c.execute(
                """
                INSERT INTO memories (
                    id, project_id, tier, kind, title, content, tags, status,
                    surprise_score, decay_score, access_count, valid_from, valid_to,
                    last_accessed_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    mem.id,
                    mem.project_id,
                    mem.tier.value,
                    mem.kind.value,
                    mem.title,
                    mem.content,
                    json.dumps(mem.tags, ensure_ascii=False),
                    mem.status.value,
                    mem.surprise_score,
                    mem.decay_score,
                    mem.access_count,
                    mem.valid_from,
                    mem.valid_to,
                    mem.last_accessed_at,
                    mem.created_at,
                    mem.updated_at,
                ),
            )
            self._sync_fts(c, mem, mem_rowid=cur.lastrowid, is_new=True)
            for ptr in mem.pointers:
                ptr.memory_id = mem.id
                c.execute(
                    """
                    INSERT INTO pointers (
                        id, memory_id, source_type, uri, start_line, end_line,
                        anchor_text, anchor_offset, tail_anchor, tail_offset, snippet_hash, verified_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        ptr.id,
                        ptr.memory_id,
                        ptr.source_type,
                        ptr.uri,
                        ptr.start_line,
                        ptr.end_line,
                        ptr.anchor_text,
                        ptr.anchor_offset,
                        ptr.tail_anchor,
                        ptr.tail_offset,
                        ptr.snippet_hash,
                        ptr.verified_at,
                    ),
                )
        return mem

    def get_pointers_for_memory(self, conn: sqlite3.Connection, memory_id: str) -> list[PointerRecord]:
        rows = conn.execute(
            "SELECT * FROM pointers WHERE memory_id = ? ORDER BY start_line ASC;",
            (memory_id,),
        ).fetchall()
        return [self._row_to_pointer(r) for r in rows]

    def get_memory(self, memory_id: str, *, conn: sqlite3.Connection | None = None) -> MemoryRecord | None:
        """按 ID 获取单个记忆节点及附属指针。"""
        with self._use_conn(conn, immediate=False, read_only=True) as c:
            row = c.execute("SELECT * FROM memories WHERE id = ?;", (memory_id,)).fetchone()
            if row is None:
                return None
            ptrs = self.get_pointers_for_memory(c, memory_id)
            return self._row_to_memory(row, ptrs)

    def get_memories_batch(
        self,
        memory_ids: list[str],
        *,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, MemoryRecord]:
        """按 ID 列表分块批量获取记忆节点及附属指针。"""
        unique_ids = list(dict.fromkeys(memory_ids))
        if not unique_ids:
            return {}
        out: dict[str, MemoryRecord] = {}
        with self._use_conn(conn, immediate=False, read_only=True) as c:
            ptr_map = self._fetch_pointers_map(c, unique_ids)
            for chunk in _chunks(unique_ids):
                placeholders = ",".join("?" for _ in chunk)
                rows = c.execute(f"SELECT * FROM memories WHERE id IN ({placeholders});", chunk).fetchall()
                for r in rows:
                    out[r["id"]] = self._row_to_memory(r, ptr_map.get(r["id"], []))
        return out

    def list_memories(
        self,
        project_id: str = "default",
        tiers: list[MemoryTier] | None = None,
        statuses: list[MemoryStatus] | None = None,
        limit: int = 100,
        offset: int = 0,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> list[MemoryRecord]:
        """按层级与状态分页筛选记忆节点列表（禁止负 limit）。"""
        if limit <= 0:
            return []
        safe_offset = max(0, offset)
        clauses = ["project_id = ?"]
        params: list[object] = [project_id]

        if tiers:
            placeholders = ",".join("?" for _ in tiers)
            clauses.append(f"tier IN ({placeholders})")
            params.extend(t.value for t in tiers)

        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(s.value for s in statuses)

        params.extend([limit, safe_offset])
        sql = (
            f"SELECT * FROM memories WHERE {' AND '.join(clauses)} "
            "ORDER BY surprise_score DESC, updated_at DESC LIMIT ? OFFSET ?;"
        )
        with self._use_conn(conn, immediate=False, read_only=True) as c:
            rows = c.execute(sql, params).fetchall()
            ids = [r["id"] for r in rows]
            ptr_map = self._fetch_pointers_map(c, ids)
            return [self._row_to_memory(r, ptr_map.get(r["id"], [])) for r in rows]

    def get_project_status(
        self,
        project_id: str = "default",
        *,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        """在统一只读快照内按状态和层级精确聚合统计项目信息，不受字符预算截断影响。"""
        with self._use_conn(conn, immediate=False, read_only=True) as c:
            if not c.in_transaction:
                c.execute("BEGIN DEFERRED;")
            mem_row = c.execute(
                """
                SELECT
                    SUM(CASE WHEN status = 'active' AND tier = 'L1_PINNED' THEN 1 ELSE 0 END) AS l1_pinned,
                    SUM(CASE WHEN status = 'active' AND tier = 'L2_GIST' THEN 1 ELSE 0 END) AS l2_gist,
                    SUM(CASE WHEN status = 'active' AND tier = 'L3_ARCHIVE' THEN 1 ELSE 0 END) AS l3_archive,
                    SUM(CASE WHEN status = 'superseded' THEN 1 ELSE 0 END) AS superseded_guardrails
                FROM memories
                WHERE project_id = ?;
                """,
                (project_id,),
            ).fetchone()
            open_conflict_cnt = int(
                c.execute(
                    "SELECT COUNT(*) FROM conflicts WHERE project_id = ? AND status = 'open';",
                    (project_id,),
                ).fetchone()[0]
            )
            pending_dream_cnt = int(
                c.execute(
                    "SELECT COUNT(*) FROM dream_queue WHERE project_id = ? AND status = 'pending';",
                    (project_id,),
                ).fetchone()[0]
            )
            open_conflicts = [
                c_rec.model_dump()
                for c_rec in self.list_open_conflicts(project_id=project_id, limit=50, conn=c)
            ]
            l1_rows = c.execute(
                "SELECT title FROM memories WHERE project_id = ? AND tier = 'L1_PINNED' AND status = 'active' ORDER BY surprise_score DESC, updated_at DESC LIMIT 100;",
                (project_id,),
            ).fetchall()
            return {
                "counts": {
                    "l1_pinned": int(mem_row["l1_pinned"] or 0),
                    "l2_gist": int(mem_row["l2_gist"] or 0),
                    "l3_archive": int(mem_row["l3_archive"] or 0),
                    "superseded_guardrails": int(mem_row["superseded_guardrails"] or 0),
                    "open_conflicts": open_conflict_cnt,
                    "pending_dream_tasks": pending_dream_cnt,
                },
                "open_conflicts": open_conflicts,
                "l1_titles": [r["title"] for r in l1_rows],
            }

    def update_memory(
        self,
        memory_id: str,
        *,
        tier: MemoryTier | None = None,
        title: str | None = None,
        content: str | None = None,
        tags: list[str] | None = None,
        status: MemoryStatus | None = None,
        surprise_score: float | None = None,
        decay_score: float | None = None,
        access_count: int | None = None,
        valid_to: str | None = _UNSET,
        touch_access: bool = False,
        conn: sqlite3.Connection | None = None,
    ) -> MemoryRecord | None:
        """在单一写事务内先校验模型再原子落库，仅文本或标签变化时重建 FTS5 索引。"""
        with self._use_conn(conn, immediate=True) as c:
            row = c.execute("SELECT rowid, * FROM memories WHERE id = ?;", (memory_id,)).fetchone()
            if row is None:
                return None
            ptrs = self.get_pointers_for_memory(c, memory_id)
            existing = self._row_to_memory(row, ptrs)
            mem_rowid = int(row["rowid"])

            now = utc_now_iso()
            new_tier = tier or existing.tier
            new_title = title if title is not None else existing.title
            new_content = content if content is not None else existing.content
            new_tags = tags if tags is not None else existing.tags
            new_status = status or existing.status
            new_surprise = surprise_score if surprise_score is not None else existing.surprise_score
            new_decay = decay_score if decay_score is not None else existing.decay_score
            new_valid_to = existing.valid_to if valid_to is _UNSET else valid_to
            new_access_count = (
                access_count
                if access_count is not None
                else existing.access_count + (1 if touch_access else 0)
            )
            new_last_accessed = now if touch_access else existing.last_accessed_at

            # 先构造并完成 Pydantic 边界校验，避免校验失败前污染表数据
            updated = MemoryRecord(
                id=existing.id,
                project_id=existing.project_id,
                tier=new_tier,
                kind=existing.kind,
                title=new_title,
                content=new_content,
                tags=new_tags,
                status=new_status,
                surprise_score=new_surprise,
                decay_score=new_decay,
                access_count=new_access_count,
                valid_from=existing.valid_from,
                valid_to=new_valid_to,
                last_accessed_at=new_last_accessed,
                created_at=existing.created_at,
                updated_at=now,
                pointers=existing.pointers,
            )

            c.execute(
                """
                UPDATE memories
                SET tier = ?, title = ?, content = ?, tags = ?, status = ?,
                    surprise_score = ?, decay_score = ?, access_count = ?,
                    valid_to = ?, last_accessed_at = ?, updated_at = ?
                WHERE id = ?;
                """,
                (
                    updated.tier.value,
                    updated.title,
                    updated.content,
                    json.dumps(updated.tags, ensure_ascii=False),
                    updated.status.value,
                    updated.surprise_score,
                    updated.decay_score,
                    updated.access_count,
                    updated.valid_to,
                    updated.last_accessed_at,
                    updated.updated_at,
                    memory_id,
                ),
            )

            text_changed = (
                updated.title != existing.title
                or updated.content != existing.content
                or updated.tags != existing.tags
            )
            if text_changed:
                self._sync_fts(c, updated, mem_rowid=mem_rowid, is_new=False)

            return updated

    def batch_update_decay_and_tier(
        self,
        updates: list[tuple[str, float, MemoryTier | None]],
        *,
        conn: sqlite3.Connection | None = None,
    ) -> int:
        """批量更新衰减分与层级，仅作用于仍处于活跃 L2_GIST 态的节点（防止覆盖并发 L1 pin）。"""
        if not updates:
            return 0
        with self._use_conn(conn, immediate=True) as c:
            changed = 0
            for mem_id, new_decay, new_tier in updates:
                clamped = max(0.0, min(1.0, float(new_decay)))
                if new_tier is not None:
                    cur = c.execute(
                        "UPDATE memories SET decay_score = ?, tier = ? WHERE id = ? AND tier = 'L2_GIST' AND status = 'active';",
                        (clamped, new_tier.value, mem_id),
                    )
                else:
                    cur = c.execute(
                        "UPDATE memories SET decay_score = ? WHERE id = ? AND tier = 'L2_GIST' AND status = 'active';",
                        (clamped, mem_id),
                    )
                changed += cur.rowcount
            return changed

    def delete_memory(self, memory_id: str, *, conn: sqlite3.Connection | None = None) -> bool:
        """物理删除指定记忆节点及按 rowid O(log N) 清理 FTS 记录。"""
        with self._use_conn(conn, immediate=True) as c:
            row = c.execute("SELECT rowid FROM memories WHERE id = ?;", (memory_id,)).fetchone()
            if row is not None:
                c.execute("DELETE FROM memories_fts WHERE rowid = ?;", (int(row["rowid"]),))
            cur = c.execute("DELETE FROM memories WHERE id = ?;", (memory_id,))
            return cur.rowcount > 0

    def add_pointer(self, pointer: PointerRecord, *, conn: sqlite3.Connection | None = None) -> PointerRecord:
        """为已有记忆节点附加原文指针。"""
        with self._use_conn(conn, immediate=True) as c:
            c.execute(
                """
                INSERT INTO pointers (
                    id, memory_id, source_type, uri, start_line, end_line,
                    anchor_text, anchor_offset, tail_anchor, tail_offset, snippet_hash, verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    pointer.id,
                    pointer.memory_id,
                    pointer.source_type,
                    pointer.uri,
                    pointer.start_line,
                    pointer.end_line,
                    pointer.anchor_text,
                    pointer.anchor_offset,
                    pointer.tail_anchor,
                    pointer.tail_offset,
                    pointer.snippet_hash,
                    pointer.verified_at,
                ),
            )
        return pointer

    def reassign_pointer(
        self,
        pointer_id: str,
        new_memory_id: str,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> bool:
        """安全迁移指针归属至新记忆节点（避免复制插入导致的主键冲突）。"""
        with self._use_conn(conn, immediate=True) as c:
            cur = c.execute(
                "UPDATE pointers SET memory_id = ? WHERE id = ?;",
                (new_memory_id, pointer_id),
            )
            return cur.rowcount > 0

    def delete_pointers(self, pointer_ids: list[str], *, conn: sqlite3.Connection | None = None) -> int:
        """批量删除多余的重复指针记录。"""
        if not pointer_ids:
            return 0
        removed = 0
        with self._use_conn(conn, immediate=True) as c:
            for chunk in _chunks(pointer_ids):
                placeholders = ",".join("?" for _ in chunk)
                cur = c.execute(f"DELETE FROM pointers WHERE id IN ({placeholders});", chunk)
                removed += cur.rowcount
        return removed

    def get_pointer(self, pointer_id: str, *, conn: sqlite3.Connection | None = None) -> PointerRecord | None:
        with self._use_conn(conn, immediate=False, read_only=True) as c:
            row = c.execute("SELECT * FROM pointers WHERE id = ?;", (pointer_id,)).fetchone()
            return self._row_to_pointer(row) if row else None

    def list_all_pointers(
        self,
        project_id: str = "default",
        *,
        active_only: bool = True,
        conn: sqlite3.Connection | None = None,
    ) -> list[PointerRecord]:
        with self._use_conn(conn, immediate=False, read_only=True) as c:
            status_clause = "AND m.status = 'active'" if active_only else ""
            rows = c.execute(
                f"""
                SELECT p.* FROM pointers p
                JOIN memories m ON p.memory_id = m.id
                WHERE m.project_id = ? {status_clause};
                """,
                (project_id,),
            ).fetchall()
            return [self._row_to_pointer(r) for r in rows]

    def update_pointer_location(
        self,
        pointer_id: str,
        start_line: int,
        end_line: int,
        snippet_hash: str,
        *,
        anchor_offset: int | None = None,
        tail_anchor: str | None = None,
        tail_offset: int | None = None,
        expected: PointerRecord | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> bool:
        """在自愈重定位成功后更新指针位置、首尾锚点偏移与校验和。"""
        set_parts = ["start_line = ?", "end_line = ?", "snippet_hash = ?", "verified_at = ?"]
        params: list[object] = [start_line, end_line, snippet_hash, utc_now_iso()]
        if anchor_offset is not None:
            set_parts.append("anchor_offset = ?")
            params.append(anchor_offset)
        if tail_anchor is not None:
            set_parts.append("tail_anchor = ?")
            params.append(tail_anchor)
        if tail_offset is not None:
            set_parts.append("tail_offset = ?")
            params.append(tail_offset)
        params.append(pointer_id)

        with self._use_conn(conn, immediate=True) as c:
            if expected is not None and self.get_pointer(pointer_id, conn=c) != expected:
                return False
            cur = c.execute(f"UPDATE pointers SET {', '.join(set_parts)} WHERE id = ?;", params)
            return cur.rowcount > 0

    def add_edge(self, edge: CausalEdgeRecord, *, conn: sqlite3.Connection | None = None) -> CausalEdgeRecord:
        """添加一条因果或演化关系边（重复边幂等忽略，禁止自环）。"""
        with self._use_conn(conn, immediate=True) as c:
            c.execute(
                """
                INSERT OR IGNORE INTO causal_edges (id, project_id, from_id, to_id, relation, rationale, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    edge.id,
                    edge.project_id,
                    edge.from_id,
                    edge.to_id,
                    edge.relation.value,
                    edge.rationale,
                    edge.created_at,
                ),
            )
        return edge

    def redirect_edges(
        self,
        old_memory_id: str,
        new_memory_id: str,
        *,
        project_id: str,
        conn: sqlite3.Connection | None = None,
    ) -> int:
        """合并重复记忆时将旧节点的因果边安全重定向至保留节点，避免自环或唯一键冲突。"""
        if old_memory_id == new_memory_id:
            return 0
        moved = 0
        with self._use_conn(conn, immediate=True) as c:
            rows = c.execute(
                "SELECT * FROM causal_edges WHERE project_id = ? AND (from_id = ? OR to_id = ?);",
                (project_id, old_memory_id, old_memory_id),
            ).fetchall()
            for r in rows:
                new_from = new_memory_id if r["from_id"] == old_memory_id else r["from_id"]
                new_to = new_memory_id if r["to_id"] == old_memory_id else r["to_id"]
                if new_from == new_to:
                    c.execute("DELETE FROM causal_edges WHERE id = ?;", (r["id"],))
                    continue
                exists = c.execute(
                    """
                    SELECT 1 FROM causal_edges
                    WHERE project_id = ? AND from_id = ? AND to_id = ? AND relation = ? AND id != ?;
                    """,
                    (project_id, new_from, new_to, r["relation"], r["id"]),
                ).fetchone()
                if exists:
                    c.execute("DELETE FROM causal_edges WHERE id = ?;", (r["id"],))
                else:
                    c.execute(
                        "UPDATE causal_edges SET from_id = ?, to_id = ? WHERE id = ?;",
                        (new_from, new_to, r["id"]),
                    )
                    moved += 1
        return moved

    def get_edges_for_nodes(
        self,
        node_ids: list[str],
        *,
        project_id: str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> list[CausalEdgeRecord]:
        """分块查询与给定节点集合相连的同项目因果边（防参数超限）。"""
        unique_ids = list(dict.fromkeys(node_ids))
        if not unique_ids:
            return []
        edge_map: dict[str, CausalEdgeRecord] = {}
        with self._use_conn(conn, immediate=False, read_only=True) as c:
            for chunk in _chunks(unique_ids):
                placeholders = ",".join("?" for _ in chunk)
                params: list[object] = [*chunk, *chunk]
                proj_clause = ""
                if project_id is not None:
                    proj_clause = "AND project_id = ? "
                    params.append(project_id)
                sql = (
                    f"SELECT * FROM causal_edges WHERE (from_id IN ({placeholders}) "
                    f"OR to_id IN ({placeholders})) {proj_clause}ORDER BY created_at DESC;"
                )
                for r in c.execute(sql, params).fetchall():
                    edge_map[r["id"]] = self._row_to_edge(r)
        return sorted(edge_map.values(), key=lambda e: e.created_at, reverse=True)

    def add_conflict(self, conflict: ConflictRecord, *, conn: sqlite3.Connection | None = None) -> ConflictRecord:
        """记录一条潜在的核心约束冲突告警。"""
        with self._use_conn(conn, immediate=True) as c:
            c.execute(
                """
                INSERT INTO conflicts (
                    id, project_id, pinned_memory_id, candidate_memory_id,
                    description, severity, status, created_at, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    conflict.id,
                    conflict.project_id,
                    conflict.pinned_memory_id,
                    conflict.candidate_memory_id,
                    conflict.description,
                    conflict.severity.value,
                    conflict.status.value,
                    conflict.created_at,
                    conflict.resolved_at,
                ),
            )
        return conflict

    def list_open_conflicts(
        self,
        project_id: str = "default",
        *,
        limit: int | None = 100,
        memory_id: str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> list[ConflictRecord]:
        if limit is not None and limit <= 0:
            return []
        sql = "SELECT * FROM conflicts WHERE project_id = ? AND status = 'open'"
        params: list[object] = [project_id]
        if memory_id is not None:
            sql += " AND (pinned_memory_id = ? OR candidate_memory_id = ?)"
            params.extend((memory_id, memory_id))
        sql += " ORDER BY created_at DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._use_conn(conn, immediate=False, read_only=True) as c:
            rows = c.execute(sql, params).fetchall()
            return [self._row_to_conflict(r) for r in rows]

    def resolve_conflict(
        self,
        conflict_id: str,
        status: ConflictStatus = ConflictStatus.RESOLVED,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> bool:
        with self._use_conn(conn, immediate=True) as c:
            cur = c.execute(
                "UPDATE conflicts SET status = ?, resolved_at = ? WHERE id = ?;",
                (status.value, utc_now_iso(), conflict_id),
            )
            return cur.rowcount > 0

    def resolve_conflicts_for_memory(
        self,
        memory_id: str,
        status: ConflictStatus = ConflictStatus.DISMISSED,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> int:
        """在记忆被废止或遗忘时联动清理相关联的未决冲突，防止幽灵告警。"""
        with self._use_conn(conn, immediate=True) as c:
            cur = c.execute(
                """
                UPDATE conflicts
                SET status = ?, resolved_at = ?
                WHERE status = 'open' AND (pinned_memory_id = ? OR candidate_memory_id = ?);
                """,
                (status.value, utc_now_iso(), memory_id, memory_id),
            )
            return cur.rowcount

    def redirect_conflicts(
        self,
        old_memory_id: str,
        new_memory_id: str,
        *,
        project_id: str,
        conn: sqlite3.Connection | None = None,
    ) -> int:
        """合并重复记忆时迁移旧节点上的未决冲突至保留节点（已存在同对或自冲突时关闭）。"""
        if old_memory_id == new_memory_id:
            return 0
        now = utc_now_iso()
        moved = 0
        with self._use_conn(conn, immediate=True) as c:
            rows = c.execute(
                """
                SELECT id, pinned_memory_id, candidate_memory_id
                FROM conflicts
                WHERE project_id = ? AND status = 'open'
                  AND (candidate_memory_id = ? OR pinned_memory_id = ?);
                """,
                (project_id, old_memory_id, old_memory_id),
            ).fetchall()
            for r in rows:
                if r["pinned_memory_id"] == old_memory_id or r["pinned_memory_id"] == new_memory_id:
                    c.execute(
                        "UPDATE conflicts SET status = ?, resolved_at = ? WHERE id = ?;",
                        (ConflictStatus.DISMISSED.value, now, r["id"]),
                    )
                    continue
                dup = c.execute(
                    """
                    SELECT 1 FROM conflicts
                    WHERE project_id = ? AND status = 'open' AND id != ?
                      AND (
                        (pinned_memory_id = ? AND candidate_memory_id = ?)
                        OR (pinned_memory_id = ? AND candidate_memory_id = ?)
                      );
                    """,
                    (
                        project_id,
                        r["id"],
                        r["pinned_memory_id"],
                        new_memory_id,
                        new_memory_id,
                        r["pinned_memory_id"],
                    ),
                ).fetchone()
                if dup:
                    c.execute(
                        "UPDATE conflicts SET status = ?, resolved_at = ? WHERE id = ?;",
                        (ConflictStatus.DISMISSED.value, now, r["id"]),
                    )
                else:
                    c.execute(
                        "UPDATE conflicts SET candidate_memory_id = ? WHERE id = ?;",
                        (new_memory_id, r["id"]),
                    )
                    moved += 1
        return moved

    def enqueue_dream_task(
        self,
        task: DreamTaskRecord,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> DreamTaskRecord:
        """将观察事件写入微睡眠异步队列。"""
        with self._use_conn(conn, immediate=True) as c:
            c.execute(
                """
                INSERT INTO dream_queue (
                    id, project_id, event_type, payload_json, status,
                    attempts, claimed_at, error_message, created_at, processed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    task.id,
                    task.project_id,
                    task.event_type,
                    json.dumps(task.payload, ensure_ascii=False),
                    task.status.value,
                    task.attempts,
                    task.claimed_at,
                    task.error_message,
                    task.created_at,
                    task.processed_at,
                ),
            )
        return task

    def list_pending_dream_tasks(
        self,
        project_id: str = "default",
        limit: int = 50,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> list[DreamTaskRecord]:
        if limit <= 0:
            return []
        with self._use_conn(conn, immediate=False, read_only=True) as c:
            rows = c.execute(
                "SELECT * FROM dream_queue WHERE project_id = ? AND status = 'pending' ORDER BY created_at ASC LIMIT ?;",
                (project_id, limit),
            ).fetchall()
            return [self._row_to_dream_task(r) for r in rows]

    def claim_pending_dream_tasks(
        self,
        project_id: str = "default",
        limit: int = 50,
        *,
        stale_after_seconds: int = 300,
        max_attempts: int = 3,
        conn: sqlite3.Connection | None = None,
    ) -> list[DreamTaskRecord]:
        """原子回收僵尸 processing 任务后认领待处理微睡眠任务。"""
        if limit <= 0:
            return []
        now = utc_now_iso()
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=max(1, stale_after_seconds))).isoformat(
            timespec="microseconds"
        )
        with self._use_conn(conn, immediate=True) as c:
            # 1. 回收超过租约但尚未达重试上限的僵尸任务
            c.execute(
                """
                UPDATE dream_queue
                SET status = 'pending', error_message = 'stale_processing_reclaimed'
                WHERE project_id = ? AND status = 'processing'
                  AND (claimed_at IS NULL OR claimed_at < ?)
                  AND attempts < ?;
                """,
                (project_id, cutoff, max_attempts),
            )
            # 超出重试上限的僵尸任务标为失败
            c.execute(
                """
                UPDATE dream_queue
                SET status = 'failed', error_message = 'max_attempts_exceeded', processed_at = ?
                WHERE project_id = ? AND status = 'processing'
                  AND (claimed_at IS NULL OR claimed_at < ?)
                  AND attempts >= ?;
                """,
                (now, project_id, cutoff, max_attempts),
            )

            # 2. 认领待执行任务
            rows = c.execute(
                "SELECT * FROM dream_queue WHERE project_id = ? AND status = 'pending' ORDER BY created_at ASC LIMIT ?;",
                (project_id, limit),
            ).fetchall()
            if not rows:
                return []
            ids = [r["id"] for r in rows]
            for chunk in _chunks(ids):
                placeholders = ",".join("?" for _ in chunk)
                c.execute(
                    f"UPDATE dream_queue SET status = 'processing', claimed_at = ?, attempts = attempts + 1 WHERE id IN ({placeholders});",
                    [now, *chunk],
                )

            tasks: list[DreamTaskRecord] = []
            for r in rows:
                t = self._row_to_dream_task(r)
                t.status = DreamTaskStatus.PROCESSING
                t.claimed_at = now
                t.attempts += 1
                tasks.append(t)
            return tasks

    def mark_dream_task(
        self,
        task_id: str,
        status: str | DreamTaskStatus,
        error_message: str | None = None,
        *,
        expected_attempts: int | None = None,
        require_processing: bool = False,
        conn: sqlite3.Connection | None = None,
    ) -> bool:
        """更新微睡眠任务状态；支持按 processing 与认领代数做租约并发保护。"""
        st_val = status.value if isinstance(status, DreamTaskStatus) else str(status)
        clauses = ["id = ?"]
        params: list[object] = [st_val, error_message, utc_now_iso(), task_id]
        if require_processing:
            clauses.append("status = 'processing'")
        if expected_attempts is not None:
            clauses.append("attempts = ?")
            params.append(expected_attempts)

        with self._use_conn(conn, immediate=True) as c:
            cur = c.execute(
                f"UPDATE dream_queue SET status = ?, error_message = ?, processed_at = ? WHERE {' AND '.join(clauses)};",
                params,
            )
            return cur.rowcount > 0

    def search_memories_text(
        self,
        query: str,
        *,
        project_id: str = "default",
        tiers: list[MemoryTier] | None = None,
        include_superseded: bool = False,
        limit: int = 10,
        conn: sqlite3.Connection | None = None,
    ) -> list[MemoryRecord]:
        """混合全文检索：在统一读快照下执行 FTS5 加权匹配与转义 LIKE 回退。"""
        if limit <= 0:
            return []
        q = query.strip()
        allowed_statuses = [MemoryStatus.ACTIVE.value]
        if include_superseded:
            allowed_statuses.append(MemoryStatus.SUPERSEDED.value)
        allowed_status_enums = [MemoryStatus(s) for s in allowed_statuses]

        if not q:
            return self.list_memories(
                project_id=project_id,
                tiers=tiers,
                statuses=allowed_status_enums,
                limit=limit,
                conn=conn,
            )

        status_placeholders = ",".join("?" for _ in allowed_statuses)
        tier_clause = ""
        tier_params: list[object] = []
        if tiers:
            t_ph = ",".join("?" for _ in tiers)
            tier_clause = f"AND m.tier IN ({t_ph})"
            tier_params = [t.value for t in tiers]

        tokens = [tok for tok in _QUERY_SPLIT_RE.split(q) if tok]
        if not tokens:
            tokens = [q]
        tokens = list(dict.fromkeys(tokens))[:12]

        matched_ids: list[str] = []
        with self._use_conn(conn, immediate=False, read_only=True) as c:
            if not c.in_transaction:
                c.execute("BEGIN DEFERRED;")
            # 阶段 1：只要存在可走 FTS5 的长词元，先走 FTS5 倒排筛候选并在同条 SQL 内过滤短词（防单短词整句短路）
            fts_min_len = 3 if self._fts_tokenizer == "trigram" else 1
            fts_tokens = [tok for tok in tokens if len(tok) >= fts_min_len]
            short_tokens = [tok for tok in tokens if len(tok) < fts_min_len]
            if fts_tokens:
                fts_expr = " AND ".join('"' + tok.replace('"', '""') + '"' for tok in fts_tokens)
                short_clauses: list[str] = []
                short_params: list[object] = []
                for stok in short_tokens:
                    pat = f"%{_escape_like(stok)}%"
                    # 使用索引中的标签原文，避免命中 memories.tags 的 JSON 引号或转义符。
                    short_clauses.append(
                        "(m.title LIKE ? ESCAPE '\\' OR m.content LIKE ? ESCAPE '\\' OR f.tags LIKE ? ESCAPE '\\')"
                    )
                    short_params.extend([pat, pat, pat])
                short_sql = f"AND {' AND '.join(short_clauses)}" if short_clauses else ""
                try:
                    fts_rows = c.execute(
                        f"""
                        SELECT m.id
                        FROM memories_fts f
                        JOIN memories m ON f.rowid = m.rowid AND f.memory_id = m.id
                        WHERE f.project_id = ?
                          AND m.status IN ({status_placeholders})
                          {tier_clause}
                          AND memories_fts MATCH ?
                          {short_sql}
                        ORDER BY bm25(memories_fts, 0.0, 0.0, 3.0, 1.0, 2.0), m.surprise_score DESC
                        LIMIT ?;
                        """,
                        [project_id, *allowed_statuses, *tier_params, fts_expr, *short_params, limit],
                    ).fetchall()
                    matched_ids = [r["id"] for r in fts_rows]
                except sqlite3.OperationalError:
                    matched_ids = []

            # 阶段 2：短词或全词 FTS 未满 limit 时，使用转义 LIKE 按命中词数与字段权重排序补齐
            if len(matched_ids) < limit:
                score_parts: list[str] = []
                score_params: list[object] = []
                or_clauses: list[str] = []
                or_params: list[object] = []
                for tok in tokens:
                    pat = f"%{_escape_like(tok)}%"
                    or_clauses.append(
                        "(m.title LIKE ? ESCAPE '\\' OR m.content LIKE ? ESCAPE '\\' OR f.tags LIKE ? ESCAPE '\\')"
                    )
                    or_params.extend([pat, pat, pat])
                    score_parts.append(
                        "(CASE WHEN m.title LIKE ? ESCAPE '\\' THEN 3 ELSE 0 END "
                        "+ CASE WHEN f.tags LIKE ? ESCAPE '\\' THEN 2 ELSE 0 END "
                        "+ CASE WHEN m.content LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END)"
                    )
                    score_params.extend([pat, pat, pat])

                not_in_clause = ""
                if matched_ids:
                    ex_ph = ",".join("?" for _ in matched_ids)
                    not_in_clause = f"AND m.id NOT IN ({ex_ph})"

                relevance_expr = " + ".join(score_parts)
                like_sql = f"""
                    SELECT m.id
                    FROM memories m
                    LEFT JOIN memories_fts f ON f.rowid = m.rowid AND f.memory_id = m.id
                    WHERE m.project_id = ?
                      AND m.status IN ({status_placeholders})
                      {tier_clause}
                      {not_in_clause}
                      AND ({' OR '.join(or_clauses)})
                    ORDER BY ({relevance_expr}) DESC, m.surprise_score DESC, m.decay_score DESC, m.updated_at DESC
                    LIMIT ?;
                """
                rows = c.execute(
                    like_sql,
                    [
                        project_id,
                        *allowed_statuses,
                        *tier_params,
                        *matched_ids,
                        *or_params,
                        *score_params,
                        limit - len(matched_ids),
                    ],
                ).fetchall()
                matched_ids.extend(r["id"] for r in rows)

            mem_map = self.get_memories_batch(matched_ids, conn=c)
            allowed_set = set(allowed_status_enums)
            return [
                mem_map[mid]
                for mid in matched_ids
                if mid in mem_map and mem_map[mid].status in allowed_set
            ]
