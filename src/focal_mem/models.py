"""FocalMem 核心数据模型与枚举定义。"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


def utc_now_iso() -> str:
    """生成固定微秒精度的标准 UTC ISO-8601 时间戳字符串。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def new_id(prefix: str) -> str:
    """生成带语义前缀的短 UUID 标识符。"""
    return f"{prefix}_{uuid4().hex[:12]}"


class MemoryTier(str, Enum):
    """视觉焦距三级分辨率层级。"""

    L1_PINNED = "L1_PINNED"
    L2_GIST = "L2_GIST"
    L3_ARCHIVE = "L3_ARCHIVE"


class MemoryKind(str, Enum):
    """记忆节点语义类型。"""

    CONSTRAINT = "constraint"
    DECISION = "decision"
    FACT = "fact"
    ENTITY = "entity"
    EPISODIC = "episodic"


class MemoryStatus(str, Enum):
    """记忆生命周期状态（用于主动遗忘与废案隔离）。"""

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    FORGOTTEN = "forgotten"


class EdgeRelation(str, Enum):
    """因果与演化图谱边类型。"""

    CAUSES = "causes"
    DEPENDS_ON = "depends_on"
    SUPERSEDES = "supersedes"
    CONTRADICTS = "contradicts"
    RELATED_TO = "related_to"


class ConflictSeverity(str, Enum):
    """设定冲突告警严重度分级。"""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class ConflictStatus(str, Enum):
    """设定冲突告警状态。"""

    OPEN = "open"
    RESOLVED = "resolved"
    DISMISSED = "dismissed"


class DreamTaskStatus(str, Enum):
    """微睡眠队列任务状态。"""

    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


class PointerRecord(BaseModel):
    """指向磁盘原文或会话记录的自愈型指针记录。"""

    id: str = Field(default_factory=lambda: new_id("ptr"))
    memory_id: str
    source_type: str = "file"
    uri: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    anchor_text: str = ""
    anchor_offset: int = Field(default=0, ge=0)
    tail_anchor: str = ""
    tail_offset: int | None = Field(default=0, ge=0, description="尾锚点距末行的偏移，旧库未知时为空")
    snippet_hash: str = ""
    verified_at: str = Field(default_factory=utc_now_iso)

    @model_validator(mode="after")
    def _validate_line_order(self) -> PointerRecord:
        if self.end_line < self.start_line:
            raise ValueError(f"结束行号 ({self.end_line}) 不能小于起始行号 ({self.start_line})")
        return self


class MemoryRecord(BaseModel):
    """分层记忆节点记录。"""

    id: str = Field(default_factory=lambda: new_id("mem"))
    project_id: str = "default"
    tier: MemoryTier = MemoryTier.L2_GIST
    kind: MemoryKind = MemoryKind.FACT
    title: str
    content: str
    tags: list[str] = Field(default_factory=list)
    status: MemoryStatus = MemoryStatus.ACTIVE
    surprise_score: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    decay_score: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)
    access_count: int = Field(default=0, ge=0)
    valid_from: str = ""
    valid_to: str | None = None
    last_accessed_at: str = ""
    created_at: str = ""
    updated_at: str = ""
    pointers: list[PointerRecord] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _share_initial_timestamp(cls, data: Any) -> Any:
        if isinstance(data, dict):
            now = utc_now_iso()
            copied = dict(data)
            for field in ("valid_from", "last_accessed_at", "created_at", "updated_at"):
                if not copied.get(field):
                    copied[field] = now
            return copied
        return data


class CausalEdgeRecord(BaseModel):
    """因果/演化图谱边记录。"""

    id: str = Field(default_factory=lambda: new_id("edge"))
    project_id: str = "default"
    from_id: str
    to_id: str
    relation: EdgeRelation
    rationale: str = ""
    created_at: str = Field(default_factory=utc_now_iso)

    @model_validator(mode="after")
    def _prevent_self_loop(self) -> CausalEdgeRecord:
        if self.from_id == self.to_id:
            raise ValueError("因果边禁止自环（from_id 不能等于 to_id）")
        return self


class ConflictRecord(BaseModel):
    """核心铁律冲突告警记录。"""

    id: str = Field(default_factory=lambda: new_id("conf"))
    project_id: str = "default"
    pinned_memory_id: str
    candidate_memory_id: str | None = None
    description: str
    severity: ConflictSeverity = ConflictSeverity.WARNING
    status: ConflictStatus = ConflictStatus.OPEN
    created_at: str = Field(default_factory=utc_now_iso)
    resolved_at: str | None = None


class DreamTaskRecord(BaseModel):
    """微睡眠异步整理任务队列记录。"""

    id: str = Field(default_factory=lambda: new_id("drm"))
    project_id: str = "default"
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    status: DreamTaskStatus = DreamTaskStatus.PENDING
    attempts: int = Field(default=0, ge=0)
    claimed_at: str | None = None
    error_message: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    processed_at: str | None = None


class HydratedSnippet(BaseModel):
    """通过指针按需拉回高清层的原文切片结果。"""

    pointer_id: str
    memory_id: str
    uri: str
    start_line: int
    end_line: int
    context_start_line: int
    context_end_line: int
    content: str
    healed: bool = False
    truncated: bool = False
    status_note: str = "ok"
