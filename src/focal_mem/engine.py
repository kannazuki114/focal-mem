"""FocalMem 核心调度引擎：视觉焦距打包、因果检索、主动遗忘与快照导出。"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from focal_mem.db import FocalDatabase
from focal_mem.models import (
    CausalEdgeRecord,
    ConflictRecord,
    ConflictSeverity,
    ConflictStatus,
    EdgeRelation,
    HydratedSnippet,
    MemoryKind,
    MemoryRecord,
    MemoryStatus,
    MemoryTier,
    PointerRecord,
    utc_now_iso,
)
from focal_mem.pointer import build_pointer, read_pointer

_NEGATION_OR_CHANGE_MARKERS = (
    "不再", "不要", "取消", "废弃", "禁用", "删除", "移除", "禁止", "关闭", "停用", "放弃",
    "改为", "改成", "改用", "替换为", "取代", "推翻", "不可", "严禁", "绝不",
    "stop using", "deprecated", "replaced by", "never", "avoid", "disable", "forbid",
)

_POLARITY_PAIRS = (
    ({"启用", "开启", "打开", "允许", "保留", "enable", "allow"}, {"禁用", "关闭", "停用", "禁止", "取消", "删除", "移除", "disable", "forbid", "never"}),
    ({"必须", "强制", "仅限", "must", "only"}, {"取消", "可选", "不再", "无需", "放弃", "optional", "skip"}),
)

_STOP_TERMS = {
    "系统", "数据", "数据库", "功能", "接口", "方案", "配置", "逻辑", "代码", "文件", "项目",
    "设定", "模式", "方式", "内容", "记录", "要求", "支持", "实现", "处理", "当前", "后续",
    "测试", "阶段", "默认", "必须", "禁止", "决定", "采用", "使用", "改为", "改成", "取消",
    "the", "and", "for", "with", "use", "using", "this", "that", "from", "into",
}


def _gist_preview(text: str, max_chars: int = 180) -> str:
    compact = " ".join(text.strip().split())
    if len(compact) <= max_chars:
        return compact
    if max_chars < 4:
        return compact[:max_chars]
    return compact[: max_chars - 3] + "..."


def _extract_ascii_terms(text: str, tags: list[str] | None = None) -> set[str]:
    """提取去噪后的英文与数字关键词集合。"""
    combined = f"{text} {' '.join(tags or [])}"
    return {
        w.lower()
        for w in re.findall(r"[A-Za-z0-9_]{2,}", combined)
        if w.lower() not in _STOP_TERMS
    }


def _extract_cjk_chunks(text: str, tags: list[str] | None = None) -> list[str]:
    """提取去重后的连续中文片段列表。"""
    combined = f"{text} {' '.join(tags or [])}"
    return list(dict.fromkeys(re.findall(r"[\u4e00-\u9fff]{2,}", combined)))


def _longest_common_cjk_substrings(chunks_a: list[str], chunks_b: list[str]) -> list[str]:
    """查找两个中文片段集之间的极大公共连续子串，避免单一 3+ 字词被 2-gram 切分放大为多个特征。"""
    raw_matches: set[str] = set()
    for a in chunks_a:
        for b in chunks_b:
            la, lb = len(a), len(b)
            dp = [0] * (lb + 1)
            for i in range(1, la + 1):
                new_dp = [0] * (lb + 1)
                for j in range(1, lb + 1):
                    if a[i - 1] == b[j - 1]:
                        length = dp[j - 1] + 1
                        new_dp[j] = length
                        if length >= 2:
                            # 向后看一位，若下一字符不再相同，或到达任一字符串末尾，即为极大匹配段
                            if i == la or j == lb or a[i] != b[j]:
                                sub = a[i - length : i]
                                if sub not in _STOP_TERMS:
                                    raw_matches.add(sub)
                dp = new_dp

    # 剔除被更长公共串完全包含的子串，防止单次命中重复计数
    ordered = sorted(raw_matches, key=len, reverse=True)
    maximal: list[str] = []
    for sub in ordered:
        if any(sub != existing and sub in existing for existing in maximal):
            continue
        maximal.append(sub)
    return maximal


def _compute_concept_overlap(
    cand_ascii: set[str],
    cand_cjk: list[str],
    pin_ascii: set[str],
    pin_cjk: list[str],
) -> tuple[list[str], int]:
    """计算独立概念重叠列表与有效特征权重（3-5 字单个中文词严格计 1 权重）。"""
    ascii_hits = sorted(cand_ascii & pin_ascii)
    cjk_hits = _longest_common_cjk_substrings(cand_cjk, pin_cjk)
    weight = len(ascii_hits)
    for phrase in cjk_hits:
        # 若极大连续中文重合仅 2~5 字（如“世界观”“微服务”），封顶只计 1 个概念；>=6 字的整段短语计 2 权重
        weight += 2 if len(phrase) >= 6 else 1
    return [*cjk_hits, *ascii_hits], weight


def _extract_terms(text: str, tags: list[str] | None = None) -> set[str]:
    """兼容方法：提取英文关键词与连续中文概念集合。"""
    return _extract_ascii_terms(text, tags) | {
        c for c in _extract_cjk_chunks(text, tags) if c not in _STOP_TERMS
    }


def _has_marker(text_lower: str) -> bool:
    for m in _NEGATION_OR_CHANGE_MARKERS:
        if m.isascii():
            if re.search(rf"\b{re.escape(m)}\b", text_lower):
                return True
        elif m in text_lower:
            return True
    return False


def _has_opposite_polarity(text_a: str, text_b: str) -> bool:
    low_a, low_b = text_a.lower(), text_b.lower()
    for pos_words, neg_words in _POLARITY_PAIRS:
        a_pos = any((re.search(rf"\b{re.escape(w)}\b", low_a) if w.isascii() else w in low_a) for w in pos_words)
        a_neg = any((re.search(rf"\b{re.escape(w)}\b", low_a) if w.isascii() else w in low_a) for w in neg_words)
        b_pos = any((re.search(rf"\b{re.escape(w)}\b", low_b) if w.isascii() else w in low_b) for w in pos_words)
        b_neg = any((re.search(rf"\b{re.escape(w)}\b", low_b) if w.isascii() else w in low_b) for w in neg_words)
        if (a_pos and b_neg) or (a_neg and b_pos):
            return True
    return False


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def empty_bootstrap_pack(project_id: str = "default", *, max_chars: int = 8000) -> dict[str, Any]:
    """构造与真实空库完全同构的开局对焦空数据包（供缺库只读兜底复用）。"""
    safe_max_chars = max(1, max_chars)
    return {
        "project_id": project_id,
        "open_conflicts": [],
        "l1_pinned": [],
        "l2_gist": [],
        "superseded_guardrails": [],
        "budget": {
            "used_chars": 0,
            "max_chars": safe_max_chars,
            "truncated": False,
        },
    }


def empty_graph_result(
    query: str,
    *,
    depth: int = 1,
    include_superseded: bool = False,
) -> dict[str, Any]:
    """构造与真实空库完全同构的图谱检索空结果（供缺库只读兜底复用）。"""
    hops = max(0, min(2, depth))
    return {
        "query": query,
        "depth_applied": hops,
        "include_superseded": include_superseded,
        "nodes": [],
        "edges": [],
    }


def _clamp_unit(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} 必须为有限数值，当前传入: {value}")
    return max(0.0, min(1.0, float(value)))


def prepare_commit_payload(
    *,
    title: str,
    content: str,
    project_id: str = "default",
    tier: MemoryTier = MemoryTier.L2_GIST,
    kind: MemoryKind = MemoryKind.FACT,
    tags: list[str] | None = None,
    surprise_score: float = 0.6,
    file_path: str | None = None,
    start_line: int | None = None,
    end_line: int | None = None,
    anchor_text: str | None = None,
    prebuilt_pointer: PointerRecord | None = None,
    base_dir: Path,
    allow_outside_paths: bool = False,
) -> MemoryRecord:
    """在触及任何数据库或写锁前完成字段校验与可选指针哈希构建。"""
    clean_title = title.strip()
    clean_content = content.strip()
    if not clean_title or not clean_content:
        raise ValueError("记忆 title 与 content 均不可为空")

    mem = MemoryRecord(
        project_id=project_id,
        tier=tier,
        kind=kind,
        title=clean_title,
        content=clean_content,
        tags=tags or [],
        surprise_score=_clamp_unit(surprise_score, "surprise_score"),
    )

    if prebuilt_pointer is not None:
        mem.pointers.append(prebuilt_pointer.model_copy(update={"memory_id": mem.id}))
    elif file_path and file_path.strip():
        if start_line is None or end_line is None:
            raise ValueError("附加原文指针时必须同时提供 start_line 与 end_line")
        ptr = build_pointer(
            mem.id,
            file_path,
            start_line,
            end_line,
            anchor_text=anchor_text,
            base_dir=base_dir,
            allow_outside_base=allow_outside_paths,
        )
        mem.pointers.append(ptr)
    return mem


class FocalEngine:
    """分层上下文与因果记忆调度引擎。"""

    def __init__(
        self,
        db_path: str | Path,
        base_dir: str | Path | None = None,
        *,
        allow_outside_paths: bool = False,
        create_if_missing: bool = True,
        read_only: bool = False,
        upgrade_on_open: bool = True,
    ) -> None:
        self.db = FocalDatabase(
            db_path, create_if_missing=create_if_missing, read_only=read_only, upgrade_on_open=upgrade_on_open
        )
        self.base_dir = Path(base_dir).resolve() if base_dir else Path(db_path).resolve().parent
        self.allow_outside_paths = allow_outside_paths

    @property
    def db_identity(self) -> tuple[int, int] | None:
        return self.db.file_identity

    def verify_db_identity(self) -> None:
        """校验数据库文件在多阶段操作期间未被外部删除或同路径替换。"""
        self.db.verify_file_identity()

    def commit_memory(
        self,
        *,
        title: str,
        content: str,
        project_id: str = "default",
        tier: MemoryTier = MemoryTier.L2_GIST,
        kind: MemoryKind = MemoryKind.FACT,
        tags: list[str] | None = None,
        surprise_score: float = 0.6,
        file_path: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        anchor_text: str | None = None,
        prebuilt_pointer: PointerRecord | None = None,
        parent_id: str | None = None,
        relation: EdgeRelation = EdgeRelation.RELATED_TO,
        rationale: str = "",
        check_conflicts: bool = True,
        conn: Any = None,
    ) -> dict[str, Any]:
        """写入记忆节点（磁盘读取在写锁之外完成，支持复用外层事务或独立单事务原子提交）。"""
        mem = prepare_commit_payload(
            title=title,
            content=content,
            project_id=project_id,
            tier=tier,
            kind=kind,
            tags=tags,
            surprise_score=surprise_score,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            anchor_text=anchor_text,
            prebuilt_pointer=prebuilt_pointer,
            base_dir=self.base_dir,
            allow_outside_paths=self.allow_outside_paths,
        )

        def _persist(tx_conn: Any) -> tuple[CausalEdgeRecord | None, list[ConflictRecord]]:
            edge_obj: CausalEdgeRecord | None = None
            if parent_id:
                parent = self.db.get_memory(parent_id, conn=tx_conn)
                if parent is None:
                    raise ValueError(f"父记忆节点不存在: {parent_id}")
                if parent.project_id != project_id:
                    raise ValueError(f"禁止跨项目建立因果边: {parent.project_id} != {project_id}")

            self.db.insert_memory(mem, conn=tx_conn)

            if parent_id:
                edge_obj = CausalEdgeRecord(
                    project_id=project_id,
                    from_id=mem.id,
                    to_id=parent_id,
                    relation=relation,
                    rationale=rationale,
                )
                self.db.add_edge(edge_obj, conn=tx_conn)

            conflicts_found: list[ConflictRecord] = []
            if check_conflicts:
                conflicts_found = self._detect_pinned_conflicts(mem, conn=tx_conn)
            return edge_obj, conflicts_found

        if conn is not None:
            edge, detected_conflicts = _persist(conn)
        else:
            with self.db.transaction() as tx_conn:
                edge, detected_conflicts = _persist(tx_conn)

        return {
            "memory": mem.model_dump(),
            "edge": edge.model_dump() if edge else None,
            "conflicts": [c.model_dump() for c in detected_conflicts],
        }

    def _detect_pinned_conflicts(
        self, candidate: MemoryRecord, *, conn: Any = None, pinned_rule: MemoryRecord | None = None,
    ) -> list[ConflictRecord]:
        """双向检测候选记忆与指定或全部活跃 L1 核心铁律的冲突。"""
        pinned_nodes = []
        if pinned_rule is not None:
            pinned_nodes = [pinned_rule]
        else:
            offset = 0
            while True:
                batch = self.db.list_memories(
                    project_id=candidate.project_id,
                    tiers=[MemoryTier.L1_PINNED],
                    statuses=[MemoryStatus.ACTIVE],
                    limit=200,
                    offset=offset,
                    conn=conn,
                )
                pinned_nodes.extend(batch)
                if len(batch) < 200:
                    break
                offset += 200

        if not pinned_nodes:
            return []

        existing_open = self.db.list_open_conflicts(
            project_id=candidate.project_id, memory_id=candidate.id, limit=None, conn=conn,
        )
        existing_pairs: set[frozenset[str]] = {
            frozenset((c.pinned_memory_id, c.candidate_memory_id))
            for c in existing_open
            if c.candidate_memory_id is not None
        }

        cand_text = f"{candidate.title} {candidate.content}"
        cand_lower = cand_text.lower()
        cand_has_marker = _has_marker(cand_lower)
        cand_ascii = _extract_ascii_terms(cand_text, candidate.tags)
        cand_cjk = _extract_cjk_chunks(cand_text, candidate.tags)

        conflicts: list[ConflictRecord] = []
        for pinned in pinned_nodes:
            if pinned.id == candidate.id:
                continue
            if frozenset((pinned.id, candidate.id)) in existing_pairs:
                continue

            pin_text = f"{pinned.title} {pinned.content}"
            pin_lower = pin_text.lower()
            pin_has_marker = _has_marker(pin_lower)
            opposite_polarity = _has_opposite_polarity(cand_text, pin_text)

            # 双向触发：任一方含变更/否定约束词，或存在反义极性切换
            if not (cand_has_marker or pin_has_marker or opposite_polarity):
                continue

            pin_ascii = _extract_ascii_terms(pin_text, pinned.tags)
            pin_cjk = _extract_cjk_chunks(pin_text, pinned.tags)
            overlap_terms, overlap_weight = _compute_concept_overlap(cand_ascii, cand_cjk, pin_ascii, pin_cjk)
            threshold = 1 if (opposite_polarity and overlap_weight >= 1 and (set(candidate.tags) & set(pinned.tags))) else 2
            if overlap_weight >= threshold:
                severity = (
                    ConflictSeverity.CRITICAL
                    if opposite_polarity and pinned.kind == MemoryKind.CONSTRAINT
                    else ConflictSeverity.WARNING
                )
                conflict = ConflictRecord(
                    project_id=candidate.project_id,
                    pinned_memory_id=pinned.id,
                    candidate_memory_id=candidate.id,
                    description=(
                        f"新记忆「{candidate.title}」与 L1 核心铁律「{pinned.title}」"
                        f"在关键特征（{', '.join(overlap_terms[:4])}）上存在约束或极性冲突，请确认是否以新设定为准。"
                    ),
                    severity=severity,
                )
                self.db.add_conflict(conflict, conn=conn)
                existing_pairs.add(frozenset((pinned.id, candidate.id)))
                conflicts.append(conflict)
        return conflicts

    def _detect_edited_memory_conflicts(self, updated: MemoryRecord, *, conn: Any) -> list[ConflictRecord]:
        conflicts = self._detect_pinned_conflicts(updated, conn=conn)
        if updated.tier != MemoryTier.L1_PINNED:
            return conflicts

        offset = 0
        batch_size = 200
        while True:
            batch = self.db.list_memories(
                project_id=updated.project_id,
                tiers=[MemoryTier.L2_GIST],
                statuses=[MemoryStatus.ACTIVE],
                limit=batch_size,
                offset=offset,
                conn=conn,
            )
            for candidate in batch:
                conflicts.extend(self._detect_pinned_conflicts(candidate, conn=conn, pinned_rule=updated))
            if len(batch) < batch_size:
                return conflicts
            offset += batch_size

    def supersede_memory(
        self,
        *,
        old_memory_id: str,
        new_title: str,
        new_content: str,
        reason: str = "",
        new_tier: MemoryTier | None = None,
        file_path: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        """主动遗忘阀：验证旧记忆为活跃态，在事务外构建指针后单事务原子废止并关联新方案。"""
        clean_title = new_title.strip()
        clean_content = new_content.strip()
        if not clean_title or not clean_content:
            raise ValueError("替代记忆的 title 与 content 不可为空")

        old_snapshot = self.db.get_memory(old_memory_id)
        if old_snapshot is None:
            raise ValueError(f"未找到待废止记忆: {old_memory_id}")
        if old_snapshot.status != MemoryStatus.ACTIVE:
            raise ValueError(f"仅允许废止 ACTIVE 状态的记忆（当前为 {old_snapshot.status.value}）: {old_memory_id}")

        target_tier = new_tier or old_snapshot.tier
        new_mem = MemoryRecord(
            project_id=old_snapshot.project_id,
            tier=target_tier,
            kind=old_snapshot.kind,
            title=clean_title,
            content=clean_content,
            tags=old_snapshot.tags,
            surprise_score=max(0.75, old_snapshot.surprise_score),
        )
        if file_path and file_path.strip():
            if start_line is None or end_line is None:
                raise ValueError("附加原文指针时必须同时提供 start_line 与 end_line")
            ptr = build_pointer(
                new_mem.id,
                file_path,
                start_line,
                end_line,
                base_dir=self.base_dir,
                allow_outside_base=self.allow_outside_paths,
            )
            new_mem.pointers.append(ptr)

        with self.db.transaction() as conn:
            old_mem = self.db.get_memory(old_memory_id, conn=conn)
            if old_mem is None or old_mem.status != MemoryStatus.ACTIVE:
                raise ValueError(f"待废止记忆状态已变化或不存在: {old_memory_id}")

            # 以事务内最新旧记忆校准替代记忆元数据，防止并发 pin 或改标签丢失
            new_mem = new_mem.model_copy(
                update={
                    "project_id": old_mem.project_id,
                    "tier": new_tier or old_mem.tier,
                    "kind": old_mem.kind,
                    "tags": list(old_mem.tags),
                    "surprise_score": max(0.75, old_mem.surprise_score),
                }
            )
            self.db.insert_memory(new_mem, conn=conn)
            edge = CausalEdgeRecord(
                project_id=old_mem.project_id,
                from_id=new_mem.id,
                to_id=old_mem.id,
                relation=EdgeRelation.SUPERSEDES,
                rationale=reason or "由新方案替代",
            )
            self.db.add_edge(edge, conn=conn)
            updated_old = self.db.update_memory(
                old_mem.id,
                status=MemoryStatus.SUPERSEDED,
                decay_score=0.0,
                valid_to=utc_now_iso(),
                conn=conn,
            )
            self.db.resolve_conflicts_for_memory(old_mem.id, status=ConflictStatus.DISMISSED, conn=conn)
            new_conflicts = self._detect_pinned_conflicts(new_mem, conn=conn)

        return {
            "superseded": updated_old.model_dump() if updated_old else None,
            "replacement": new_mem.model_dump(),
            "edge": edge.model_dump(),
            "conflicts": [c.model_dump() for c in new_conflicts],
        }

    def forget_memory(self, memory_id: str, reason: str = "") -> MemoryRecord | None:
        """将无效噪音或废稿标记为已遗忘，保留原因留痕并关闭其关联幽灵冲突。"""
        with self.db.transaction() as conn:
            existing = self.db.get_memory(memory_id, conn=conn)
            if existing is None:
                return None
            new_content = existing.content
            clean_reason = reason.strip()
            if clean_reason:
                new_content = f"{existing.content}\n[遗忘原因: {clean_reason}]"
            updated = self.db.update_memory(
                memory_id,
                content=new_content,
                status=MemoryStatus.FORGOTTEN,
                decay_score=0.0,
                valid_to=utc_now_iso(),
                conn=conn,
            )
            self.db.resolve_conflicts_for_memory(memory_id, status=ConflictStatus.DISMISSED, conn=conn)
            return updated

    def pin_memory(self, memory_id: str) -> MemoryRecord | None:
        """将记忆激活并钉死在 L1 高清焦点层，清空过期 valid_to 并检查 L1 间冲突。"""
        with self.db.transaction() as conn:
            updated = self.db.update_memory(
                memory_id,
                tier=MemoryTier.L1_PINNED,
                status=MemoryStatus.ACTIVE,
                surprise_score=1.0,
                decay_score=1.0,
                valid_to=None,
                touch_access=True,
                conn=conn,
            )
            if updated is not None:
                self._detect_pinned_conflicts(updated, conn=conn)
            return updated

    def bootstrap(
        self,
        *,
        project_id: str = "default",
        task_hint: str = "",
        l2_limit: int = 8,
        l1_limit: int = 30,
        conflict_limit: int = 20,
        max_chars: int = 8000,
    ) -> dict[str, Any]:
        """开局对焦：带预算与层级过滤的 L1 铁律、冲突告警、L2 摘要卡及废案禁区打包。"""
        safe_l2_limit = max(0, min(50, l2_limit))
        safe_l1_limit = max(0, min(100, l1_limit))
        safe_conflict_limit = max(0, min(50, conflict_limit))
        safe_max_chars = max(1, max_chars)

        l1_nodes = self.db.list_memories(
            project_id=project_id,
            tiers=[MemoryTier.L1_PINNED],
            statuses=[MemoryStatus.ACTIVE],
            limit=safe_l1_limit,
        )

        def rank_l2(m: MemoryRecord) -> tuple[float, str]:
            return (0.6 * m.surprise_score + 0.4 * m.decay_score, m.updated_at)

        l2_nodes: list[MemoryRecord] = []
        if safe_l2_limit > 0:
            if task_hint.strip():
                l2_nodes = self.db.search_memories_text(
                    task_hint,
                    project_id=project_id,
                    tiers=[MemoryTier.L2_GIST],
                    include_superseded=False,
                    limit=safe_l2_limit,
                )
                if len(l2_nodes) < safe_l2_limit:
                    existing_ids = {m.id for m in l2_nodes}
                    recent_l2 = self.db.list_memories(
                        project_id=project_id,
                        tiers=[MemoryTier.L2_GIST],
                        statuses=[MemoryStatus.ACTIVE],
                        limit=safe_l2_limit * 2,
                    )
                    recent_l2.sort(key=rank_l2, reverse=True)
                    for m in recent_l2:
                        if m.id not in existing_ids:
                            l2_nodes.append(m)
                            if len(l2_nodes) >= safe_l2_limit:
                                break
            else:
                pool = self.db.list_memories(
                    project_id=project_id,
                    tiers=[MemoryTier.L2_GIST],
                    statuses=[MemoryStatus.ACTIVE],
                    limit=max(safe_l2_limit * 2, 20),
                )
                pool.sort(key=rank_l2, reverse=True)
                l2_nodes = pool[:safe_l2_limit]

        open_conflicts = self.db.list_open_conflicts(project_id=project_id, limit=safe_conflict_limit)
        superseded_recent = self.db.list_memories(
            project_id=project_id,
            statuses=[MemoryStatus.SUPERSEDED],
            limit=5,
        )

        used_chars = 0
        truncated = False

        def serialize_node(m: MemoryRecord, *, full: bool) -> dict[str, Any] | None:
            nonlocal used_chars, truncated
            remaining = safe_max_chars - used_chars
            if remaining < 62:
                truncated = True
                return None

            title = m.title
            if len(title) + 61 > remaining:
                title = _gist_preview(title, max_chars=(remaining - 60) // 2)
                truncated = True
            raw_text = m.content if full else _gist_preview(m.content, max_chars=200)
            text_budget = remaining - len(title) - 60
            if len(raw_text) > text_budget:
                if not full:
                    truncated = True
                    return None
                raw_text = _gist_preview(raw_text, max_chars=text_budget)
                truncated = True
            used_chars += len(title) + len(raw_text) + 60

            entry = {
                "id": m.id,
                "tier": m.tier.value,
                "kind": m.kind.value,
                "title": title,
                "content": raw_text,
                "tags": [],
                "pointers": [],
            }
            for pointer in m.pointers[:5]:
                ref = {"id": pointer.id, "uri": pointer.uri, "lines": f"{pointer.start_line}-{pointer.end_line}"}
                cost = sum(map(len, ref.values())) + 12
                if used_chars + cost <= safe_max_chars:
                    entry["pointers"].append(ref)
                    used_chars += cost
                else:
                    truncated = True
            for tag in m.tags[:6]:
                cost = len(tag) + 3
                if used_chars + cost <= safe_max_chars:
                    entry["tags"].append(tag)
                    used_chars += cost
                else:
                    truncated = True
            return entry

        # 优先确保核心铁律（L1_PINNED）进入预算，防止大批量冲突告警将其挤出焦距
        serialized_l1 = []
        for m in l1_nodes:
            node = serialize_node(m, full=True)
            if node is None:
                break
            serialized_l1.append(node)

        # 为冲突告警设定独立字符配额（严格不超过总预算 20% 且不超过剩余预算），首条超额时裁剪摘要避免挤占核心层
        conflict_budget = safe_max_chars // 5
        conflict_used = 0
        serialized_conflicts = []
        for c in open_conflicts:
            c_dict = c.model_dump()
            est = len(c.description) + 40
            limit_for_item = min(safe_max_chars - used_chars, conflict_budget - conflict_used)
            if est <= limit_for_item:
                serialized_conflicts.append(c_dict)
                used_chars += est
                conflict_used += est
            elif not serialized_conflicts and limit_for_item >= 48:
                c_dict["description"] = _gist_preview(c.description, max_chars=limit_for_item - 40)
                capped_est = len(c_dict["description"]) + 40
                serialized_conflicts.append(c_dict)
                used_chars += capped_est
                conflict_used += capped_est
                truncated = True
                break
            else:
                truncated = True
                break

        serialized_l2 = []
        for m in l2_nodes:
            node = serialize_node(m, full=False)
            if node is None:
                break
            serialized_l2.append(node)

        serialized_guardrails = []
        for m in superseded_recent:
            cost = len(m.title) + len(m.id) + len(m.valid_to or "") + 18
            if used_chars + cost > safe_max_chars:
                truncated = True
                break
            serialized_guardrails.append({"id": m.id, "title": m.title, "valid_to": m.valid_to})
            used_chars += cost

        return {
            "project_id": project_id,
            "open_conflicts": serialized_conflicts,
            "l1_pinned": serialized_l1,
            "l2_gist": serialized_l2,
            "superseded_guardrails": serialized_guardrails,
            "budget": {
                "used_chars": used_chars,
                "max_chars": safe_max_chars,
                "truncated": truncated,
            },
        }

    def query_graph(
        self,
        *,
        query: str,
        project_id: str = "default",
        depth: int = 1,
        include_superseded: bool = False,
        limit: int = 8,
        max_nodes: int = 40,
        max_edges: int = 80,
    ) -> dict[str, Any]:
        """因果图谱 + 轻量索引检索：批量查邻、严控项目与状态边界、补齐诱导子图边。"""
        safe_limit = max(1, min(50, limit))
        safe_max_nodes = max(safe_limit, min(100, max_nodes))
        hops = max(0, min(2, depth))

        seeds = self.db.search_memories_text(
            query,
            project_id=project_id,
            include_superseded=include_superseded,
            limit=safe_limit,
        )
        node_map: dict[str, MemoryRecord] = {m.id: m for m in seeds}
        hop_dist: dict[str, int] = {m.id: 0 for m in seeds}
        rejected_ids: set[str] = set()

        allowed_statuses = {MemoryStatus.ACTIVE}
        if include_superseded:
            allowed_statuses.add(MemoryStatus.SUPERSEDED)

        frontier = list(node_map.keys())
        for hop in range(1, hops + 1):
            if not frontier or len(node_map) >= safe_max_nodes:
                break
            edges = self.db.get_edges_for_nodes(frontier, project_id=project_id)
            candidate_ids: list[str] = []
            for edge in edges:
                for neighbor_id in (edge.from_id, edge.to_id):
                    if neighbor_id not in node_map and neighbor_id not in rejected_ids:
                        candidate_ids.append(neighbor_id)

            if not candidate_ids:
                break
            neighbors = self.db.get_memories_batch(candidate_ids)
            next_frontier: list[str] = []
            for nid in dict.fromkeys(candidate_ids):
                if len(node_map) >= safe_max_nodes:
                    break
                neighbor = neighbors.get(nid)
                if neighbor is None or neighbor.project_id != project_id or neighbor.status not in allowed_statuses:
                    rejected_ids.add(nid)
                    continue
                node_map[nid] = neighbor
                hop_dist[nid] = hop
                next_frontier.append(nid)
            frontier = next_frontier

        # 确定 node_map 后统一提取内部诱导子图边（同时覆盖 depth=0 种子间边与末跳邻居间边）
        all_edges = self.db.get_edges_for_nodes(list(node_map.keys()), project_id=project_id)
        induced_edges = [
            e
            for e in all_edges
            if e.project_id == project_id and e.from_id in node_map and e.to_id in node_map
        ][:max(0, max_edges)]

        return {
            "query": query,
            "depth_applied": hops,
            "include_superseded": include_superseded,
            "nodes": [
                {
                    "id": m.id,
                    "hop": hop_dist.get(m.id, 0),
                    "tier": m.tier.value,
                    "kind": m.kind.value,
                    "status": m.status.value,
                    "title": m.title,
                    "gist": _gist_preview(m.content, max_chars=200),
                    "pointers": [
                        {"id": p.id, "uri": p.uri, "lines": f"{p.start_line}-{p.end_line}"}
                        for p in m.pointers
                    ],
                }
                for m in node_map.values()
            ],
            "edges": [
                {
                    "id": e.id,
                    "from": e.from_id,
                    "relation": e.relation.value,
                    "to": e.to_id,
                    "rationale": e.rationale,
                }
                for e in induced_edges
            ],
        }

    def hydrate_pointer(
        self,
        pointer_id: str,
        *,
        context_lines: int = 5,
        max_lines: int = 200,
        max_chars: int = 12000,
    ) -> HydratedSnippet:
        """按指针将原文拉回高清层；仅在读取成功且记忆活跃时刷新热度并将 L3 升回 L2。"""
        ptr = self.db.get_pointer(pointer_id)
        if ptr is None:
            raise ValueError(f"未找到指针: {pointer_id}")

        snippet, pending = read_pointer(
            self.db,
            ptr,
            context_lines=max(0, min(50, context_lines)),
            base_dir=self.base_dir,
            allow_outside_base=self.allow_outside_paths,
            defer_write=True,
            max_lines=max_lines,
            max_chars=max_chars,
        )
        read_ok = snippet.status_note == "ok" or snippet.status_note.startswith("relocated:")
        if read_ok and not self.db.read_only:
            with self.db.transaction() as conn:
                if self.db.get_pointer(pointer_id, conn=conn) != ptr:
                    return snippet
                mem = self.db.get_memory(ptr.memory_id, conn=conn)
                if mem is not None and mem.status == MemoryStatus.ACTIVE:
                    if pending is not None:
                        start, end, snippet_hash, anchor_offset, tail_anchor, tail_offset = pending
                        self.db.update_pointer_location(
                            pointer_id, start, end, snippet_hash, anchor_offset=anchor_offset,
                            tail_anchor=tail_anchor, tail_offset=tail_offset, conn=conn,
                        )
                    target_tier = MemoryTier.L2_GIST if mem.tier == MemoryTier.L3_ARCHIVE else None
                    self.db.update_memory(
                        ptr.memory_id,
                        tier=target_tier,
                        decay_score=1.0,
                        touch_access=True,
                        conn=conn,
                    )
        return snippet

    def apply_decay_and_tier_shift(
        self,
        *,
        project_id: str = "default",
        half_life_hours: float = 72.0,
        demote_threshold: float = 0.25,
        now: datetime | None = None,
    ) -> dict[str, int]:
        """全量分页扫描活跃 L2_GIST 记忆计算热度衰减，不污染 updated_at 或重建 FTS5。"""
        if half_life_hours <= 0:
            raise ValueError(f"half_life_hours 必须大于 0，当前传入: {half_life_hours}")

        ref_now = _normalize_utc(now or datetime.now(timezone.utc))
        updates: list[tuple[str, float, MemoryTier | None]] = []
        decayed_count = 0
        demoted_count = 0

        offset = 0
        while True:
            batch = self.db.list_memories(
                project_id=project_id,
                tiers=[MemoryTier.L2_GIST],
                statuses=[MemoryStatus.ACTIVE],
                limit=200,
                offset=offset,
            )
            if not batch:
                break
            for mem in batch:
                last_dt = _normalize_utc(datetime.fromisoformat(mem.last_accessed_at))
                elapsed_hours = max(0.0, (ref_now - last_dt).total_seconds() / 3600.0)
                effective_half_life = half_life_hours * (1.0 + mem.surprise_score + min(1.0, mem.access_count * 0.1))
                new_decay = max(0.0, min(1.0, round(math.exp(-math.log(2) * elapsed_hours / effective_half_life), 4)))

                if new_decay < demote_threshold:
                    updates.append((mem.id, new_decay, MemoryTier.L3_ARCHIVE))
                    demoted_count += 1
                elif abs(new_decay - mem.decay_score) >= 0.01:
                    updates.append((mem.id, new_decay, None))
                    decayed_count += 1

            if len(batch) < 200:
                break
            offset += 200

        if updates:
            self.db.batch_update_decay_and_tier(updates)

        return {"decayed": decayed_count, "demoted_to_l3": demoted_count}

    def export_snapshot(
        self,
        *,
        project_id: str = "default",
        task_hint: str = "",
        max_chars: int = 8000,
    ) -> str:
        """导出受预算控制且已隔离废案的跨会话交接快照 Markdown。"""
        pack = self.bootstrap(
            project_id=project_id,
            task_hint=task_hint,
            l2_limit=15,
            max_chars=max_chars,
        )
        return self.format_snapshot_from_pack(pack)

    @staticmethod
    def format_snapshot_from_pack(pack: dict[str, Any]) -> str:
        """将已检索完成的 bootstrap 焦距包渲染为可读 Markdown 快照。"""
        project_id = pack.get("project_id", "default")
        lines: list[str] = [
            f"# FocalMem 上下文交接快照 (Project: {project_id})",
            "",
        ]

        if pack.get("open_conflicts"):
            lines.append("## 待确认冲突告警")
            for conf in pack["open_conflicts"]:
                sev = str(conf.get("severity", "warning")).upper()
                lines.append(f"- **[{sev}]** {conf['description']} (`{conf['id']}`)")
            lines.append("")

        lines.append("## L1 核心铁律（不可违背）")
        if not pack.get("l1_pinned"):
            lines.append("- （暂无 L1 锚定记忆）")
        else:
            for item in pack["l1_pinned"]:
                ptr_text = (
                    " | 指针: " + ", ".join(f"{p['uri']}:{p['lines']}" for p in item["pointers"])
                    if item.get("pointers")
                    else ""
                )
                lines.append(f"- **[{item['kind']}] {item['title']}** (`{item['id']}`): {item['content']}{ptr_text}")
        lines.append("")

        lines.append("## L2 活跃摘要（余光层）")
        if not pack.get("l2_gist"):
            lines.append("- （暂无 L2 活跃摘要）")
        else:
            for item in pack["l2_gist"]:
                ptr_text = (
                    " | 指针: " + ", ".join(f"{p['uri']}:{p['lines']}" for p in item["pointers"])
                    if item.get("pointers")
                    else ""
                )
                lines.append(f"- **{item['title']}** (`{item['id']}`): {item['content']}{ptr_text}")
        lines.append("")

        if pack.get("superseded_guardrails"):
            lines.append("## 已废止方案禁区（禁止翻旧账）")
            for item in pack["superseded_guardrails"]:
                lines.append(f"- ~~{item['title']}~~ (`{item['id']}`，已于 {item['valid_to']} 作废)")
            lines.append("")

        budget = pack.get("budget") or {}
        if budget.get("truncated"):
            lines.append(f"> 注：受记忆字符预算（{budget.get('max_chars')} 字符）限制，部分内容已裁剪。")
            lines.append("")

        return "\n".join(lines).strip() + "\n"
