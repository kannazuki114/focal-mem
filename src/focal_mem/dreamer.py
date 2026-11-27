"""微睡眠后台整理引擎（Dreamer）：支持本地启发式与多协议轻量 LLM 双模离线整理。"""

from __future__ import annotations

import difflib
import json
import logging
import math
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from focal_mem import pointer
from focal_mem.engine import FocalEngine
from focal_mem.models import (
    ConflictRecord,
    ConflictSeverity,
    ConflictStatus,
    DreamTaskRecord,
    DreamTaskStatus,
    MemoryKind,
    MemoryRecord,
    MemoryStatus,
    MemoryTier,
    PointerRecord,
    new_id,
    utc_now_iso,
)
from focal_mem.pointer import _read_lines, _read_pointer_impl, resolve_uri
from focal_mem.workspace import is_same_or_within

logger = logging.getLogger(__name__)

_NUM_RE = re.compile(r"\d+(?:\.\d+)*")
_NEGATION_TOKENS = (
    "启用", "禁用", "开启", "关闭", "允许", "禁止", "必须", "不可", "不再", "取消",
    "enable", "disable", "allow", "forbid", "must", "never", "no", "not",
)
_HEURISTIC_ZH_KWS = ("必须", "禁止", "决定", "采用", "改为", "改成", "设定", "规则")
_HEURISTIC_EN_RE = re.compile(r"\b(constraint|decision|must|never|forbid|always|avoid)\b", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")


def chunk_file_for_ingest(
    target: Path,
    base_dir: Path,
    *,
    max_chunk_lines: int = 80,
    max_chunk_chars: int = 3200,
) -> list[dict[str, Any]]:
    """按标题与自然空行将长文件切分为局部语义块，避免生成全文件巨型指针。"""
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    nonblank_indices = [idx for idx, ln in enumerate(lines) if ln.strip()]
    if not nonblank_indices:
        raise ValueError(f"目标文件为空，未入队: {target}")

    resolved_target = target.resolve()
    resolved_base = base_dir.resolve()
    if is_same_or_within(resolved_target, resolved_base):
        source_uri = resolved_target.relative_to(resolved_base).as_posix()
    else:
        source_uri = str(resolved_target)

    first_idx, last_idx = nonblank_indices[0], nonblank_indices[-1]
    whole_text = "\n".join(lines[first_idx : last_idx + 1]).strip()
    if (last_idx - first_idx + 1) <= max_chunk_lines and len(whole_text) <= max_chunk_chars:
        return [
            {
                "text": whole_text,
                "source_uri": source_uri,
                "start_line": first_idx + 1,
                "end_line": last_idx + 1,
                "title_hint": target.stem,
            }
        ]

    # 先拆出不跨越空行与 Markdown 标题的自然段落（1-based 闭区间）
    segments: list[tuple[int, int]] = []
    seg_start: int | None = None
    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if not stripped:
            if seg_start is not None:
                segments.append((seg_start, idx))
                seg_start = None
            continue
        if _HEADING_RE.match(ln) and seg_start is not None:
            segments.append((seg_start, idx))
            seg_start = idx + 1
        elif seg_start is None:
            seg_start = idx + 1
    if seg_start is not None:
        segments.append((seg_start, len(lines)))

    # 进一步按行数与字符数上限拆分超长单段落，再合并过小相邻段落
    atomic_spans: list[tuple[int, int]] = []
    for s_ln, e_ln in segments:
        cur_s = s_ln
        cur_chars = 0
        for ln_no in range(s_ln, e_ln + 1):
            ln_len = len(lines[ln_no - 1]) + 1
            if ln_no > cur_s and ((ln_no - cur_s + 1) > max_chunk_lines or (cur_chars + ln_len) > max_chunk_chars):
                atomic_spans.append((cur_s, ln_no - 1))
                cur_s = ln_no
                cur_chars = ln_len
            else:
                cur_chars += ln_len
        atomic_spans.append((cur_s, e_ln))

    merged_spans: list[tuple[int, int]] = []
    for s_ln, e_ln in atomic_spans:
        if not merged_spans:
            merged_spans.append((s_ln, e_ln))
            continue
        prev_s, prev_e = merged_spans[-1]
        is_major_heading = bool(_HEADING_RE.match(lines[s_ln - 1]))
        combined_lines = e_ln - prev_s + 1
        combined_chars = sum(len(lines[i - 1]) + 1 for i in range(prev_s, e_ln + 1))
        if not is_major_heading and combined_lines <= max_chunk_lines and combined_chars <= max_chunk_chars:
            merged_spans[-1] = (prev_s, e_ln)
        else:
            merged_spans.append((s_ln, e_ln))

    multi = len(merged_spans) > 1
    chunks: list[dict[str, Any]] = []
    for s_ln, e_ln in merged_spans:
        chunk_text = "\n".join(lines[s_ln - 1 : e_ln]).strip()
        if not chunk_text:
            continue
        chunks.append(
            {
                "text": chunk_text,
                "source_uri": source_uri,
                "start_line": s_ln,
                "end_line": e_ln,
                "title_hint": f"{target.stem}:{s_ln}-{e_ln}" if multi else target.stem,
            }
        )
    return chunks


def empty_dream_report(project_id: str = "default") -> dict[str, Any]:
    """构造与真实空库完全同构的微睡眠周期零处理报告（供缺库场景直接返回）。"""
    return {
        "project_id": project_id,
        "tasks_processed": 0,
        "failed_tasks": 0,
        "llm_used": False,
        "llm_fallbacks": 0,
        "memories_ingested": 0,
        "duplicates_merged": 0,
        "conflicts_detected": 0,
        "decay": {"decayed": 0, "demoted_to_l3": 0},
        "pointers": {
            "checked": 0,
            "healed": 0,
            "missing": 0,
            "drifted_unverified": 0,
            "errors": 0,
        },
    }


def _extract_semantic_guards(text: str) -> tuple[tuple[str, ...], set[str]]:
    """有序提取数字/版本号（保留重复与先后顺序）与极性关键词，防止去重误合并。"""
    nums = tuple(_NUM_RE.findall(text))
    low = text.lower()
    polarities: set[str] = set()
    for tok in _NEGATION_TOKENS:
        if tok.isascii():
            if re.search(rf"\b{re.escape(tok)}\b", low):
                polarities.add(tok)
        elif tok in low:
            polarities.add(tok)
    return nums, polarities


def _clean_json_text(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("```"):
        stripped = _CODE_FENCE_RE.sub("", stripped).strip()
    return stripped


def _select_provider(provider: str, base_url: str, model: str) -> str:
    """优先使用显式协议，其次根据网关，再根据无网关时的模型判定。"""
    if provider in {"gemini", "openai"}:
        return provider
    if base_url:
        endpoint = urlsplit(base_url)
        if (
            endpoint.hostname == "generativelanguage.googleapis.com"
            and not endpoint.path.rstrip("/").endswith("/openai")
        ):
            return "gemini"
        return "openai"
    return "gemini" if model.lower().startswith("gemini") else "openai"


@dataclass(slots=True)
class DreamerConfig:
    """微睡眠整理器可选外部小模型配置，支持 OpenAI-compatible 与原生 Gemini REST。"""

    api_key: str | None = None
    base_url: str = ""
    model: str = ""
    provider: str = "auto"
    timeout_seconds: float = 20.0

    def __post_init__(self) -> None:
        self.provider = (self.provider or "auto").strip().lower()
        self.base_url = (self.base_url or "").strip().rstrip("/")
        self.model = (self.model or "").strip()
        if self.resolved_provider() == "gemini":
            self.base_url = self.base_url or "https://generativelanguage.googleapis.com/v1beta"
            self.model = self.model or "gemini-2.5-flash"
        else:
            self.base_url = self.base_url or "https://api.openai.com/v1"
            self.model = self.model or "gpt-4o-mini"

    def resolved_provider(self) -> str:
        return _select_provider(self.provider, self.base_url, self.model)

    @classmethod
    def from_env(cls) -> DreamerConfig:
        gemini_key = os.environ.get("GEMINI_API_KEY")
        focal_key = os.environ.get("FOCAL_LLM_API_KEY")
        openai_key = os.environ.get("OPENAI_API_KEY")
        raw_provider = (os.environ.get("FOCAL_LLM_PROVIDER") or "auto").strip().lower()
        explicit_url = os.environ.get("FOCAL_LLM_BASE_URL")
        explicit_model = (os.environ.get("FOCAL_LLM_MODEL") or "").strip()
        clean_url = explicit_url.strip().rstrip("/") if explicit_url else ""

        chosen_provider = _select_provider(raw_provider, clean_url, explicit_model)
        if (
            raw_provider not in {"gemini", "openai"}
            and not clean_url and not explicit_model and not focal_key and not openai_key and gemini_key
        ):
            chosen_provider = "gemini"

        return cls(
            api_key=focal_key or (gemini_key if chosen_provider == "gemini" else openai_key),
            base_url=clean_url,
            model=explicit_model,
            provider=chosen_provider,
        )


class FocalDreamer:
    """空闲时段异步整理器：任务抢占与恢复、去重合并、冲突嗅探、热度降级与批量指针体检。"""

    def __init__(self, engine: FocalEngine, config: DreamerConfig | None = None) -> None:
        self.engine = engine
        self.db = engine.db
        self.config = config or DreamerConfig.from_env()

    def enqueue_observation(
        self,
        *,
        text: str,
        project_id: str = "default",
        source_uri: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        title_hint: str = "",
        conn: sqlite3.Connection | None = None,
    ) -> DreamTaskRecord:
        """极速入队观察文本（供 Hook 或后台观察器 <50ms 调用，不阻塞前台）。"""
        task = DreamTaskRecord(
            project_id=project_id,
            event_type="observation",
            payload={
                "text": text,
                "source_uri": source_uri,
                "start_line": start_line,
                "end_line": end_line,
                "title_hint": title_hint,
            },
        )
        return self.db.enqueue_dream_task(task, conn=conn)

    def _call_light_llm(
        self,
        text: str,
        pinned_summaries: list[str],
        *,
        client: httpx.Client | None = None,
    ) -> dict[str, Any] | None:
        """调用轻量 LLM 抽取摘要与冲突；兼容 Gemini/OpenAI 协议、结构校验与降级重试。"""
        if not self.config.api_key:
            return None

        system_prompt = (
            "你是一个上下文记忆整理助手。请从给定交互草稿中提炼高价值结论，并检测是否与既有核心铁律冲突。"
            "严格返回 JSON 对象，字段包括: "
            "items (数组，元素含 title, content, kind[constraint|decision|fact|entity], surprise[0-1]), "
            "conflicts (数组，元素含 pinned_id_or_title, description, item_index[对应 items 数组中触发冲突项的整数下标，从0开始], candidate_title[触发冲突项的 title])。"
            "不要输出多余文本。"
        )
        user_prompt = (
            "【既有 L1 核心铁律】\n"
            + ("\n".join(f"- {s}" for s in pinned_summaries) if pinned_summaries else "（无）")
            + f"\n\n【待整理新观察内容】\n{text[:4000]}"
        )

        owns_client = client is None
        http = client or httpx.Client(timeout=self.config.timeout_seconds)
        try:
            provider = self.config.resolved_provider()
            raw_content: str
            if provider == "gemini":
                url = f"{self.config.base_url}/models/{self.config.model}:generateContent"
                resp = http.post(
                    url,
                    headers={"x-goog-api-key": self.config.api_key},
                    json={
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                parts = data["candidates"][0]["content"]["parts"]
                raw_content = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
            else:
                url = f"{self.config.base_url}/chat/completions"
                headers = {"Authorization": f"Bearer {self.config.api_key}"}
                payload: dict[str, Any] = {
                    "model": self.config.model,
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                resp = http.post(url, headers=headers, json=payload)
                if resp.status_code == 400:
                    # 兼容不支持 response_format 或 temperature 的推理模型与中转端点
                    fallback_payload = {
                        "model": self.config.model,
                        "messages": payload["messages"],
                    }
                    resp = http.post(url, headers=headers, json=fallback_payload)
                resp.raise_for_status()
                msg_content = resp.json()["choices"][0]["message"]["content"]
                if isinstance(msg_content, list):
                    raw_content = "".join(
                        str(part.get("text", "")) for part in msg_content if isinstance(part, dict)
                    )
                else:
                    raw_content = str(msg_content)

            parsed = json.loads(_clean_json_text(raw_content))
            if not isinstance(parsed, dict):
                logger.warning("LLM 返回非 dict JSON 结构，已降级到本地规则提取")
                return None
            return parsed
        except Exception as exc:
            logger.warning("LLM 微睡眠调用失败 (%s)，已安全降级: %s", type(exc).__name__, exc)
            return None
        finally:
            if owns_client:
                http.close()

    def _heuristic_extract(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """零外部 API 时的本地规则抽取（英文词边界匹配），自动过滤空文本与 null 值。"""
        text = str(payload.get("text") or "").strip()
        if not text:
            return []

        title_hint = str(payload.get("title_hint") or "").strip()
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return []

        key_lines = [
            ln
            for ln in lines
            if any(kw in ln for kw in _HEURISTIC_ZH_KWS) or _HEURISTIC_EN_RE.search(ln)
        ]
        summary_lines = key_lines[:5] if key_lines else lines[:3]
        summary_text = "；".join(summary_lines)
        if len(summary_text) > 360:
            summary_text = summary_text[:357] + "..."

        derived_title = title_hint or (summary_lines[0][:32] if summary_lines else "微睡眠观察摘要")
        kind = MemoryKind.DECISION.value if key_lines else MemoryKind.EPISODIC.value
        surprise = 0.72 if key_lines else 0.45

        return [
            {
                "title": derived_title,
                "content": summary_text,
                "kind": kind,
                "surprise": surprise,
            }
        ]

    def _deduplicate_l2(self, project_id: str) -> int:
        """合并高度重复的 L2 记忆：带数值/极性防误伤护栏、长度/quick_ratio 剪枝与因果边重定向。"""
        l2_nodes = self.db.list_memories(
            project_id=project_id,
            tiers=[MemoryTier.L2_GIST],
            statuses=[MemoryStatus.ACTIVE],
            limit=500,
        )
        l2_nodes.sort(key=lambda m: (m.surprise_score, m.updated_at), reverse=True)

        sigs = [" ".join(f"{m.title} {m.content}".split()) for m in l2_nodes]
        guards = [_extract_semantic_guards(s) for s in sigs]

        merged_count = 0
        dropped_ids: set[str] = set()

        for i, keeper in enumerate(l2_nodes):
            if keeper.id in dropped_ids:
                continue
            keeper_sig = sigs[i]
            keeper_len = len(keeper_sig)
            keeper_nums, keeper_pols = guards[i]
            matcher = difflib.SequenceMatcher(None, keeper_sig, "")

            for j in range(i + 1, len(l2_nodes)):
                dup = l2_nodes[j]
                if dup.id in dropped_ids or dup.kind != keeper.kind:
                    continue

                dup_nums, dup_pols = guards[j]
                if keeper_nums != dup_nums or keeper_pols != dup_pols:
                    continue

                dup_sig = sigs[j]
                dup_len = len(dup_sig)
                if keeper_len == 0 or dup_len == 0:
                    continue
                if (2.0 * min(keeper_len, dup_len) / (keeper_len + dup_len)) < 0.86:
                    continue

                matcher.set_seq2(dup_sig)
                if matcher.real_quick_ratio() < 0.86 or matcher.quick_ratio() < 0.86:
                    continue
                if matcher.ratio() < 0.86:
                    continue

                with self.db.transaction() as conn:
                    # 内容相似度基于事务外快照，已改动的记忆交给下次整理重新比较。
                    fresh_keeper = self.db.get_memory(keeper.id, conn=conn)
                    fresh_dup = self.db.get_memory(dup.id, conn=conn)
                    if (
                        fresh_keeper is None
                        or fresh_dup is None
                        or fresh_keeper.tier != MemoryTier.L2_GIST
                        or fresh_keeper.status != MemoryStatus.ACTIVE
                        or fresh_dup.tier != MemoryTier.L2_GIST
                        or fresh_dup.status != MemoryStatus.ACTIVE
                        or (fresh_keeper.title, fresh_keeper.content, fresh_keeper.kind)
                        != (keeper.title, keeper.content, keeper.kind)
                        or (fresh_dup.title, fresh_dup.content, fresh_dup.kind)
                        != (dup.title, dup.content, dup.kind)
                    ):
                        continue

                    existing_ptr_keys = {(p.uri, p.start_line, p.end_line) for p in fresh_keeper.pointers}
                    redundant_ptr_ids: list[str] = []
                    for ptr in fresh_dup.pointers:
                        key = (ptr.uri, ptr.start_line, ptr.end_line)
                        if key not in existing_ptr_keys:
                            self.db.reassign_pointer(ptr.id, fresh_keeper.id, conn=conn)
                            existing_ptr_keys.add(key)
                        else:
                            redundant_ptr_ids.append(ptr.id)
                    if redundant_ptr_ids:
                        self.db.delete_pointers(redundant_ptr_ids, conn=conn)

                    merged_tags = list(dict.fromkeys([*fresh_keeper.tags, *fresh_dup.tags]))
                    merged_access = fresh_keeper.access_count + fresh_dup.access_count
                    merged_surprise = max(fresh_keeper.surprise_score, fresh_dup.surprise_score)
                    merged_decay = max(fresh_keeper.decay_score, fresh_dup.decay_score)
                    if (
                        merged_tags != fresh_keeper.tags
                        or merged_access != fresh_keeper.access_count
                        or merged_surprise != fresh_keeper.surprise_score
                        or merged_decay != fresh_keeper.decay_score
                    ):
                        self.db.update_memory(
                            fresh_keeper.id,
                            tags=merged_tags,
                            access_count=merged_access,
                            surprise_score=merged_surprise,
                            decay_score=merged_decay,
                            conn=conn,
                        )

                    self.db.redirect_edges(fresh_dup.id, fresh_keeper.id, project_id=project_id, conn=conn)
                    self.db.update_memory(
                        fresh_dup.id,
                        status=MemoryStatus.FORGOTTEN,
                        decay_score=0.0,
                        valid_to=utc_now_iso(),
                        conn=conn,
                    )
                    self.db.redirect_conflicts(
                        fresh_dup.id, fresh_keeper.id, project_id=project_id, conn=conn
                    )

                dropped_ids.add(dup.id)
                merged_count += 1

        return merged_count

    def _audit_pointers(self, project_id: str) -> dict[str, int]:
        """按物理文件分组缓存内容批量体检活跃指针，在单一事务内回写修复结果并隔离单条错误。"""
        pointers = self.db.list_all_pointers(project_id=project_id, active_only=True)
        checked = 0
        healed = 0
        missing = 0
        drifted_unverified = 0
        errors = 0

        file_cache: dict[Path, list[str] | None] = {}
        pending_updates = []

        for ptr in pointers:
            if ptr.source_type != "file":
                continue
            checked += 1
            try:
                target = resolve_uri(
                    ptr.uri,
                    self.engine.base_dir,
                    allow_outside_base=self.engine.allow_outside_paths,
                )
                if target not in file_cache:
                    file_cache[target] = _read_lines(target) if target.is_file() else None

                cached_lines = file_cache[target]
                res, update_tuple = _read_pointer_impl(
                    self.db,
                    ptr,
                    context_lines=0,
                    base_dir=self.engine.base_dir,
                    allow_outside_base=self.engine.allow_outside_paths,
                    defer_write=True,
                    cached_lines=cached_lines,
                )
                if update_tuple is not None:
                    pending_updates.append((ptr, update_tuple, res.healed))
                elif res.status_note.startswith("missing_file"):
                    missing += 1
                elif res.status_note == "drifted_unverified":
                    drifted_unverified += 1
            except Exception as exc:
                errors += 1
                logger.warning("指针体检异常 (%s): %s", ptr.id, exc)

        if pending_updates:
            with self.db.transaction() as conn:
                for ptr, (s_ln, e_ln, h_val, off, tail_anc, tail_off), relocated in pending_updates:
                    if self.db.update_pointer_location(
                        ptr.id,
                        s_ln,
                        e_ln,
                        h_val,
                        anchor_offset=off,
                        tail_anchor=tail_anc,
                        tail_offset=tail_off,
                        expected=ptr,
                        conn=conn,
                    ) and relocated:
                        healed += 1

        return {
            "checked": checked,
            "healed": healed,
            "missing": missing,
            "drifted_unverified": drifted_unverified,
            "errors": errors,
        }

    def run_cycle(
        self,
        *,
        project_id: str = "default",
        half_life_hours: float = 72.0,
        demote_threshold: float = 0.25,
        max_tasks: int = 50,
    ) -> dict[str, Any]:
        """执行一次完整的微睡眠整理周期（连接复用、连续网络熔断、指针容错降级与精准冲突关联）。"""
        self.engine.verify_db_identity()
        safe_limit = max(1, min(50, max_tasks))
        claimed_tasks = self.db.claim_pending_dream_tasks(project_id=project_id, limit=safe_limit)
        pinned = self.db.list_memories(
            project_id=project_id,
            tiers=[MemoryTier.L1_PINNED],
            statuses=[MemoryStatus.ACTIVE],
            limit=200,
        )
        pinned_summaries = [f"[{m.id}] {m.title}: {m.content}" for m in pinned]
        pinned_by_id = {m.id: m for m in pinned}
        pinned_by_title = {m.title.strip(): m for m in pinned}

        ingested = 0
        new_conflicts = 0
        failed_tasks = 0
        llm_fallbacks = 0
        any_llm_used = False
        consecutive_llm_failures = 0
        circuit_open = False

        http_client = httpx.Client(timeout=self.config.timeout_seconds) if self.config.api_key else None
        try:
            for task in claimed_tasks:
                self.engine.verify_db_identity()
                try:
                    text = str(task.payload.get("text") or "").strip()
                    llm_res: dict[str, Any] | None = None
                    if text and self.config.api_key and not circuit_open:
                        llm_res = self._call_light_llm(text, pinned_summaries, client=http_client)
                        if llm_res is None:
                            llm_fallbacks += 1
                            consecutive_llm_failures += 1
                            if consecutive_llm_failures >= 3:
                                circuit_open = True
                                logger.warning("连续 %d 次 LLM 调用失败，本周期触发熔断降级至启发式整理", consecutive_llm_failures)
                        else:
                            consecutive_llm_failures = 0

                    raw_items = llm_res.get("items") if isinstance(llm_res, dict) else None
                    usable_items = (
                        [
                            (item_index, it)
                            for item_index, it in enumerate(raw_items)
                            if isinstance(it, dict) and str(it.get("content") or "").strip()
                        ]
                        if isinstance(raw_items, list)
                        else []
                    )
                    # 若 LLM 返回非空列表但没有任何有效 content 项，视作畸形响应并降级至启发式提取
                    task_llm_used = isinstance(raw_items, list) and (len(raw_items) == 0 or len(usable_items) > 0)
                    if task_llm_used:
                        any_llm_used = True
                        extracted_items = usable_items
                    else:
                        if isinstance(raw_items, list) and len(raw_items) > 0:
                            llm_fallbacks += 1
                            logger.warning("LLM 返回非空 items 但缺少可用 content 字段，已降级启发式提取")
                        extracted_items = list(enumerate(self._heuristic_extract(task.payload)))

                    source_uri = task.payload.get("source_uri")
                    start_line = task.payload.get("start_line")
                    end_line = task.payload.get("end_line")

                    # 同一任务提取的记忆共享源范围，只在事务外读取一次文件。
                    prebuilt_ptr: PointerRecord | None = None
                    source_note = ""
                    if extracted_items and source_uri and start_line and end_line:
                        try:
                            prebuilt_ptr = pointer.build_pointer(
                                "probe",
                                str(source_uri),
                                int(start_line),
                                int(end_line),
                                base_dir=self.engine.base_dir,
                                allow_outside_base=self.engine.allow_outside_paths,
                            )
                        except (OSError, TypeError, ValueError, OverflowError) as ptr_err:
                            logger.warning("观察指针已失效 (%s)，降级为纯文本记忆入库: %s", source_uri, ptr_err)
                            source_note = f"\n[原关联路径: {source_uri}]"

                    prepared_commits: list[tuple[int, dict[str, Any]]] = []
                    for item_index, item in extracted_items:
                        raw_content = str(item.get("content") or "").strip()
                        if not raw_content:
                            continue
                        raw_title = str(item.get("title") or "").strip() or raw_content[:32]
                        raw_kind = str(item.get("kind") or "fact").lower()
                        kind = MemoryKind(raw_kind) if raw_kind in {k.value for k in MemoryKind} else MemoryKind.FACT
                        try:
                            raw_surprise = float(
                                item.get("surprise", 0.5) if item.get("surprise") is not None else 0.5
                            )
                            surprise = max(0.0, min(1.0, raw_surprise)) if math.isfinite(raw_surprise) else 0.5
                        except (TypeError, ValueError, OverflowError):
                            surprise = 0.5

                        commit_kwargs: dict[str, Any] = {
                            "title": raw_title,
                            "content": raw_content + source_note,
                            "project_id": project_id,
                            "tier": MemoryTier.L2_GIST,
                            "kind": kind,
                            "surprise_score": surprise,
                            "check_conflicts": not task_llm_used,
                        }
                        if prebuilt_ptr is not None:
                            commit_kwargs["prebuilt_pointer"] = prebuilt_ptr.model_copy(update={"id": new_id("ptr")})
                        prepared_commits.append((item_index, commit_kwargs))

                    # 在单一事务中原子写入所有提取记忆、精确关联冲突并校验任务租约代数
                    task_ingested = 0
                    task_conflicts = 0
                    with self.db.transaction() as tx_conn:
                        created_by_index: dict[int, str] = {}
                        created_by_title: dict[str, str | None] = {}
                        for item_index, ck in prepared_commits:
                            res = self.engine.commit_memory(**ck, conn=tx_conn)
                            cid = res["memory"]["id"]
                            created_by_index[item_index] = cid
                            title = ck["title"]
                            created_by_title[title] = None if title in created_by_title else cid
                            task_ingested += 1
                            task_conflicts += len(res["conflicts"])

                        if task_llm_used and isinstance(llm_res, dict):
                            raw_confs = llm_res.get("conflicts") or []
                            if isinstance(raw_confs, list):
                                for conf in raw_confs:
                                    if not isinstance(conf, dict):
                                        continue
                                    ref = str(
                                        conf.get("pinned_id_or_title") or conf.get("pinned_title") or ""
                                    ).strip()
                                    bracketed_id = re.match(r"^\[([^\]]+)\]", ref)
                                    cleaned_ref = bracketed_id[1].strip() if bracketed_id else ref
                                    target_pin = (
                                        pinned_by_id.get(cleaned_ref)
                                        or pinned_by_title.get(ref)
                                        or pinned_by_title.get(re.sub(r"^\[[^\]]+\]\s*", "", ref).strip())
                                    )
                                    if target_pin is None:
                                        logger.warning("LLM 返回冲突未能匹配到精确 L1 节点 (%s)，已忽略防错绑", ref)
                                        continue
                                    desc = str(conf.get("description") or "").strip()
                                    if not desc:
                                        continue

                                    # 仅在显式提供合法 item_index 或匹配 candidate_title 时绑定，否则保持 None 防错绑
                                    cand_id: str | None = None
                                    raw_idx = conf.get("item_index")
                                    if type(raw_idx) is int:
                                        cand_id = created_by_index.get(raw_idx)
                                    if cand_id is None and isinstance(conf.get("candidate_title"), str):
                                        cand_id = created_by_title.get(conf["candidate_title"].strip())

                                    self.db.add_conflict(
                                        ConflictRecord(
                                            project_id=project_id,
                                            pinned_memory_id=target_pin.id,
                                            candidate_memory_id=cand_id,
                                            description=desc,
                                            severity=ConflictSeverity.WARNING,
                                        ),
                                        conn=tx_conn,
                                    )
                                    task_conflicts += 1

                        lease_ok = self.db.mark_dream_task(
                            task.id,
                            DreamTaskStatus.DONE,
                            expected_attempts=task.attempts,
                            require_processing=True,
                            conn=tx_conn,
                        )
                        if not lease_ok:
                            raise RuntimeError(f"微睡眠任务 {task.id} 认领租约已丢失（被其他 Worker 抢占），事务已回滚")

                    ingested += task_ingested
                    new_conflicts += task_conflicts
                except Exception as exc:
                    self.engine.verify_db_identity()
                    failed_tasks += 1
                    logger.warning("处理微睡眠任务 %s 失败: %s", task.id, exc)
                    self.db.mark_dream_task(
                        task.id,
                        DreamTaskStatus.FAILED,
                        str(exc),
                        expected_attempts=task.attempts,
                        require_processing=True,
                    )
        finally:
            if http_client is not None:
                http_client.close()

        self.engine.verify_db_identity()
        merged = self._deduplicate_l2(project_id)
        self.engine.verify_db_identity()
        decay_report = self.engine.apply_decay_and_tier_shift(
            project_id=project_id,
            half_life_hours=half_life_hours,
            demote_threshold=demote_threshold,
        )
        self.engine.verify_db_identity()
        pointer_report = self._audit_pointers(project_id)
        self.engine.verify_db_identity()

        return {
            "project_id": project_id,
            "tasks_processed": len(claimed_tasks),
            "failed_tasks": failed_tasks,
            "llm_used": any_llm_used,
            "llm_fallbacks": llm_fallbacks,
            "memories_ingested": ingested,
            "duplicates_merged": merged,
            "conflicts_detected": new_conflicts,
            "decay": decay_report,
            "pointers": pointer_report,
        }
