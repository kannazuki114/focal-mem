"""自愈型原文指针构建、读取与行号漂移重定位模块。"""

from __future__ import annotations

import difflib
import hashlib
import math
from pathlib import Path

from focal_mem.db import FocalDatabase
from focal_mem.models import HydratedSnippet, PointerRecord


def normalize_text_for_hash(text: str) -> str:
    """规范化换行与每行尾随空白，剥离首尾纯空行但保留首行缩进（防缩进变更漏检）。"""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def compute_snippet_hash(text: str) -> str:
    """计算片段规范化后的 SHA-256 前 16 位十六进制指纹。"""
    normalized = normalize_text_for_hash(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def resolve_uri(
    uri: str,
    base_dir: Path | None = None,
    *,
    allow_outside_base: bool = False,
) -> Path:
    """将指针 URI 解析为本地文件路径，并在限定工作区时拦截路径穿越。"""
    raw_path = Path(uri)
    if base_dir is None:
        return raw_path.resolve()

    resolved_base = base_dir.resolve()
    resolved_target = raw_path.resolve() if raw_path.is_absolute() else (resolved_base / raw_path).resolve()

    if not allow_outside_base and not resolved_target.is_relative_to(resolved_base):
        raise ValueError(f"路径越界被拒绝（不在工作区 {resolved_base} 内）: {uri}")
    return resolved_target


def _read_lines(file_path: Path) -> list[str]:
    text = file_path.read_text(encoding="utf-8", errors="replace")
    return text.splitlines()


def build_pointer(
    memory_id: str,
    uri: str | Path,
    start_line: int,
    end_line: int,
    *,
    source_type: str = "file",
    anchor_text: str | None = None,
    base_dir: Path | None = None,
    allow_outside_base: bool = False,
) -> PointerRecord:
    """根据指定文件行号范围构建带校验指纹与锚点的指针记录。"""
    if start_line < 1 or end_line < start_line:
        raise ValueError(f"非法行号范围: {start_line}-{end_line}")

    uri_str = str(uri)
    target = resolve_uri(uri_str, base_dir, allow_outside_base=allow_outside_base)
    if not target.is_file():
        raise FileNotFoundError(f"指针目标文件不存在: {target}")

    lines = _read_lines(target)
    if end_line > len(lines):
        raise ValueError(f"行号越界: {end_line} > 文件总行数 {len(lines)}")

    snippet_lines = lines[start_line - 1 : end_line]
    snippet = "\n".join(snippet_lines)
    clean_custom = anchor_text.strip() if anchor_text else ""
    inferred_anchor = clean_custom
    anchor_offset = 0

    if not inferred_anchor:
        for offset, ln in enumerate(snippet_lines):
            stripped = ln.strip()
            if stripped:
                inferred_anchor = stripped[:80]
                anchor_offset = offset
                break
    else:
        for offset, ln in enumerate(snippet_lines):
            if clean_custom in ln:
                anchor_offset = offset
                break

    return PointerRecord(
        memory_id=memory_id,
        source_type=source_type,
        uri=uri_str,
        start_line=start_line,
        end_line=end_line,
        anchor_text=inferred_anchor,
        anchor_offset=anchor_offset,
        snippet_hash=compute_snippet_hash(snippet),
    )


def _find_best_relocation(
    lines: list[str],
    pointer: PointerRecord,
) -> tuple[int, int, str, int] | None:
    """使用行哈希预过滤与锚点剪枝匹配实现高性能行号重定位，返回 (start, end, hash, new_offset)。"""
    total = len(lines)
    span = max(1, pointer.end_line - pointer.start_line + 1)
    if total == 0:
        return None

    # 阶段 1：精确片段指纹匹配（先按行级集合缩小候选起点，再做全窗口 SHA-256 校验）
    if pointer.snippet_hash and total >= span:
        anchor = pointer.anchor_text.strip()
        offset = max(0, min(pointer.anchor_offset, span - 1))
        candidates: list[tuple[int, int]] = []

        if anchor and len(anchor) >= 4:
            # 优先直接探测包含锚点行附近的极少数候选窗口
            for ln_idx, ln in enumerate(lines):
                if anchor in ln:
                    s_idx = ln_idx - offset
                    if 0 <= s_idx <= total - span:
                        window_text = "\n".join(lines[s_idx : s_idx + span])
                        if compute_snippet_hash(window_text) == pointer.snippet_hash:
                            candidates.append((s_idx + 1, s_idx + span))
        if not candidates:
            # 兜底线性滑动（避免昂贵开销，仅当锚点为空或自身也被微小修改时回退）
            for idx in range(0, total - span + 1):
                window_text = "\n".join(lines[idx : idx + span])
                if compute_snippet_hash(window_text) == pointer.snippet_hash:
                    candidates.append((idx + 1, idx + span))

        if candidates:
            best = min(candidates, key=lambda pair: abs(pair[0] - pointer.start_line))
            snippet = "\n".join(lines[best[0] - 1 : best[1]])
            return best[0], best[1], compute_snippet_hash(snippet), pointer.anchor_offset

    # 阶段 2：基于锚点文本的多级剪枝匹配（防极短行误命中、支持行尾长文本、平局距离优先）
    anchor = pointer.anchor_text.strip()
    if len(anchor) < 6:
        # 过短锚点（如 '{', '}', 'pass'）禁止孤立单行重定位，避免大面积误吸附
        return None

    expected_anchor_line = pointer.start_line + max(0, pointer.anchor_offset)
    exact_matches: list[int] = []
    fuzzy_candidates: list[tuple[float, int]] = []
    min_len_for_ratio = math.ceil(len(anchor) * 0.72 / (2.0 - 0.72))
    matcher = difflib.SequenceMatcher(None, anchor, "")

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if anchor in stripped:
            exact_matches.append(idx + 1)
        elif not exact_matches and len(stripped) >= min_len_for_ratio:
            matcher.set_seq2(stripped)
            if matcher.real_quick_ratio() >= 0.72 and matcher.quick_ratio() >= 0.72:
                ratio = matcher.ratio()
                if ratio >= 0.72:
                    fuzzy_candidates.append((ratio, idx + 1))

    matched_anchor_line: int | None = None
    if exact_matches:
        # 存在多个同名锚点行时无法单凭首行区分不同章节，宁可返回未校验也不篡改指针
        if len(exact_matches) > 1:
            return None
        matched_anchor_line = exact_matches[0]
    elif fuzzy_candidates:
        best_score = max(score for score, _ in fuzzy_candidates)
        near_top = [ln for score, ln in fuzzy_candidates if best_score - score <= 0.02]
        if len(near_top) > 1:
            return None
        matched_anchor_line = near_top[0]

    if matched_anchor_line is None:
        return None

    target_start = max(1, matched_anchor_line - max(0, pointer.anchor_offset))
    new_end = min(total, target_start + span - 1)
    new_offset = max(0, matched_anchor_line - target_start)
    new_snippet = "\n".join(lines[target_start - 1 : new_end])
    return target_start, new_end, compute_snippet_hash(new_snippet), new_offset


def read_pointer(
    db: FocalDatabase,
    pointer: PointerRecord,
    *,
    context_lines: int = 5,
    base_dir: Path | None = None,
    allow_outside_base: bool = False,
    defer_write: bool = False,
) -> tuple[HydratedSnippet, tuple[int, int, str, int] | None] | HydratedSnippet:
    """读取指针原文内容并在偏移时自动自愈；内部兼容直接返还结果与批量巡检延迟回写。"""
    snippet_res, pending_update = _read_pointer_impl(
        db,
        pointer,
        context_lines=context_lines,
        base_dir=base_dir,
        allow_outside_base=allow_outside_base,
        defer_write=defer_write,
    )
    if defer_write:
        return snippet_res, pending_update
    return snippet_res


def _read_pointer_impl(
    db: FocalDatabase,
    pointer: PointerRecord,
    *,
    context_lines: int = 5,
    base_dir: Path | None = None,
    allow_outside_base: bool = False,
    defer_write: bool = False,
    cached_lines: list[str] | None = None,
) -> tuple[HydratedSnippet, tuple[int, int, str, int] | None]:
    if pointer.source_type != "file":
        return (
            HydratedSnippet(
                pointer_id=pointer.id,
                memory_id=pointer.memory_id,
                uri=pointer.uri,
                start_line=pointer.start_line,
                end_line=pointer.end_line,
                context_start_line=pointer.start_line,
                context_end_line=pointer.end_line,
                content="",
                healed=False,
                status_note=f"non_file_source: {pointer.source_type}",
            ),
            None,
        )

    target = resolve_uri(pointer.uri, base_dir, allow_outside_base=allow_outside_base)
    if not target.is_file():
        return (
            HydratedSnippet(
                pointer_id=pointer.id,
                memory_id=pointer.memory_id,
                uri=pointer.uri,
                start_line=pointer.start_line,
                end_line=pointer.end_line,
                context_start_line=pointer.start_line,
                context_end_line=pointer.end_line,
                content="",
                healed=False,
                status_note=f"missing_file: {target}",
            ),
            None,
        )

    lines = cached_lines if cached_lines is not None else _read_lines(target)
    total = len(lines)
    if total == 0:
        return (
            HydratedSnippet(
                pointer_id=pointer.id,
                memory_id=pointer.memory_id,
                uri=pointer.uri,
                start_line=0,
                end_line=0,
                context_start_line=0,
                context_end_line=0,
                content="",
                healed=False,
                status_note="drifted_unverified",
            ),
            None,
        )

    eff_start = pointer.start_line
    eff_end = pointer.end_line
    healed = False
    status_note = "ok"
    pending_update: tuple[int, int, str, int] | None = None

    in_bounds = 1 <= eff_start <= eff_end <= total
    current_snippet = "\n".join(lines[eff_start - 1 : eff_end]) if in_bounds else ""

    if in_bounds and pointer.snippet_hash:
        hash_matches = compute_snippet_hash(current_snippet) == pointer.snippet_hash
    elif in_bounds and pointer.anchor_text.strip():
        # 若指针缺少指纹，退而校验锚点文本是否仍存在当前范围
        hash_matches = pointer.anchor_text.strip() in current_snippet
    else:
        hash_matches = in_bounds

    if not hash_matches:
        relocated = _find_best_relocation(lines, pointer)
        if relocated is not None:
            eff_start, eff_end, new_hash, new_offset = relocated
            pending_update = (eff_start, eff_end, new_hash, new_offset)
            if not defer_write:
                db.update_pointer_location(
                    pointer.id,
                    eff_start,
                    eff_end,
                    new_hash,
                    anchor_offset=new_offset,
                )
            healed = True
            status_note = f"relocated: {pointer.start_line}-{pointer.end_line} -> {eff_start}-{eff_end}"
        else:
            eff_start = max(1, min(eff_start, total))
            eff_end = max(eff_start, min(eff_end, total))
            status_note = "drifted_unverified"

    ctx_start = max(1, eff_start - max(0, context_lines))
    ctx_end = min(total, eff_end + max(0, context_lines))
    formatted = [f"{ln}: {lines[ln - 1]}" for ln in range(ctx_start, ctx_end + 1)]

    return (
        HydratedSnippet(
            pointer_id=pointer.id,
            memory_id=pointer.memory_id,
            uri=pointer.uri,
            start_line=eff_start,
            end_line=eff_end,
            context_start_line=ctx_start,
            context_end_line=ctx_end,
            content="\n".join(formatted),
            healed=healed,
            status_note=status_note,
        ),
        pending_update,
    )
