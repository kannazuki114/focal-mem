"""自愈型原文指针构建、读取与行号漂移重定位模块。"""

from __future__ import annotations

import difflib
import hashlib
import math
from pathlib import Path

from focal_mem.db import FocalDatabase
from focal_mem.models import HydratedSnippet, PointerRecord
from focal_mem.workspace import is_same_or_within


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

    if not allow_outside_base and not is_same_or_within(resolved_target, resolved_base):
        raise ValueError(f"路径越界被拒绝（不在工作区 {resolved_base} 内）: {uri}")
    return resolved_target


def _read_lines(file_path: Path) -> list[str]:
    text = file_path.read_text(encoding="utf-8", errors="replace")
    return text.splitlines()


def _extract_tail_anchor(
    snippet_lines: list[str],
    anchor_offset: int,
    anchor_text: str,
) -> tuple[str, int]:
    """提取位于首锚点之后的末尾有效锚点及其距片段末行的偏移，用于支持段落增删行后的伸缩自愈。"""
    if len(snippet_lines) <= 1:
        return "", 0
    last_idx = len(snippet_lines) - 1
    for idx in range(last_idx, anchor_offset, -1):
        stripped = snippet_lines[idx].strip()
        if len(stripped) >= 6 and stripped[:80] != anchor_text:
            return stripped[:80], last_idx - idx
    return "", 0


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
    """根据指定文件行号范围构建带校验指纹与首尾锚点的指针记录。"""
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
        fallback_anchor = ""
        fallback_offset = 0
        for offset, ln in enumerate(snippet_lines):
            stripped = ln.strip()
            if not stripped:
                continue
            if not fallback_anchor:
                fallback_anchor, fallback_offset = stripped[:80], offset
            if len(stripped) >= 6:
                inferred_anchor, anchor_offset = stripped[:80], offset
                break
        if not inferred_anchor:
            inferred_anchor, anchor_offset = fallback_anchor, fallback_offset
    else:
        for offset, ln in enumerate(snippet_lines):
            if clean_custom in ln:
                anchor_offset = offset
                break

    tail_anchor, tail_offset = _extract_tail_anchor(snippet_lines, anchor_offset, inferred_anchor)

    return PointerRecord(
        memory_id=memory_id,
        source_type=source_type,
        uri=uri_str,
        start_line=start_line,
        end_line=end_line,
        anchor_text=inferred_anchor,
        anchor_offset=anchor_offset,
        tail_anchor=tail_anchor,
        tail_offset=tail_offset,
        snippet_hash=compute_snippet_hash(snippet),
    )


def _find_best_relocation(
    lines: list[str],
    pointer: PointerRecord,
) -> tuple[int, int, str, int, str, int] | None:
    """使用首尾锚点预过滤与伸缩重定位，返回 (start, end, hash, new_offset, new_tail, new_tail_offset)。"""
    total = len(lines)
    span = max(1, pointer.end_line - pointer.start_line + 1)
    if total == 0:
        return None

    anchor = pointer.anchor_text.strip()
    tail_anchor = pointer.tail_anchor.strip()

    # 阶段 1：精确片段指纹匹配（先按锚点直探，再仅对含锚点/首尾特征的候选滑窗算 SHA-256）
    if pointer.snippet_hash and total >= span:
        offset = max(0, min(pointer.anchor_offset, span - 1))
        candidates: list[tuple[int, int]] = []
        seen_starts: set[int] = set()
        anchor_lines: list[int] = []

        if anchor:
            anchor_lines = [idx for idx, ln in enumerate(lines) if anchor in ln]
            for ln_idx in anchor_lines:
                s_idx = ln_idx - offset
                if 0 <= s_idx <= total - span and s_idx not in seen_starts:
                    seen_starts.add(s_idx)
                    window_text = "\n".join(lines[s_idx : s_idx + span])
                    if compute_snippet_hash(window_text) == pointer.snippet_hash:
                        candidates.append((s_idx + 1, s_idx + span))

        if not candidates:
            # 按行级候选范围收敛：若存在 anchor，仅探测实际跨越某条 anchor 行的窗口，大幅降低大文件哈希开销
            candidate_indices: list[int]
            if anchor_lines:
                idx_set: set[int] = set()
                for ln_idx in anchor_lines:
                    low_s = max(0, ln_idx - span + 1)
                    high_s = min(total - span, ln_idx)
                    for s in range(low_s, high_s + 1):
                        if s not in seen_starts:
                            idx_set.add(s)
                candidate_indices = sorted(idx_set)
            else:
                # 旧指针可能缺少有效首锚点，精确回退须包含以空行开头的窗口。
                candidate_indices = range(total - span + 1)

            for idx in candidate_indices:
                if tail_anchor and len(tail_anchor) >= 6:
                    if not any(tail_anchor in lines[k] for k in range(idx, idx + span)):
                        continue
                window_text = "\n".join(lines[idx : idx + span])
                if compute_snippet_hash(window_text) == pointer.snippet_hash:
                    candidates.append((idx + 1, idx + span))

        if candidates:
            best = min(candidates, key=lambda pair: abs(pair[0] - pointer.start_line))
            seg = lines[best[0] - 1 : best[1]]
            if anchor and anchor not in seg[offset]:
                offsets = [i for i, ln in enumerate(seg) if anchor in ln]
                offset = min(offsets, key=lambda i: abs(i - offset), default=offset)
            new_tail, new_tail_offset = _extract_tail_anchor(seg, offset, anchor)
            return best[0], best[1], pointer.snippet_hash, offset, new_tail, new_tail_offset

    # 未知尾偏移的多行块无法用首锚点和旧行数确认末尾，仅无尾锚点的单行指针可进入 Stage 2。
    if pointer.tail_offset is None and (span > 1 or tail_anchor):
        return None

    # 阶段 1.5：段落内部增删导致指纹改变时，利用唯一首锚点 + 尾锚点执行伸缩自愈
    if (
        pointer.tail_offset is not None
        and len(anchor) >= 6
        and len(tail_anchor) >= 6
        and tail_anchor != anchor
    ):
        exact_starts = [idx + 1 for idx, ln in enumerate(lines) if anchor in ln.strip()]
        if len(exact_starts) == 1:
            anchor_line = exact_starts[0]
            max_window_end = min(total, anchor_line + max(span * 3, 120))
            exact_tails = [
                ln_no
                for ln_no in range(anchor_line + 1, max_window_end + 1)
                if tail_anchor in lines[ln_no - 1].strip()
            ]
            if len(exact_tails) == 1:
                new_end = min(total, exact_tails[0] + max(0, pointer.tail_offset))
                target_start = max(1, anchor_line - max(0, pointer.anchor_offset))
                if new_end >= target_start:
                    new_offset = max(0, anchor_line - target_start)
                    seg = lines[target_start - 1 : new_end]
                    extracted_tail, extracted_tail_offset = _extract_tail_anchor(seg, new_offset, anchor)
                    new_tail = extracted_tail or tail_anchor
                    new_tail_offset = (
                        extracted_tail_offset if extracted_tail else max(0, new_end - exact_tails[0])
                    )
                    return target_start, new_end, compute_snippet_hash("\n".join(seg)), new_offset, new_tail, new_tail_offset

    # 阶段 2：基于首锚点文本的多级剪枝匹配（防极短行误命中、同名重复章节保持未校验防篡改）
    if len(anchor) < 6:
        # 过短锚点（如 '{', '}', 'pass'）禁止孤立单行重定位，避免大面积误吸附
        return None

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
    seg = lines[target_start - 1 : new_end]
    new_tail, new_tail_offset = _extract_tail_anchor(seg, new_offset, anchor)
    return target_start, new_end, compute_snippet_hash("\n".join(seg)), new_offset, new_tail, new_tail_offset


def read_pointer(
    db: FocalDatabase,
    pointer: PointerRecord,
    *,
    context_lines: int = 5,
    base_dir: Path | None = None,
    allow_outside_base: bool = False,
    defer_write: bool = False,
    max_lines: int = 200,
    max_chars: int = 12000,
) -> tuple[HydratedSnippet, tuple[int, int, str, int, str, int] | None] | HydratedSnippet:
    """读取指针原文内容并在偏移时自动自愈，同时对超大上下文实施行数/字符数硬截断保护。"""
    snippet_res, pending_update = _read_pointer_impl(
        db,
        pointer,
        context_lines=context_lines,
        base_dir=base_dir,
        allow_outside_base=allow_outside_base,
        defer_write=defer_write,
        max_lines=max_lines,
        max_chars=max_chars,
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
    max_lines: int = 200,
    max_chars: int = 12000,
) -> tuple[HydratedSnippet, tuple[int, int, str, int, str, int] | None]:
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
    pending_update: tuple[int, int, str, int, str, int] | None = None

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
            eff_start, eff_end, new_hash, new_offset, new_tail, new_tail_offset = relocated
            pending_update = (eff_start, eff_end, new_hash, new_offset, new_tail, new_tail_offset)
            healed = True
            status_note = f"relocated: {pointer.start_line}-{pointer.end_line} -> {eff_start}-{eff_end}"
        else:
            eff_start = max(1, min(eff_start, total))
            eff_end = max(eff_start, min(eff_end, total))
            status_note = "drifted_unverified"
    elif pointer.snippet_hash:
        # 旧库缺少尾偏移时，只从已通过原指纹校验的范围重新提取。
        offset = max(0, min(pointer.anchor_offset, eff_end - eff_start))
        tail, tail_offset = _extract_tail_anchor(lines[eff_start - 1 : eff_end], offset, pointer.anchor_text)
        if (offset, tail, tail_offset) != (pointer.anchor_offset, pointer.tail_anchor, pointer.tail_offset):
            pending_update = (eff_start, eff_end, pointer.snippet_hash, offset, tail, tail_offset)

    if pending_update is not None and not defer_write and not db.read_only:
        start, end, snippet_hash, offset, tail, tail_offset = pending_update
        db.update_pointer_location(
            pointer.id, start, end, snippet_hash, anchor_offset=offset, tail_anchor=tail,
            tail_offset=tail_offset, expected=pointer,
        )

    safe_max_lines = max(1, max_lines)
    safe_max_chars = max(1, max_chars)
    ctx_start = max(1, eff_start - max(0, context_lines))
    ctx_end = min(total, eff_end + max(0, context_lines))

    truncated = False
    if (ctx_end - ctx_start + 1) > safe_max_lines:
        ctx_end = ctx_start + safe_max_lines - 1
        truncated = True

    formatted: list[str] = []
    used_chars = 0
    trunc_hint = " … [输出已截断]"
    for ln in range(ctx_start, ctx_end + 1):
        line_str = f"{ln}: {lines[ln - 1]}"
        extra = len(line_str) + (1 if formatted else 0)
        if used_chars + extra > safe_max_chars:
            if not formatted:
                formatted.append(line_str[:safe_max_chars])
            truncated = True
            break
        formatted.append(line_str)
        used_chars += extra

    content_text = "\n".join(formatted)
    if truncated and safe_max_chars > len(trunc_hint) + 8:
        content_text = content_text[:safe_max_chars - len(trunc_hint)].rstrip("\n")
    ctx_end = ctx_start + content_text.count("\n")
    if truncated and safe_max_chars > len(trunc_hint) + 8:
        content_text += trunc_hint

    return (
        HydratedSnippet(
            pointer_id=pointer.id,
            memory_id=pointer.memory_id,
            uri=pointer.uri,
            start_line=eff_start,
            end_line=eff_end,
            context_start_line=ctx_start,
            context_end_line=ctx_end,
            content=content_text,
            healed=healed,
            truncated=truncated,
            status_note=status_note,
        ),
        pending_update,
    )
