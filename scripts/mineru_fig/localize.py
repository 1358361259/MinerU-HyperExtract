"""Multi-strategy PDF figure localization, column/prose boundary trimming, and cross-page scoring."""

from __future__ import annotations

import math
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from .models import (
    LEGEND_ELSEWHERE_PATTERN,
    MIN_ACCEPTED_CONFIDENCE,
    TABLE_CAPTION_PATTERN,
    Candidate,
    Rect,
    Target,
    TextBox,
    candidate_with_adjusted_score,
    horizontal_overlap_ratio,
    intersect_area,
    normalize_label,
    rect_union,
    vertical_gap,
)
from .pdf_io import rect_from_pixels, render_page, scale_rect, text_lines
from .targets import caption_line_extent, merged_caption_line, opens_caption_line

_HEADER_TERMS = (
    "article",
    "research article",
    "open access",
    "cellpress",
    "cell press",
    "neuron",
    "nature",
    "science",
    "downloaded from",
    "https://",
    "doi.org",
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ALPHA_WORD_RE = re.compile(r"[^\W\d_\u4e00-\u9fff]{2,}")
_EQ_NUM_END_RE = re.compile(r"\(\d+[a-z]?\)\s*$")
_TABLE_CAP_PREFIX_RE = re.compile(
    r"^(?:(?:Supplementary|Extended\s+Data|Appendix)\s+)?Tab(?:le)?\.?\s+(?:[A-Za-z]\s*[.-]\s*\d+|[A-Za-z]?\d+)\b|"
    r"^(?:附录|附|补充)?表\s*(?:[A-Za-z]\s*[.-]\s*\d+|[A-Za-z]?\d+)",
    re.I,
)


def is_page_furniture(rect: Rect, page: dict[str, Any]) -> bool:
    width_ratio = rect.width / max(1.0, page["width"])
    height_ratio = rect.height / max(1.0, page["height"])
    area_ratio = rect.area / max(1.0, page["width"] * page["height"])
    return (
        (width_ratio < 0.08 and height_ratio > 0.45)
        or area_ratio < 0.0015
        or rect.width < 18
        or rect.height < 18
    )


def is_caption_text_box(box: TextBox, target: Target) -> bool:
    if target.caption_box and intersect_area(box.rect, target.caption_box) > 0:
        return True
    norm_box = normalize_label(box.text)
    return bool(
        re.search(
            rf"(?i)(?<![A-Za-z0-9]){re.escape(target.label)}(?![A-Za-z0-9])",
            norm_box,
        )
    )


def is_paragraph_like_box(box: TextBox, rect: Rect) -> bool:
    """True iff text box reads as prose rather than a numeric axis tick row."""
    text = box.text.strip()
    cjk_chars = len(_CJK_RE.findall(text))
    alpha_words = len(_ALPHA_WORD_RE.findall(text))
    if alpha_words < 3 and cjk_chars < 12:
        return False
    return (
        len(text) >= 38
        or cjk_chars >= 18
        or box.rect.width >= min(240.0, rect.width * 0.34)
    )


def text_overlap_ratio(rect: Rect, page: dict[str, Any], target: Target) -> float:
    overlap = 0.0
    for box in page["texts"]:
        if is_caption_text_box(box, target):
            continue
        overlap += intersect_area(rect, box.rect)
    return overlap / max(1.0, rect.area)


def paragraph_text_overlap_ratio(
    rect: Rect,
    page: dict[str, Any],
    target: Target,
) -> float:
    overlap = 0.0
    for box in page["texts"]:
        if is_caption_text_box(box, target):
            continue
        if not is_paragraph_like_box(box, rect) or box.rect.height > 32:
            continue
        box_overlap = intersect_area(rect, box.rect)
        if box_overlap / max(1.0, box.rect.area) < 0.65:
            continue
        overlap += box_overlap
    return overlap / max(1.0, rect.area)


def candidate_is_near_caption(rect: Rect, page: dict[str, Any], target: Target) -> bool:
    if not target.caption_box:
        return True
    gap_ratio = vertical_gap(rect, target.caption_box) / max(1.0, page["height"])
    horizontal = horizontal_overlap_ratio(rect, target.caption_box)
    return gap_ratio <= 0.34 and horizontal >= 0.18


def score_candidate(
    source: str,
    rect: Rect,
    box_count: int,
    reasons: list[str],
    page: dict[str, Any],
    target: Target,
    framed: bool = False,
) -> Candidate:
    confidence = 0.64 if source == "pdf-image-object" else 0.48
    area_ratio = rect.area / max(1.0, page["width"] * page["height"])
    confidence += min(0.08, area_ratio * 0.55)
    if target.caption_box:
        gap_ratio = vertical_gap(rect, target.caption_box) / max(1.0, page["height"])
        horizontal = horizontal_overlap_ratio(rect, target.caption_box)
        if gap_ratio <= 0.04:
            confidence += 0.18
            reasons.append("touches caption band")
        elif gap_ratio <= 0.18:
            confidence += 0.12
            reasons.append("near caption")
        elif gap_ratio <= 0.32:
            confidence += 0.07
            reasons.append("same page as caption")
        if horizontal >= 0.65:
            confidence += 0.10
            reasons.append("same column as caption")
        elif horizontal >= 0.25:
            confidence += 0.05
            reasons.append("partial caption-column overlap")
        if rect.top >= target.caption_box.bottom - 4.0:
            # Prefer figures above their caption unless no valid above-caption figure exists.
            confidence -= 0.08
    if box_count > 1:
        confidence += 0.04
    warnings: list[str] = []
    if framed:
        reasons.append("text framed against caption")
        return Candidate(
            source,
            rect,
            max(0.0, min(1.0, confidence)),
            tuple(reasons),
            tuple(warnings),
        )
    paragraph_overlap = paragraph_text_overlap_ratio(rect, page, target)
    if source == "rendered-ink":
        if paragraph_overlap > 0.03:
            confidence -= min(0.55, paragraph_overlap * 4.0)
            warnings.append("paragraph-like text overlap")
    else:
        overlap = text_overlap_ratio(rect, page, target)
        if overlap > 0.03:
            confidence -= min(0.50, overlap * 2.4)
            warnings.append("substantial non-caption text overlap")
        if paragraph_overlap > 0.04:
            confidence -= min(0.55, paragraph_overlap * 4.0)
            warnings.append("paragraph-like text overlap")
    confidence = max(0.0, min(1.0, confidence))
    return Candidate(source, rect, confidence, tuple(reasons), tuple(warnings))


def _separated_by_other_caption(
    box: Rect,
    target: Target,
    page_targets: list[Target],
) -> bool:
    """True iff another figure's caption lies strictly between box and target.caption_box."""
    caption = target.caption_box
    if not caption or not page_targets:
        return False
    band_top = min(box.bottom, caption.top)
    band_bottom = max(box.top, caption.bottom)
    for other in page_targets:
        other_box = other.caption_box
        if not other_box or other.label == target.label:
            continue
        other_mid_y = (other_box.top + other_box.bottom) / 2
        if band_top < other_mid_y < band_bottom:
            if (
                horizontal_overlap_ratio(box, other_box) >= 0.15
                or horizontal_overlap_ratio(caption, other_box) >= 0.15
            ):
                return True
    return False


def _belongs_to_other_caption(
    box: Rect,
    target: Target,
    page_targets: list[Target],
    page: dict[str, Any],
) -> bool:
    """True iff box sits below target.caption_box AND above another figure's caption in that column."""
    caption = target.caption_box
    if not caption or not page_targets:
        return False
    if box.top < caption.bottom - 4.0:
        return False
    for other in page_targets:
        other_box = other.caption_box
        if not other_box or other.label == target.label:
            continue
        if (
            other_box.top >= caption.bottom
            and box.bottom <= other_box.top + 4.0
            and horizontal_overlap_ratio(box, other_box) >= 0.20
            and not _separated_by_other_caption(box, other, page_targets)
        ):
            return True
    return False


def _expand_horizontal_panel_band(
    seed_group: list[Rect],
    all_boxes: list[Rect],
    page: dict[str, Any],
    caption: Rect | None,
    others: list[Target],
) -> list[Rect]:
    """Transitively absorb sibling raster panels on the same horizontal band (handles short centered captions)."""
    if not seed_group:
        return seed_group
    selected = list(seed_group)
    max_x_gap = page["width"] * 0.14
    changed = True
    while changed:
        changed = False
        band = rect_union(selected)
        for box in all_boxes:
            if box in selected:
                continue
            v_ov = min(box.bottom, band.bottom) - max(box.top, band.top)
            min_h = max(1.0, min(box.height, band.height))
            if v_ov / min_h < 0.35:
                continue
            if box.right < band.left:
                h_gap = band.left - box.right
            elif box.left > band.right:
                h_gap = box.left - band.right
            else:
                h_gap = 0.0
            if h_gap > max_x_gap:
                continue
            if caption:
                if band.bottom <= caption.top + 4.0 and (box.top >= caption.bottom - 4.0 or box.bottom > caption.top + 4.0):
                    continue
                if band.top >= caption.bottom - 4.0 and box.bottom <= caption.top + 4.0:
                    continue
            # Ensure no prose column lies inside the horizontal gap between band and box.
            gap_left = min(band.right, box.right)
            gap_right = max(band.left, box.left)
            if gap_right > gap_left + 12.0:
                gap_rect = Rect(gap_left, min(band.top, box.top), gap_right - gap_left, max(band.bottom, box.bottom) - min(band.top, box.top))
                prose_in_gap = sum(
                    1
                    for tb in page["texts"]
                    if is_paragraph_like_box(tb, gap_rect)
                    and intersect_area(tb.rect, gap_rect) / max(1.0, tb.rect.area) >= 0.45
                )
                if prose_in_gap >= 2:
                    continue
            # Ensure no other figure's caption owns the column of this sibling panel (e.g. side-by-side Figs)
            if caption and others:
                blocked = False
                for other in others:
                    ob = other.caption_box
                    if (
                        ob
                        and other is not caption
                        and ob is not caption
                        and abs(ob.top - caption.top) <= max(120.0, page["height"] * 0.12)
                        and horizontal_overlap_ratio(box, ob) >= 0.30
                        and horizontal_overlap_ratio(box, caption) < 0.15
                    ):
                        blocked = True
                        break
                if blocked:
                    continue
            selected.append(box)
            changed = True
    return selected


def choose_image_candidate(
    page: dict[str, Any],
    target: Target,
    page_targets: list[Target] | None = None,
) -> Candidate | None:
    others = page_targets or []
    header_bottom = page.get("header_bottom")
    footer_top = page.get("footer_top")
    if header_bottom is not None and float(header_bottom) > page["height"] * 0.22:
        header_bottom = None
    if footer_top is not None and float(footer_top) < page["height"] * 0.78:
        footer_top = None
    boxes: list[Rect] = []
    for raw_box in page["images"]:
        box = raw_box
        if header_bottom is not None:
            hb_lim = float(header_bottom) + 2.0
            if box.bottom <= hb_lim:
                continue
            if box.top < hb_lim and not has_top_figure_evidence(box, hb_lim, page, target):
                new_h = box.bottom - hb_lim
                if new_h <= 18.0:
                    continue
                box = Rect(box.left, hb_lim, box.width, new_h)
        if footer_top is not None:
            ft_lim = float(footer_top) - 2.0
            if box.top >= ft_lim:
                continue
            if box.bottom > ft_lim:
                new_h = ft_lim - box.top
                if new_h <= 18.0:
                    continue
                box = Rect(box.left, box.top, box.width, new_h)
        if (
            not is_page_furniture(box, page)
            and not _separated_by_other_caption(box, target, others)
            and not _belongs_to_other_caption(box, target, others, page)
        ):
            boxes.append(box)
    candidates: list[Candidate] = [
        score_candidate("pdf-image-object", box, 1, ["pdf image object"], page, target)
        for box in boxes
    ]
    near = [box for box in boxes if candidate_is_near_caption(box, page, target)]
    if target.caption_box:
        near_groups = [
            [b for b in near if b.bottom <= target.caption_box.top + 4.0],
            [b for b in near if b.top >= target.caption_box.bottom - 4.0],
        ]
    else:
        near_groups = [near]
    for group in near_groups:
        if not group:
            continue
        expanded = _expand_horizontal_panel_band(group, boxes, page, target.caption_box, others)
        if len(expanded) > 1:
            candidates.append(
                score_candidate(
                    "pdf-image-object",
                    rect_union(expanded),
                    len(expanded),
                    ["compound pdf image object group"],
                    page,
                    target,
                )
            )
    return max(candidates, key=lambda item: item.confidence) if candidates else None


def should_caption_region_override(
    candidate: Candidate | None,
    region_candidate: Candidate,
    page: dict[str, Any] | None = None,
) -> bool:
    if not candidate:
        return True
    if (
        candidate.source == "pdf-image-object"
        and not region_candidate.warnings
        and region_candidate.confidence >= MIN_ACCEPTED_CONFIDENCE
        and intersect_area(candidate.rect, region_candidate.rect)
        >= candidate.rect.area * 0.95
    ):
        return True
    # Never let a region candidate WITH text/prose overlap warnings expand over a clean PDF image object!
    if candidate.source == "pdf-image-object" and not candidate.warnings and region_candidate.warnings:
        return False
    if candidate.source == "pdf-image-object" and candidate.confidence >= 0.84:
        overlap = intersect_area(candidate.rect, region_candidate.rect)
        overlap_ratio = overlap / max(
            1.0, min(candidate.rect.area, region_candidate.rect.area)
        )
        if overlap_ratio < 0.20:
            return False
    return (
        region_candidate.confidence >= candidate.confidence + 0.02
        or (
            not region_candidate.warnings
            and region_candidate.confidence >= 0.50
            and region_candidate.rect.area >= candidate.rect.area * 1.25
        )
        or (
            candidate.confidence <= 0.86
            and region_candidate.confidence >= candidate.confidence - 0.06
        )
    )


def boolean_intervals(active: np.ndarray) -> list[tuple[int, int]]:
    arr = np.asarray(active, dtype=bool)
    if arr.size == 0 or not arr.any():
        return []
    padded = np.empty(arr.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = arr
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def merge_intervals(
    intervals: list[tuple[int, int]],
    max_gap: int,
) -> list[tuple[int, int]]:
    if not intervals:
        return []
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= max_gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def rendered_content_x_bounds(
    mask: np.ndarray,
    page: dict[str, Any],
    sx: float,
) -> tuple[float, float]:
    col_counts = mask.sum(axis=0)
    active = col_counts >= max(8, int(mask.shape[0] * 0.0015))
    intervals = boolean_intervals(active)
    if not intervals:
        return page["width"] * 0.05, page["width"] * 0.95
    left = max(page["width"] * 0.02, min(s for s, _ in intervals) / sx)
    right = min(page["width"] * 0.98, max(e for _, e in intervals) / sx)
    if right - left < page["width"] * 0.25:
        return page["width"] * 0.05, page["width"] * 0.95
    return left, right


def is_same_row_label_neighbor(
    rect: Rect,
    other: Rect,
    max_gap: float,
    right_edge: bool,
) -> bool:
    overlap = min(rect.bottom, other.bottom) - max(rect.top, other.top)
    if overlap < 0.5 * max(1.0, min(rect.height, other.height)):
        return False
    gap = rect.left - other.right if right_edge else other.left - rect.right
    return -1.0 <= gap <= max_gap


def drop_edge_figure_labels(
    margin: list[Rect],
    inner: list[Rect],
    max_gap: float,
    right_edge: bool,
) -> list[Rect]:
    """Keep margin axis ticks linked to inner row labels; return pure margin furniture."""
    ordered = sorted(margin, key=lambda r: r.left if right_edge else -r.right)
    labels = list(inner)
    furniture: list[Rect] = []
    for rect in ordered:
        if any(
            is_same_row_label_neighbor(rect, other, max_gap, right_edge)
            for other in labels
        ):
            labels.append(rect)
        else:
            furniture.append(rect)
    return furniture


def mask_margin_furniture_text(
    mask: np.ndarray,
    page: dict[str, Any],
    sx: float,
) -> None:
    page_width = max(1.0, page["width"])
    narrow_boxes = [
        box.rect for box in page["texts"] if box.rect.width <= page_width * 0.04
    ]
    left_margin = [r for r in narrow_boxes if r.right <= page_width * 0.07]
    right_margin = [r for r in narrow_boxes if r.left >= page_width * 0.93]
    inner = [
        r
        for r in narrow_boxes
        if page_width * 0.07 < r.right and r.left < page_width * 0.93
    ]
    margin_padding = page_width * 0.035
    left_margin = drop_edge_figure_labels(left_margin, inner, margin_padding, right_edge=False)
    right_margin = drop_edge_figure_labels(right_margin, inner, margin_padding, right_edge=True)
    for rect in page.get("line_numbers", []):
        if rect.right <= page_width * 0.5:
            mask[:, : min(mask.shape[1], int(math.ceil((rect.right + 2.0) * sx)))] = False
        else:
            mask[:, max(0, int(math.floor((rect.left - 2.0) * sx))) :] = False
    if left_margin:
        boundary = max(r.right for r in left_margin) + margin_padding
        mask[:, : min(mask.shape[1], int(math.ceil(boundary * sx)))] = False
    if right_margin:
        boundary = min(r.left for r in right_margin) - margin_padding
        mask[:, max(0, int(math.floor(boundary * sx))) :] = False


def detect_two_column_text_windows(
    page: dict[str, Any],
    content_left: float,
    content_right: float,
) -> list[tuple[float, float]]:
    content_width = max(1.0, content_right - content_left)
    midpoint = (content_left + content_right) / 2
    boxes: list[Rect] = []
    for box in page["texts"]:
        rect = box.rect
        if rect.top < page["height"] * 0.09 or rect.height > 32:
            continue
        if rect.left < content_left - 20 or rect.right > content_right + 20:
            continue
        if rect.width < max(140.0, content_width * 0.20) or rect.width > content_width * 0.60:
            continue
        boxes.append(rect)
    left_boxes = [b for b in boxes if (b.left + b.right) / 2 < midpoint]
    right_boxes = [b for b in boxes if (b.left + b.right) / 2 >= midpoint]
    if len(left_boxes) < 4 or len(right_boxes) < 4:
        return []
    left_rights = sorted(b.right for b in left_boxes)
    right_lefts = sorted(b.left for b in right_boxes)
    raw_left = (min(b.left for b in left_boxes), left_rights[(len(left_rights) * 3) // 4])
    raw_right = (right_lefts[len(right_lefts) // 4], max(b.right for b in right_boxes))
    gutter = raw_right[0] - raw_left[1]
    if gutter < max(8.0, page["width"] * 0.009):
        return []
    left = (
        max(content_left, raw_left[0] - 10.0),
        min(content_right, raw_left[1] + min(10.0, gutter * 0.35)),
    )
    right = (
        max(content_left, raw_right[0] - min(10.0, gutter * 0.35)),
        min(content_right, raw_right[1] + 10.0),
    )
    min_width = content_width * 0.20
    max_width = content_width * 0.70
    if not (min_width <= left[1] - left[0] <= max_width):
        return []
    if not (min_width <= right[1] - right[0] <= max_width):
        return []
    return [left, right]


def _single_window_body_text_floor(
    page: dict[str, Any],
    x_window: tuple[float, float],
    caption_top: float,
    top: float,
) -> float:
    left, right = x_window
    width = max(1.0, right - left)
    boxes = [
        box
        for box in page["texts"]
        if top <= box.rect.top
        and box.rect.bottom <= caption_top
        and min(box.rect.right, right) - max(box.rect.left, left) >= box.rect.width * 0.6
    ]
    lines = text_lines(boxes)
    wide = [line for line in lines if line.width >= width * 0.5]
    floor = top
    for previous, line in zip(wide, wide[1:]):
        spacing = line.top - previous.top
        if spacing <= 0 or spacing > max(line.height, previous.height) * 1.8:
            continue
        bottom = line.bottom
        for following in lines:
            if (
                following.width < width * 0.5
                and 0 < following.top - line.top <= line.height * 1.8
                and abs(following.left - line.left) <= 6.0
            ):
                bottom = max(bottom, following.bottom)
        floor = max(floor, bottom)
    return floor


def body_text_floor(
    page: dict[str, Any],
    x_window: tuple[float, float],
    caption_top: float,
    top: float,
    *,
    columns: list[tuple[float, float]] | None = None,
) -> float:
    """Bottom edge of the lowest multi-line body text block above the caption."""
    floor = _single_window_body_text_floor(page, x_window, caption_top, top)
    left, right = x_window
    if right - left >= page["width"] * 0.65:
        cols = columns if columns is not None else detect_two_column_text_windows(page, left, right)
        for col in cols:
            floor = max(floor, _single_window_body_text_floor(page, col, caption_top, top))
    return floor


def caption_paragraph_extent(page: dict[str, Any], target: Target) -> Rect | None:
    caption = target.caption_box
    if not caption:
        return None
    first = caption_line_extent(caption, page)
    runs = text_lines(
        [
            box
            for box in page["texts"]
            if first.top < box.rect.top < first.top + page["height"] * 0.5
        ]
    )
    paragraph = [first]
    for run in runs:
        last = paragraph[-1]
        spacing = run.top - last.top
        if spacing <= 0:
            continue
        if spacing > last.height * 1.8:
            break
        if abs(run.left - first.left) <= 10.0 and abs(run.height - first.height) <= first.height * 0.55:
            paragraph.append(run)
    return rect_union(paragraph)


def caption_column_window(
    page: dict[str, Any],
    target: Target,
    content_left: float,
    content_right: float,
    *,
    columns: list[tuple[float, float]] | None = None,
    paragraph: Rect | None = None,
) -> tuple[float, float] | None:
    caption = target.caption_box
    if not caption:
        return None
    cols = columns if columns is not None else detect_two_column_text_windows(page, content_left, content_right)
    if len(cols) != 2:
        return None
    caption_center = (caption.left + caption.right) / 2
    column = None
    for cand in cols:
        if cand[0] - 8.0 <= caption_center <= cand[1] + 8.0:
            column = cand
            break
    if column is None:
        column = min(
            cols,
            key=lambda c: min(abs(caption_center - c[0]), abs(caption_center - c[1])),
        )
    para = paragraph if paragraph is not None else caption_paragraph_extent(page, target)
    left_col_right = cols[0][1]
    right_col_left = cols[1][0]
    if para:
        column_width = max(1.0, column[1] - column[0])
        crosses = para.right > column[1] + 12.0 or para.left < column[0] - 12.0
        crosses_gutter = para.left < left_col_right - 20.0 and para.right > right_col_left + 20.0
        if crosses_gutter or (crosses and para.width > column_width * 1.18):
            return None
    return column


def table_caption_lines(page: dict[str, Any]) -> list[Rect]:
    out: list[Rect] = []
    for box in page["texts"]:
        merged = merged_caption_line(box, page) if box.text.strip()[:1].lower() in ("t", "s", "e", "a", "表", "附", "补") else box.text
        if TABLE_CAPTION_PATTERN.match(merged) and opens_caption_line(box.rect, page):
            out.append(caption_line_extent(box.rect, page))
    return out


def caption_x_window(
    page: dict[str, Any],
    target: Target,
    page_targets: list[Target],
    content_left: float,
    content_right: float,
    *,
    columns: list[tuple[float, float]] | None = None,
    paragraph: Rect | None = None,
    table_caps: list[Rect] | None = None,
) -> tuple[float, float]:
    caption = target.caption_box
    if not caption:
        return content_left, content_right
    content_width = max(1.0, content_right - content_left)
    content_mid = (content_left + content_right) / 2
    center = (caption.left + caption.right) / 2
    para = paragraph if paragraph is not None else (caption_paragraph_extent(page, target) or caption)
    if para.width >= content_width * 0.62:
        return content_left, content_right

    t_caps = table_caps if table_caps is not None else table_caption_lines(page)
    # Only consider neighbor captions in a nearby vertical band so a bottom-right table
    # doesn't split a top full-width figure whose caption happens to be short.
    v_tol = page["height"] * 0.25
    neighbor_boxes = [
        item.caption_box
        for item in page_targets
        if item.caption_box
        and item is not target
        and (
            abs(item.caption_box.top - caption.top) <= v_tol
            or (
                horizontal_overlap_ratio(item.caption_box, caption) < 0.15
                and item.caption_box.bottom >= caption.top - page["height"] * 0.45
                and item.caption_box.top <= caption.bottom + v_tol
            )
            or (
                detect_two_column_text_windows(page, content_left, content_right) != []
                and horizontal_overlap_ratio(item.caption_box, caption) < 0.10
            )
        )
    ] + [
        tb
        for tb in t_caps
        if tb.bottom >= caption.top - page["height"] * 0.35 and tb.top <= caption.bottom + v_tol
    ]

    centers = sorted(
        (b.left + b.right) / 2
        for b in neighbor_boxes
        if abs(((b.left + b.right) / 2) - center) > content_width * 0.12
    )
    left_neighbors = [v for v in centers if v < center]
    right_neighbors = [v for v in centers if v > center]

    # Centered short captions (e.g. "Fig. 1. Computational model.") with no side neighbors stay full-width.
    if not left_neighbors and not right_neighbors and abs(center - content_mid) <= content_width * 0.09:
        # Check if adjacent column prose sits right beside caption before returning full width.
        pass

    left, right = content_left, content_right
    hard_left: float | None = None
    hard_right: float | None = None
    cols_probe = columns if columns is not None else detect_two_column_text_windows(page, content_left, content_right)

    if left_neighbors:
        left = (max(left_neighbors) + center) / 2
    elif center > content_left + content_width * 0.58:
        left = content_left + content_width * 0.50
        opp_prose_left = [
            b.rect
            for b in page["texts"]
            if b.rect.right <= content_mid - 8.0
            and b.rect.bottom <= caption.top + 8.0
            and b.rect.top >= max(0.0, caption.top - page["height"] * 0.45)
            and is_paragraph_like_box(b, Rect(content_left, 0, content_width * 0.5, page["height"]))
        ]
        if len(opp_prose_left) >= 3:
            hard_left = max(b.right + 3.0 for b in opp_prose_left)
            left = max(left, hard_left)
    if right_neighbors:
        right = (min(right_neighbors) + center) / 2
    elif not left_neighbors and abs(center - content_mid) <= content_width * 0.09:
        return content_left, content_right
    elif not left_neighbors and center < content_left + content_width * 0.42:
        # Check if prose or a 2-column gutter occupies the opposite half above/beside this left-side caption;
        # otherwise allow full width.
        opp_prose = [
            b.rect
            for b in page["texts"]
            if b.rect.left >= content_mid + 8.0
            and b.rect.bottom <= caption.top + 8.0
            and b.rect.top >= max(0.0, caption.top - page["height"] * 0.45)
            and is_paragraph_like_box(b, Rect(content_mid, 0, content_width * 0.5, page["height"]))
        ]
        if len(opp_prose) >= 3:
            hard_right = min(b.left - 3.0 for b in opp_prose)
            right = hard_right
        elif len(cols_probe) == 2 and caption.right <= cols_probe[1][0]:
            hard_right = cols_probe[1][0]
            right = hard_right
        else:
            return content_left, content_right

    pad = 10.0
    left = max(content_left, min(caption.left - pad, left - pad))
    right = min(content_right, max(caption.right + pad, right + pad))
    if right - left < max(page["width"] * 0.18, caption.width * 1.05):
        extra = max(20.0, caption.width * 0.15)
        left = max(content_left, caption.left - extra)
        right = min(content_right, caption.right + extra)

    if hard_right is not None:
        right = min(right, max(caption.right + 4.0, hard_right))
    if hard_left is not None:
        left = max(left, min(caption.left - 4.0, hard_left))

    # Clamp against same-band side-by-side neighbor captions even when 2-col prose isn't detected
    same_band_neighbors = [
        nb
        for nb in neighbor_boxes
        if abs(nb.top - caption.top) <= max(120.0, page["height"] * 0.15)
    ]
    left_box_edges = [nb.right + 2.0 for nb in same_band_neighbors if nb.right < caption.left - 4.0]
    right_box_edges = [nb.left - 2.0 for nb in same_band_neighbors if nb.left > caption.right + 4.0]
    if left_box_edges:
        left = max(left, min(caption.left - 4.0, max(left_box_edges)))
    if right_box_edges:
        right = min(right, max(caption.right + 4.0, min(right_box_edges)))

    cols = cols_probe
    if len(cols) == 2:
        (_, left_column_right), (right_column_left, _) = cols
        if para.right <= right_column_left + 4.0 and (
            right_neighbors or hard_right is not None or right <= right_column_left + pad + 4.0
        ):
            right = min(right, right_column_left)
        if para.left >= left_column_right - 4.0 and (
            left_neighbors or hard_left is not None or left >= left_column_right - pad - 4.0
        ):
            left = max(left, left_column_right)
    return left, right


def caption_y_window(
    page: dict[str, Any],
    target: Target,
    page_targets: list[Target],
    x_window: tuple[float, float],
    *,
    columns: list[tuple[float, float]] | None = None,
    table_caps: list[Rect] | None = None,
) -> tuple[float, float]:
    caption = target.caption_box
    if not caption:
        return page["height"] * 0.05, page["height"] * 0.95
    left, right = x_window
    window_rect = Rect(left, 0, right - left, page["height"])
    top = 0.0
    for item in page_targets:
        other = item.caption_box
        if not other or item is target or other.bottom >= caption.top:
            continue
        same_window = (
            intersect_area(window_rect, other) / max(1.0, other.area) >= 0.25
            or left <= (other.left + other.right) / 2 <= right
        )
        if same_window:
            other_para = caption_paragraph_extent(page, item) or other
            top = max(top, min(caption.top - 12.0, other_para.bottom + 8.0))
    has_top_band_text = any(
        box.rect.top <= page["height"] * 0.06
        and not is_caption_text_box(box, target)
        for box in page["texts"]
    )
    if caption.top > page["height"] * 0.28 and (has_top_band_text or "header_bottom" in page):
        top = max(top, page["height"] * 0.055)
    if "header_bottom" in page:
        top = max(top, page["header_bottom"] + 4.0)
    numbers = page.get("line_numbers", [])
    for box in page["texts"]:
        rect = box.rect
        if rect in numbers or rect.bottom > caption.top or rect.right < left or rect.left > right:
            continue
        center = (rect.top + rect.bottom) / 2
        if any(num.top <= center <= num.bottom for num in numbers):
            top = max(top, rect.bottom + 4.0)
    floor = body_text_floor(page, x_window, caption.top, top, columns=columns)
    if floor > top:
        top = floor + 4.0
    win_boxes = [
        b
        for b in page["texts"]
        if b.rect.bottom < caption.top - 24.0
        and b.rect.right >= left
        and b.rect.left <= right
        and b.text.strip()
    ]
    for box in win_boxes:
        if box.rect.bottom <= top:
            continue
        if _TABLE_CAP_PREFIX_RE.match(box.text.strip()) and opens_caption_line(box.rect, page):
            table_bottom = box.rect.bottom
            row_runs = sorted(
                (b.rect for b in win_boxes if b.rect.top >= box.rect.top - 2.0),
                key=lambda r: r.top,
            )
            for r in row_runs:
                if r.top <= table_bottom + 20.0:
                    table_bottom = max(table_bottom, r.bottom)
                else:
                    break
            if table_bottom + 8.0 < caption.top - 24.0:
                top = max(top, table_bottom + 6.0)
    bottom = max(top + 12.0, caption.top - 4.0)
    return top, bottom


def side_caption_window(
    page: dict[str, Any],
    target: Target,
    page_targets: list[Target],
    content_left: float,
    content_right: float,
    *,
    paragraph: Rect | None = None,
    table_caps: list[Rect] | None = None,
) -> tuple[tuple[float, float], tuple[float, float], Rect] | None:
    """Locate figure window when legend sits in a narrow column beside the figure."""
    para = paragraph if paragraph is not None else caption_paragraph_extent(page, target)
    if not para:
        return None
    content_width = max(1.0, content_right - content_left)
    if para.width > content_width * 0.45:
        return None
    gap = 6.0
    if para.left >= content_left + content_width * 0.5:
        x_window = (content_left, para.left - gap)
    elif para.right <= content_left + content_width * 0.5:
        x_window = (para.right + gap, content_right)
    else:
        return None
    left, right = x_window
    window = Rect(left, 0, right - left, page["height"])
    top = page.get("header_bottom", page["height"] * 0.05 - 4.0) + 4.0
    bottom = page.get("footer_top", page["height"] * 0.95 + 4.0) - 4.0
    t_caps = table_caps if table_caps is not None else table_caption_lines(page)
    others = [
        item.caption_box
        for item in page_targets
        if item.caption_box and item is not target
    ] + t_caps
    for other in others:
        if intersect_area(window, other) <= 0:
            continue
        if other.bottom <= para.top:
            top = max(top, other.bottom + 12.0)
        else:
            bottom = min(bottom, other.top - 4.0)
    for box in page["texts"]:
        rect = box.rect
        if intersect_area(window, rect) / max(1.0, rect.area) < 0.65:
            continue
        if not is_paragraph_like_box(box, window) or rect.height > 32:
            continue
        if rect.bottom <= para.top + 2.0:
            top = max(top, rect.bottom + 4.0)
        elif rect.top >= para.bottom - 2.0:
            bottom = min(bottom, rect.top - 4.0)
        else:
            return None
    if bottom - top < page["height"] * 0.05:
        return None
    return x_window, (top, bottom), para


def trim_leading_header_rows(
    row_counts: np.ndarray,
    start: int,
    end: int,
    window_width: int,
    sy: float,
) -> int:
    if end - start < max(24, int(18 * sy)):
        return start
    segment = row_counts[start:end]
    window = max(4, int(8 * sy))
    if len(segment) <= window:
        return start
    rolling = np.convolve(segment, np.ones(window, dtype=np.int32), mode="valid")
    dense_threshold = max(
        window * max(5, int(window_width * 0.006)),
        int(window_width * window * 0.010),
    )
    dense_indexes = np.where(rolling >= dense_threshold)[0]
    if dense_indexes.size == 0:
        return start
    return max(start, start + int(dense_indexes[0]) - int(10 * sy))


def looks_like_page_header_text(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", text.strip()).lower()
    if not normalized:
        return True
    if normalized in ("ll", "report"):
        return True
    return any(term in normalized for term in _HEADER_TERMS)


def has_top_figure_evidence(
    rect: Rect,
    header_floor: float,
    page: dict[str, Any],
    target: Target,
) -> bool:
    top_band_height = header_floor - rect.top
    if top_band_height <= 0:
        return False
    top_band = Rect(rect.left, rect.top, rect.width, top_band_height)
    text_boxes = [
        box
        for box in page["texts"]
        if not is_caption_text_box(box, target)
        and not looks_like_page_header_text(box.text)
        and intersect_area(box.rect, top_band) / max(1.0, box.rect.area) >= 0.35
    ]
    if len(text_boxes) >= 5:
        return True
    text_area = sum(intersect_area(box.rect, top_band) for box in text_boxes)
    if text_area / max(1.0, top_band.area) >= 0.012:
        return True
    image_area = sum(
        intersect_area(img, top_band)
        for img in page["images"]
        if not is_page_furniture(img, page)
    )
    return image_area / max(1.0, top_band.area) >= 0.012


def trim_leading_paragraph_text(
    rect: Rect,
    page: dict[str, Any],
    target: Target,
) -> Rect:
    """Trim leading multi-line prose, orphaned prose clauses, or display-equation rows at top of rect."""
    top_limit = rect.top + rect.height * 0.35
    paragraph_boxes = [
        box
        for box in page["texts"]
        if not is_caption_text_box(box, target)
        and is_paragraph_like_box(box, rect)
        and box.rect.top < top_limit
        and intersect_area(box.rect, rect) / max(1.0, box.rect.area) >= 0.65
    ]
    if len(paragraph_boxes) >= 4:
        top = max(box.rect.bottom for box in paragraph_boxes) + 6.0
        if rect.bottom - top >= max(48.0, page["height"] * 0.12):
            return Rect(rect.left, top, rect.width, rect.bottom - top)

    # Also catch 1-2 line prose fragments or equation rows sitting above the actual figure visuals.
    inner_imgs = [
        img
        for img in page.get("images", ())
        if not is_page_furniture(img, page) and intersect_area(img, rect) >= img.area * 0.5
    ]
    img_top = min((img.top for img in inner_imgs), default=rect.bottom)
    top_band_limit = min(rect.top + rect.height * 0.28, img_top + 2.0)
    top_boxes = [
        box
        for box in page["texts"]
        if not is_caption_text_box(box, target)
        and box.rect.top >= rect.top - 2.0
        and box.rect.bottom <= top_band_limit
        and intersect_area(box.rect, rect) / max(1.0, box.rect.area) >= 0.5
    ]
    if not top_boxes:
        return rect

    # Group into visual rows
    rows: list[list[TextBox]] = []
    for box in sorted(top_boxes, key=lambda b: (b.rect.top, b.rect.left)):
        cy = box.rect.top + box.rect.height / 2
        if rows and abs(cy - (rows[-1][0].rect.top + rows[-1][0].rect.height / 2)) <= max(4.0, rows[-1][0].rect.height * 0.6):
            rows[-1].append(box)
        else:
            rows.append([box])

    trim_y: float | None = None
    for row in rows:
        row_sorted = sorted(row, key=lambda b: b.rect.left)
        row_rect = rect_union([b.rect for b in row_sorted])
        row_txt = re.sub(r"\s+", " ", " ".join(b.text.strip() for b in row_sorted)).strip()
        if not row_txt:
            continue
        is_eq_row = bool(_EQ_NUM_END_RE.search(row_txt) and row_rect.right >= rect.left + rect.width * 0.72)
        alpha_words = _ALPHA_WORD_RE.findall(row_txt)
        is_prose_row = (
            len(alpha_words) >= 5
            and (
                row_txt[0].islower()
                or row_txt.endswith((".", ",", ";", ":"))
                or any(w.lower() in ("where", "which", "respectively", "shown", "illustrated", "table") for w in alpha_words)
            )
        )
        if not (is_eq_row or is_prose_row):
            break
        trim_y = row_rect.bottom + 4.0

    if trim_y is not None and rect.bottom - trim_y >= max(48.0, page["height"] * 0.12):
        return Rect(rect.left, trim_y, rect.width, rect.bottom - trim_y)
    return rect


def trim_side_paragraph_text(
    rect: Rect,
    page: dict[str, Any],
    target: Target,
) -> Rect:
    """Clamp rect horizontally when a 2-column prose block bleeds into left/right side of figure."""
    if not target.caption_box or rect.width < page["width"] * 0.55:
        return rect
    cap = target.caption_box
    cap_center = (cap.left + cap.right) / 2.0
    page_mid = page["width"] / 2.0
    if cap.width > page["width"] * 0.55:
        return rect
    prose_boxes = [
        box
        for box in page["texts"]
        if not is_caption_text_box(box, target)
        and is_paragraph_like_box(box, rect)
        and box.rect.height <= 32.0
        and intersect_area(box.rect, rect) / max(1.0, box.rect.area) >= 0.65
    ]
    if len(prose_boxes) < 3:
        return rect
    if cap_center < page_mid:
        right_prose = [b.rect for b in prose_boxes if b.rect.left >= max(cap.right + 8.0, page_mid - 15.0)]
        if len(right_prose) >= 3:
            cut_right = min(r.left for r in right_prose) - 4.0
            if cut_right - rect.left >= page["width"] * 0.25 and cut_right >= cap.right - 20.0:
                return Rect(rect.left, rect.top, cut_right - rect.left, rect.height)
    else:
        left_prose = [b.rect for b in prose_boxes if b.rect.right <= min(cap.left - 8.0, page_mid + 15.0)]
        if len(left_prose) >= 3:
            cut_left = max(r.right for r in left_prose) + 4.0
            if rect.right - cut_left >= page["width"] * 0.25 and cut_left <= cap.left + 20.0:
                return Rect(cut_left, rect.top, rect.right - cut_left, rect.height)
    return rect


def prefer_window_candidate(
    default_candidate: Candidate | None,
    column_candidate: Candidate | None,
    page_target_count: int,
) -> Candidate | None:
    if not default_candidate:
        return column_candidate
    if not column_candidate:
        return default_candidate
    if (
        default_candidate.confidence < MIN_ACCEPTED_CONFIDENCE
        and column_candidate.confidence >= default_candidate.confidence + 0.05
    ):
        return column_candidate
    if (
        page_target_count > 1
        and column_candidate.confidence >= default_candidate.confidence - 0.08
        and (
            column_candidate.rect.area >= default_candidate.rect.area * 1.12
            or column_candidate.rect.area <= default_candidate.rect.area * 0.92
            or column_candidate.confidence >= default_candidate.confidence
        )
    ):
        return column_candidate
    if column_candidate.confidence > default_candidate.confidence + 0.03:
        return column_candidate
    if (
        column_candidate.confidence >= default_candidate.confidence - 0.02
        and column_candidate.rect.area >= default_candidate.rect.area * 1.25
    ):
        return column_candidate
    return default_candidate


class _PageAnalysisCache:
    """Thread-safe per-page cache for NumPy visual masks, bounds, columns, and ink CCs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[int, int, int], dict[str, Any]] = {}

    def get_page_visual(self, image: Image.Image, page: dict[str, Any]) -> dict[str, Any]:
        page_id = int(page.get("number") or id(page))
        key = (page_id, image.width, image.height)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                return cached
        sx = image.width / page["width"]
        sy = image.height / page["height"]
        arr = np.asarray(image)
        visual = np.any(arr < 250, axis=2).copy()
        mask_margin_furniture_text(visual, page, sx)
        content_left, content_right = rendered_content_x_bounds(visual, page, sx)
        columns = detect_two_column_text_windows(page, content_left, content_right)
        t_caps = table_caption_lines(page)
        entry: dict[str, Any] = {
            "arr": arr,
            "sx": sx,
            "sy": sy,
            "visual": visual,
            "content_left": content_left,
            "content_right": content_right,
            "columns": columns,
            "table_caps": t_caps,
            "ink_data": None,
        }
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                return existing
            self._entries[key] = entry
            return entry

    def get_ink_components(
        self,
        image: Image.Image,
        page: dict[str, Any],
    ) -> tuple[np.ndarray, list[Any], int, float, float]:
        vis = self.get_page_visual(image, page)
        with self._lock:
            if vis["ink_data"] is not None:
                return vis["ink_data"]
        arr = vis["arr"]
        sx = vis["sx"]
        sy = vis["sy"]
        ink = np.any(arr < 245, axis=2)
        body_top = page.get("header_bottom", 0.0)
        body_bottom = page.get("footer_top", page["height"])
        ink[: max(0, math.ceil(body_top * sy)), :] = False
        ink[min(ink.shape[0], math.floor(body_bottom * sy)) :, :] = False
        for box in page["texts"]:
            left, top, right, bottom = scale_rect(box.rect, sx, sy)
            pad = 3
            ink[
                max(0, top - pad) : min(ink.shape[0], bottom + pad),
                max(0, left - pad) : min(ink.shape[1], right + pad),
            ] = False
        joined, count = ndimage.label(
            ndimage.binary_dilation(ink, iterations=max(1, round(1.5 * sx)))
        )
        labeled = np.where(ink, joined, 0)
        slices = ndimage.find_objects(labeled)
        data = (labeled, slices, count, sx, sy)
        with self._lock:
            if vis["ink_data"] is None:
                vis["ink_data"] = data
            return vis["ink_data"]


def _below_caption_y_window(
    page: dict[str, Any],
    target: Target,
    page_targets: list[Target],
    x_window: tuple[float, float],
) -> tuple[float, float] | None:
    caption = target.caption_box
    if not caption:
        return None
    para = caption_paragraph_extent(page, target) or caption
    left, right = x_window
    window_rect = Rect(left, 0, right - left, page["height"])
    top = para.bottom + 4.0
    bottom = page.get("footer_top", page["height"] * 0.95) - 4.0
    for item in page_targets:
        other = item.caption_box
        if not other or item is target or other.top <= para.bottom:
            continue
        if intersect_area(window_rect, other) / max(1.0, other.area) >= 0.25 or left <= (other.left + other.right) / 2 <= right:
            bottom = min(bottom, other.top - 4.0)
    if bottom - top < max(48.0, page["height"] * 0.05):
        return None
    return top, bottom


def choose_caption_region_candidate(
    image: Image.Image,
    page: dict[str, Any],
    target: Target,
    page_targets: list[Target],
    *,
    analysis_cache: _PageAnalysisCache | None = None,
) -> Candidate | None:
    if not target.caption_box:
        return None
    if analysis_cache is not None:
        vis = analysis_cache.get_page_visual(image, page)
        sx = vis["sx"]
        sy = vis["sy"]
        visual = vis["visual"]
        content_left = vis["content_left"]
        content_right = vis["content_right"]
        columns = vis["columns"]
        table_caps = vis["table_caps"]
    else:
        sx = image.width / page["width"]
        sy = image.height / page["height"]
        arr = np.asarray(image)
        visual = np.any(arr < 250, axis=2).copy()
        mask_margin_furniture_text(visual, page, sx)
        content_left, content_right = rendered_content_x_bounds(visual, page, sx)
        columns = detect_two_column_text_windows(page, content_left, content_right)
        table_caps = table_caption_lines(page)

    para = caption_paragraph_extent(page, target)

    def build_candidate(
        x_window: tuple[float, float],
        reason: str | None = None,
        y_window: tuple[float, float] | None = None,
        level_with: Rect | None = None,
    ) -> Candidate | None:
        x_left, x_right = x_window
        y_top, y_bottom = y_window or caption_y_window(
            page,
            target,
            page_targets,
            (x_left, x_right),
            columns=columns,
            table_caps=table_caps,
        )
        x0 = max(0, int(math.floor(x_left * sx)))
        x1 = min(image.width, int(math.ceil(x_right * sx)))
        y0 = max(0, int(math.floor(y_top * sy)))
        y1 = min(image.height, int(math.ceil(y_bottom * sy)))
        if x1 - x0 < 24 or y1 - y0 < 24:
            return None

        window = visual[y0:y1, x0:x1]
        row_counts = window.sum(axis=1)
        row_threshold = max(5, int(window.shape[1] * 0.003))
        intervals = boolean_intervals(row_counts >= row_threshold)
        intervals = merge_intervals(intervals, max(2, int(6 * sy)))
        intervals = [
            (s, e)
            for s, e in intervals
            if e - s >= max(4, int(3 * sy))
            and int(row_counts[s:e].sum()) >= (e - s) * row_threshold
        ]
        if not intervals:
            return None

        max_cluster_gap = max(8, int(36 * sy))
        if level_with is None:
            is_below = y_top >= (target.caption_box.bottom - 2.0)
            seeds = [intervals[0]] if is_below else [intervals[-1]]
        else:
            level_top = level_with.top * sy - y0
            level_bottom = level_with.bottom * sy - y0
            seeds = [(s, e) for s, e in intervals if e >= level_top and s <= level_bottom]
            if not seeds:
                return None
        start, end = seeds[0][0], seeds[-1][1]
        for prev_start, prev_end in reversed([iv for iv in intervals if iv[1] <= start]):
            if start - prev_end > max_cluster_gap:
                break
            start = prev_start
        for next_start, next_end in [iv for iv in intervals if iv[0] >= end]:
            if next_start - end > max_cluster_gap:
                break
            end = next_end
        start = trim_leading_header_rows(row_counts, start, end, window.shape[1], sy)
        pad_y = max(2, int(3 * sy))
        start = max(0, start - pad_y)
        end = min(window.shape[0], end + pad_y)
        if end - start < max(10, int(8 * sy)):
            return None

        band = window[start:end, :]
        col_counts = band.sum(axis=0)
        col_threshold = max(4, int(band.shape[0] * 0.004))
        col_intervals = boolean_intervals(col_counts >= col_threshold)
        col_intervals = merge_intervals(col_intervals, max(2, int(8 * sx)))
        col_intervals = [
            (sc, ec)
            for sc, ec in col_intervals
            if ec - sc >= max(6, int(6 * sx))
        ]
        if not col_intervals:
            return None
        col_start = min(sc for sc, _ in col_intervals)
        col_end = max(ec for _, ec in col_intervals)
        pad_x = max(2, int(4 * sx))
        bbox = (
            max(0, x0 + col_start - pad_x),
            max(0, y0 + start),
            min(image.width, x0 + col_end + pad_x),
            min(image.height, y0 + end),
        )
        rect = rect_from_pixels(bbox, sx, sy)
        warnings: list[str] = []
        header_floor = page["height"] * 0.11
        header_probe = Rect(rect.left, 0, rect.width, header_floor + 8)
        has_header_text = any(
            box.rect.top < page["height"] * 0.12
            and not is_caption_text_box(box, target)
            and intersect_area(box.rect, header_probe) > 0
            for box in page["texts"]
        )
        if (
            has_header_text
            and rect.top <= page["height"] * 0.055 + 1
            and rect.top < header_floor
            and target.caption_box.top > page["height"] * 0.30
            and rect.bottom - header_floor >= page["height"] * 0.08
            and not has_top_figure_evidence(rect, header_floor, page, target)
        ):
            rect = Rect(rect.left, header_floor, rect.width, rect.bottom - header_floor)
            warnings.append("trimmed page header band")

        trimmed_rect = trim_leading_paragraph_text(rect, page, target)
        if trimmed_rect != rect:
            rect = trimmed_rect
            warnings.append("trimmed leading paragraph text")
        side_trimmed = trim_side_paragraph_text(rect, page, target)
        if side_trimmed != rect:
            rect = side_trimmed
            warnings.append("trimmed side paragraph text")

        # Absorb directly-above sibling raster panel (e.g. photo panels (a),(b) above vector plots (c)-(f))
        absorbed_imgs: list[Rect] = []
        if level_with is None and y_top < target.caption_box.top:
            gap_lim = max(85.0, page["height"] * 0.08)
            other_caps_all = [
                item.caption_box
                for item in page_targets
                if item.caption_box and item is not target
            ] + table_caps
            absorbed_imgs = []
            for img_box in page.get("images", ()):
                if (
                    is_page_furniture(img_box, page)
                    or img_box.top < y_top - 2.0
                    or img_box.left < x_left - 14.0
                    or img_box.right > x_right + 14.0
                    or horizontal_overlap_ratio(img_box, rect) < 0.40
                ):
                    continue
                if img_box.bottom < rect.top and 0.0 <= rect.top - img_box.bottom <= gap_lim:
                    gap_band = Rect(x_left, img_box.bottom, x_right - x_left, rect.top - img_box.bottom)
                    has_gap_prose = any(
                        not is_caption_text_box(tb, target)
                        and is_paragraph_like_box(tb, gap_band)
                        and intersect_area(tb.rect, gap_band) / max(1.0, tb.rect.area) >= 0.45
                        for tb in page["texts"]
                    )
                    has_gap_cap = any(
                        intersect_area(oc, Rect(x_left, img_box.top, x_right - x_left, rect.top - img_box.top)) > 0
                        for oc in other_caps_all
                    )
                    if not has_gap_prose and not has_gap_cap:
                        absorbed_imgs.append(img_box)
            if absorbed_imgs:
                rect = rect_union([rect, *absorbed_imgs])

        if warnings or absorbed_imgs:
            tx0 = max(0, int(rect.left * sx))
            ty0 = max(0, int(rect.top * sy))
            tx1 = min(image.width, int(math.ceil(rect.right * sx)))
            ty1 = min(image.height, int(math.ceil(rect.bottom * sy)))
            ys, xs = np.nonzero(visual[ty0:ty1, tx0:tx1])
            if xs.size:
                rect = rect_from_pixels(
                    (
                        max(tx0, tx0 + int(xs.min()) - pad_x),
                        max(ty0, ty0 + int(ys.min()) - pad_y),
                        min(tx1, tx0 + int(xs.max()) + 1 + pad_x),
                        min(ty1, ty0 + int(ys.max()) + 1 + pad_y),
                    ),
                    sx,
                    sy,
                )
        page_area = max(1.0, page["width"] * page["height"])
        if rect.width < page["width"] * 0.12 or rect.height < page["height"] * 0.035:
            return None
        if rect.area / page_area > 0.72:
            return None

        reasons = ["rendered pixels bounded by caption"]
        if absorbed_imgs:
            reasons.append("absorbed above raster panel")
        if reason:
            reasons.append(reason)
        confidence = 0.76
        gap_ratio = vertical_gap(rect, target.caption_box) / max(1.0, page["height"])
        if gap_ratio <= 0.035:
            confidence += 0.11
            reasons.append("touches caption band")
        elif gap_ratio <= 0.12:
            confidence += 0.07
            reasons.append("near caption")
        if horizontal_overlap_ratio(rect, target.caption_box) >= 0.60:
            confidence += 0.06
            reasons.append("caption-aligned region")
        confidence += min(0.04, (rect.area / page_area) * 0.20)
        if rect.top >= target.caption_box.bottom - 4.0:
            confidence -= 0.06
        overlap = text_overlap_ratio(rect, page, target)
        if overlap > 0.12:
            confidence -= min(0.35, overlap * 1.4)
            warnings.append("substantial non-caption text overlap")
        paragraph_overlap = paragraph_text_overlap_ratio(rect, page, target)
        if paragraph_overlap > 0.04:
            confidence -= min(0.60, paragraph_overlap * 4.4)
            warnings.append("paragraph-like text overlap")
        if paragraph_overlap > 0.12:
            confidence = min(confidence, 0.36)
        if rect.top <= page["height"] * 0.055 + 1 and target.caption_box.top > page["height"] * 0.35:
            confidence -= 0.04
            warnings.append("touches page header band")
        return Candidate(
            "caption-bounded-region",
            rect,
            max(0.0, min(1.0, confidence)),
            tuple(reasons),
            tuple(warnings),
        )

    default_window = caption_x_window(
        page,
        target,
        page_targets,
        content_left,
        content_right,
        columns=columns,
        paragraph=para,
        table_caps=table_caps,
    )
    column_window = caption_column_window(
        page,
        target,
        content_left,
        content_right,
        columns=columns,
        paragraph=para,
    )
    column_candidate = None
    if column_window and (
        abs(column_window[0] - default_window[0]) > 4
        or abs(column_window[1] - default_window[1]) > 4
    ):
        column_candidate = build_candidate(column_window, "detected text column")
    candidate = prefer_window_candidate(
        build_candidate(default_window), column_candidate, len(page_targets)
    )
    if candidate and candidate.confidence >= MIN_ACCEPTED_CONFIDENCE:
        return candidate

    # Side-caption fallback (Neuron / Cell Press)
    side = side_caption_window(
        page,
        target,
        page_targets,
        content_left,
        content_right,
        paragraph=para,
        table_caps=table_caps,
    )
    if side:
        x_window, y_window, s_para = side
        side_candidate = build_candidate(x_window, "beside caption", y_window, s_para)
        if (
            side_candidate
            and not any(
                other is not target
                and other.caption_box
                and vertical_gap(side_candidate.rect, other.caption_box) <= page["height"] * 0.12
                and horizontal_overlap_ratio(side_candidate.rect, other.caption_box) >= 0.10
                for other in page_targets
            )
            and (not candidate or side_candidate.confidence > candidate.confidence)
        ):
            return side_candidate

    # Below-caption fallback for caption-above-figure layouts
    below_win = _below_caption_y_window(page, target, page_targets, default_window)
    if below_win:
        below_cand = build_candidate(default_window, "below caption", below_win)
        if below_cand and (not candidate or below_cand.confidence > candidate.confidence):
            return below_cand
    return candidate


def is_drawn_frame(component: np.ndarray) -> bool:
    """True iff component is a closed 4-edge rectangle outline (boxed algorithm/listing)."""
    height, width = component.shape
    if height < 40 or width < 40:
        return False
    edge = 3
    edges = (
        component[:edge, :].any(axis=0).mean(),
        component[-edge:, :].any(axis=0).mean(),
        component[:, :edge].any(axis=1).mean(),
        component[:, -edge:].any(axis=1).mean(),
    )
    inside = component[edge * 2 : -edge * 2, edge * 2 : -edge * 2]
    return min(edges) >= 0.85 and inside.mean() <= 0.05


def choose_ink_candidate(
    image: Image.Image,
    page: dict[str, Any],
    target: Target,
    page_targets: list[Target] | None = None,
    *,
    analysis_cache: _PageAnalysisCache | None = None,
) -> Candidate | None:
    others = page_targets or []
    if analysis_cache is not None:
        labeled, slices, count, sx, sy = analysis_cache.get_ink_components(image, page)
        ink_shape = labeled.shape
    else:
        sx = image.width / page["width"]
        sy = image.height / page["height"]
        arr = np.asarray(image)
        ink = np.any(arr < 245, axis=2)
        body_top_raw = page.get("header_bottom", 0.0)
        body_bottom_raw = page.get("footer_top", page["height"])
        ink[: max(0, math.ceil(body_top_raw * sy)), :] = False
        ink[min(ink.shape[0], math.floor(body_bottom_raw * sy)) :, :] = False
        for box in page["texts"]:
            left, top, right, bottom = scale_rect(box.rect, sx, sy)
            pad = 3
            ink[
                max(0, top - pad) : min(ink.shape[0], bottom + pad),
                max(0, left - pad) : min(ink.shape[1], right + pad),
            ] = False
        joined, count = ndimage.label(
            ndimage.binary_dilation(ink, iterations=max(1, round(1.5 * sx)))
        )
        labeled = np.where(ink, joined, 0)
        slices = ndimage.find_objects(labeled)
        ink_shape = ink.shape

    header_floor = page["height"] * 0.11
    has_publisher_header = any(
        box.rect.top < header_floor and looks_like_page_header_text(box.text)
        for box in page["texts"]
    )
    mask_header_band = has_publisher_header and not has_top_figure_evidence(
        Rect(0, 0, page["width"], header_floor), header_floor, page, target
    )
    body_top = max(page.get("header_bottom", 0.0), header_floor if mask_header_band else 0.0)
    body_bottom = page.get("footer_top", page["height"])

    above_boxes: list[Rect] = []
    below_boxes: list[Rect] = []
    small_marks: list[Rect] = []
    frames: list[Rect] = []
    for index in range(count):
        slc = slices[index] if index < len(slices) else None
        if slc is None:
            continue
        ys, xs = slc
        if xs.start <= 1 or ys.start <= 1 or xs.stop >= ink_shape[1] - 1 or ys.stop >= ink_shape[0] - 1:
            continue
        width = xs.stop - xs.start
        height = ys.stop - ys.start
        area = int((labeled[slc] == index + 1).sum())
        if width < 8 or height < 8 or area < 45:
            continue
        rect = rect_from_pixels((xs.start, ys.start, xs.stop, ys.stop), sx, sy)
        if mask_header_band and rect.bottom <= header_floor:
            continue
        if is_page_furniture(rect, page):
            if rect.height <= 32 and rect.width <= page["width"] * 0.30:
                small_marks.append(rect)
            continue
        if not candidate_is_near_caption(rect, page, target):
            continue
        if target.caption_box:
            if _separated_by_other_caption(rect, target, others) or _belongs_to_other_caption(
                rect, target, others, page
            ):
                continue
            caption = target.caption_box
            same_column = horizontal_overlap_ratio(rect, caption) >= 0.08
            above = rect.bottom <= caption.top + 4.0 and caption.top - rect.bottom <= page["height"] * 0.62
            below = rect.top >= caption.bottom - 4.0 and rect.top - caption.bottom <= page["height"] * 0.40
            if not same_column or not (above or below):
                continue
            if (
                vertical_gap(rect, caption) <= page["height"] * 0.04
                and horizontal_overlap_ratio(rect, caption) >= 0.80
                and is_drawn_frame(labeled[slc] == index + 1)
            ):
                frames.append(rect)
            if above:
                above_boxes.append(rect)
            else:
                below_boxes.append(rect)
        else:
            above_boxes.append(rect)

    # Never union components on opposite sides (above AND below) of the same caption.
    candidate_groups = [g for g in (above_boxes, below_boxes) if g]
    if not candidate_groups:
        return None

    best_cand: Candidate | None = None
    for boxes in candidate_groups:
        union = rect_union(boxes)
        b_top, b_bottom = body_top, body_bottom
        if target.caption_box:
            if union.bottom <= target.caption_box.top + 2.0:
                b_bottom = min(b_bottom, target.caption_box.top)
            elif union.top >= target.caption_box.bottom - 2.0:
                b_top = max(b_top, target.caption_box.bottom)
        padding = page["width"] * 0.06
        vicinity = Rect(
            union.left - padding,
            union.top - padding,
            union.width + 2 * padding,
            union.height + 2 * padding,
        )
        marks = [
            r
            for r in small_marks
            if b_top < r.top
            and r.bottom < b_bottom
            and vicinity.left <= r.left <= vicinity.right
            and vicinity.top <= r.top <= vicinity.bottom
        ]
        labels = [
            box.rect
            for box in page["texts"]
            if not looks_like_page_header_text(box.text)
            and not is_caption_text_box(box, target)
            and not LEGEND_ELSEWHERE_PATTERN.search(box.text)
            and b_top < box.rect.top
            and box.rect.bottom < b_bottom
            and box.rect.width <= page["width"] * 0.30
            and box.rect.height <= 32
            and len(box.text) <= 80
            and vicinity.left <= box.rect.left <= vicinity.right
            and vicinity.top <= box.rect.top <= vicinity.bottom
        ]
        full_union = rect_union([union, *marks, *labels])
        cand = score_candidate(
            "rendered-ink",
            full_union,
            len(boxes),
            ["compound rendered ink component group"],
            page,
            target,
            framed=any(
                f.left <= full_union.left + 1.0
                and f.top <= full_union.top + 1.0
                and f.right >= full_union.right - 1.0
                and f.bottom >= full_union.bottom - 1.0
                for f in frames
            ),
        )
        if best_cand is None or cand.confidence > best_cand.confidence:
            best_cand = cand
    return best_cand


def target_for_candidate_page(target: Target, page_number: int) -> Target:
    same_page = page_number == target.page_number
    return Target(
        label=target.label,
        page_number=page_number,
        caption_box=target.caption_box if same_page else None,
        caption_text=target.caption_text,
        source=target.source,
    )


def candidate_page_numbers(target: Target, pages: dict[int, dict[str, Any]]) -> list[int]:
    numbers: list[int] = []
    for p in (target.page_number, target.page_number - 1, target.page_number + 1):
        if p in pages and p not in numbers:
            numbers.append(p)
    return numbers


def caption_near_page_boundary(target: Target, pages: dict[int, dict[str, Any]]) -> bool:
    if not target.caption_box:
        return False
    page = pages.get(target.page_number)
    if not page:
        return False
    height = max(1.0, page["height"])
    return target.caption_box.top <= height * 0.16 or target.caption_box.bottom >= height * 0.84


def caption_boundary_direction(
    target: Target, pages: dict[int, dict[str, Any]]
) -> str | None:
    if not target.caption_box:
        return None
    page = pages.get(target.page_number)
    if not page:
        return None
    height = max(1.0, page["height"])
    if target.caption_box.bottom >= height * 0.84:
        return "next"
    if target.caption_box.top <= height * 0.16:
        return "previous"
    return None


def caption_requests_next_page(target: Target) -> bool:
    return bool(re.search(r"\bsee\s+next\s+page\b", target.caption_text, re.I))


def page_has_other_caption_target(
    *, page_number: int, target: Target, all_targets: list[Target]
) -> bool:
    return any(
        o.page_number == page_number
        and o.label != target.label
        and o.caption_box is not None
        for o in all_targets
    )


def candidate_is_near_other_caption(
    *,
    candidate: Candidate,
    page: dict[str, Any],
    page_number: int,
    target: Target,
    all_targets: list[Target],
) -> bool:
    for other in all_targets:
        if (
            other.page_number != page_number
            or other.label == target.label
            or not other.caption_box
        ):
            continue
        gap_ratio = vertical_gap(candidate.rect, other.caption_box) / max(1.0, page["height"])
        horizontal = horizontal_overlap_ratio(candidate.rect, other.caption_box)
        caption_below = other.caption_box.top >= candidate.rect.bottom - 4
        if gap_ratio <= 0.12 and (horizontal >= 0.10 or caption_below):
            return True
    return False


def adjust_cross_page_candidate(
    candidate: Candidate,
    *,
    target: Target,
    candidate_page_number: int,
    caption_page_candidate: Candidate | None,
    pages: dict[int, dict[str, Any]],
    all_targets: list[Target],
) -> Candidate:
    if candidate_page_number == target.page_number:
        return candidate_with_adjusted_score(
            candidate, delta=0.0, reason="candidate on caption page"
        )
    previous_page = candidate_page_number < target.page_number
    weak_caption_page = (
        caption_page_candidate is None
        or caption_page_candidate.confidence < MIN_ACCEPTED_CONFIDENCE
    )
    delta = -0.04
    reasons = [
        "previous page visual candidate" if previous_page else "next page visual candidate"
    ]
    if weak_caption_page:
        delta += 0.16
        reasons.append("caption page has no strong visual candidate")
    if caption_near_page_boundary(target, pages):
        delta += 0.06
        reasons.append("caption near page boundary")
    direction = caption_boundary_direction(target, pages)
    if direction == "next":
        delta += -0.10 if previous_page else 0.10
        reasons.append(
            "caption is at bottom of page"
            if previous_page
            else "caption bottom suggests next page visual"
        )
    elif direction == "previous":
        delta += 0.10 if previous_page else -0.10
        reasons.append(
            "caption top suggests previous page visual"
            if previous_page
            else "caption is at top of page"
        )
    if page_has_other_caption_target(
        page_number=candidate_page_number, target=target, all_targets=all_targets
    ):
        delta -= 0.16
        reasons.append("adjacent page has a different figure caption")
        page = pages.get(candidate_page_number)
        if page and candidate_is_near_other_caption(
            candidate=candidate,
            page=page,
            page_number=candidate_page_number,
            target=target,
            all_targets=all_targets,
        ):
            delta -= 0.50
            reasons.append("candidate is aligned to that different caption")
    if caption_requests_next_page(target) and not previous_page:
        delta += 0.16
        reasons.append("caption says see next page")
    return candidate_with_adjusted_score(
        candidate,
        delta=delta,
        reason="; ".join(reasons),
        warning=f"caption detected on page {target.page_number}",
    )


def resolve_candidate_on_page(
    *,
    pdf_path: Path,
    pages: dict[int, dict[str, Any]],
    render_cache: dict[int, Image.Image],
    target: Target,
    all_targets: list[Target],
    page_number: int,
    dpi: int,
    poppler_bin: Path | None,
    backend: str = "auto",
    analysis_cache: _PageAnalysisCache | None = None,
    cache_lock: threading.Lock | None = None,
) -> tuple[Candidate | None, Image.Image | None]:
    page = pages.get(page_number)
    if not page:
        return None, None
    page_target = target_for_candidate_page(target, page_number)
    page_targets = [
        item for item in all_targets if item.page_number == page_number and item.caption_box
    ]

    def _get_page_img() -> Image.Image:
        if cache_lock is not None:
            with cache_lock:
                img = render_cache.get(page_number)
            if img is not None:
                return img
            rendered = render_page(pdf_path, page_number, dpi, poppler_bin, backend=backend)
            with cache_lock:
                return render_cache.setdefault(page_number, rendered)
        img = render_cache.get(page_number)
        if img is None:
            img = render_page(pdf_path, page_number, dpi, poppler_bin, backend=backend)
            render_cache[page_number] = img
        return img

    image: Image.Image | None = None
    candidate = choose_image_candidate(page, page_target, page_targets)
    if page_target.caption_box:
        image = _get_page_img()
        region_candidate = choose_caption_region_candidate(
            image, page, page_target, page_targets, analysis_cache=analysis_cache
        )
        if region_candidate and should_caption_region_override(
            candidate, region_candidate, page
        ):
            candidate = region_candidate
        elif (
            candidate is not None
            and candidate.source == "pdf-image-object"
            and region_candidate is not None
            and not region_candidate.warnings
            and region_candidate.confidence >= MIN_ACCEPTED_CONFIDENCE
            and intersect_area(candidate.rect, region_candidate.rect) > 0
        ):
            # If the clean caption-bounded region already contains >=92% of actual rendered ink pixels
            # inside the PDF image object box, the extra area is ghost-layer/transparent margin padding.
            if analysis_cache is not None:
                vis = analysis_cache.get_page_visual(image, page)
                vis_mask, sx_v, sy_v = vis["visual"], vis["sx"], vis["sy"]
            else:
                sx_v = image.width / page["width"]
                sy_v = image.height / page["height"]
                vis_mask = np.any(np.asarray(image) < 250, axis=2)
            hb_val = float(page["header_bottom"]) if ("header_bottom" in page and float(page["header_bottom"]) <= page["height"] * 0.22) else None
            ft_val = float(page["footer_top"]) if ("footer_top" in page and float(page["footer_top"]) >= page["height"] * 0.78) else None
            hb_px = max(0, int(math.ceil((hb_val + 2.0) * sy_v))) if hb_val is not None else 0
            ft_px = min(vis_mask.shape[0], int(math.floor((ft_val - 2.0) * sy_v))) if ft_val is not None else vis_mask.shape[0]
            cx0, cy0, cx1, cy1 = scale_rect(candidate.rect, sx_v, sy_v)
            rx0, ry0, rx1, ry1 = scale_rect(region_candidate.rect, sx_v, sy_v)
            cy0 = max(hb_px, cy0)
            cy1 = min(ft_px, cy1)
            ry0 = max(hb_px, ry0)
            ry1 = min(ft_px, ry1)
            if cx1 > cx0 and cy1 > cy0 and rx1 > rx0 and ry1 > ry0:
                cand_ink = int(vis_mask[cy0:cy1, cx0:cx1].sum())
                ix0, iy0 = max(cx0, rx0), max(cy0, ry0)
                ix1, iy1 = min(cx1, rx1), min(cy1, ry1)
                inter_ink = int(vis_mask[iy0:iy1, ix0:ix1].sum()) if (ix1 > ix0 and iy1 > iy0) else 0
                if cand_ink > 0 and inter_ink >= 0.92 * cand_ink:
                    candidate = region_candidate
    page_area = max(1.0, page["width"] * page["height"])
    image_objects_without_caption = (
        candidate is not None
        and candidate.source == "pdf-image-object"
        and not page_target.caption_box
    )
    should_try_ink = (
        not candidate
        or candidate.confidence < 0.72
        or image_objects_without_caption
        or (
            candidate.source == "pdf-image-object"
            and candidate.rect.area / page_area < 0.12
        )
    )
    if should_try_ink:
        image = _get_page_img()
        ink_candidate = choose_ink_candidate(
            image, page, page_target, page_targets, analysis_cache=analysis_cache
        )
        if (
            ink_candidate
            and candidate
            and candidate.source == "caption-bounded-region"
            and candidate.confidence >= MIN_ACCEPTED_CONFIDENCE
            and intersect_area(candidate.rect, ink_candidate.rect)
            >= ink_candidate.rect.area * 0.95
        ):
            ink_candidate = None
        if (
            ink_candidate
            and image_objects_without_caption
            and not ink_candidate.warnings
            and intersect_area(candidate.rect, ink_candidate.rect)
            >= candidate.rect.area * 0.95
        ):
            return (
                Candidate(
                    ink_candidate.source,
                    ink_candidate.rect,
                    max(candidate.confidence, ink_candidate.confidence),
                    (*ink_candidate.reasons, "holds the pdf image objects"),
                    ink_candidate.warnings,
                ),
                image,
            )
        if ink_candidate and (
            not candidate
            or ink_candidate.confidence >= candidate.confidence - 0.04
            or (
                candidate.source != "caption-bounded-region"
                and not ink_candidate.warnings
                and ink_candidate.confidence >= 0.45
                and ink_candidate.rect.area >= candidate.rect.area * 1.8
            )
        ):
            candidate = ink_candidate
    return candidate, image
