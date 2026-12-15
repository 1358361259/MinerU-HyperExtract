"""Caption target extraction from PDF text layer and MinerU semantic JSON."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .models import (
    _FIG_NUM_TOKEN,
    _HTML_SUB_SUP_PATTERN,
    Rect,
    Target,
    TextBox,
    _is_garbled_sub_sup_caption,
    base_figure_label,
    caption_label,
    normalize_label,
    normalize_ligatures,
    normalize_manifest_label,
    rect_union,
    unpunctuated_chinese_caption_label,
    unpunctuated_english_caption_label,
)
from .pdf_io import text_lines

_CAPTION_HEAD_PREFIX_RE = re.compile(
    r"^\s*(?:fig|extended|supplementary|appendix|图|附|补)",
    re.I,
)
_EXCLUDED_CONTENT_JSON_NAMES = {
    "figures.json",
    "manifest.json",
    "layout.json",
    "_meta.json",
}
_CONTENT_LIST_CACHE: dict[tuple[Path, int, int], list[Any] | None] = {}


def caption_line_extent(caption: Rect, page: dict[str, Any]) -> Rect:
    """Extend a font-split caption label box across its full first line without jumping a 2-col gutter."""
    caption_center_y = (caption.top + caption.bottom) / 2
    same_line: list[Rect] = [caption]
    for box in page["texts"]:
        rect = box.rect
        center_y = (rect.top + rect.bottom) / 2
        if abs(center_y - caption_center_y) > max(4.0, caption.height * 0.55):
            continue
        if rect.left < caption.left - 4.0:
            continue
        same_line.append(rect)
    same_line.sort(key=lambda r: r.left)
    connected: list[Rect] = []
    right = caption.right
    page_mid = page["width"] / 2.0
    badge_w_limit = max(95.0, caption.height * 7.5)
    for rect in same_line:
        if rect.right < caption.left - 4.0:
            continue
        run_w = right - caption.left
        is_short_badge = run_w <= badge_w_limit and len(connected) <= 2
        # Allow a wide separator gap ONLY right after a short badge (e.g. "FIGURE 1  Title...").
        gap_limit = max(36.0, caption.height * 3.0) if is_short_badge else max(11.0, caption.height * 1.05)
        gap = rect.left - right
        if gap > gap_limit:
            break
        if (
            not is_short_badge
            and gap >= 12.0
            and right <= page_mid + 12.0
            and rect.left >= page_mid - 12.0
        ):
            break
        connected.append(rect)
        right = max(right, rect.right)
    return rect_union(connected or [caption])


def merged_caption_line(text_box: TextBox, page: dict[str, Any]) -> str:
    """Reassemble a caption line split by font changes without jumping across a 2-col gutter."""
    if not _CAPTION_HEAD_PREFIX_RE.match(text_box.text):
        return text_box.text
    center_y = text_box.rect.top + text_box.rect.height / 2
    same_line: list[TextBox] = []
    for other in page["texts"]:
        if other is text_box or other.rect.left < text_box.rect.right - 2:
            continue
        other_center_y = other.rect.top + other.rect.height / 2
        if abs(other_center_y - center_y) > max(6.0, text_box.rect.height * 0.75):
            continue
        same_line.append(other)
    line = text_box.text
    current_right = text_box.rect.right
    page_width = float(page["width"])
    badge_w_limit = max(95.0, text_box.rect.height * 7.5)
    for other in sorted(same_line, key=lambda b: b.rect.left):
        gap = other.rect.left - current_right
        run_w = current_right - text_box.rect.left
        is_short_badge = (
            len(line.strip()) <= 26
            and not _has_descriptive_caption_body(line)
            and run_w <= badge_w_limit
        )
        step_limit = max(36.0, page_width * 0.06) if is_short_badge else max(11.0, text_box.rect.height * 1.05)
        if gap > step_limit:
            break
        if (
            len(line.strip()) > 20
            and gap >= 12.0
            and current_right <= page_width * 0.52
            and other.rect.left >= page_width * 0.48
        ):
            break
        line += ("" if gap <= 1.0 else " ") + other.text
        current_right = max(current_right, other.rect.right)
        if len(line) >= 800:
            break
    return re.sub(r"\s+", " ", line).strip()


def _line_runs_for_band(
    boxes: list[TextBox],
) -> list[tuple[Rect, float, str]]:
    """Group horizontal text runs keeping median box height & concatenated text."""
    rows: list[list[TextBox]] = []
    for box in sorted(boxes, key=lambda item: (item.rect.top, item.rect.left)):
        center = box.rect.top + box.rect.height / 2
        for row in rows:
            first = row[0].rect
            if abs(center - (first.top + first.height / 2)) <= max(3.0, first.height * 0.5):
                row.append(box)
                break
        else:
            rows.append([box])
    runs: list[tuple[Rect, float, str]] = []
    for row in rows:
        row.sort(key=lambda b: b.rect.left)
        cur = [row[0]]
        for b in row[1:]:
            prev_r = max(item.rect.right for item in cur)
            prev_h = cur[0].rect.height
            if b.rect.left - prev_r > max(6.0, prev_h * 0.85):
                heights = sorted(item.rect.height for item in cur)
                med_h = heights[len(heights) // 2]
                runs.append((rect_union([i.rect for i in cur]), med_h, " ".join(i.text for i in cur)))
                cur = []
            cur.append(b)
        heights = sorted(item.rect.height for item in cur)
        med_h = heights[len(heights) // 2]
        runs.append((rect_union([i.rect for i in cur]), med_h, " ".join(i.text for i in cur)))
    return sorted(runs, key=lambda item: (item[0].top, item[0].left))


def opens_caption_line(label: Rect, page: dict[str, Any]) -> bool:
    """True iff label starts its own line and paragraph (filters inline & wrapped prose refs)."""
    same_row_boxes = [
        box for box in page["texts"] if abs(box.rect.top - label.top) <= max(4.0, label.height)
    ]
    line_runs = _line_runs_for_band(same_row_boxes)
    line_rect = label
    line_h = label.height
    for run_rect, med_h, _ in line_runs:
        if run_rect.left <= label.left + 1 and run_rect.right >= label.right - 1:
            line_rect = run_rect
            # Use median box height on the line rather than union height inflated by tall ligatures (ﬂ) or math.
            line_h = min(label.height * 1.15, med_h) if med_h > 0 else label.height
            break
    if line_rect.left < label.left - 1:
        return False

    prev_boxes = [
        box
        for box in page["texts"]
        if line_rect.top - max(line_h, label.height) * 2.4 <= box.rect.top < line_rect.top - 1
    ]
    for prev_rect, prev_h, prev_txt in _line_runs_for_band(prev_boxes):
        dy = line_rect.top - prev_rect.top
        eff_h = max(line_h, prev_h, 1.0)
        if not (0 < dy <= eff_h * 1.65):
            continue
        if abs(prev_h - line_h) > max(2.5, line_h * 0.28):
            continue
        # Must overlap horizontally in the same column
        if prev_rect.right < line_rect.left + 10.0 or prev_rect.left > line_rect.right + 10.0:
            continue
        if prev_rect.left > line_rect.left + eff_h * 2.2:
            continue
        # Classic full-line wrap (right-aligned or same width)
        if abs(prev_rect.right - line_rect.right) <= 12.0 and prev_rect.width >= line_rect.width * 0.75:
            return False
        # Short paragraph-ending line ("Figure 4b." / "Fig. 2.") directly below a wide unended prose line
        if (
            prev_rect.width >= max(page["width"] * 0.22, line_rect.width * 1.35)
            and prev_rect.right >= line_rect.right - 12.0
            and not re.search(r"[.?!:。？！：]\s*$", prev_txt.strip())
        ):
            return False
    return True


def _has_descriptive_caption_body(caption_text: str) -> bool:
    """True when caption_text carries actual description beyond just 'Figure 4b.'."""
    s = re.sub(r"\s+", " ", caption_text).strip()
    m = (
        re.match(
            rf"^\s*(?:(?:Extended\s+Data|Supplementary|Appendix)\s+)?Fig(?:ure)?\.?\s*{_FIG_NUM_TOKEN}[A-Za-z]?\s*[.:：|—–-]?\s*(.*)$",
            s,
            re.I,
        )
        or re.match(rf"^\s*(?:补充|附录|附)?图\s*{_FIG_NUM_TOKEN}[A-Za-z]?\s*[.:：|—–-]?\s*(.*)$", s, re.I)
    )
    if not m:
        return len(s) >= 12
    tail = (m.group(1) or "").strip()
    return len(tail) >= 3


def targets_from_pdf_text(pages: dict[int, dict[str, Any]]) -> list[Target]:
    punctuated: list[Target] = []
    unpunctuated: list[Target] = []
    seen_punctuated: set[tuple[str, int]] = set()
    seen_unpunctuated: set[tuple[str, int]] = set()

    for page_number, page in sorted(pages.items()):
        for text_box in page["texts"]:
            if not _CAPTION_HEAD_PREFIX_RE.match(text_box.text):
                continue
            caption_text = normalize_ligatures(merged_caption_line(text_box, page))
            raw_box_norm = normalize_ligatures(text_box.text.strip())
            # Reject bare subpanel-letter prose endings like "Figure 4b." with no following title.
            if re.match(
                rf"^\s*(?:(?:Extended\s+Data|Supplementary|Appendix)\s+)?Fig(?:ure)?\.?\s*{_FIG_NUM_TOKEN}[A-Za-z]\s*\.?\s*$",
                caption_text,
                re.I,
            ):
                continue

            label = caption_label(caption_text)
            is_punctuated = bool(label)
            if not is_punctuated:
                tail = (
                    caption_text[len(raw_box_norm) :].lstrip()
                    if caption_text.startswith(raw_box_norm)
                    else ""
                )
                if tail and re.match(r"^[a-z]", tail):
                    label = unpunctuated_chinese_caption_label(caption_text)
                else:
                    label = (
                        caption_label(raw_box_norm)
                        or unpunctuated_chinese_caption_label(caption_text)
                        or unpunctuated_english_caption_label(caption_text)
                    )
            if not label or not opens_caption_line(text_box.rect, page):
                continue

            key = (label, page_number)
            seen_bucket = seen_punctuated if is_punctuated else seen_unpunctuated
            if key in seen_bucket:
                continue
            seen_bucket.add(key)
            found = punctuated if is_punctuated else unpunctuated
            found.append(
                Target(
                    label=label,
                    page_number=page_number,
                    caption_box=caption_line_extent(text_box.rect, page),
                    caption_text=caption_text,
                    source="pdf-text",
                )
            )

    # Prefer punctuated targets, but if a punctuated hit has no caption body (e.g. false bare 'Fig. 2.')
    # and an unpunctuated hit on the same label has full caption text, prefer the full caption!
    best_by_label_page: dict[tuple[str, int], Target] = {}
    for t in punctuated:
        best_by_label_page[(t.label, t.page_number)] = t
    punctuated_labels = {t.label for t in punctuated if _has_descriptive_caption_body(t.caption_text)}
    for t in unpunctuated:
        if t.label not in punctuated_labels:
            key = (t.label, t.page_number)
            existing = best_by_label_page.get(key)
            if existing is None or (not _has_descriptive_caption_body(existing.caption_text) and _has_descriptive_caption_body(t.caption_text)):
                best_by_label_page[key] = t

    targets = list(best_by_label_page.values())
    targets.sort(key=lambda t: (t.page_number, t.label))
    return targets


def _load_content_list_json(path: Path | None) -> list[Any] | None:
    """Load and validate a MinerU content_list JSON at most once per (path, mtime, size)."""
    if not path or not path.is_file() or path.suffix.lower() != ".json":
        return None
    if "figure_crops" in path.parts:
        return None
    lower_name = path.name.lower()
    if lower_name in _EXCLUDED_CONTENT_JSON_NAMES or lower_name.endswith(
        ("_model.json", "_middle.json")
    ):
        return None
    try:
        st = path.stat()
        if st.st_size > 80 * 1024 * 1024:
            return None
        cache_key = (path.resolve(), st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    if cache_key in _CONTENT_LIST_CACHE:
        return _CONTENT_LIST_CACHE[cache_key]
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        _CONTENT_LIST_CACHE[cache_key] = None
        return None
    valid = (
        isinstance(data, list)
        and bool(data)
        and any(isinstance(item, dict) and "page_idx" in item and "type" in item for item in data[:60])
    )
    result = data if valid else None
    _CONTENT_LIST_CACHE[cache_key] = result
    return result


def _is_mineru_content_list_json(path: Path) -> bool:
    """Detect MinerU content_list JSON, including <stem>.json from mineru-open-api -f md,json."""
    return _load_content_list_json(path) is not None


def find_mineru_semantic_files(mineru_dir: Path) -> tuple[Path | None, Path | None]:
    """Locate manifest.json and content_list JSON (including <stem>.json) under mineru_dir."""
    if not mineru_dir.exists():
        return None, None
    manifest = mineru_dir / "manifest.json"
    if not manifest.is_file():
        matches = sorted(mineru_dir.rglob("manifest.json"))
        manifest = matches[0] if matches else None

    content_list: Path | None = mineru_dir / "content_list.json"
    if not content_list.is_file():
        candidates = sorted(mineru_dir.rglob("*_content_list.json"))
        if not candidates:
            candidates = sorted(mineru_dir.rglob("content_list.json"))
        if not candidates:
            top_json = [p for p in sorted(mineru_dir.glob("*.json")) if _is_mineru_content_list_json(p)]
            candidates = top_json or [
                p for p in sorted(mineru_dir.rglob("*.json")) if _is_mineru_content_list_json(p)
            ]
        content_list = candidates[0] if candidates else None
    return manifest, content_list


def mineru_entry_captions(entry: dict[str, Any]) -> list[str]:
    captions: list[str] = []
    for key in ("image_caption", "chart_caption", "table_caption", "img_caption", "caption"):
        value = entry.get(key)
        if isinstance(value, list):
            captions.extend(str(c) for c in value if c)
        elif isinstance(value, str) and value.strip():
            captions.append(value)
    return captions


def targets_from_manifest(manifest_path: Path | None) -> list[Target]:
    if not manifest_path or not manifest_path.is_file():
        return []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    if not isinstance(manifest, dict):
        return []
    entries: list[dict[str, Any]] = []
    for section in manifest.get("sections") or []:
        if isinstance(section, dict):
            entries.extend(f for f in (section.get("figures") or []) if isinstance(f, dict))
    entries.extend(f for f in (manifest.get("allFigures") or []) if isinstance(f, dict))
    targets: list[Target] = []
    seen: set[tuple[str, int]] = set()
    for entry in entries:
        caption = entry.get("caption")
        label = caption_label(caption) if isinstance(caption, str) else ""
        if not label and isinstance(caption, str):
            label = unpunctuated_english_caption_label(caption) or unpunctuated_chinese_caption_label(caption)
        if not label:
            for key in ("label", "baseLabel"):
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    cand = normalize_manifest_label(val)
                    if re.match(
                        rf"(?i)^(?:Extended Data |Supplementary |Appendix )?Figure\s+{_FIG_NUM_TOKEN}",
                        cand,
                    ):
                        label = cand
                        break
        page_number: int | None = None
        for key in ("pdfCropPage", "page"):
            val = entry.get(key)
            if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
                page_number = int(val) + 1
                break
        if not label or not page_number:
            continue
        key = (label, page_number)
        if key in seen:
            continue
        seen.add(key)
        targets.append(
            Target(
                label=label,
                page_number=page_number,
                caption_box=None,
                caption_text=str(caption) if isinstance(caption, str) else label,
                source="mineru-manifest",
            )
        )
    return targets


def targets_from_content_list(content_path: Path | None) -> list[Target]:
    content = _load_content_list_json(content_path)
    if not content:
        return []
    targets: list[Target] = []
    seen: set[tuple[str, int]] = set()
    for entry in content:
        if not isinstance(entry, dict):
            continue
        etype = str(entry.get("type") or "").lower()
        if etype == "table":
            continue
        page_idx = entry.get("page_idx")
        if page_idx is None:
            continue
        for caption in mineru_entry_captions(entry):
            cap_str = str(caption)
            label = (
                caption_label(cap_str)
                or unpunctuated_chinese_caption_label(cap_str)
                or unpunctuated_english_caption_label(cap_str)
            )
            if not label:
                continue
            page_number = int(page_idx) + 1
            key = (label, page_number)
            if key in seen:
                continue
            seen.add(key)
            targets.append(
                Target(
                    label=label,
                    page_number=page_number,
                    caption_box=None,
                    caption_text=cap_str,
                    source="mineru-caption",
                )
            )
    return targets


def extract_full_pdf_caption_text(page: dict[str, Any], target: Target) -> str:
    """Reconstruct complete multi-line figure caption text from clean PDF text boxes."""
    caption = target.caption_box
    if not caption:
        return normalize_ligatures(target.caption_text or "")
    first = caption_line_extent(caption, page)
    candidate_boxes = [
        box
        for box in page.get("texts", [])
        if first.top - 4.0 <= box.rect.top < first.top + page["height"] * 0.45
        and box.rect.left >= first.left - 12.0
        and box.rect.height <= max(first.height * 2.8, 36.0)
        and not (box.rect.height > box.rect.width * 2.5 and box.rect.height > 36.0)
    ]
    rows: list[list[TextBox]] = []
    for box in sorted(candidate_boxes, key=lambda b: (b.rect.top, b.rect.left)):
        cy = box.rect.top + box.rect.height / 2.0
        for row in rows:
            ref = row[0].rect
            if abs(cy - (ref.top + ref.height / 2.0)) <= max(4.0, min(ref.height, first.height * 1.6) * 0.55):
                row.append(box)
                break
        else:
            rows.append([box])

    page_mid = page["width"] / 2.0
    is_two_col = first.width <= page["width"] * 0.48 and (first.right <= page_mid + 12.0 or first.left >= page_mid - 12.0)

    def _row_run_text(row: list[TextBox]) -> tuple[Rect, float, str]:
        row_s = sorted(row, key=lambda b: b.rect.left)
        kept = [row_s[0]]
        cur_r = row_s[0].rect.right
        for b in row_s[1:]:
            gap = b.rect.left - cur_r
            step_lim = max(36.0, page["width"] * 0.06) if len(kept) == 1 else max(11.0, kept[0].rect.height * 1.15)
            if gap > step_lim:
                break
            if is_two_col and gap >= 12.0 and cur_r <= page_mid + 12.0 and b.rect.left >= page_mid - 12.0:
                break
            kept.append(b)
            cur_r = max(cur_r, b.rect.right)
        r_rect = rect_union([b.rect for b in kept])
        heights = sorted(b.rect.height for b in kept)
        txt = normalize_ligatures(" ".join(b.text.strip() for b in kept if b.text.strip()))
        return r_rect, heights[len(heights) // 2], re.sub(r"\s+", " ", txt).strip()

    row_runs = [_row_run_text(r) for r in rows if r]
    first_idx: int | None = None
    for idx, (rr, _, _) in enumerate(row_runs):
        if abs(rr.top - first.top) <= max(4.0, first.height * 0.55) and abs(rr.left - first.left) <= 10.0:
            first_idx = idx
            break
    if first_idx is None:
        return normalize_ligatures(target.caption_text or "")

    parts = [row_runs[first_idx][2]]
    last_rect, last_h, _ = row_runs[first_idx]
    for rr, rh, rt in row_runs[first_idx + 1 :]:
        spacing = rr.top - last_rect.top
        if spacing <= 0 or spacing > max(last_h, rh) * 1.85:
            break
        # Support hanging-indent captions (e.g. Phys. Fluids side captions where lines 2+ indent under title text)
        straddles_mid = first.left < page_mid < first.right
        left_ok = (first.left - 14.0 <= rr.left <= first.left + 85.0) and not (
            straddles_mid and rr.left >= page_mid - 12.0 and rr.left > first.left + 12.0
        )
        if not left_ok or (is_two_col and first.right <= page_mid + 12.0 and rr.left >= page_mid - 12.0):
            break
        if abs(rh - first.height) > first.height * 0.55:
            break
        if _CAPTION_HEAD_PREFIX_RE.match(rt) and caption_label(rt):
            break
        if parts[-1].endswith("-") and rt and rt[0].islower():
            parts[-1] = parts[-1][:-1] + rt
        else:
            parts.append(rt)
        last_rect, last_h = rr, rh
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def merge_targets(
    pdf_targets: list[Target],
    mineru_targets: list[Target],
    pages: dict[int, dict[str, Any]],
) -> list[Target]:
    """Merge PDF and MinerU semantic targets, preserving multi-page (continued) targets per page."""
    by_key: dict[str, Target] = {}
    for target in pdf_targets + mineru_targets:
        is_cont = "(continued" in target.label.lower()
        key = f"{target.label}@@p{target.page_number}" if is_cont else target.label
        existing = by_key.get(key)
        if not existing:
            by_key[key] = target
            continue
        page_number = existing.page_number
        if target.source == "mineru-manifest" and existing.source != "mineru-manifest":
            page_number = target.page_number
        t_garbled = _is_garbled_sub_sup_caption(target.caption_text)
        e_garbled = _is_garbled_sub_sup_caption(existing.caption_text)
        if t_garbled and not e_garbled:
            caption_text = existing.caption_text
        elif e_garbled and not t_garbled:
            caption_text = target.caption_text
        else:
            caption_text = (
                target.caption_text
                if len(target.caption_text) > len(existing.caption_text)
                else existing.caption_text
            )
        sources: list[str] = []
        for src in (existing.source, target.source):
            for part in src.split("+"):
                if part not in sources:
                    sources.append(part)
        caption_box = (
            existing.caption_box if existing.page_number == page_number else None
        )
        if not caption_box and target.caption_box and target.page_number == page_number:
            caption_box = target.caption_box
        by_key[key] = Target(
            label=existing.label,
            page_number=page_number,
            caption_box=caption_box,
            caption_text=caption_text,
            source="+".join(sources),
        )

    # Number 3+ page continuation targets sequentially: '(continued)', '(continued 2)', '(continued 3)'...
    cont_groups: dict[str, list[str]] = {}
    for key, tgt in by_key.items():
        if "(continued" in tgt.label.lower():
            base_cont = f"{base_figure_label(tgt.label)} (continued)"
            cont_groups.setdefault(base_cont, []).append(key)
    for base_cont, keys in cont_groups.items():
        if len(keys) <= 1:
            continue
        keys.sort(key=lambda k: by_key[k].page_number)
        for ord_idx, k in enumerate(keys, start=1):
            if ord_idx > 1:
                old = by_key[k]
                new_lbl = f"{base_figure_label(old.label)} (continued {ord_idx})"
                by_key[k] = Target(
                    label=new_lbl,
                    page_number=old.page_number,
                    caption_box=old.caption_box,
                    caption_text=old.caption_text,
                    source=old.source,
                )

    targets = sorted(by_key.values(), key=lambda item: (item.page_number, item.label))
    resolved: list[Target] = []
    for target in targets:
        caption_box = target.caption_box
        if not caption_box and target.page_number in pages:
            base_lbl = base_figure_label(target.label)
            label_pattern = re.compile(re.escape(base_lbl).replace(r"\ ", r"\s+"), re.I)
            page_obj = pages[target.page_number]
            for require_open in (True, False):
                for box in page_obj["texts"]:
                    if label_pattern.search(normalize_label(box.text)):
                        if not require_open or opens_caption_line(box.rect, page_obj):
                            caption_box = caption_line_extent(box.rect, page_obj)
                            break
                if caption_box is not None:
                    break
        cap_text = target.caption_text
        if caption_box and target.page_number in pages:
            trimmed_cap = cap_text.strip()
            looks_truncated = (
                len(trimmed_cap) < 48
                or not trimmed_cap.endswith((".", "!", "?", "。"))
                or bool(re.search(r"\b(?:and|or|of|for|with|in|to|from|at|by|the|a|an)\s*$", trimmed_cap, re.I))
            )
            if looks_truncated:
                full_cap = extract_full_pdf_caption_text(
                    pages[target.page_number],
                    Target(target.label, target.page_number, caption_box, cap_text, target.source),
                )
                if len(full_cap) > len(cap_text):
                    cap_text = full_cap
        resolved.append(
            Target(
                label=target.label,
                page_number=target.page_number,
                caption_box=caption_box,
                caption_text=cap_text,
                source=target.source,
            )
        )
    return resolved


def build_case_targets(
    pages: dict[int, dict[str, Any]],
    mineru_dir: Path | None = None,
    *,
    semantic_files: tuple[Path | None, Path | None] | None = None,
) -> list[Target]:
    pdf_targets = targets_from_pdf_text(pages)
    if not mineru_dir and not semantic_files:
        return merge_targets(pdf_targets, [], pages)
    manifest_path, content_path = (
        semantic_files if semantic_files is not None else find_mineru_semantic_files(mineru_dir)  # type: ignore[arg-type]
    )
    return merge_targets(
        targets_from_manifest(manifest_path) + pdf_targets,
        targets_from_content_list(content_path),
        pages,
    )
