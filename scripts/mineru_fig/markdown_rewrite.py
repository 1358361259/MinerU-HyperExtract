"""Markdown figure placement rewriting, audit, HTML image preservation, and intermediate pruning."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any

from .models import (
    CAPTION_PATTERN,
    CHINESE_UNPUNCTUATED_CAPTION_PATTERN,
    ENGLISH_UNPUNCTUATED_CAPTION_PATTERN,
    MD_IMAGE_PATTERN,
    TABLE_CAPTION_PATTERN,
    _normalize_md_path,
    base_figure_label,
    markdown_caption_label,
    normalize_label,
)
from .targets import _load_content_list_json, mineru_entry_captions

_SUBPANEL_PAREN_RE = re.compile(r"\([a-zA-Z]\)[.:]?")
_SUBPANEL_SINGLE_RE = re.compile(r"[a-zA-Z][):]")
_SUBPANEL_MULTI_RE = re.compile(r"(?:\([a-zA-Z]\)\s*){2,4}")
_NUMERIC_SUBPANEL_RE = re.compile(r"\(\d{1,2}\)")
_BARE_PANEL_LETTER_RE = re.compile(r"[a-zA-Z]")
_NUMBERED_CALLOUT_LEGEND_RE = re.compile(r"^\s*1\.\s+\S+.*?[,;]\s*2\.\s+\S+")
_CHART_BULLET_PREFIX_RE = re.compile(r"^[-–—\*]\s+\S")
_CHART_GLYPH_PREFIX_RE = re.compile(r"^[•▪■□▲△▼▽●○◆◇★☆]\s*\S")
_LEAKED_SUBPANEL_CAP_RE = re.compile(r"\(([a-zA-Z])\)\s+(.+)")
_IMG_SRC_ATTR_RE = re.compile(
    r'(<img\b[^>]*?\bsrc\s*=\s*)(?:(["\'])([^"\']+)\2|([^\s"\'>]+))',
    re.I,
)

MINERU_INTERMEDIATE_EXACT = {
    "manifest.json",
    "content_list.json",
    "layout.json",
}
MINERU_INTERMEDIATE_SUFFIXES = (
    "_content_list.json",
    "_content_list_v2.json",
    "_model.json",
    "_middle.json",
    "_layout.pdf",
    "_span.pdf",
    "_origin.pdf",
)


def iter_markdown_code_math_table_mask(lines: list[str]) -> list[bool]:
    """Return True per line if inside fenced code, display math, or HTML/GFM table."""
    masked: list[bool] = []
    in_fence = False
    in_math = False
    html_table_depth = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            masked.append(True)
            continue
        if in_fence:
            masked.append(True)
            continue
        if stripped == "$$":
            in_math = not in_math
            masked.append(True)
            continue
        if not in_math and stripped.startswith("$$") and not stripped.endswith("$$"):
            in_math = True
            masked.append(True)
            continue
        if in_math:
            masked.append(True)
            if stripped.endswith("$$"):
                in_math = False
            continue
        lower = stripped.lower()
        if "<table" in lower:
            html_table_depth += lower.count("<table")
        if html_table_depth > 0:
            masked.append(True)
            if "</table" in lower:
                html_table_depth = max(0, html_table_depth - lower.count("</table"))
            continue
        if stripped.startswith("|"):
            masked.append(True)
            continue
        masked.append(False)
    return masked


def _is_primary_caption_line(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped and markdown_caption_label(stripped))


def _is_subpanel_marker_line(line: str) -> bool:
    """Match standalone sub-panel markers like '(a)', '(b)', 'a)', '(A).' — never digits/prose."""
    stripped = line.strip()
    if not stripped:
        return False
    return bool(
        _SUBPANEL_PAREN_RE.fullmatch(stripped)
        or _SUBPANEL_SINGLE_RE.fullmatch(stripped)
        or _SUBPANEL_MULTI_RE.fullmatch(stripped)
    )


def _is_block_spacer_line(line: str) -> bool:
    """Only blank lines and pure sub-panel markers may separate images in the same figure block."""
    stripped = line.strip()
    return (not stripped) or _is_subpanel_marker_line(stripped)


def _is_leaked_chart_legend_line(
    line: str,
    *,
    allow_single_dash_bullet: bool = False,
) -> bool:
    """Match short plot/chart legend lines MinerU leaks between a chart and its caption."""
    stripped = line.strip()
    if not stripped or _is_primary_caption_line(stripped):
        return False
    if stripped.startswith("#") or MD_IMAGE_PATTERN.fullmatch(stripped):
        return False
    if len(stripped) >= 120 or stripped.endswith("."):
        return False
    if _CHART_GLYPH_PREFIX_RE.match(stripped):
        return True
    if _CHART_BULLET_PREFIX_RE.match(stripped):
        # Protect normal Markdown bullet lists when NOT strictly sandwiched between a figure and caption,
        # unless the line packs multiple inline legend items ("- Our model - Lumped model").
        if allow_single_dash_bullet or len(re.findall(r"(?:^|\s)[-–—\*]\s+\S", stripped)) >= 2:
            return True
    return False


def _is_short_subpanel_legend_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or _is_primary_caption_line(stripped):
        return False
    if stripped.startswith("#") or MD_IMAGE_PATTERN.fullmatch(stripped):
        return False
    if _NUMBERED_CALLOUT_LEGEND_RE.match(stripped) and len(stripped) < 1200:
        return True
    if len(stripped) >= 120:
        return False
    if re.match(r"^\([a-zA-Z]\)\s+\S", stripped):
        return True
    return _is_leaked_chart_legend_line(stripped, allow_single_dash_bullet=True)


def _is_leaked_subpanel_caption_line(line: str, caption_text: str = "") -> bool:
    """Match short leaked sub-panel title lines like '(a) RMCHS' adjacent to matching figure caption."""
    stripped = line.strip()
    if not stripped or _is_primary_caption_line(stripped):
        return False
    if stripped.startswith("#") or MD_IMAGE_PATTERN.fullmatch(stripped):
        return False
    if len(stripped) > 60:
        return False
    m = _LEAKED_SUBPANEL_CAP_RE.fullmatch(stripped)
    if not m:
        return False
    body = m.group(2).strip()
    if not body or body.endswith((".", "?", "!", "。", "？", "！")):
        return False
    if len(body.split()) > 6 or len(re.findall(r"[\u4e00-\u9fff]", body)) > 20:
        return False
    if caption_text:
        letter = m.group(1)
        if not re.search(rf"\(\s*{re.escape(letter)}\s*\)", caption_text, re.I):
            return False
    return True


def _is_leaked_figure_interior_label(line: str) -> bool:
    """Match short diagram/panel text labels leaked strictly between a figure image and its caption.

    E.g., 'Checkerboard', 'Gyroid', 'Split-P2', 'a', 'C', '(14)', '(15)' — NEVER prose sentences.
    """
    stripped = line.strip()
    if not stripped or _is_primary_caption_line(stripped) or TABLE_CAPTION_PATTERN.match(stripped):
        return False
    if stripped.startswith(("#", "|", "<", "$")) or MD_IMAGE_PATTERN.fullmatch(stripped):
        return False
    if _is_subpanel_marker_line(stripped) or _is_leaked_chart_legend_line(stripped, allow_single_dash_bullet=True):
        return True
    if _NUMERIC_SUBPANEL_RE.fullmatch(stripped) or _BARE_PANEL_LETTER_RE.fullmatch(stripped):
        return True
    if len(stripped) <= 45 and not stripped.endswith((".", "?", "!", "。", "？", "！", ",", ";")):
        words = stripped.split()
        if len(words) <= 4 and not re.match(r"^(?:where|and|the|in|for|with|as|from|this|that)\b", stripped, re.I):
            return True
    return False


def _find_standalone_subpanel_marker_lines(lines: list[str]) -> set[int]:
    """Find standalone '(a)'/'(b)' orphan lines anywhere outside code, math, and table blocks."""
    found: set[int] = set()
    masked = iter_markdown_code_math_table_mask(lines)
    for idx, line in enumerate(lines):
        if masked[idx]:
            continue
        stripped = line.strip()
        if not _is_subpanel_marker_line(stripped):
            continue
        prev_blank = idx == 0 or not lines[idx - 1].strip()
        next_blank = idx == len(lines) - 1 or not lines[idx + 1].strip()
        if prev_blank and next_blank:
            found.add(idx)
    return found


def _content_list_chart_legend_texts(content_path: Path | None) -> set[str]:
    """Collect exact non-caption chart legend strings from MinerU content_list JSON."""
    legends: set[str] = set()
    entries = _load_content_list_json(content_path) or []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("img_path"):
            continue
        for caption in mineru_entry_captions(entry):
            cleaned = caption.strip()
            if (
                cleaned
                and not _is_primary_caption_line(cleaned)
                and not _is_subpanel_marker_line(cleaned)
                and _is_leaked_chart_legend_line(cleaned, allow_single_dash_bullet=True)
            ):
                legends.add(cleaned)
    return legends


def _content_list_image_page_map(content_path: Path | None) -> dict[str, int]:
    """Map raw MinerU image paths/basenames to 1-based page numbers."""
    page_map: dict[str, int] = {}
    entries = _load_content_list_json(content_path) or []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        p_idx = entry.get("page_idx")
        img_path = entry.get("img_path")
        if p_idx is None or not isinstance(img_path, str) or not img_path.strip():
            continue
        norm = _normalize_md_path(img_path)
        if not norm:
            continue
        pnum = int(p_idx) + 1
        page_map.setdefault(norm, pnum)
        page_map.setdefault(Path(norm).name, pnum)
    return page_map


def _content_list_image_label_map(content_path: Path | None) -> dict[str, str]:
    """Map MinerU image paths to normalized figure labels with same-page sub-panel propagation."""
    mapping: dict[str, str] = {}
    entries = _load_content_list_json(content_path)
    if not entries:
        return mapping

    def bind_paths(paths: list[str], label: str) -> None:
        for raw_p in paths:
            norm = _normalize_md_path(raw_p)
            if not norm:
                continue
            mapping[norm] = label
            mapping[Path(norm).name] = label

    current_page: Any = None
    pending_imgs: list[str] = []

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        page_idx = entry.get("page_idx")
        if page_idx != current_page:
            current_page = page_idx
            pending_imgs = []

        etype = str(entry.get("type") or "").lower()
        if etype in ("header", "footer", "page_number", "page_footnote", "aside_text"):
            continue

        img_path = entry.get("img_path")
        if isinstance(img_path, str) and img_path.strip():
            captions = mineru_entry_captions(entry)
            matched_label = ""
            for caption in captions:
                lbl = markdown_caption_label(caption)
                if lbl:
                    matched_label = lbl
                    break
            if matched_label:
                bind_paths([*pending_imgs, img_path], matched_label)
                pending_imgs = []
            else:
                if all(
                    (not str(c).strip())
                    or _is_subpanel_marker_line(str(c))
                    or bool(_BARE_PANEL_LETTER_RE.fullmatch(str(c).strip()))
                    for c in captions
                ):
                    pending_imgs.append(img_path)
                else:
                    pending_imgs = []
            continue

        text = str(entry.get("text") or "").strip()
        if not text or _is_subpanel_marker_line(text):
            continue
        standalone_lbl = markdown_caption_label(text)
        if standalone_lbl:
            if pending_imgs:
                bind_paths(pending_imgs, standalone_lbl)
                pending_imgs = []
        else:
            pending_imgs = []

    return mapping


def find_primary_markdown_file(search_dir: Path, explicit: Path | None = None) -> Path | None:
    if explicit:
        return explicit if explicit.is_file() else None
    if not search_dir.exists():
        return None
    full_md = search_dir / "full.md"
    if full_md.is_file():
        return full_md
    candidates = [
        p
        for p in sorted(search_dir.rglob("*.md"))
        if not p.name.endswith(".raw.md") and "figure_crops" not in p.parts
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_size)


def _strip_caption_label_prefix(caption_text: str) -> str:
    s = re.sub(r"\s+", " ", (caption_text or "")).strip()
    m = CAPTION_PATTERN.match(s) or ENGLISH_UNPUNCTUATED_CAPTION_PATTERN.match(s) or CHINESE_UNPUNCTUATED_CAPTION_PATTERN.match(s)
    if m:
        s = s[m.end() :]
    return re.sub(r"^[\s.:：|—–-]+", "", s).strip()


def _restore_prefixless_captions(
    lines: list[str],
    figures: list[dict[str, Any]],
    image_line_refs: dict[int, str],
) -> tuple[list[str], int]:
    """Restore missing 'Figure N.' prefixes in Markdown when MinerU dropped the label token."""
    existing_labels = {lbl for ln in lines if (lbl := markdown_caption_label(ln))}
    missing_figs = [
        fig
        for fig in figures
        if normalize_label(str(fig.get("label") or "")) not in existing_labels
        and fig.get("captionText")
    ]
    if not missing_figs:
        return lines, 0

    rebuilt = list(lines)
    masked = iter_markdown_code_math_table_mask(rebuilt)
    restored = 0

    for fig in missing_figs:
        lbl = normalize_label(str(fig.get("label") or ""))
        cap_body = _strip_caption_label_prefix(str(fig.get("captionText") or ""))
        words = re.findall(r"[A-Za-z0-9\u4e00-\u9fff-]+", cap_body)
        if len(words) < 4:
            continue
        sig_words = [w.lower() for w in words[:6]]
        sig_prefix = " ".join(sig_words[:4])

        matched_idx: int | None = None
        for idx, ln in enumerate(rebuilt):
            if masked[idx]:
                continue
            st = ln.strip()
            if not st or st.startswith(("#", "![")) or markdown_caption_label(st):
                continue
            # Require an image embed right above (within 3 non-blank lines)
            has_img_above = False
            probe = idx - 1
            non_blank = 0
            while probe >= 0 and non_blank < 3:
                pt = rebuilt[probe].strip()
                if not pt:
                    probe -= 1
                    continue
                non_blank += 1
                if probe in image_line_refs or MD_IMAGE_PATTERN.fullmatch(pt):
                    has_img_above = True
                    break
                if not _is_leaked_figure_interior_label(pt):
                    break
                probe -= 1
            if not has_img_above:
                continue
            ln_words = [w.lower() for w in re.findall(r"[A-Za-z0-9\u4e00-\u9fff-]+", st)[:8]]
            if " ".join(ln_words[:4]) == sig_prefix:
                matched_idx = idx
                break

        if matched_idx is not None:
            rebuilt[matched_idx] = f"{lbl}. {rebuilt[matched_idx].lstrip()}"
            restored += 1
    return rebuilt, restored


def audit_markdown_figure_placement(
    md_text: str,
    figures: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify every extracted figure is placed once, adjacent to its own caption, with no orphans."""
    lines = md_text.splitlines()
    masked = iter_markdown_code_math_table_mask(lines)
    expected_labels: list[str] = []
    crop_name_to_label: dict[str, str] = {}
    for fig in figures:
        lbl = normalize_label(str(fig.get("label") or ""))
        if lbl and fig.get("cropPath"):
            if lbl not in expected_labels:
                expected_labels.append(lbl)
            crop_name_to_label[Path(str(fig["cropPath"])).name] = lbl

    caption_lines_by_label: dict[str, list[int]] = {}
    for idx, line in enumerate(lines):
        if masked[idx]:
            continue
        stripped = line.strip()
        lbl = markdown_caption_label(stripped)
        if lbl:
            caption_lines_by_label.setdefault(lbl, []).append(idx)

    placed_positions: dict[str, list[int]] = {}
    residual_raw_images = 0
    for idx, line in enumerate(lines):
        if masked[idx]:
            continue
        m = MD_IMAGE_PATTERN.fullmatch(line.strip())
        if not m:
            continue
        alt, raw_target = m.group(1).strip(), _normalize_md_path(m.group(2))
        if re.match(r"^https?://", raw_target, re.I):
            continue
        if raw_target.startswith("figure_crops/") or "/figure_crops/" in raw_target:
            lbl = crop_name_to_label.get(Path(raw_target).name) or normalize_label(alt)
            if lbl:
                placed_positions.setdefault(lbl, []).append(idx)
        else:
            residual_raw_images += 1

    unplaced = [lbl for lbl in expected_labels if lbl not in placed_positions]
    duplicates = sorted(lbl for lbl, pos in placed_positions.items() if len(pos) > 1)

    misplaced: list[dict[str, Any]] = []
    orphan_subpanel_indices: set[int] = _find_standalone_subpanel_marker_lines(lines)
    residual_chart_legend_indices: set[int] = set()

    def _cont_base_key(label: str) -> str:
        return f"{base_figure_label(label)} (continued)" if "(continued" in label.lower() else ""

    def _is_adjacent_to_own_caption(img_idx: int, lbl: str) -> tuple[bool, str]:
        other_reason = ""
        lbl_cont_base = _cont_base_key(lbl)
        for direction in (1, -1):
            non_blank = 0
            probe = img_idx + direction
            seen_legends: list[int] = []
            while 0 <= probe < len(lines) and non_blank < 4:
                txt = lines[probe].strip()
                if not txt:
                    probe += direction
                    continue
                non_blank += 1
                if MD_IMAGE_PATTERN.fullmatch(txt):
                    break
                cap_lbl = markdown_caption_label(txt)
                if cap_lbl:
                    if cap_lbl == lbl or (lbl_cont_base and _cont_base_key(cap_lbl) == lbl_cont_base):
                        if direction == 1:
                            residual_chart_legend_indices.update(seen_legends)
                        return True, ""
                    if not other_reason:
                        other_reason = f"adjacent to {cap_lbl} instead of {lbl}"
                    break
                if _NUMBERED_CALLOUT_LEGEND_RE.match(txt) and len(txt) < 1200:
                    probe += direction
                    continue
                if _is_leaked_chart_legend_line(txt, allow_single_dash_bullet=True):
                    seen_legends.append(probe)
                    probe += direction
                    continue
                if not (_is_subpanel_marker_line(txt) or _is_short_subpanel_legend_line(txt)):
                    break
                probe += direction
        if other_reason:
            return False, other_reason
        if lbl in caption_lines_by_label:
            return False, f"caption for {lbl} is elsewhere (line {caption_lines_by_label[lbl][0] + 1})"
        if lbl_cont_base and lbl_cont_base in caption_lines_by_label:
            return False, f"caption for {lbl} is elsewhere (line {caption_lines_by_label[lbl_cont_base][0] + 1})"
        return True, ""

    for lbl, positions in placed_positions.items():
        for img_idx in positions:
            ok_adj, reason = _is_adjacent_to_own_caption(img_idx, lbl)
            if not ok_adj:
                misplaced.append({"label": lbl, "line": img_idx + 1, "reason": reason})
            for direction in (-1, 1):
                probe = img_idx + direction
                steps = 0
                while 0 <= probe < len(lines) and steps < 4:
                    txt = lines[probe].strip()
                    if not txt:
                        probe += direction
                        continue
                    steps += 1
                    if _is_subpanel_marker_line(txt):
                        orphan_subpanel_indices.add(probe)
                    else:
                        break
                    probe += direction

    for cap_indices in caption_lines_by_label.values():
        for cap_idx in cap_indices:
            probe = cap_idx - 1
            steps = 0
            while probe >= 0 and steps < 4:
                txt = lines[probe].strip()
                if not txt:
                    probe -= 1
                    continue
                steps += 1
                if _is_subpanel_marker_line(txt):
                    orphan_subpanel_indices.add(probe)
                else:
                    break
                probe -= 1

    ok = (
        not unplaced
        and not duplicates
        and not misplaced
        and residual_raw_images == 0
        and len(orphan_subpanel_indices) == 0
        and len(residual_chart_legend_indices) == 0
    )
    return {
        "ok": ok,
        "expectedCount": len(expected_labels),
        "placedCount": sum(1 for lbl in expected_labels if lbl in placed_positions),
        "unplacedLabels": unplaced,
        "duplicateLabels": duplicates,
        "misplacedLabels": misplaced,
        "residualRawImages": residual_raw_images,
        "orphanSubpanelLines": len(orphan_subpanel_indices),
        "residualChartLegendLines": len(residual_chart_legend_indices),
    }


def rewrite_mineru_markdown(
    md_path: Path,
    figures: list[dict[str, Any]],
    *,
    content_list_path: Path | None = None,
    keep_backup: bool = False,
    strip_remaining_raw_images: bool = False,
) -> dict[str, Any]:
    """Replace fragmented MinerU image blocks with precision figure crops."""
    original = md_path.read_text(encoding="utf-8", errors="replace")
    crop_by_label: dict[str, dict[str, Any]] = {}
    for fig in figures:
        label = normalize_label(str(fig.get("label") or ""))
        if label and fig.get("cropPath") and label not in crop_by_label:
            crop_by_label[label] = fig
    if not crop_by_label:
        return {"rewritten": False, "replacedBlocks": 0, "insertedMissing": 0}

    def rel_crop_link(fig: dict[str, Any]) -> str:
        rel = os.path.relpath(Path(fig["cropPath"]).resolve(), md_path.resolve().parent)
        return Path(rel).as_posix()

    img_label_map = _content_list_image_label_map(content_list_path)
    img_page_map = _content_list_image_page_map(content_list_path)
    json_chart_legends = _content_list_chart_legend_texts(content_list_path)
    lines = original.splitlines()
    masked = iter_markdown_code_math_table_mask(lines)

    # Restore captions where MinerU dropped the 'FIGURE N' prefix (e.g. Wiley Adv. Sci.).
    pre_raw_refs: dict[int, str] = {}
    for idx, line in enumerate(lines):
        if masked[idx]:
            continue
        m = MD_IMAGE_PATTERN.fullmatch(line.strip())
        if m and not re.match(r"^https?://", m.group(2).strip(), re.I):
            norm = _normalize_md_path(m.group(2))
            if not (norm.startswith("figure_crops/") or "/figure_crops/" in norm):
                pre_raw_refs[idx] = norm
    lines, restored_captions = _restore_prefixless_captions(lines, figures, pre_raw_refs)
    masked = iter_markdown_code_math_table_mask(lines)

    image_line_refs: dict[int, str] = {}
    already_placed_crop_labels: set[str] = set()
    crop_name_to_label = {
        Path(str(fig["cropPath"])).name: lbl for lbl, fig in crop_by_label.items()
    }
    for idx, line in enumerate(lines):
        if masked[idx]:
            continue
        stripped = line.strip()
        m = MD_IMAGE_PATTERN.fullmatch(stripped)
        if m and not re.match(r"^https?://", m.group(2).strip(), re.I):
            norm = _normalize_md_path(m.group(2))
            if norm.startswith("figure_crops/") or "/figure_crops/" in norm:
                existing_lbl = crop_name_to_label.get(Path(norm).name) or normalize_label(m.group(1))
                if existing_lbl and existing_lbl in crop_by_label:
                    expected_rel = rel_crop_link(crop_by_label[existing_lbl])
                    if norm != expected_rel:
                        lines[idx] = f"![{existing_lbl}]({expected_rel})"
                    already_placed_crop_labels.add(existing_lbl)
            else:
                image_line_refs[idx] = norm

    # Group consecutive RAW image lines separated ONLY by blank lines, subpanel markers, or bare panel letters.
    blocks: list[list[int]] = []
    current: list[int] = []
    for idx in sorted(image_line_refs):
        if current:
            between = lines[current[-1] + 1 : idx]
            has_hard_boundary = any(
                not (_is_block_spacer_line(b) or _BARE_PANEL_LETTER_RE.fullmatch(b.strip()))
                for b in between
            )
            prev_label = img_label_map.get(image_line_refs[current[-1]]) or img_label_map.get(
                Path(image_line_refs[current[-1]]).name
            )
            curr_label = img_label_map.get(image_line_refs[idx]) or img_label_map.get(
                Path(image_line_refs[idx]).name
            )
            conflict = bool(prev_label and curr_label and prev_label != curr_label)
            if has_hard_boundary or conflict:
                blocks.append(current)
                current = []
        current.append(idx)
    if current:
        blocks.append(current)

    placed_labels: set[str] = set(already_placed_crop_labels)
    replaced_blocks = 0
    line_replacements: dict[int, str | None] = {}
    md_caption_labels_all = {lbl for ln in lines if (lbl := markdown_caption_label(ln))}

    # Track ordered continuation crops ('Figure X (continued)', 'Figure X (continued 2)', ...)
    cont_queue_by_base: dict[str, list[dict[str, Any]]] = {}
    for lbl_k, fig_k in crop_by_label.items():
        if "(continued" in lbl_k.lower():
            base_c = f"{base_figure_label(lbl_k)} (continued)"
            cont_queue_by_base.setdefault(base_c, []).append(fig_k)
    for lst_k in cont_queue_by_base.values():
        lst_k.sort(key=lambda f: int(f.get("pageNumber") or f.get("captionPageNumber") or 0))

    def _resolve_fig_for_label(raw_lbl: str, block_page: int | None = None) -> tuple[str, dict[str, Any] | None]:
        if not raw_lbl:
            return "", None
        if "(continued" in raw_lbl.lower():
            base_c = f"{base_figure_label(raw_lbl)} (continued)"
            q = [f for f in cont_queue_by_base.get(base_c, []) if normalize_label(str(f.get("label") or "")) not in placed_labels]
            if q:
                if block_page is not None:
                    for cand_f in q:
                        if int(cand_f.get("captionPageNumber") or cand_f.get("pageNumber") or 0) == block_page:
                            return normalize_label(str(cand_f.get("label") or "")), cand_f
                return normalize_label(str(q[0].get("label") or "")), q[0]
        return raw_lbl, crop_by_label.get(raw_lbl)

    def find_adjacent_caption_label(start_idx: int, end_idx: int) -> str:
        for direction, origin in ((1, end_idx + 1), (-1, start_idx - 1)):
            probe = origin
            short_skipped = 0
            while 0 <= probe < len(lines):
                text = lines[probe].strip()
                if not text or _is_subpanel_marker_line(text):
                    probe += direction
                    continue
                if probe in image_line_refs or MD_IMAGE_PATTERN.fullmatch(text):
                    break
                lbl = markdown_caption_label(text)
                if lbl:
                    return lbl
                if (_is_short_subpanel_legend_line(text) or _is_leaked_figure_interior_label(text)) and short_skipped < 6:
                    short_skipped += 1
                    probe += direction
                    continue
                break
        return ""

    def mark_adjacent_subpanel_markers_for_removal(start_idx: int, end_idx: int) -> None:
        for j in range(start_idx, end_idx + 1):
            if j not in line_replacements and (
                _is_subpanel_marker_line(lines[j]) or _BARE_PANEL_LETTER_RE.fullmatch(lines[j].strip())
            ):
                line_replacements[j] = None
        for direction, origin in ((-1, start_idx - 1), (1, end_idx + 1)):
            probe = origin
            while 0 <= probe < len(lines):
                txt = lines[probe].strip()
                if not txt:
                    probe += direction
                    continue
                if _is_subpanel_marker_line(txt) or _NUMERIC_SUBPANEL_RE.fullmatch(txt):
                    line_replacements.setdefault(probe, None)
                    probe += direction
                    continue
                break

    for block in blocks:
        map_label = ""
        block_page: int | None = None
        for idx in block:
            p = image_line_refs[idx]
            if block_page is None:
                block_page = img_page_map.get(p) or img_page_map.get(Path(p).name)
            if not map_label:
                map_label = img_label_map.get(p) or img_label_map.get(Path(p).name) or ""
        adj_label = find_adjacent_caption_label(block[0], block[-1])
        label, fig = _resolve_fig_for_label(adj_label or map_label, block_page=block_page)
        emitted_caption = ""
        if not fig and block_page is not None:
            # Fallback for uncaptioned raw image blocks where VLM omitted the caption from Markdown/JSON
            page_cands = [
                f
                for lbl_c, f in crop_by_label.items()
                if lbl_c not in placed_labels
                and lbl_c not in md_caption_labels_all
                and int(f.get("captionPageNumber") or f.get("pageNumber") or 0) == block_page
            ]
            if len(page_cands) == 1:
                fig = page_cands[0]
                label = normalize_label(str(fig.get("label") or ""))
                cap_txt = str(fig.get("captionText") or "").strip()
                if cap_txt:
                    if not markdown_caption_label(cap_txt):
                        cap_txt = f"{label}. {cap_txt}"
                    emitted_caption = cap_txt
        if not fig:
            continue
        if label in placed_labels:
            for idx in block:
                line_replacements[idx] = None
            mark_adjacent_subpanel_markers_for_removal(block[0], block[-1])
            continue
        link = f"![{label}]({rel_crop_link(fig)})"
        if emitted_caption:
            link = f"{link}\n\n{emitted_caption}"
        line_replacements[block[0]] = link
        for idx in block[1:]:
            line_replacements[idx] = None
        mark_adjacent_subpanel_markers_for_removal(block[0], block[-1])
        placed_labels.add(label)
        replaced_blocks += 1

    if strip_remaining_raw_images:
        for idx in sorted(image_line_refs):
            if idx not in line_replacements:
                mark_adjacent_subpanel_markers_for_removal(idx, idx)

    rebuilt: list[str] = []
    stripped_orphan_raw = 0
    removed_subpanel_markers = 0
    for idx, line in enumerate(lines):
        if idx in line_replacements:
            replacement = line_replacements[idx]
            if replacement is not None:
                rebuilt.append(replacement)
            elif _is_subpanel_marker_line(line):
                removed_subpanel_markers += 1
            continue
        if strip_remaining_raw_images and idx in image_line_refs:
            stripped_orphan_raw += 1
            continue
        rebuilt.append(line)

    standalone_orphans = _find_standalone_subpanel_marker_lines(rebuilt)
    if standalone_orphans:
        rebuilt = [line for i, line in enumerate(rebuilt) if i not in standalone_orphans]
        removed_subpanel_markers += len(standalone_orphans)

    inserted_missing = 0
    removed_chart_legends = 0
    final_lines: list[str] = []
    rebuilt_masked = iter_markdown_code_math_table_mask(rebuilt)

    def _find_matching_figure_above(buf: list[str], expected_lbl: str) -> int | None:
        """Return index in buf if buf ends with a run of leaked interior labels directly below expected_lbl's image."""
        checked = 0
        for idx_b in range(len(buf) - 1, -1, -1):
            t = buf[idx_b].strip()
            if not t:
                continue
            m_img = MD_IMAGE_PATTERN.fullmatch(t)
            if m_img:
                alt_lbl = normalize_label(m_img.group(1))
                tgt_name = Path(_normalize_md_path(m_img.group(2))).name
                return idx_b if (crop_name_to_label.get(tgt_name) or alt_lbl) == expected_lbl else None
            if _is_leaked_figure_interior_label(t) or t in json_chart_legends:
                checked += 1
                if checked > 26:
                    return None
                continue
            return None
        return None

    for idx_r, line in enumerate(rebuilt):
        stripped = line.strip()
        lbl_raw = "" if rebuilt_masked[idx_r] else markdown_caption_label(stripped)
        lbl, _resolved_fig = _resolve_fig_for_label(lbl_raw) if lbl_raw else ("", None)
        if lbl and lbl in crop_by_label:
            # Clean strictly sandwiched lines between `![lbl](...)` and its caption (safe: zero prose!).
            img_match_idx = _find_matching_figure_above(final_lines, lbl)
            if img_match_idx is not None:
                kept_tail = []
                for drop_idx in range(img_match_idx + 1, len(final_lines)):
                    dt = final_lines[drop_idx].strip()
                    if not dt:
                        continue
                    if _is_subpanel_marker_line(dt) or _is_leaked_subpanel_caption_line(dt, stripped):
                        removed_subpanel_markers += 1
                    elif _is_leaked_chart_legend_line(dt, allow_single_dash_bullet=True) or dt in json_chart_legends:
                        removed_chart_legends += 1
                    elif _NUMBERED_CALLOUT_LEGEND_RE.match(dt):
                        kept_tail.append(final_lines[drop_idx])
                    elif _is_leaked_figure_interior_label(dt):
                        removed_chart_legends += 1
                    else:
                        kept_tail.append(final_lines[drop_idx])
                final_lines = final_lines[: img_match_idx + 1] + kept_tail

                # Also strip leaked '(a) Label' / subpanel markers strictly above the matching image.
                probe = img_match_idx - 1
                drop_above: list[int] = []
                while probe >= 0:
                    prev_txt = final_lines[probe].strip()
                    if not prev_txt:
                        probe -= 1
                        continue
                    if _is_subpanel_marker_line(prev_txt) or _is_leaked_subpanel_caption_line(prev_txt, stripped):
                        drop_above.append(probe)
                        probe -= 1
                        continue
                    break
                if drop_above:
                    drop_set = set(drop_above)
                    final_lines = [ln for idx_fl, ln in enumerate(final_lines) if idx_fl not in drop_set]
                    removed_subpanel_markers += len(drop_above)
            else:
                # No matching image above yet; only strip explicit json legends and orphan markers/subpanel captions
                # (never touch normal bullet lists `- item` above a missed figure!).
                while final_lines:
                    tail = final_lines[-1].strip()
                    if not tail:
                        final_lines.pop()
                        continue
                    if _is_subpanel_marker_line(tail) or _is_leaked_subpanel_caption_line(tail, stripped):
                        final_lines.pop()
                        removed_subpanel_markers += 1
                        continue
                    if tail in json_chart_legends or _is_leaked_chart_legend_line(tail, allow_single_dash_bullet=False):
                        final_lines.pop()
                        removed_chart_legends += 1
                        continue
                    break

            if lbl not in placed_labels:
                fig = crop_by_label[lbl]
                if final_lines and final_lines[-1].strip():
                    final_lines.append("")
                final_lines.append(f"![{lbl}]({rel_crop_link(fig)})")
                final_lines.append("")
                placed_labels.add(lbl)
                inserted_missing += 1
            elif final_lines and final_lines[-1].strip():
                final_lines.append("")
        final_lines.append(line)

    new_text = re.sub(r"\n{3,}", "\n\n", "\n".join(final_lines)).rstrip() + "\n"
    placement_audit = audit_markdown_figure_placement(new_text, figures)

    if new_text == original:
        return {
            "rewritten": False,
            "mdPath": str(md_path),
            "replacedBlocks": replaced_blocks,
            "insertedMissing": inserted_missing,
            "restoredCaptions": restored_captions,
            "removedSubpanelMarkers": removed_subpanel_markers,
            "removedChartLegendLines": removed_chart_legends,
            "placementAudit": placement_audit,
        }
    if keep_backup:
        backup = md_path.with_suffix(".raw.md")
        if not backup.exists():
            backup.write_text(original, encoding="utf-8")
    md_path.write_text(new_text, encoding="utf-8")
    return {
        "rewritten": True,
        "mdPath": str(md_path),
        "replacedBlocks": replaced_blocks,
        "insertedMissing": inserted_missing,
        "restoredCaptions": restored_captions,
        "strippedOrphanRawImages": stripped_orphan_raw,
        "removedSubpanelMarkers": removed_subpanel_markers,
        "removedChartLegendLines": removed_chart_legends,
        "placedLabels": sorted(placed_labels),
        "placementAudit": placement_audit,
    }


def preserve_markdown_html_images(
    md_path: Path,
    mineru_dir: Path,
    crop_dir: Path,
) -> dict[str, Any]:
    """Copy local HTML <img> assets into crop_dir/table_images/ and rewrite src attributes."""
    if not md_path or not md_path.is_file():
        return {"preserved": [], "unresolved": []}

    original = md_path.read_text(encoding="utf-8", errors="replace")
    table_dir = crop_dir / "table_images"
    preserved: list[dict[str, str]] = []
    unresolved: list[str] = []
    used_dest_names: dict[str, Path] = {}

    def _replace_src(match: re.Match[str]) -> str:
        prefix = match.group(1)
        quote = match.group(2) or '"'
        raw_src = match.group(3) if match.group(3) is not None else (match.group(4) or "")
        stripped_src = raw_src.strip()
        if not stripped_src or re.match(r"^(?:https?://|data:)", stripped_src, re.I):
            return match.group(0)
        norm = _normalize_md_path(stripped_src)
        if norm == "figure_crops" or norm.startswith("figure_crops/") or "/figure_crops/" in norm:
            return match.group(0)

        rel_path = Path(stripped_src)
        src_file = (md_path.parent / rel_path).resolve()
        if not src_file.is_file() and mineru_dir is not None:
            fallback = (mineru_dir / rel_path).resolve()
            if fallback.is_file():
                src_file = fallback
        if not src_file.is_file():
            unresolved.append(raw_src)
            return match.group(0)

        table_dir.mkdir(parents=True, exist_ok=True)
        dest_name = rel_path.name
        stem = rel_path.stem
        suffix = rel_path.suffix
        counter = 2
        while dest_name in used_dest_names and used_dest_names[dest_name] != src_file:
            dest_name = f"{stem}_{counter}{suffix}"
            counter += 1
        used_dest_names[dest_name] = src_file
        dest_file = (table_dir / dest_name).resolve()
        if src_file != dest_file:
            shutil.copy2(src_file, dest_file)
        new_rel = os.path.relpath(dest_file, md_path.parent).replace("\\", "/")
        preserved.append({"from": raw_src, "to": new_rel})
        return f"{prefix}{quote}{new_rel}{quote}"

    updated = _IMG_SRC_ATTR_RE.sub(_replace_src, original)
    if updated != original:
        md_path.write_text(updated, encoding="utf-8")
    return {"preserved": preserved, "unresolved": unresolved}


def prune_raw_mineru_images(mineru_dir: Path) -> list[str]:
    """Remove MinerU raw images/ directories after verified crops are ready."""
    removed: list[str] = []
    for root, dirs, _ in os.walk(mineru_dir):
        if "figure_crops" in Path(root).parts:
            dirs[:] = []
            continue
        if "images" in dirs:
            img_dir = Path(root) / "images"
            shutil.rmtree(img_dir)
            removed.append(str(img_dir))
            dirs.remove("images")
    return sorted(removed)


def clean_mineru_intermediates(
    mineru_dir: Path,
    *,
    source_pdf: Path | None = None,
) -> list[str]:
    """Remove MinerU raw images/ and intermediate JSON/debug PDFs in a single directory walk."""
    removed = prune_raw_mineru_images(mineru_dir)
    protected_pdf = source_pdf.resolve() if source_pdf else None
    seen: set[Path] = set()

    for root, dirs, files in os.walk(mineru_dir):
        root_path = Path(root)
        if "figure_crops" in root_path.parts:
            dirs[:] = []
            continue
        if "figure_crops" in dirs:
            dirs.remove("figure_crops")
        for fname in sorted(files):
            candidate = root_path / fname
            resolved = candidate.resolve()
            if resolved in seen or (protected_pdf and resolved == protected_pdf):
                continue
            low = fname.lower()
            is_target = (
                low in MINERU_INTERMEDIATE_EXACT
                or low.endswith(MINERU_INTERMEDIATE_SUFFIXES)
                or (low.endswith(".json") and _load_content_list_json(candidate) is not None)
            )
            if is_target:
                seen.add(resolved)
                candidate.unlink()
                removed.append(str(candidate))
    return removed
