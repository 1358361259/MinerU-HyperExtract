#!/usr/bin/env python3
"""Precision PDF-native figure extractor CLI and orchestration facade for the MinerU skill.

Decomposed into `mineru_fig/` modules while preserving full CLI & public API compatibility.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mineru_fig.localize import (  # noqa: E402,F401
    _PageAnalysisCache,
    adjust_cross_page_candidate,
    body_text_floor,
    candidate_is_near_caption,
    candidate_is_near_other_caption,
    candidate_page_numbers,
    caption_boundary_direction,
    caption_column_window,
    caption_near_page_boundary,
    caption_paragraph_extent,
    caption_requests_next_page,
    caption_x_window,
    caption_y_window,
    choose_caption_region_candidate,
    choose_image_candidate,
    choose_ink_candidate,
    detect_two_column_text_windows,
    drop_edge_figure_labels,
    has_top_figure_evidence,
    is_caption_text_box,
    is_drawn_frame,
    is_page_furniture,
    is_paragraph_like_box,
    is_same_row_label_neighbor,
    looks_like_page_header_text,
    mask_margin_furniture_text,
    page_has_other_caption_target,
    paragraph_text_overlap_ratio,
    prefer_window_candidate,
    rendered_content_x_bounds,
    resolve_candidate_on_page,
    score_candidate,
    should_caption_region_override,
    side_caption_window,
    table_caption_lines,
    target_for_candidate_page,
    text_overlap_ratio,
    trim_leading_header_rows,
    trim_leading_paragraph_text,
    trim_side_paragraph_text,
)
from mineru_fig.markdown_clean import (  # noqa: E402,F401
    clean_and_audit_markdown_text,
    extract_pdf_dashed_numeric_ranges,
    extract_pdf_hyphenated_words,
)
from mineru_fig.markdown_rewrite import (  # noqa: E402,F401
    _content_list_image_label_map,
    audit_markdown_figure_placement,
    clean_mineru_intermediates,
    find_primary_markdown_file,
    preserve_markdown_html_images,
    prune_raw_mineru_images,
    rewrite_mineru_markdown,
)
from mineru_fig.models import (  # noqa: E402,F401
    ALGORITHM_VERSION,
    CAPTION_PATTERN,
    CHINESE_UNPUNCTUATED_CAPTION_PATTERN,
    DEFAULT_COMMAND_TIMEOUT_SECONDS,
    DEFAULT_DETECT_DPI,
    DEFAULT_DPI,
    ENGLISH_UNPUNCTUATED_CAPTION_PATTERN,
    LEGEND_ELSEWHERE_PATTERN,
    MD_IMAGE_PATTERN,
    MIN_ACCEPTED_CONFIDENCE,
    TABLE_CAPTION_PATTERN,
    Candidate,
    Rect,
    Target,
    TextBox,
    _figure_sort_key,
    _is_garbled_sub_sup_caption,
    caption_label,
    horizontal_overlap_ratio,
    intersect_area,
    label_namespace,
    markdown_caption_label,
    normalize_label,
    normalize_manifest_label,
    normalize_pua_symbols,
    parse_label_set,
    parse_page_set,
    rect_union,
    safe_stem,
    stable_figure_id,
    unpunctuated_chinese_caption_label,
    unpunctuated_english_caption_label,
)
from mineru_fig.overview import (  # noqa: E402,F401
    _clean_affiliation_line,
    _clean_author_line,
    _extract_paper_metadata,
    build_figures_overview_sheet,
    make_contact_sheet,
)
from mineru_fig.pdf_io import (  # noqa: E402,F401
    _has_fitz,
    _release_thread_fitz_docs,
    _resolve_render_backend,
    _try_import_fitz,
    compute_crop_bbox,
    crop_image,
    draw_overlay,
    figure_crop_margin_pixels,
    mark_line_numbers,
    mark_running_furniture,
    parse_pdf_fitz,
    parse_pdf_pages,
    parse_pdf_xml,
    parse_pdf_xml_loose,
    render_cropped_figure,
    render_page,
    render_pages_parallel,
    resolve_poppler_bin,
    run_poppler,
    text_lines,
)
from mineru_fig.rich_text import (  # noqa: E402,F401
    _clean_caption_summary,
    _parse_caption_rich_atoms,
)
from mineru_fig.targets import (  # noqa: E402,F401
    build_case_targets,
    caption_line_extent,
    extract_full_pdf_caption_text,
    find_mineru_semantic_files,
    merge_targets,
    merged_caption_line,
    opens_caption_line,
    targets_from_content_list,
    targets_from_manifest,
    targets_from_pdf_text,
)

_CROP_NAME_PAT = re.compile(
    r"^(extended-data-figure|supplementary-figure|appendix-figure|figure)-"
    r"(?:([a-z])-(\d+)|([a-z]?\d+))([a-z]?)(?:-cont(\d*))?-p(\d+)(?:-(\d+))?$",
    re.I,
)


def build_qa_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Build a compact triage summary spotlighting only items that need human/agent review."""
    figures = payload.get("figures") or []
    flagged_figures: list[dict[str, Any]] = []
    for f in figures:
        if not isinstance(f, dict):
            continue
        conf = f.get("confidence")
        warns = [str(w) for w in (f.get("warnings") or []) if w]
        low_conf = isinstance(conf, (int, float)) and conf < 0.72
        if low_conf or warns:
            flagged_figures.append(
                {
                    "label": f.get("label"),
                    "page": f.get("pageNumber") or f.get("captionPageNumber"),
                    "confidence": conf,
                    "warnings": warns,
                }
            )

    placement = (payload.get("markdownRewrite") or {}).get("placementAudit") or {}
    placement_issues: list[str] = []
    if placement and not placement.get("ok", True):
        for key in ("unplacedLabels", "duplicateLabels", "misplacedLabels"):
            vals = placement.get(key) or []
            if vals:
                placement_issues.append(f"{key}={vals}")
        for key in ("residualRawImages", "orphanSubpanelLines", "residualChartLegendLines"):
            cnt = int(placement.get(key) or 0)
            if cnt > 0:
                placement_issues.append(f"{key}={cnt}")

    ta = payload.get("textAudit") or {}
    katex_errs = ta.get("katexSyntaxErrors") or []
    detached_eqs = ta.get("detachedEquationNumbers") or []
    garbled_tags = ta.get("garbledEquationTags") or []
    prose_warns = ta.get("proseLossWarnings") or []
    prose_ratio = ta.get("proseRetentionRatio", 1.0)
    missing_cnt = int(payload.get("missingCount") or 0)
    low_conf_figs = [
        ff
        for ff in flagged_figures
        if isinstance(ff.get("confidence"), (int, float)) and ff["confidence"] < 0.72
    ]

    needs_review = (
        missing_cnt
        + len(placement_issues)
        + len(katex_errs)
        + len(detached_eqs)
        + len(garbled_tags)
        + len(prose_warns)
        + len(low_conf_figs)
    )
    ok = (
        missing_cnt == 0
        and not placement_issues
        and not katex_errs
        and not detached_eqs
        and not garbled_tags
        and not prose_warns
    )
    return {
        "ok": ok,
        "needsReviewCount": needs_review,
        "missingFigures": missing_cnt,
        "placementIssues": placement_issues,
        "flaggedFigures": flagged_figures[:20],
        "katexSyntaxErrors": katex_errs[:20],
        "detachedEquations": detached_eqs[:20],
        "garbledEquationTags": garbled_tags[:20],
        "proseRetentionRatio": prose_ratio,
        "proseLossWarnings": prose_warns,
    }


def load_existing_figure_crops(out_dir: Path) -> list[dict[str, Any]]:
    """Load existing crops from <out>/figure_crops/ for fast --rewrite-only workflows."""
    crop_dir = out_dir / "figure_crops"
    if not crop_dir.is_dir():
        return []
    saved_json = crop_dir / "figures.json"
    if saved_json.is_file():
        try:
            data = json.loads(saved_json.read_text(encoding="utf-8", errors="replace"))
            figs = data.get("figures") if isinstance(data, dict) else None
            if isinstance(figs, list):
                valid = [
                    f
                    for f in figs
                    if isinstance(f, dict)
                    and f.get("label")
                    and f.get("cropPath")
                    and Path(str(f["cropPath"])).is_file()
                ]
                if valid:
                    return valid
        except Exception:
            pass

    figures: list[dict[str, Any]] = []
    for png in sorted(crop_dir.glob("*.png")):
        m = _CROP_NAME_PAT.match(png.stem)
        if not m:
            continue
        kind = m.group(1).lower()
        sub_letter = (m.group(5) or "").lower()
        if m.group(2) and m.group(3):
            num = f"{m.group(2).upper()}.{m.group(3)}{sub_letter}"
        else:
            num = f"{m.group(4).upper()}{sub_letter}"
        if "-cont" in png.stem.lower():
            cont_num = int(m.group(6)) if (m.group(6) and m.group(6).isdigit()) else 1
            cont = " (continued)" if cont_num <= 1 else f" (continued {cont_num})"
        else:
            cont = ""
        page_str = m.group(7)
        if kind == "extended-data-figure":
            label = f"Extended Data Figure {num}{cont}"
        elif kind == "supplementary-figure":
            label = f"Supplementary Figure {num}{cont}"
        elif kind == "appendix-figure":
            label = f"Appendix Figure {num}{cont}"
        else:
            label = f"Figure {num}{cont}"
        figures.append(
            {
                "id": png.stem,
                "label": label,
                "pageNumber": int(page_str),
                "captionPageNumber": int(page_str),
                "cropPath": str(png.resolve()),
                "source": "existing-crop",
            }
        )
    figures.sort(key=_figure_sort_key)
    return figures


def _markdown_caption_map(md_path: Path | None) -> dict[str, str]:
    """Extract normalized figure label -> full Markdown caption line mapping."""
    if not md_path or not md_path.is_file():
        return {}
    caps: dict[str, str] = {}
    for line in md_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        lbl = markdown_caption_label(stripped)
        if lbl and lbl not in caps:
            caps[lbl] = stripped
    return caps


def _markdown_caption_labels(md_path: Path | None) -> list[str]:
    return list(_markdown_caption_map(md_path).keys())


def extract_figures_from_pdf(
    *,
    pdf_path: Path,
    out_dir: Path,
    mineru_dir: Path | None = None,
    dpi: int = DEFAULT_DPI,
    requested_labels: set[str] | None = None,
    include_supplementary: bool = True,
    requested_pages: set[int] | None = None,
    poppler_bin: Path | None = None,
    make_sheets: bool = False,
    make_overview: bool = True,
    make_overlays: bool = False,
    render_backend: str = "auto",
    parsed_pages_out: dict[int, dict[str, Any]] | None = None,
    semantic_files: tuple[Path | None, Path | None] | None = None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    pdf_path = Path(pdf_path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    if mineru_dir is not None:
        mineru_dir = Path(mineru_dir).expanduser().resolve()

    chosen_backend = _resolve_render_backend(render_backend)
    resolved_poppler: Path | None = None
    if chosen_backend == "poppler":
        resolved_poppler = resolve_poppler_bin(poppler_bin)
    else:
        try:
            resolved_poppler = resolve_poppler_bin(poppler_bin)
        except Exception:
            resolved_poppler = None

    dpi = max(72, min(600, int(dpi)))
    pages = parse_pdf_pages(pdf_path, poppler_bin=resolved_poppler, backend=chosen_backend)
    if parsed_pages_out is not None:
        parsed_pages_out.clear()
        parsed_pages_out.update(pages)

    total_pdf_texts = sum(len(p.get("texts", [])) for p in pages.values())
    scanned_no_text = bool(pages) and total_pdf_texts == 0

    all_targets = build_case_targets(pages, mineru_dir=mineru_dir, semantic_files=semantic_files)
    crop_dir = out_dir / "figure_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    selected_targets: list[Target] = []
    for t in all_targets:
        if requested_labels:
            if normalize_label(t.label) not in requested_labels:
                continue
        elif not include_supplementary and label_namespace(t.label) != "main":
            continue
        selected_targets.append(t)

    detect_dpi = min(dpi, DEFAULT_DETECT_DPI)
    detect_cache: dict[int, Image.Image] = {}
    needed_pages = [t.page_number for t in selected_targets if t.page_number in pages]
    render_pages_parallel(
        pdf_path,
        needed_pages,
        detect_dpi,
        resolved_poppler,
        detect_cache,
        backend=chosen_backend,
        max_workers=max_workers,
    )

    analysis_cache = _PageAnalysisCache()
    cache_lock = threading.Lock()

    def _localize_one(target: Target) -> tuple[Target, int, Candidate | None, list[tuple[int, Candidate]]]:
        try:
            caption_page_candidate, _ = resolve_candidate_on_page(
                pdf_path=pdf_path,
                pages=pages,
                render_cache=detect_cache,
                target=target,
                all_targets=all_targets,
                page_number=target.page_number,
                dpi=detect_dpi,
                poppler_bin=resolved_poppler,
                backend=chosen_backend,
                analysis_cache=analysis_cache,
                cache_lock=cache_lock,
            )
            skip_cross_page = (
                caption_page_candidate is not None
                and caption_page_candidate.confidence >= 0.85
                and not caption_page_candidate.warnings
                and not caption_requests_next_page(target)
            )
            pages_to_check = (
                [target.page_number]
                if skip_cross_page
                else candidate_page_numbers(target, pages)
            )
            page_candidates: list[tuple[int, Candidate]] = []
            for page_number in pages_to_check:
                if page_number == target.page_number:
                    cand = caption_page_candidate
                else:
                    cand, _ = resolve_candidate_on_page(
                        pdf_path=pdf_path,
                        pages=pages,
                        render_cache=detect_cache,
                        target=target,
                        all_targets=all_targets,
                        page_number=page_number,
                        dpi=detect_dpi,
                        poppler_bin=resolved_poppler,
                        backend=chosen_backend,
                        analysis_cache=analysis_cache,
                        cache_lock=cache_lock,
                    )
                if not cand:
                    continue
                page_candidates.append(
                    (
                        page_number,
                        adjust_cross_page_candidate(
                            cand,
                            target=target,
                            candidate_page_number=page_number,
                            caption_page_candidate=caption_page_candidate,
                            pages=pages,
                            all_targets=all_targets,
                        ),
                    )
                )
            if page_candidates:
                selected_page_number, candidate = max(
                    page_candidates,
                    key=lambda item: (
                        item[1].confidence,
                        1 if item[0] == target.page_number else 0,
                    ),
                )
            else:
                selected_page_number, candidate = target.page_number, None
            return target, selected_page_number, candidate, page_candidates
        finally:
            _release_thread_fitz_docs()

    # Pass 1: parallel 108-DPI localization across selected targets.
    worker_cap = max(1, int(max_workers)) if max_workers is not None else 6
    loc_workers = min(worker_cap, len(selected_targets), max(2, os.cpu_count() or 4)) if selected_targets else 1
    if len(selected_targets) <= 1 or loc_workers <= 1:
        localized_raw = [_localize_one(t) for t in selected_targets]
    else:
        with ThreadPoolExecutor(max_workers=loc_workers) as pool:
            localized_raw = list(pool.map(_localize_one, selected_targets))

    resolved_items: list[tuple[Target, int, Candidate | None, list[tuple[int, Candidate]]]] = []
    for target, selected_page_number, candidate, page_candidates in localized_raw:
        if (
            requested_pages
            and selected_page_number not in requested_pages
            and target.page_number not in requested_pages
        ):
            continue
        resolved_items.append((target, selected_page_number, candidate, page_candidates))

    figures: list[dict[str, Any]] = []
    expected_figures: list[dict[str, Any]] = []
    missing_figures: list[dict[str, Any]] = []
    overlay_items: list[tuple[str, Path]] = []
    id_counts: dict[str, int] = {}

    margin_px = figure_crop_margin_pixels(dpi)
    render_jobs: list[tuple[int, Target, int, Candidate, dict[str, Any], str, Path]] = []
    for idx_item, (target, selected_page_number, candidate, page_candidates) in enumerate(resolved_items):
        page = pages.get(selected_page_number)
        if not page or not candidate or candidate.confidence < MIN_ACCEPTED_CONFIDENCE:
            miss = {
                "label": target.label,
                "pageNumber": target.page_number,
                "captionPageNumber": target.page_number,
                "status": "no_confident_candidate",
                "confidence": round(
                    max((item[1].confidence for item in page_candidates), default=0.0),
                    3,
                ),
            }
            expected_figures.append(miss)
            missing_figures.append(miss)
            continue
        base_id = stable_figure_id(target.label, selected_page_number, 1)
        id_counts[base_id] = id_counts.get(base_id, 0) + 1
        figure_id = stable_figure_id(target.label, selected_page_number, id_counts[base_id])
        crop_path = crop_dir / f"{figure_id}.png"
        render_jobs.append((idx_item, target, selected_page_number, candidate, page, figure_id, crop_path))

    def _run_crop_job(
        job: tuple[int, Target, int, Candidate, dict[str, Any], str, Path]
    ) -> tuple[int, Image.Image, tuple[int, int, int, int]]:
        idx_item, _, page_num, cand, page_obj, _, crop_path = job
        try:
            crop, bbox = render_cropped_figure(
                pdf_path,
                page_num,
                cand.rect,
                page_obj,
                dpi=dpi,
                margin_px=margin_px,
                poppler_bin=resolved_poppler,
                detect_image=detect_cache.get(page_num),
                detect_dpi=detect_dpi,
                backend=chosen_backend,
            )
            crop.save(crop_path, format="PNG", compress_level=1)
            return idx_item, crop, bbox
        finally:
            _release_thread_fitz_docs()

    rendered_crops: dict[int, tuple[Image.Image, tuple[int, int, int, int]]] = {}
    crop_workers = min(worker_cap, len(render_jobs), max(2, os.cpu_count() or 4)) if render_jobs else 1
    if len(render_jobs) == 1 or crop_workers <= 1:
        for job in render_jobs:
            idx_item, crop_img, bbox = _run_crop_job(job)
            rendered_crops[idx_item] = (crop_img, bbox)
    elif render_jobs:
        with ThreadPoolExecutor(max_workers=crop_workers) as pool:
            for idx_item, crop_img, bbox in pool.map(_run_crop_job, render_jobs):
                rendered_crops[idx_item] = (crop_img, bbox)

    _release_thread_fitz_docs()

    for idx_item, target, selected_page_number, candidate, page, figure_id, crop_path in render_jobs:
        crop, _ = rendered_crops[idx_item]
        relation = (
            "same-page"
            if selected_page_number == target.page_number
            else "previous-page"
            if selected_page_number < target.page_number
            else "next-page"
        )
        entry: dict[str, Any] = {
            "id": figure_id,
            "label": target.label,
            "pageNumber": selected_page_number,
            "captionPageNumber": target.page_number,
            "pageRelation": relation,
            "captionSource": target.source,
            "captionText": target.caption_text,
            "source": candidate.source,
            "confidence": round(candidate.confidence, 3),
            "rect": candidate.rect.to_json(),
            "width": crop.width,
            "height": crop.height,
            "cropPath": str(crop_path),
            "reasons": list(candidate.reasons),
            "warnings": list(candidate.warnings),
        }
        want_overlays = bool(make_overlays or make_sheets)
        if want_overlays:
            overlay_dir = crop_dir / "_overlays"
            overlay_dir.mkdir(exist_ok=True)
            overlay_path = overlay_dir / f"{figure_id}_overlay.png"
            detect_img = detect_cache.get(selected_page_number)
            if detect_img is None:
                detect_img = render_page(
                    pdf_path,
                    selected_page_number,
                    detect_dpi,
                    resolved_poppler,
                    backend=chosen_backend,
                )
                detect_cache[selected_page_number] = detect_img
            ov_bbox = compute_crop_bbox(
                detect_img.width,
                detect_img.height,
                candidate.rect,
                page,
                figure_crop_margin_pixels(detect_dpi),
            )
            draw_overlay(detect_img, ov_bbox, f"{target.label} ({candidate.source})").save(
                overlay_path
            )
            overlay_items.append((f"{target.label} (p.{selected_page_number})", overlay_path))
            entry["overlayPath"] = str(overlay_path)

        figures.append(entry)
        expected_figures.append(
            {
                "label": target.label,
                "pageNumber": selected_page_number,
                "captionPageNumber": target.page_number,
                "status": "ok",
                "cropPath": str(crop_path),
                "source": candidate.source,
                "confidence": round(candidate.confidence, 3),
            }
        )

    figures.sort(key=_figure_sort_key)

    contact_sheet = None
    overview_pdf = None
    overlay_sheet = None
    if (make_overview or make_sheets) and figures:
        overview_path = crop_dir / "figures_overview.jpg"
        paper_meta = _extract_paper_metadata(pdf_path=pdf_path, parsed_pages=pages)
        contact_sheet = build_figures_overview_sheet(
            figures,
            overview_path,
            paper_meta=paper_meta,
            max_workers=max_workers,
        )
        pdf_candidate = overview_path.with_suffix(".pdf")
        if pdf_candidate.is_file():
            overview_pdf = str(pdf_candidate.resolve())
    if (make_overlays or make_sheets) and overlay_items:
        overlay_sheet_path = crop_dir / "overlay_sheet.jpg"
        make_contact_sheet(
            overlay_items,
            overlay_sheet_path,
            thumb_w=480,
            thumb_h=560,
            cols=3,
            sheet_title="Debug Overlays",
            scale=1,
            max_workers=max_workers,
        )
        overlay_sheet = str(overlay_sheet_path)

    if len(selected_targets) == 0:
        extract_status = "no_figures"
    elif figures and not missing_figures:
        extract_status = "ok"
    elif figures:
        extract_status = "partial"
    else:
        extract_status = "failed"

    _release_thread_fitz_docs()
    payload: dict[str, Any] = {
        "status": extract_status,
        "algorithmVersion": ALGORITHM_VERSION,
        "renderBackend": chosen_backend,
        "pdfPath": str(pdf_path),
        "mineruDir": str(mineru_dir) if mineru_dir else None,
        "dpi": dpi,
        "cropDir": str(crop_dir.resolve()),
        "scannedPdfWithoutTextLayer": scanned_no_text,
        "targetCount": len(selected_targets),
        "cropCount": len(figures),
        "missingCount": len(missing_figures),
        "figures": figures,
        "expectedFigures": expected_figures,
        "missingFigures": missing_figures,
        "contactSheet": contact_sheet,
        "overviewPdf": overview_pdf,
        "overlaySheet": overlay_sheet,
    }
    if scanned_no_text and not figures:
        md_fallback = find_primary_markdown_file(mineru_dir or out_dir)
        md_caps = _markdown_caption_labels(md_fallback)
        if md_caps:
            payload["scannedPdfMarkdownCaptions"] = md_caps
        payload["hint"] = (
            'Scanned PDF has no embedded text layer. Run `mineru-open-api extract "<pdf>" -o "<out>" -f "md,json" --ocr` '
            "so <stem>.json supplies figure page indices."
        )
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Precision PDF-native figure extractor for MinerU outputs."
    )
    parser.add_argument("--pdf", type=Path, default=None, help="Path to source PDF file.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory (crops written to <out>/figure_crops/).")
    parser.add_argument("--mineru-dir", type=Path, default=None, help="Optional MinerU output directory.")
    parser.add_argument("--no-mineru", action="store_true", help="Ignore MinerU files; use source PDF text layer only.")
    parser.add_argument("--labels", type=str, default="", help="Comma-separated figure labels to extract.")
    parser.add_argument("--main-only", action="store_true", help="Exclude Supplementary / Extended Data figures.")
    parser.add_argument("--pages", type=str, default="", help="1-based page filter, e.g. '1-5,8'.")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="Render DPI (default: 500).")
    parser.add_argument("--render-backend", choices=("auto", "fitz", "poppler"), default="auto")
    parser.add_argument("--poppler-bin", type=Path, default=None)
    parser.add_argument("--rewrite-md", action="store_true", help="Rewrite MinerU Markdown with figure_crops links.")
    parser.add_argument("--rewrite-only", action="store_true", help="Reuse existing <out>/figure_crops/*.png.")
    parser.add_argument("--clean-md", action="store_true", help="Apply PDF-verified Markdown cleanup.")
    parser.add_argument("--audit-text", action="store_true", help="Run read-only textAudit during --rewrite-only.")
    parser.add_argument("--md-file", type=Path, default=None, help="Explicit Markdown file to rewrite.")
    parser.add_argument("--keep-md-backup", action="store_true", help="Save original Markdown as <name>.raw.md.")
    parser.add_argument("--prune-raw-images", action="store_true", help="Remove raw images/ once crops succeed.")
    parser.add_argument("--clean-intermediates", action="store_true", help="Remove raw images/ & intermediate JSONs.")
    parser.add_argument("--force-prune", action="store_true", help="Prune even if missingCount > 0 or audit fails.")
    parser.add_argument("--save-json", action="store_true", help="Persist figure_crops/figures.json on disk.")
    parser.add_argument("--no-contact-sheet", action="store_true", help="Skip figures_overview.jpg/.pdf.")
    parser.add_argument("--overlay-sheet", action="store_true", help="Generate debug overlay_sheet.jpg.")
    parser.add_argument("--contact-sheet", action="store_true", help="Alias ensuring overview and enabling --overlay-sheet.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = args.pdf.expanduser().resolve() if args.pdf else None
    poppler_bin_arg = args.poppler_bin.expanduser().resolve() if args.poppler_bin else None
    explicit_md = args.md_file.expanduser().resolve() if args.md_file else None

    if not args.rewrite_only:
        if not pdf_path or not pdf_path.is_file():
            print(json.dumps({"status": "error", "error": f"PDF not found: {pdf_path}"}))
            return 1
    elif pdf_path and not pdf_path.is_file():
        print(json.dumps({"status": "error", "error": f"PDF not found: {pdf_path}"}))
        return 1

    mineru_dir: Path | None = None
    cached_content_path: Path | None = None
    discovered_semantic: tuple[Path | None, Path | None] | None = None
    if not args.no_mineru:
        candidate_dir = args.mineru_dir.expanduser().resolve() if args.mineru_dir else out_dir
        if candidate_dir.exists():
            manifest_path, content_path = find_mineru_semantic_files(candidate_dir)
            if manifest_path or content_path or args.mineru_dir:
                mineru_dir = candidate_dir
                cached_content_path = content_path
                discovered_semantic = (manifest_path, content_path)

    do_rewrite = bool(args.rewrite_md or args.rewrite_only)
    md_search_root = mineru_dir or out_dir
    md_file = find_primary_markdown_file(md_search_root, explicit_md)

    parsed_pages: dict[int, dict[str, Any]] = {}
    pdf_parse_error: str | None = None
    if args.rewrite_only:
        existing_figures = load_existing_figure_crops(out_dir)
        if not existing_figures and not md_file:
            print(
                json.dumps(
                    {
                        "status": "error",
                        "error": f"No existing crops or Markdown found in {out_dir} for --rewrite-only",
                    },
                    ensure_ascii=False,
                )
            )
            return 1
        if (args.clean_md or args.audit_text) and pdf_path and pdf_path.is_file():
            try:
                parsed_pages = parse_pdf_pages(
                    pdf_path,
                    poppler_bin=poppler_bin_arg,
                    backend=args.render_backend,
                    need_images=False,
                )
            except Exception as exc:
                parsed_pages = {}
                pdf_parse_error = str(exc)
        payload: dict[str, Any] = {
            "status": "ok" if existing_figures else "no_figures",
            "algorithmVersion": ALGORITHM_VERSION,
            "mode": "rewrite-only",
            "pdfPath": str(pdf_path) if pdf_path else None,
            "mineruDir": str(mineru_dir) if mineru_dir else None,
            "cropDir": str((out_dir / "figure_crops").resolve()),
            "targetCount": len(existing_figures),
            "cropCount": len(existing_figures),
            "missingCount": 0,
            "figures": existing_figures,
            "missingFigures": [],
            "contactSheet": None,
            "overviewPdf": None,
            "overlaySheet": None,
        }
    else:
        assert pdf_path is not None
        try:
            # Defer overview build when do_rewrite=True so it runs ONCE with final MD captions.
            payload = extract_figures_from_pdf(
                pdf_path=pdf_path,
                out_dir=out_dir,
                mineru_dir=mineru_dir,
                dpi=args.dpi,
                requested_labels=parse_label_set(args.labels),
                include_supplementary=not args.main_only,
                requested_pages=parse_page_set(args.pages),
                poppler_bin=poppler_bin_arg,
                make_sheets=args.contact_sheet,
                make_overview=(not args.no_contact_sheet and not do_rewrite),
                make_overlays=args.overlay_sheet,
                render_backend=args.render_backend,
                parsed_pages_out=parsed_pages,
                semantic_files=discovered_semantic,
            )
        except Exception as exc:
            print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
            return 1

    want_clean = bool(args.clean_intermediates or args.prune_raw_images)
    allow_strip_raw = bool(
        want_clean and (payload["missingCount"] == 0 or args.force_prune)
    )

    placement_ok = True
    if do_rewrite and payload["figures"]:
        if md_file:
            rewrite_res = rewrite_mineru_markdown(
                md_file,
                payload["figures"],
                content_list_path=cached_content_path,
                keep_backup=args.keep_md_backup,
                strip_remaining_raw_images=allow_strip_raw,
            )
            payload["markdownRewrite"] = rewrite_res
            placement_ok = bool(rewrite_res.get("placementAudit", {}).get("ok", True))
        else:
            payload["markdownRewrite"] = {"rewritten": False, "reason": "no_markdown_found"}
            placement_ok = False

    run_text_audit = bool(md_file and (args.clean_md or args.audit_text or (not args.rewrite_only and do_rewrite)))
    if run_text_audit:
        assert md_file is not None
        resolved_poppler_for_text = None
        if pdf_path and parsed_pages:
            try:
                resolved_poppler_for_text = resolve_poppler_bin(poppler_bin_arg)
            except Exception:
                resolved_poppler_for_text = None
        payload["textAudit"] = clean_and_audit_markdown_text(
            md_file,
            parsed_pages or None,
            apply_fixes=args.clean_md,
            pdf_path=pdf_path,
            crop_dir=Path(payload["cropDir"]),
            poppler_bin=resolved_poppler_for_text,
            render_backend=args.render_backend,
            pdf_parse_error=pdf_parse_error,
        )

    if not args.no_contact_sheet and payload.get("figures"):
        md_caps = _markdown_caption_map(md_file)
        if do_rewrite or not payload.get("contactSheet"):
            overview_path = Path(payload["cropDir"]) / "figures_overview.jpg"
            paper_meta = _extract_paper_metadata(
                md_path=md_file,
                pdf_path=pdf_path,
                parsed_pages=parsed_pages or None,
            )
            payload["contactSheet"] = build_figures_overview_sheet(
                payload["figures"],
                overview_path,
                caption_overrides=md_caps,
                paper_meta=paper_meta,
            )
            pdf_candidate = overview_path.with_suffix(".pdf")
            if pdf_candidate.is_file():
                payload["overviewPdf"] = str(pdf_candidate.resolve())

    if md_file and (do_rewrite or args.clean_md or want_clean):
        payload["preservedHtmlImages"] = preserve_markdown_html_images(
            md_file, mineru_dir or out_dir, Path(payload["cropDir"])
        )

    if want_clean and (payload["figures"] or payload.get("status") == "no_figures"):
        unresolved_html = (
            payload.get("preservedHtmlImages", {}).get("unresolved", [])
            if md_file
            else []
        )
        can_clean = (
            payload["missingCount"] == 0 and placement_ok and not unresolved_html
        ) or args.force_prune
        if can_clean:
            if args.clean_intermediates:
                payload["cleanedIntermediates"] = clean_mineru_intermediates(
                    mineru_dir or out_dir, source_pdf=pdf_path
                )
            else:
                payload["prunedRawImageDirs"] = prune_raw_mineru_images(mineru_dir or out_dir)
        else:
            reasons: list[str] = []
            if payload["missingCount"] > 0:
                reasons.append(f"{payload['missingCount']} figure(s) missing")
            if not placement_ok:
                reasons.append("placementAudit failed")
            if unresolved_html:
                reasons.append(
                    f"{len(unresolved_html)} HTML <img> reference(s) could not be preserved"
                )
            payload["cleanedIntermediates" if args.clean_intermediates else "prunedRawImageDirs"] = []
            payload["pruneSkippedReason"] = (
                f"{'; '.join(reasons)}; pass --force-prune to clean anyway."
            )

    payload["qaSummary"] = build_qa_summary(payload)

    exit_code = 0
    if do_rewrite and payload.get("figures") and not placement_ok:
        payload["status"] = "audit_failed"
        exit_code = 2
    elif payload.get("missingCount", 0) > 0:
        payload["status"] = "partial" if payload.get("cropCount", 0) > 0 else "failed"
        exit_code = 2
    elif payload.get("status") not in ("ok", "no_figures"):
        exit_code = 2

    if args.save_json:
        json_path = Path(payload["cropDir"]) / "figures.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        payload["jsonPath"] = str(json_path)

    stdout_payload = {k: v for k, v in payload.items() if k != "expectedFigures"}
    print(json.dumps(stdout_payload, indent=2, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
