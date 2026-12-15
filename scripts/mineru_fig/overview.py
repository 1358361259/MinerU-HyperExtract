"""Paper metadata extraction and vector PDF / HiDPI JPEG figures overview generation."""

from __future__ import annotations

import html
import io
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .models import TextBox, _figure_sort_key, _is_garbled_sub_sup_caption, normalize_label, normalize_pua_symbols
from .pdf_io import _get_thread_fitz_doc, _has_fitz, _try_import_fitz
from .rich_text import (
    _draw_rich_line,
    _parse_caption_rich_atoms,
    _wrap_plain_text_with_measurer,
    _wrap_rich_atoms,
    _wrap_rich_atoms_with_measurer,
)

_FONT_CACHE: dict[tuple[int, bool, bool, bool], Any] = {}
_FONT_PATH_CACHE: dict[tuple[bool, bool, bool], str | None] = {}

_PAGE_TITLE_TAG_RE = re.compile(r"^(.*?)\s*\((p\.?\s*\d+)\)\s*$", re.I)
_SKIP_HEADINGS = {
    "abstract",
    "a b s t r a c t",
    "article info",
    "a r t i c l e i n f o",
    "keywords",
    "introduction",
    "nomenclature",
    "references",
    "research article",
    "review",
    "review article",
    "original article",
    "full length article",
    "communication",
    "short communication",
    "applied thermal engineering",
    "international journal of heat and mass transfer",
    "international communications in heat and mass transfer",
    "applied energy",
    "energies",
    "energy",
    "advanced science",
}
_STOP_META_RE = re.compile(
    r"^(?:keywords?|abstract|a\s*b\s*s\s*t\s*r\s*a\s*c\s*t|article\s+info|"
    r"a\s*r\s*t\s*i\s*c\s*l\s*e\s+i\s*n\s*f\s*o|highlights?|contents?\s+lists?|journal\s+homepage)\b",
    re.I,
)
_AFFIL_RE = re.compile(
    r"\b(?:university|institute|school|department|college|laboratory|key\s+lab|"
    r"center|centre|faculty|academy|hospital|corporation|ltd\.?|inc\.?|china|usa|uk|"
    r"germany|japan|korea|france|canada|australia|singapore)\b|大学|学院|研究所|实验室|中心",
    re.I,
)
_JOURNAL_NOISE_RE = re.compile(
    r"\b(?:received|accepted|available\s+online|copyright|©|elsevier\s+ltd|"
    r"published\s+online|assoc\.?\s*editor|communicated\s+by|edited\s+by|"
    r"open\s+access|creative\s+commons)\b",
    re.I,
)


def _find_ui_font_path(
    *,
    bold: bool = False,
    prefer_cjk: bool = False,
    serif: bool = True,
) -> str | None:
    """Resolve the best available local TrueType/OpenType font file path."""
    key = (bold, prefer_cjk, serif)
    if key in _FONT_PATH_CACHE:
        return _FONT_PATH_CACHE[key]

    serif_bold = [
        r"C:\Windows\Fonts\timesbd.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        "/Library/Fonts/Times New Roman Bold.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    ]
    serif_reg = [
        r"C:\Windows\Fonts\times.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
        "/Library/Fonts/Times New Roman.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ]
    latin_bold = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    latin_reg = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    cjk_bold = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    cjk_reg = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]

    primary_bold = serif_bold + latin_bold if serif else latin_bold + serif_bold
    primary_reg = serif_reg + latin_reg if serif else latin_reg + serif_reg
    if prefer_cjk:
        candidates = (cjk_bold + primary_bold) if bold else (cjk_reg + primary_reg)
    else:
        candidates = (primary_bold + cjk_bold) if bold else (primary_reg + cjk_reg)

    chosen: str | None = None
    for path in candidates:
        if os.path.isfile(path):
            chosen = path
            break
    _FONT_PATH_CACHE[key] = chosen
    return chosen


def _load_ui_font(
    size: int,
    *,
    bold: bool = False,
    prefer_cjk: bool = False,
    serif: bool = True,
) -> Any:
    """Load Times New Roman (serif=True) or sans-serif TrueType font, with CJK fallback."""
    key = (size, bold, prefer_cjk, serif)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    font: Any = None
    path = _find_ui_font_path(bold=bold, prefer_cjk=prefer_cjk, serif=serif)
    if path:
        try:
            font = ImageFont.truetype(path, size=size)
        except Exception:
            font = None
    if font is None:
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _flatten_to_rgb(raw_img: Image.Image, bg: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    if raw_img.mode in ("RGBA", "LA") or (raw_img.mode == "P" and "transparency" in raw_img.info):
        rgba = raw_img.convert("RGBA")
        rgb_img = Image.new("RGB", rgba.size, bg)
        rgb_img.paste(rgba, mask=rgba.split()[-1])
        return rgb_img
    return raw_img.convert("RGB")


def _clean_author_line(raw: str) -> str:
    """Strip affiliation indices/HTML tags/PUA glyphs from an author line while preserving '*'."""
    s = normalize_pua_symbols(html.unescape(raw or "")).replace("\\*", "*")
    s = re.sub(r"<sup>\s*[*∗✉📧\ue000-\uf8ff]\s*</sup>", "*", s, flags=re.I)
    s = re.sub(r"<sup>.*?</sup>", "", s, flags=re.I | re.S)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\$\s*\^\s*\{\s*\\ast\s*\}\s*\$|\$\s*\\ast\s*\$", "*", s)
    s = re.sub(r"\$[^$\n]{1,12}\$", "", s)
    s = re.sub(r"[∗✉📧\ue923\ue929⇑]", "*", s)
    s = re.sub(r"[\ue000-\uf8ff\ufffd†‡§#]+", "", s)
    # Normalize semicolon author lists (e.g. 'Hopman ; Politiek ; Waterson')
    s = re.sub(r"\s*;\s*", ", ", s)
    # Remove comma-isolated numeric affiliation indices (e.g. 'Tisha Dixit, 1, Ebrahim Al-Hajri')
    s = re.sub(r"(?<=,)\s*\d+(?:\s*,\s*\d+)*(?=\s*(?:,|\*|$))", "", s)
    # Remove attached or spaced trailing digit affiliation indices (e.g. 'Al-Ketan1, 2' or 'Zhang 1, 2').
    s = re.sub(r"(?<=[A-Za-z\u4e00-\u9fff])\s*\d+(?:\s*,\s*\d+)*(?=\s*(?:,|\*|$))", "", s)
    # Remove bare Elsevier lowercase affiliation letters (e.g. 'Jiajian Huang a, Yuan Zhou a, *' or 'Yinxi Lu a Guangzhi Li').
    for _ in range(2):
        s = re.sub(r"(?<=[A-Za-z\u4e00-\u9fff]{2})\s+[a-z](?:\s*,\s*[a-z])*(?=\s*(?:,|\*|$))", "", s)
        s = re.sub(r"(?<=[A-Za-z\u4e00-\u9fff]{2})\s+[a-z](?:\s*,\s*[a-z])*(?=\s+[A-Z\u4e00-\u9fff])", ",", s)
    # Collapse dangling comma before '*' ('Yuan Zhou, *' -> 'Yuan Zhou*').
    s = re.sub(r"\s*,\s*\*", "*", s)
    s = re.sub(r"\s+\*", "*", s)
    s = re.sub(r"\*{2,}", "*", s)
    s = re.sub(r"(?:,\s*){2,}", ", ", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;.")
    return s


def _clean_affiliation_line(raw: str) -> str:
    """Clean HTML tags, PUA glyphs, emails, and leading footnote indices from an affiliation line."""
    s = normalize_pua_symbols(html.unescape(raw or ""))
    s = re.sub(r"<sup>.*?</sup>", "", s, flags=re.I | re.S)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"[\ue000-\uf8ff\ufffd]", "", s)
    s = re.sub(r"[;,\s]*\bCorresponding\s+authors?\b\s*:.*$", "", s, flags=re.I)
    s = re.sub(r"[;,\s]*\be-?mails?\b\s*:.*$", "", s, flags=re.I)
    s = re.sub(r"[;,\s]*\S+@\S+\.\S+.*$", "", s)
    s = re.sub(r"^\s*(?:[a-z]\s+|\d+\s+)(?=[A-Z\u4e00-\u9fff])", "", s)
    s = re.sub(r"\s*,\s*;\s*", "; ", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s+", " ", s).strip(" ;,")
    return s


def _parse_zotero_stem_meta(stem: str) -> dict[str, str]:
    """Fallback parser for Zotero-style filenames like '2026_Paper Title_Journal_Author'."""
    parts = [p.strip() for p in (stem or "").split("_") if p.strip()]
    out: dict[str, str] = {}
    if len(parts) >= 4 and re.fullmatch(r"(?:19|20)\d{2}", parts[0]):
        year = parts[0]
        out["title"] = "_".join(parts[1:-2]).strip()
        out["journal"] = f"{parts[-2]} ({year})"
        out["authors"] = parts[-1]
    return out


def _extract_paper_metadata(
    md_path: Path | None = None,
    pdf_path: Path | None = None,
    parsed_pages: dict[int, dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Extract generic paper title, authors (with corresponding '*'), affiliation, and journal citation."""
    title = ""
    authors = ""
    affiliation = ""
    journal = ""

    if md_path and md_path.is_file():
        try:
            md_lines = md_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception:
            md_lines = []
        title_idx: int | None = None
        for idx, ln in enumerate(md_lines[:40]):
            m = re.match(r"^#\s+(.+?)\s*$", ln.strip())
            if not m:
                continue
            cand = re.sub(r"<[^>]+>", "", m.group(1)).strip()
            low = cand.lower()
            if (
                len(cand) >= 12
                and low not in _SKIP_HEADINGS
                and not re.match(r"^\d+\.", cand)
                and not _JOURNAL_NOISE_RE.search(cand)
            ):
                title = cand
                title_idx = idx
                break
        if title_idx is not None:
            affil_parts: list[str] = []
            bio_authors: list[str] = []
            for ln in md_lines[title_idx + 1 : title_idx + 18]:
                s = ln.strip()
                if not s:
                    continue
                if s.startswith("#") or s.startswith("![") or s.startswith("|") or s.startswith("<table"):
                    break
                if _STOP_META_RE.match(s):
                    break
                if _AFFIL_RE.search(s) or "@" in s:
                    # Handle ASME/IEEE author+bio lines: 'Oraib Al-Ketan<sup>1,2</sup> Core Technology Platforms...'
                    m_bio = re.match(
                        r"^(.+?)(?:<sup>[^<]+</sup>|\s+(?:Core\s+Technology|Department\s+of|School\s+of|College\s+of|Faculty\s+of|"
                        r"Institute\s+(?:of|for)|Institut\b|Center\s+(?:of|for)|Centre\s+(?:of|for)|Laboratory|Laboratoire|"
                        r"University|Université|Ecole|Polytechnic|National\b|Research\b|CNRS\b|Advanced)\b)",
                        s,
                        re.I,
                    )
                    if m_bio and not authors:
                        cand_auth = _clean_author_line(m_bio.group(1))
                        if 3 <= len(cand_auth) <= 60 and len(cand_auth.split()) <= 6 and not _AFFIL_RE.search(cand_auth):
                            bio_authors.append(cand_auth)
                    if "@" in s and not _AFFIL_RE.search(s):
                        continue
                    aff_raw = re.sub(r"\be-?mails?\s*:.*$", "", s, flags=re.I)
                    if m_bio and bio_authors:
                        aff_raw = aff_raw[m_bio.end(1) :]
                    cl_aff = _clean_affiliation_line(aff_raw)
                    if cl_aff and len(affil_parts) < 3 and cl_aff not in affil_parts:
                        affil_parts.append(cl_aff)
                    continue
                if not authors and not affil_parts:
                    cleaned = _clean_author_line(s)
                    if 2 <= len(cleaned) <= 260 and not cleaned.endswith(".") and not _JOURNAL_NOISE_RE.search(cleaned):
                        authors = cleaned
            if not authors and bio_authors:
                authors = ", ".join(bio_authors)
            if affil_parts:
                affiliation = "; ".join(affil_parts)

    if pdf_path and pdf_path.is_file() and _has_fitz():
        try:
            with _try_import_fitz().open(str(pdf_path)) as doc:
                meta = doc.metadata or {}
                if not title:
                    mt = re.sub(r"\s+", " ", str(meta.get("title") or "")).strip()
                    if len(mt) >= 8 and not mt.lower().endswith(".pdf") and mt.lower() != "untitled" and mt.lower() not in _SKIP_HEADINGS:
                        title = mt

                if len(doc) >= 1:
                    p1_lines = [
                        re.sub(r"\s+", " ", ln).strip()
                        for ln in (doc[0].get_text("text") or "").splitlines()[:35]
                        if ln.strip()
                    ]
                    pdf_author_cand = ""
                    pdf_affil_lines: list[str] = []
                    for p1_ln in p1_lines:
                        if _STOP_META_RE.match(p1_ln):
                            break
                        if _JOURNAL_NOISE_RE.search(p1_ln):
                            continue
                        if title and (
                            p1_ln.lower() in title.lower()
                            or title.lower().startswith(p1_ln.lower()[:20])
                        ):
                            continue
                        if _AFFIL_RE.search(p1_ln):
                            cl_a = _clean_affiliation_line(p1_ln)
                            if cl_a and len(pdf_affil_lines) < 3:
                                pdf_affil_lines.append(cl_a)
                            continue
                        if pdf_affil_lines and re.match(r"^\d{5,6}\b|^[A-Za-z\s]+,\s*\d{4,6}", p1_ln):
                            pdf_affil_lines[-1] = f"{pdf_affil_lines[-1]} {p1_ln}".strip()
                            continue
                        if (
                            not pdf_author_cand
                            and not pdf_affil_lines
                            and "," in p1_ln
                            and len(p1_ln) <= 260
                            and not re.search(r"\b(?:19|20)\d{2}\b", p1_ln)
                        ):
                            pdf_author_cand = _clean_author_line(p1_ln)
                    if pdf_author_cand:
                        if not authors:
                            authors = pdf_author_cand
                        elif "*" not in authors and "*" in pdf_author_cand:
                            norm_md_a = re.sub(r"[^a-z]", "", authors.lower())
                            norm_pdf_a = re.sub(r"[^a-z]", "", pdf_author_cand.lower())
                            if norm_md_a == norm_pdf_a or (
                                norm_md_a and norm_pdf_a and norm_md_a[:12] == norm_pdf_a[:12]
                            ):
                                authors = pdf_author_cand
                    if not affiliation and pdf_affil_lines:
                        affiliation = "; ".join(pdf_affil_lines)

                if not authors:
                    ma = _clean_author_line(str(meta.get("author") or ""))
                    if len(ma) >= 2:
                        authors = ma
                subj = re.sub(r"\s+", " ", str(meta.get("subject") or "")).strip()
                if subj and (re.search(r"\b(?:19|20)\d{2}\b", subj) or re.search(r"\b(?:doi|arxiv)\b", subj, re.I)):
                    clean_subj = re.sub(r"[.;,\s]*doi\s*:\s*\S+.*$", "", subj, flags=re.I).strip(" .,;")
                    journal = clean_subj or subj

                if not journal:
                    for p_idx in range(min(2, len(doc))):
                        pg = doc[p_idx]
                        ph = float(pg.rect.height or 800.0)
                        blocks = pg.get_text("blocks") or []
                        for blk in blocks:
                            by0, by1, btxt = float(blk[1]), float(blk[3]), str(blk[4] or "")
                            if by0 > ph * 0.14 and by1 < ph * 0.88:
                                continue
                            for raw_ln in btxt.splitlines():
                                ln = re.sub(r"\s+", " ", raw_ln).strip()
                                if (
                                    16 <= len(ln) <= 140
                                    and re.search(r"\b(?:19|20)\d{2}\b", ln)
                                    and not _JOURNAL_NOISE_RE.search(ln)
                                ):
                                    journal = ln
                                    break
                            if journal:
                                break
                        if journal:
                            break
        except Exception:
            pass

    if not journal and parsed_pages:
        for pnum in sorted(parsed_pages)[:2]:
            pg = parsed_pages[pnum]
            ph = float(pg.get("height") or 800.0)
            hdr_boxes = [b for b in pg.get("texts", []) if b.rect.top <= ph * 0.10]
            if hdr_boxes:
                rows: list[list[TextBox]] = []
                for b in sorted(hdr_boxes, key=lambda x: (x.rect.top, x.rect.left)):
                    if rows and abs(b.rect.top - rows[-1][0].rect.top) <= 6.0:
                        rows[-1].append(b)
                    else:
                        rows.append([b])
                for r in rows:
                    ln = re.sub(r"\s+", " ", " ".join(x.text.strip() for x in sorted(r, key=lambda x: x.rect.left))).strip()
                    if (
                        16 <= len(ln) <= 140
                        and re.search(r"\b(?:19|20)\d{2}\b", ln)
                        and not _JOURNAL_NOISE_RE.search(ln)
                    ):
                        journal = ln
                        break
            if journal:
                break

    stem_src = (pdf_path.stem if pdf_path else "") or (md_path.stem if md_path else "")
    zmeta = _parse_zotero_stem_meta(stem_src)
    if not title and zmeta.get("title"):
        title = zmeta["title"]
    if not journal and zmeta.get("journal"):
        journal = zmeta["journal"]
    if not authors and zmeta.get("authors"):
        authors = zmeta["authors"]

    out: dict[str, str] = {}
    if title:
        out["title"] = normalize_pua_symbols(title).strip()
    if authors:
        out["authors"] = authors
    if affiliation:
        out["affiliation"] = affiliation
    if journal:
        clean_j = normalize_pua_symbols(journal)
        clean_j = re.sub(r"[\ue000-\uf8ff\ufffd]", "–", clean_j)
        out["journal"] = re.sub(r"\s+", " ", clean_j).strip()
    return out


def _render_vector_overview_pdf(
    norm_items: list[tuple[str, Path, str]],
    out_jpg_path: Path,
    vector_pdf_path: Path | None,
    *,
    thumb_w: int = 680,
    thumb_h: int = 460,
    cols: int = 4,
    sheet_title: str | None = None,
    paper_meta: dict[str, str] | None = None,
    raster_scale: float = 2.0,
    max_workers: int | None = None,
) -> bool:
    """Render a true vector overview PDF and rasterize a HiDPI overview JPEG from it."""
    if not _has_fitz():
        return False
    import fitz  # type: ignore[import-not-found]

    meta = paper_meta or {}
    paper_title = (meta.get("title") or "").strip()
    paper_authors = (meta.get("authors") or "").strip()
    paper_affiliation = (meta.get("affiliation") or "").strip()
    paper_journal = (meta.get("journal") or "").strip()

    has_captions = any(cap.strip() for _, _, cap in norm_items)
    has_cjk = (
        any(re.search(r"[\u4e00-\u9fff]", f"{t} {c}") for t, _, c in norm_items)
        or bool(sheet_title and re.search(r"[\u4e00-\u9fff]", sheet_title))
        or bool(re.search(r"[\u4e00-\u9fff]", f"{paper_title} {paper_authors} {paper_affiliation} {paper_journal}"))
    )

    reg_path = _find_ui_font_path(bold=False, prefer_cjk=has_cjk, serif=True)
    bold_path = _find_ui_font_path(bold=True, prefer_cjk=has_cjk, serif=True) or reg_path
    if not reg_path:
        return False

    try:
        reg_font = fitz.Font(fontfile=reg_path)
        bold_font = fitz.Font(fontfile=bold_path) if bold_path else reg_font
    except Exception:
        return False

    def _rgb(c: tuple[int, int, int]) -> tuple[float, float, float]:
        return (c[0] / 255.0, c[1] / 255.0, c[2] / 255.0)

    effective_cols = max(1, min(cols, len(norm_items)))
    inner_pad = 16.0
    header_h = 128.0 if has_captions else 58.0
    card_w = float(thumb_w) + 2.0 * inner_pad
    card_h = header_h + float(thumb_h) + 2.0 * inner_pad
    gap = 24.0
    outer_pad = 32.0
    rows = math.ceil(len(norm_items) / effective_cols)
    width = 2.0 * outer_pad + effective_cols * card_w + (effective_cols - 1) * gap

    title_fs = 28.0
    page_fs = 23.0
    cap_fs = 21.0
    script_fs = 14.5
    banner_fs = 38.0
    banner_badge_fs = 42.0 if effective_cols >= 3 else 30.0
    meta_title_fs = 42.0 if effective_cols >= 3 else 34.0
    meta_authors_fs = 26.0 if effective_cols >= 3 else 22.0
    meta_affil_fs = 21.0 if effective_cols >= 3 else 18.0
    meta_journal_fs = 24.0 if effective_cols >= 3 else 20.0

    badge_inset = outer_pad + 12.0
    badge_h = 68.0 if effective_cols >= 3 else 50.0
    count_label = f"{len(norm_items)} figure{'s' if len(norm_items) != 1 else ''}"
    left_badge_w = (
        float(bold_font.text_length(sheet_title, fontsize=banner_badge_fs)) + 44.0
        if sheet_title
        else 0.0
    )
    right_badge_w = float(bold_font.text_length(count_label, fontsize=banner_badge_fs)) + 44.0
    side_clearance = badge_inset + max(left_badge_w, right_badge_w) + 32.0
    stacked_badges = (width - 2.0 * side_clearance) < 420.0

    meta_max_w = width - 2.0 * (outer_pad + 20.0)
    side_meta_max_w = meta_max_w if stacked_badges else max(360.0, width - 2.0 * side_clearance)

    meta_title_lines = (
        _wrap_plain_text_with_measurer(
            paper_title,
            lambda s: bold_font.text_length(s, fontsize=meta_title_fs),
            meta_max_w,
            max_lines=2,
        )
        if paper_title
        else []
    )
    meta_author_lines = (
        _wrap_plain_text_with_measurer(
            paper_authors,
            lambda s: reg_font.text_length(s, fontsize=meta_authors_fs),
            side_meta_max_w,
            max_lines=2,
        )
        if paper_authors
        else []
    )
    meta_affil_lines = (
        _wrap_plain_text_with_measurer(
            paper_affiliation,
            lambda s: reg_font.text_length(s, fontsize=meta_affil_fs),
            side_meta_max_w,
            max_lines=2,
        )
        if paper_affiliation
        else []
    )
    meta_journal_lines = (
        _wrap_plain_text_with_measurer(
            paper_journal,
            lambda s: bold_font.text_length(s, fontsize=meta_journal_fs),
            side_meta_max_w,
            max_lines=1,
        )
        if paper_journal
        else []
    )
    has_meta = bool(meta_title_lines or meta_author_lines or meta_affil_lines or meta_journal_lines)
    if sheet_title or has_meta:
        if has_meta:
            banner_h = (badge_h + 36.0) if stacked_badges else 28.0
            if meta_title_lines:
                banner_h += len(meta_title_lines) * (meta_title_fs + 10.0) + 12.0
            if meta_author_lines:
                banner_h += len(meta_author_lines) * (meta_authors_fs + 8.0) + 6.0
            if meta_affil_lines:
                banner_h += len(meta_affil_lines) * (meta_affil_fs + 7.0) + 8.0
            if meta_journal_lines:
                banner_h += len(meta_journal_lines) * (meta_journal_fs + 6.0)
            banner_h += 24.0
        else:
            banner_h = 84.0
    else:
        banner_h = 0.0

    height = banner_h + 2.0 * outer_pad + rows * card_h + (rows - 1) * gap
    # Guard against excessive raster RAM or PDF 14,400pt bounds on 50+ figure papers.
    effective_scale = float(raster_scale)
    while height * effective_scale > 13500.0 and effective_scale > 1.0:
        effective_scale = max(1.0, effective_scale * 0.8)

    bg_col = _rgb((243, 245, 248))
    card_bg = _rgb((255, 255, 255))
    card_border = _rgb((200, 208, 220))
    divider_col = _rgb((226, 232, 240))
    accent_col = _rgb((37, 99, 235))
    title_col = _rgb((0, 0, 0))
    muted_col = _rgb((0, 0, 0))
    pill_bg = _rgb((224, 236, 255))
    pill_fg = _rgb((23, 58, 168))
    pill_border = _rgb((147, 185, 248))
    shadow_col = _rgb((226, 231, 239))

    reg_asc = min(0.90, max(0.75, float(getattr(reg_font, "ascender", 0.85))))
    bold_asc = min(0.90, max(0.75, float(getattr(bold_font, "ascender", 0.85))))

    doc = fitz.open()
    try:
        page = doc.new_page(width=width, height=min(14300.0, height))
        page.insert_font(fontname="FReg", fontfile=reg_path)
        page.insert_font(fontname="FBold", fontfile=bold_path or reg_path)
        page.draw_rect(fitz.Rect(0, 0, width, height), color=None, fill=bg_col)

        if sheet_title or has_meta:
            page.draw_rect(fitz.Rect(0, 0, width, banner_h), color=None, fill=card_bg)
            page.draw_rect(fitz.Rect(0, 0, width, 6.0), color=None, fill=accent_col)
            page.draw_line(
                fitz.Point(0, banner_h - 0.75),
                fitz.Point(width, banner_h - 0.75),
                color=card_border,
                width=1.5,
            )
            if has_meta:
                my = (badge_h + 36.0) if stacked_badges else 28.0
                for tl in meta_title_lines:
                    tlw = float(bold_font.text_length(tl, fontsize=meta_title_fs))
                    tx = max(outer_pad, (width - tlw) / 2.0)
                    page.insert_text(
                        fitz.Point(tx, my + bold_asc * meta_title_fs),
                        tl,
                        fontname="FBold",
                        fontsize=meta_title_fs,
                        color=title_col,
                    )
                    my += meta_title_fs + 10.0
                if meta_title_lines:
                    my += 12.0

                band_top_y = my
                text_min_x = outer_pad if stacked_badges else side_clearance
                for al in meta_author_lines:
                    alw = float(reg_font.text_length(al, fontsize=meta_authors_fs))
                    ax = max(text_min_x, (width - alw) / 2.0)
                    page.insert_text(
                        fitz.Point(ax, my + reg_asc * meta_authors_fs),
                        al,
                        fontname="FReg",
                        fontsize=meta_authors_fs,
                        color=title_col,
                    )
                    my += meta_authors_fs + 8.0
                if meta_author_lines:
                    my += 6.0
                for afl in meta_affil_lines:
                    aflw = float(reg_font.text_length(afl, fontsize=meta_affil_fs))
                    afx = max(text_min_x, (width - aflw) / 2.0)
                    page.insert_text(
                        fitz.Point(afx, my + reg_asc * meta_affil_fs),
                        afl,
                        fontname="FReg",
                        fontsize=meta_affil_fs,
                        color=title_col,
                    )
                    my += meta_affil_fs + 7.0
                band_bot_y = my
                if meta_affil_lines:
                    my += 8.0
                journal_top_y = my
                for jl in meta_journal_lines:
                    jlw = float(bold_font.text_length(jl, fontsize=meta_journal_fs))
                    jx = max(text_min_x, (width - jlw) / 2.0)
                    page.insert_text(
                        fitz.Point(jx, my + bold_asc * meta_journal_fs),
                        jl,
                        fontname="FBold",
                        fontsize=meta_journal_fs,
                        color=title_col,
                    )
                    my += meta_journal_fs + 6.0

                if stacked_badges:
                    badge_y = 18.0
                elif band_bot_y > band_top_y:
                    badge_y = (band_top_y + band_bot_y) / 2.0 - badge_h / 2.0
                elif meta_journal_lines:
                    badge_y = (journal_top_y + my) / 2.0 - badge_h / 2.0
                else:
                    badge_y = (banner_h - badge_h) / 2.0
                badge_y = max(14.0, min(banner_h - badge_h - 14.0, badge_y))

                badge_text_baseline = badge_y + (badge_h + 0.68 * banner_badge_fs) / 2.0
                if sheet_title:
                    page.draw_rect(
                        fitz.Rect(badge_inset, badge_y, badge_inset + left_badge_w, badge_y + badge_h),
                        color=pill_border,
                        fill=pill_bg,
                        width=1.8,
                        radius=0.38,
                    )
                    page.insert_text(
                        fitz.Point(badge_inset + 22.0, badge_text_baseline),
                        sheet_title,
                        fontname="FBold",
                        fontsize=banner_badge_fs,
                        color=pill_fg,
                    )
                cx0 = width - badge_inset - right_badge_w
                page.draw_rect(
                    fitz.Rect(cx0, badge_y, cx0 + right_badge_w, badge_y + badge_h),
                    color=pill_border,
                    fill=pill_bg,
                    width=1.8,
                    radius=0.38,
                )
                page.insert_text(
                    fitz.Point(cx0 + 22.0, badge_text_baseline),
                    count_label,
                    fontname="FBold",
                    fontsize=banner_badge_fs,
                    color=pill_fg,
                )
            else:
                tw = float(bold_font.text_length(sheet_title or "", fontsize=banner_fs))
                page.insert_text(
                    fitz.Point(max(outer_pad, (width - tw) / 2.0), 22.0 + bold_asc * banner_fs),
                    sheet_title or "",
                    fontname="FBold",
                    fontsize=banner_fs,
                    color=title_col,
                )
                cw = float(bold_font.text_length(count_label, fontsize=banner_badge_fs))
                page.insert_text(
                    fitz.Point(width - outer_pad - cw, 32.0 + bold_asc * banner_badge_fs),
                    count_label,
                    fontname="FBold",
                    fontsize=banner_badge_fs,
                    color=title_col,
                )

        y_offset = banner_h + outer_pad
        max_embed_dim = int(max(thumb_w, thumb_h) * max(2.0, effective_scale))

        def _prep_thumb(item: tuple[str, Path, str]) -> tuple[int, int, bytes]:
            _, ipath, _ = item
            with Image.open(ipath) as raw_img:
                rgb_img = _flatten_to_rgb(raw_img)
                orig_w, orig_h = rgb_img.size
                if max(orig_w, orig_h) > max_embed_dim:
                    rgb_img.thumbnail((max_embed_dim, max_embed_dim), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                if rgb_img.width * rgb_img.height > 120_000:
                    rgb_img.save(buf, format="JPEG", quality=92, subsampling=0)
                else:
                    rgb_img.save(buf, format="PNG", compress_level=1)
                img_bytes = buf.getvalue()
                if len(img_bytes) > 550_000:
                    buf_jpg = io.BytesIO()
                    rgb_img.save(buf_jpg, format="JPEG", quality=92, subsampling=0)
                    img_bytes = buf_jpg.getvalue()
                return orig_w, orig_h, img_bytes

        cap = max(1, int(max_workers)) if max_workers is not None else 6
        thumb_workers = min(cap, len(norm_items), max(2, os.cpu_count() or 4))
        if len(norm_items) <= 2 or thumb_workers <= 1:
            prepared_thumbs = [_prep_thumb(it) for it in norm_items]
        else:
            with ThreadPoolExecutor(max_workers=thumb_workers) as pool:
                prepared_thumbs = list(pool.map(_prep_thumb, norm_items))

        for index, ((raw_title, img_path, raw_caption), (orig_w, orig_h, img_bytes)) in enumerate(
            zip(norm_items, prepared_thumbs)
        ):
            row, col = divmod(index, effective_cols)
            x0 = outer_pad + col * (card_w + gap)
            y0 = y_offset + row * (card_h + gap)
            card_rect = fitz.Rect(x0, y0, x0 + card_w, y0 + card_h)

            page.draw_rect(
                fitz.Rect(x0 + 2.0, y0 + 3.0, x0 + card_w + 2.0, y0 + card_h + 3.0),
                color=None,
                fill=shadow_col,
            )
            page.draw_rect(card_rect, color=card_border, fill=card_bg, width=1.0)
            page.draw_rect(fitz.Rect(x0, y0, x0 + card_w, y0 + 3.5), color=None, fill=accent_col)

            page_tag = ""
            display_title = raw_title
            m_page = _PAGE_TITLE_TAG_RE.match(raw_title)
            if m_page:
                display_title = m_page.group(1).strip()
                page_tag = m_page.group(2).strip()

            text_x = x0 + inner_pad
            page.insert_text(
                fitz.Point(text_x, y0 + 14.0 + bold_asc * title_fs),
                display_title,
                fontname="FBold",
                fontsize=title_fs,
                color=title_col,
            )

            if page_tag:
                pw = float(bold_font.text_length(page_tag, fontsize=page_fs))
                pill_w = pw + 24.0
                pill_h = 34.0
                px0 = x0 + card_w - inner_pad - pill_w
                py0 = y0 + 11.0
                pill_rect = fitz.Rect(px0, py0, px0 + pill_w, py0 + pill_h)
                page.draw_rect(pill_rect, color=pill_border, fill=pill_bg, width=1.0, radius=0.38)
                page.insert_text(
                    fitz.Point(px0 + 12.0, py0 + 5.0 + bold_asc * page_fs),
                    page_tag,
                    fontname="FBold",
                    fontsize=page_fs,
                    color=pill_fg,
                )

            if has_captions:
                atoms = _parse_caption_rich_atoms(raw_caption)
                if not atoms:
                    atoms = [("text", "(No caption text)")]
                cap_lines = _wrap_rich_atoms_with_measurer(
                    atoms,
                    measure_text=lambda s: reg_font.text_length(s, fontsize=cap_fs),
                    measure_script=lambda s: reg_font.text_length(s, fontsize=script_fs),
                    max_width=card_w - 2.0 * inner_pad,
                    max_lines=2,
                )
                cap_y = y0 + 54.0
                for cl in cap_lines:
                    cx = text_x
                    base_y = cap_y + reg_asc * cap_fs
                    for kind, val in cl:
                        if kind == "text":
                            s = str(val)
                            page.insert_text(fitz.Point(cx, base_y), s, fontname="FReg", fontsize=cap_fs, color=muted_col)
                            cx += float(reg_font.text_length(s, fontsize=cap_fs))
                        elif kind == "overbar":
                            s = str(val)
                            w = float(reg_font.text_length(s, fontsize=cap_fs))
                            page.insert_text(fitz.Point(cx, base_y), s, fontname="FReg", fontsize=cap_fs, color=muted_col)
                            bar_y = base_y - cap_fs * 0.78
                            page.draw_line(
                                fitz.Point(cx + 0.5, bar_y),
                                fitz.Point(cx + max(2.0, w - 0.5), bar_y),
                                color=muted_col,
                                width=1.1,
                            )
                            cx += w
                        elif kind == "sup":
                            s = str(val)
                            page.insert_text(fitz.Point(cx, base_y - 5.5), s, fontname="FReg", fontsize=script_fs, color=muted_col)
                            cx += float(reg_font.text_length(s, fontsize=script_fs)) + 1.0
                        elif kind == "sub":
                            s = str(val)
                            page.insert_text(fitz.Point(cx, base_y + 4.5), s, fontname="FReg", fontsize=script_fs, color=muted_col)
                            cx += float(reg_font.text_length(s, fontsize=script_fs)) + 1.0
                        elif kind == "subsup":
                            sub_s, sup_s = val
                            page.insert_text(fitz.Point(cx, base_y + 4.5), sub_s, fontname="FReg", fontsize=script_fs, color=muted_col)
                            page.insert_text(fitz.Point(cx, base_y - 5.5), sup_s, fontname="FReg", fontsize=script_fs, color=muted_col)
                            cx += (
                                max(
                                    float(reg_font.text_length(sub_s, fontsize=script_fs)),
                                    float(reg_font.text_length(sup_s, fontsize=script_fs)),
                                )
                                + 1.5
                            )
                    cap_y += 30.0

            page.draw_line(
                fitz.Point(x0 + inner_pad, y0 + header_h - 0.5),
                fitz.Point(x0 + card_w - inner_pad, y0 + header_h - 0.5),
                color=divider_col,
                width=1.0,
            )

            fit_scale = min(float(thumb_w) / max(1, orig_w), float(thumb_h) / max(1, orig_h))
            disp_w = orig_w * fit_scale
            disp_h = orig_h * fit_scale
            ix0 = x0 + inner_pad + (float(thumb_w) - disp_w) / 2.0
            iy0 = y0 + header_h + inner_pad + (float(thumb_h) - disp_h) / 2.0
            img_rect = fitz.Rect(ix0, iy0, ix0 + disp_w, iy0 + disp_h)
            page.insert_image(img_rect, stream=img_bytes)

        if vector_pdf_path is not None:
            try:
                doc.subset_fonts()
            except Exception:
                pass
            doc.save(str(vector_pdf_path), garbage=2, deflate=True)

        pix = page.get_pixmap(matrix=fitz.Matrix(effective_scale, effective_scale), alpha=False)
        out_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        out_img.save(out_jpg_path, quality=94, subsampling=0)
        return True
    except Exception:
        return False
    finally:
        doc.close()


def make_contact_sheet(
    items: list[tuple[str, Path] | tuple[str, Path, str]],
    out_path: Path,
    thumb_w: int = 680,
    thumb_h: int = 460,
    cols: int = 4,
    sheet_title: str | None = None,
    *,
    paper_meta: dict[str, str] | None = None,
    vector_pdf_path: Path | None = None,
    scale: int = 2,
    max_workers: int | None = None,
) -> None:
    """Render a crisp HiDPI card-grid overview image (and optional true vector PDF) of extracted figures."""
    if not items:
        return

    norm_items: list[tuple[str, Path, str]] = []
    for item in items:
        if len(item) >= 3:
            norm_items.append((str(item[0]), Path(item[1]), str(item[2] or "")))
        else:
            norm_items.append((str(item[0]), Path(item[1]), ""))

    if _render_vector_overview_pdf(
        norm_items,
        out_path,
        vector_pdf_path,
        thumb_w=thumb_w,
        thumb_h=thumb_h,
        cols=cols,
        sheet_title=sheet_title,
        paper_meta=paper_meta,
        raster_scale=float(max(1, scale)),
        max_workers=max_workers,
    ):
        return

    s = max(1, int(scale))
    thumb_w_s = thumb_w * s
    thumb_h_s = thumb_h * s

    has_captions = any(cap.strip() for _, _, cap in norm_items)
    has_cjk = any(
        re.search(r"[\u4e00-\u9fff]", f"{t} {c}")
        for t, _, c in norm_items
    ) or bool(sheet_title and re.search(r"[\u4e00-\u9fff]", sheet_title))

    effective_cols = max(1, min(cols, len(norm_items)))
    inner_pad = 16 * s
    header_h = (128 if has_captions else 58) * s
    card_w = thumb_w_s + 2 * inner_pad
    card_h = header_h + thumb_h_s + 2 * inner_pad

    title_font = _load_ui_font(28 * s, bold=True, prefer_cjk=has_cjk, serif=True)
    page_font = _load_ui_font(18 * s, bold=False, prefer_cjk=has_cjk, serif=True)
    caption_font = _load_ui_font(21 * s, bold=False, prefer_cjk=has_cjk, serif=True)
    caption_script_font = _load_ui_font(14 * s, bold=False, prefer_cjk=has_cjk, serif=True)
    banner_font = _load_ui_font(36 * s, bold=True, prefer_cjk=has_cjk, serif=True)
    banner_sub_font = _load_ui_font(22 * s, bold=False, prefer_cjk=has_cjk, serif=True)

    bg_color = (243, 245, 248)
    card_bg = (255, 255, 255)
    card_border = (200, 208, 220)
    divider_color = (226, 232, 240)
    accent_color = (37, 99, 235)
    title_color = (0, 0, 0)
    muted_color = (0, 0, 0)
    page_pill_bg = (239, 244, 255)
    page_pill_fg = (30, 64, 175)

    tiles: list[Image.Image] = []
    for raw_title, path, raw_caption in norm_items:
        tile = Image.new("RGB", (card_w, card_h), card_bg)
        draw = ImageDraw.Draw(tile)
        draw.rectangle([0, 0, card_w - 1, 3 * s], fill=accent_color)

        page_tag = ""
        display_title = raw_title
        m_page = _PAGE_TITLE_TAG_RE.match(raw_title)
        if m_page:
            display_title = m_page.group(1).strip()
            page_tag = m_page.group(2).strip()

        text_x = inner_pad
        draw.text((text_x, 13 * s), display_title, fill=title_color, font=title_font)

        if page_tag:
            try:
                pw = int(math.ceil(draw.textlength(page_tag, font=page_font)))
            except Exception:
                pb = draw.textbbox((0, 0), page_tag, font=page_font)
                pw = pb[2] - pb[0]
            pill_w = pw + 18 * s
            pill_h = 24 * s
            pill_x0 = card_w - inner_pad - pill_w
            pill_y0 = 12 * s
            draw.rounded_rectangle(
                [pill_x0, pill_y0, pill_x0 + pill_w, pill_y0 + pill_h],
                radius=10 * s,
                fill=page_pill_bg,
            )
            draw.text((pill_x0 + 9 * s, pill_y0 + 3 * s), page_tag, fill=page_pill_fg, font=page_font)

        if has_captions:
            atoms = _parse_caption_rich_atoms(raw_caption)
            if not atoms:
                atoms = [("text", "(No caption text)")]
            cap_lines = _wrap_rich_atoms(
                draw,
                atoms,
                caption_font,
                caption_script_font,
                max_width=card_w - 2 * inner_pad,
                max_lines=2,
            )
            cap_y = 54 * s
            for cl in cap_lines:
                _draw_rich_line(
                    draw,
                    text_x,
                    cap_y,
                    cl,
                    caption_font,
                    caption_script_font,
                    muted_color,
                    sup_dy=-4.5 * s,
                    sub_dy=7.5 * s,
                )
                cap_y += 30 * s

        draw.line([(inner_pad, header_h - 1), (card_w - inner_pad, header_h - 1)], fill=divider_color, width=s)

        with Image.open(path) as img:
            thumb = _flatten_to_rgb(img, card_bg)
            thumb.thumbnail((thumb_w_s, thumb_h_s), Image.Resampling.LANCZOS)

        paste_x = inner_pad + (thumb_w_s - thumb.width) // 2
        paste_y = header_h + inner_pad + (thumb_h_s - thumb.height) // 2
        tile.paste(thumb, (paste_x, paste_y))

        draw.rectangle([0, 0, card_w - 1, card_h - 1], outline=card_border, width=s)
        tiles.append(tile)

    gap = 24 * s
    outer_pad = 32 * s
    banner_h = (76 * s) if sheet_title else 0
    rows = math.ceil(len(tiles) / effective_cols)
    width = 2 * outer_pad + effective_cols * card_w + (effective_cols - 1) * gap
    height = banner_h + 2 * outer_pad + rows * card_h + (rows - 1) * gap
    canvas = Image.new("RGB", (width, height), bg_color)
    canvas_draw = ImageDraw.Draw(canvas)

    if sheet_title:
        canvas_draw.rectangle([0, 0, width - 1, banner_h - 1], fill=(255, 255, 255))
        canvas_draw.line([(0, banner_h - 1), (width - 1, banner_h - 1)], fill=card_border, width=s)
        canvas_draw.text((outer_pad, 17 * s), sheet_title, fill=title_color, font=banner_font)
        count_label = f"{len(tiles)} figure{'s' if len(tiles) != 1 else ''}"
        try:
            cw = int(math.ceil(canvas_draw.textlength(count_label, font=banner_sub_font)))
        except Exception:
            cb = canvas_draw.textbbox((0, 0), count_label, font=banner_sub_font)
            cw = cb[2] - cb[0]
        canvas_draw.text((width - outer_pad - cw, 23 * s), count_label, fill=muted_color, font=banner_sub_font)

    y_offset = banner_h + outer_pad
    for index, tile in enumerate(tiles):
        row, col = divmod(index, effective_cols)
        x = outer_pad + col * (card_w + gap)
        y = y_offset + row * (card_h + gap)
        canvas_draw.rectangle([x + 2 * s, y + 3 * s, x + card_w + s, y + card_h + 2 * s], fill=(226, 231, 239))
        canvas.paste(tile, (x, y))

    canvas.save(out_path, quality=94, subsampling=0)


def build_figures_overview_sheet(
    figures: list[dict[str, Any]],
    out_path: Path,
    *,
    caption_overrides: dict[str, str] | None = None,
    sheet_title: str = "Figures Overview",
    paper_meta: dict[str, str] | None = None,
    emit_vector_pdf: bool = True,
    max_workers: int | None = None,
) -> str | None:
    """Build 2x HiDPI figures_overview.jpg and native vector figures_overview.pdf in natural figure order."""
    ordered = sorted(
        [f for f in figures if f.get("cropPath") and Path(str(f["cropPath"])).is_file()],
        key=_figure_sort_key,
    )
    if not ordered:
        return None
    overrides = caption_overrides or {}
    items: list[tuple[str, Path, str]] = []
    for fig in ordered:
        label = normalize_label(str(fig.get("label") or "")) or str(fig.get("id") or "Figure")
        page = int(fig.get("pageNumber") or fig.get("captionPageNumber") or 0)
        title = f"{label} (p.{page})" if page > 0 else label
        md_cap = overrides.get(label, "")
        fig_cap = str(fig.get("captionText") or "")
        if md_cap and not _is_garbled_sub_sup_caption(md_cap) and (
            _is_garbled_sub_sup_caption(fig_cap) or len(md_cap) >= len(fig_cap)
        ):
            raw_cap = md_cap
        else:
            raw_cap = fig_cap if (fig_cap and not _is_garbled_sub_sup_caption(fig_cap)) else (md_cap or fig_cap)
        items.append((title, Path(str(fig["cropPath"])), raw_cap))
    pdf_out = out_path.with_suffix(".pdf") if emit_vector_pdf else None
    make_contact_sheet(
        items,
        out_path,
        sheet_title=sheet_title,
        paper_meta=paper_meta,
        vector_pdf_path=pdf_out,
        scale=2,
        max_workers=max_workers,
    )
    return str(out_path.resolve())
