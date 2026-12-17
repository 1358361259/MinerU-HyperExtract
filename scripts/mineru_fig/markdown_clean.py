"""PDF-verified Markdown cleanup: HTML->GFM tables, Nomenclature, hyphenation, equations, headings."""

from __future__ import annotations

import html
import re
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .localize import is_paragraph_like_box
from .models import (
    MD_IMAGE_PATTERN,
    Rect,
    TextBox,
    _is_garbled_sub_sup_caption,
    caption_label,
    normalize_ligatures,
)
from .pdf_io import render_cropped_figure
from .rich_text import _parse_caption_rich_atoms
from .targets import extract_full_pdf_caption_text, targets_from_pdf_text

_UNICODE_TO_LATEX_IN_MATH: dict[str, str] = {
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "ε": r"\varepsilon",
    "ζ": r"\zeta",
    "η": r"\eta",
    "θ": r"\theta",
    "κ": r"\kappa",
    "λ": r"\lambda",
    "μ": r"\mu",
    "ν": r"\nu",
    "ξ": r"\xi",
    "π": r"\pi",
    "ρ": r"\rho",
    "σ": r"\sigma",
    "τ": r"\tau",
    "φ": r"\phi",
    "χ": r"\chi",
    "ψ": r"\psi",
    "ω": r"\omega",
    "Δ": r"\Delta",
    "Ω": r"\Omega",
    "×": r"\times",
    "·": r"\cdot",
    "⋅": r"\cdot",
    "•": r"\cdot",
    "±": r"\pm",
    "≤": r"\le",
    "≥": r"\ge",
    "≈": r"\approx",
    "∞": r"\infty",
    "−": "-",
}

_TABLE_MULTI_UNIT_SUP_RE = re.compile(
    r"(?<![A-Za-z0-9_])(mm|cm|dm|km|μm|µm|nm)([23]|[-−][123])(?![A-Za-z0-9_])"
)
_TABLE_SINGLE_UNIT_SUP_RE = re.compile(
    r"(?<=[(/·⋅•])(?:(m)([23]|[-−][123])|(s)([23]|[-−][123])|(K)([-−][12])|(kg|mol)([-−]1))(?=[)/·⋅•\s]|$)"
)

_NOMENCLATURE_HEADING_RE = re.compile(
    r"^(?:Nomenclature|List\s+of\s+symbols|Symbols)$", re.I
)
_NOMENCLATURE_SUBGROUP_RE = re.compile(
    r"^(?:Greek\s+(?:symbols?|letters?)|Latin\s+(?:symbols?|letters?)|Roman\s+(?:symbols?|letters?)|"
    r"Subscripts?\s*/\s*Superscripts?|Superscripts?\s*/\s*Subscripts?|"
    r"Subscripts?|Superscripts?|Abbreviations?|Acronyms?|"
    r"Dimensionless\s+(?:numbers?|groups?)|Non-?dimensional\s+numbers?|Indices)$",
    re.I,
)
_NOMENCLATURE_PLAIN_GROUP_RE = re.compile(
    r"^(?:Subscripts?\s*/\s*Superscripts?|Superscripts?\s*/\s*Subscripts?|"
    r"Subscripts?|Superscripts?|Abbreviations?|Acronyms?|Indices)$",
    re.I,
)
_POST_NOMENCLATURE_STOP_RE = re.compile(
    r"^(?:CRediT\b|Declaration\s+of\s+competing|Competing\s+interests?\b|"
    r"Conflict(?:s)?\s+of\s+interest|Acknowledg(?:e)?ments?\b|Data\s+availability\b|"
    r"Funding\b|References\b|Appendix\b|\d+(?:\.\d+)*\.?\s+[A-Z])",
    re.I,
)
_NOMENCLATURE_ACCENT_MAP: dict[str, str] = {
    "˙": r"\dot",
    "¯": r"\overline",
    "˜": r"\tilde",
    "ˆ": r"\hat",
    "^": r"\hat",
    "→": r"\vec",
    "¨": r"\ddot",
}
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LEGACY_SYMBOL_GARBLE_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f]|ð[^)\n]{1,16}Þ|¼\s*[A-Za-z0-9½]|½\s*\d|\bi\s+5\s+j\b"
)
_GARBLED_EQ_TAG_RE = re.compile(r"^ð\s*(\d+[a-z]?)\s*Þ$")
_BROKEN_SCI_EXP_RE = re.compile(
    r"(\$\s*[^$\n]{1,60}?\\times\s*1\s*0\s*)\^\s*\{\s*-\s*\}\s*\$\s*0?\s*<sup>\s*-?(\d+)\s*</sup>"
)


def _sanitize_legacy_control_chars(text: str) -> str:
    """Repair common legacy Elsevier PDF control-byte substitutions and strip stray control chars."""
    if not text or not _CTRL_CHAR_RE.search(text):
        return text
    s = re.sub(r"\x03(?=C\b)", "°", text)
    s = re.sub(r"\x04(?=\d)", "-", s)
    s = re.sub(r"\x07(?=\s*\d)", "~", s)
    return _CTRL_CHAR_RE.sub("", s)


def _count_body_prose_words(lines: list[str]) -> int:
    """Count words in running body-prose paragraphs (excludes tables, divs, math blocks, images, and short rows)."""
    total = 0
    in_fence = False
    in_math = False
    in_div = False
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if s.lower().startswith("<div"):
            in_div = True
            continue
        if in_div:
            if s.lower() == "</div>":
                in_div = False
            continue
        if s == "$$":
            in_math = not in_math
            continue
        if in_math or (s.startswith("$$") and s.endswith("$$") and len(s) > 4):
            continue
        if s.startswith(("#", "|", "![", "<table", "<tr", "<td")):
            continue
        # Exclude flattened Nomenclature paragraphs (math/unit-heavy symbol lists with no multi-sentence prose).
        if re.search(r"\$_\s*\{[^}]+\}\$", s) and ". " not in s:
            continue
        math_spans = len(re.findall(r"\$[^$\n]+\$", s))
        unit_parens = len(re.findall(r"\([A-Za-z0-9/·•⋅μ°%\-\^<> ]{1,20}\)", s))
        if (math_spans >= 3 or unit_parens >= 3) and ". " not in s:
            continue
        words = re.findall(r"[A-Za-z]{2,}", s)
        cjk = len(re.findall(r"[\u4e00-\u9fff]", s))
        if len(words) >= 12 or cjk >= 20:
            total += len(words) + cjk
    return total


def _audit_katex_syntax(lines: list[str]) -> list[dict[str, Any]]:
    """Fast local KaTeX syntax gate catching errors that break Markdown math rendering."""
    errors: list[dict[str, Any]] = []
    in_fence = False
    in_display = False
    disp_start = 0
    disp_buf: list[str] = []

    def _check_math_body(body: str, line_no: int) -> None:
        if len(errors) >= 30:
            return
        if _CTRL_CHAR_RE.search(body):
            errors.append({"line": line_no, "issue": "control character inside math", "snippet": body[:100]})
            return
        if re.search(r"(?<!\\)(?:\^_|_\^)", body):
            errors.append({"line": line_no, "issue": "missing group after '^' or '_'", "snippet": body[:100]})
            return
        if re.search(r"(?<!\\)[\^_]\s*\{\s*\}", body):
            errors.append({"line": line_no, "issue": "empty superscript/subscript group", "snippet": body[:100]})
            return
        if re.search(r"(?<!\\)[\^_]\s*$", body.strip()):
            errors.append({"line": line_no, "issue": "trailing bare '^' or '_'", "snippet": body[:100]})
            return
        # Check brace balance ignoring escaped \{ and \}.
        stripped_esc = re.sub(r"\\[{}]", "", body)
        if stripped_esc.count("{") != stripped_esc.count("}"):
            errors.append({"line": line_no, "issue": "unbalanced curly braces in math", "snippet": body[:100]})

    for idx, ln in enumerate(lines):
        if len(errors) >= 30:
            break
        st = ln.strip()
        if st.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if st == "$$":
            if not in_display:
                in_display = True
                disp_start = idx + 1
                disp_buf = []
            else:
                _check_math_body("\n".join(disp_buf), disp_start)
                in_display = False
                disp_buf = []
            continue
        if in_display:
            disp_buf.append(ln)
            continue
        if st.startswith("$$") and st.endswith("$$") and len(st) > 4:
            _check_math_body(st[2:-2], idx + 1)
            continue
        # Remove inline code spans `...` and escaped \$ before scanning inline $...$.
        no_code = re.sub(r"`[^`\n]+`", "", ln)
        no_esc = re.sub(r"\\\$", "", no_code)
        # Check inline math spans $...$
        spans = list(re.finditer(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)", no_esc))
        for m in spans:
            _check_math_body(m.group(1), idx + 1)
        # Check for unmatched single '$' after removing matched spans and '$$'.
        rem = re.sub(r"(?<!\$)\$(?!\$)[^$\n]+?(?<!\$)\$(?!\$)", "", no_esc)
        rem = rem.replace("$$", "")
        single_dollars = list(re.finditer(r"\$", rem))
        if len(single_dollars) % 2 == 1:
            # Allow standalone currency like '$100' when it's the only stray dollar on the line.
            if not (len(single_dollars) == 1 and re.match(r"^\d", rem[single_dollars[0].end() :])):
                errors.append({"line": idx + 1, "issue": "unclosed inline '$' math delimiter", "snippet": st[:100]})
    return errors

_ORPHAN_SUB_RE = re.compile(r"\$_\s*\{\s*([A-Za-z](?:\s*[A-Za-z0-9]){1,10})\s*\}\$")
_HYPHEN_SPACE_PAIR_RE = re.compile(r"\b([A-Za-z]{2,})\s+([a-z]{2,})\b")
_TAG_RE = re.compile(r"\\tag\s*\{([^}]+)\}")
_MULTIROW_MATH_ENV_RE = re.compile(
    r"\\begin\s*\{(?:align\*?|aligned|gather\*?|gathered|eqnarray\*?|flalign\*?|alignat\*?)\}",
    re.I,
)
_REVERSED_TABLE_CAP_RE = re.compile(
    r"^(?P<cap>.+?[.。])\s*(?P<lbl>Table\s+[A-Za-z]?\.?\d+[A-Za-z]?)\s*$",
    re.I,
)
_CHEM_SUB_RE = re.compile(
    r"\b(sCO|CO|NO|SO|CH)\s+([,.)\]]|\b(?:and|or|in|with|is|are|was|were|under|properties)\b)"
)
_COMPLEX_LATEX_RE = re.compile(r"\\(?:frac|sqrt|int|sum|prod|left|right|begin|end)\b")


def extract_pdf_hyphenated_words(pages: dict[int, dict[str, Any]]) -> dict[tuple[str, str], str]:
    """Build verified (left_frag, right_frag) -> joined_word map from PDF line-end hyphens."""
    raw_pairs: dict[tuple[str, str], str] = {}
    pdf_whole_words: set[str] = set()
    pdf_spaced_bigrams: set[tuple[str, str]] = set()
    pdf_inline_hyphenated: set[tuple[str, str]] = set()

    for page in pages.values():
        boxes = sorted(page.get("texts", []), key=lambda b: (b.rect.top, b.rect.left))
        line_end_frag_indices: set[int] = set()
        line_start_frag_indices: set[int] = set()

        # Group boxes into visual horizontal lines to determine each line's true left column margin.
        row_lefts: dict[int, float] = {}
        cur_row: list[int] = []
        cur_cy: float | None = None
        for idx, b in enumerate(boxes):
            cy = b.rect.top + b.rect.height / 2.0
            if cur_row and cur_cy is not None and abs(cy - cur_cy) <= max(4.0, b.rect.height * 0.55):
                cur_row.append(idx)
            else:
                if cur_row:
                    min_l = min(boxes[k].rect.left for k in cur_row)
                    for k in cur_row:
                        row_lefts[k] = min_l
                cur_row = [idx]
                cur_cy = cy
        if cur_row:
            min_l = min(boxes[k].rect.left for k in cur_row)
            for k in cur_row:
                row_lefts[k] = min_l

        for i, box in enumerate(boxes):
            box_txt = normalize_ligatures(box.text)
            m_end = re.search(r"\b([A-Za-z]{2,})[-\u00ad\u2010\u2011]\s*$", box_txt)
            if not m_end:
                continue
            left_frag = m_end.group(1)
            box_col_left = row_lefts.get(i, box.rect.left)
            best_next: TextBox | None = None
            best_next_idx: int | None = None
            best_dy = 1e9
            for j in range(i + 1, len(boxes)):
                cand = boxes[j]
                dy = cand.rect.top - box.rect.top
                if dy <= 1.0:
                    continue
                if dy > max(28.0, box.rect.height * 2.8):
                    break
                if abs(cand.rect.left - box.rect.left) <= max(45.0, box.rect.width * 0.25) or abs(cand.rect.left - box_col_left) <= 24.0:
                    if dy < best_dy:
                        best_dy = dy
                        best_next = cand
                        best_next_idx = j
            if not best_next or best_next_idx is None:
                continue
            m_start = re.match(r"^\s*([a-z]{2,})\b", normalize_ligatures(best_next.text))
            if not m_start:
                continue
            right_frag = m_start.group(1)
            raw_pairs[(left_frag, right_frag)] = f"{left_frag}{right_frag}"
            line_end_frag_indices.add(i)
            line_start_frag_indices.add(best_next_idx)

        for i, box in enumerate(boxes):
            txt = normalize_ligatures(box.text)
            if i in line_end_frag_indices:
                txt = re.sub(r"\b[A-Za-z]{2,}[-\u00ad\u2010\u2011]\s*$", "", txt)
            if i in line_start_frag_indices:
                txt = re.sub(r"^\s*[a-z]{2,}(?=\s|$|[.,;:!?])", "", txt)
            for m_hy in re.finditer(r"\b([A-Za-z]{2,})[-\u2010\u2011]([a-z]{2,})\b", txt):
                pdf_inline_hyphenated.add((m_hy.group(1).lower(), m_hy.group(2).lower()))
            no_hy_txt = re.sub(r"\b[A-Za-z]{2,}[-\u2010\u2011][a-z]{2,}\b", " ", txt)
            for w in re.findall(r"\b[A-Za-z]{2,}\b", no_hy_txt):
                pdf_whole_words.add(w.lower())
            for m_bg in re.finditer(r"(?=\b([A-Za-z]{2,})\s+([a-z]{2,})\b)", no_hy_txt):
                pdf_spaced_bigrams.add((m_bg.group(1).lower(), m_bg.group(2).lower()))

    verified: dict[tuple[str, str], str] = {}
    for (left_frag, right_frag), joined in raw_pairs.items():
        l_low = left_frag.lower()
        r_low = right_frag.lower()
        j_low = joined.lower()
        if (l_low, r_low) in pdf_spaced_bigrams:
            continue
        if (l_low, r_low) in pdf_inline_hyphenated and j_low not in pdf_whole_words:
            continue
        if l_low in pdf_whole_words and r_low in pdf_whole_words and j_low not in pdf_whole_words:
            continue
        verified[(left_frag, right_frag)] = joined
    return verified


def _normalize_inline_math_expr_for_markdown(expr: str) -> str:
    """Replace bare Unicode Greek/math symbols inside $...$ with standard LaTeX commands."""
    s = expr.strip()
    if not s:
        return s
    out: list[str] = []
    for idx, ch in enumerate(s):
        cmd = _UNICODE_TO_LATEX_IN_MATH.get(ch)
        if cmd:
            out.append(cmd)
            if cmd.startswith("\\") and idx + 1 < len(s) and s[idx + 1].isalpha():
                out.append(" ")
        else:
            out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _repair_table_unit_superscripts(text: str) -> tuple[str, int]:
    """Repair dropped SI unit superscripts inside table cells without touching model/chemical tokens."""
    if not text:
        return text, 0
    count = 0

    def _fmt_sup(unit: str, exp: str) -> str:
        nonlocal count
        count += 1
        clean_exp = exp.replace("−", "-")
        return f"{unit}$^{{{clean_exp}}}$" if len(clean_exp) > 1 else f"{unit}$^{clean_exp}$"

    def _single_repl(mm: re.Match[str]) -> str:
        for gi in (1, 3, 5, 7):
            if mm.group(gi):
                return _fmt_sup(mm.group(gi), mm.group(gi + 1))
        return mm.group(0)

    segments = re.split(r"(\$[^$\n]+\$|`[^`\n]+`|<[^>]+>)", text)
    out: list[str] = []
    for idx, seg in enumerate(segments):
        if idx % 2 == 1:
            out.append(seg)
            continue
        seg = _TABLE_MULTI_UNIT_SUP_RE.sub(lambda mm: _fmt_sup(mm.group(1), mm.group(2)), seg)
        seg = _TABLE_SINGLE_UNIT_SUP_RE.sub(_single_repl, seg)
        out.append(seg)
    return "".join(out), count


def _normalize_cell_math_for_markdown(text: str) -> str:
    """Normalize inline $...$ and dropped SI unit superscripts inside a Markdown table cell."""
    s = html.unescape(text or "")
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
    s = re.sub(r"\$([^$\n]+)\$", lambda mm: f"${_normalize_inline_math_expr_for_markdown(mm.group(1))}$", s)
    s, _ = _repair_table_unit_superscripts(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.replace("|", r"\|")


def _inline_math_to_html(expr: str) -> str:
    """Convert simple inline LaTeX math inside a retained HTML table cell into native HTML tags."""
    if _COMPLEX_LATEX_RE.search(expr):
        return f"${expr}$"
    atoms = _parse_caption_rich_atoms(f"${expr}$")
    parts: list[str] = []
    for kind, val in atoms:
        if kind == "text":
            parts.append(html.escape(str(val)))
        elif kind == "overbar":
            parts.append(f'<span style="text-decoration:overline">{html.escape(str(val))}</span>')
        elif kind == "sub":
            parts.append(f"<sub>{html.escape(str(val))}</sub>")
        elif kind == "sup":
            parts.append(f"<sup>{html.escape(str(val))}</sup>")
        elif kind == "subsup":
            sub_s, sup_s = val
            parts.append(f"<sub>{html.escape(sub_s)}</sub><sup>{html.escape(sup_s)}</sup>")
    return "".join(parts)


class _SimpleHTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.rows: list[list[dict[str, Any]]] = []
        self._curr_row: list[dict[str, Any]] | None = None
        self._curr_cell: dict[str, Any] | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "tr":
            self._curr_row = []
        elif t in ("td", "th"):
            if self._curr_row is None:
                self._curr_row = []
            try:
                colspan = max(1, int(attr_map.get("colspan") or "1"))
            except ValueError:
                colspan = 1
            try:
                rowspan = max(1, int(attr_map.get("rowspan") or "1"))
            except ValueError:
                rowspan = 1
            self._curr_cell = {
                "is_header": t == "th",
                "colspan": colspan,
                "rowspan": rowspan,
                "text": "",
            }
            self._buf = []
        elif self._curr_cell is not None and t in ("sub", "sup", "br", "i", "b", "em", "strong"):
            self._buf.append(f"<{t}>")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._curr_cell is not None:
            self._curr_cell["text"] = "".join(self._buf)
            if self._curr_row is not None:
                self._curr_row.append(self._curr_cell)
            self._curr_cell = None
            self._buf = []
        elif t == "tr" and self._curr_row is not None:
            if self._curr_row:
                self.rows.append(self._curr_row)
            self._curr_row = None
        elif self._curr_cell is not None and t in ("sub", "sup", "i", "b", "em", "strong"):
            self._buf.append(f"</{t}>")

    def handle_data(self, data: str) -> None:
        if self._curr_cell is not None:
            self._buf.append(data)

    def handle_entityref(self, name: str) -> None:
        if self._curr_cell is not None:
            self._buf.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._curr_cell is not None:
            self._buf.append(f"&#{name};")


def _convert_html_table_line(table_html: str) -> tuple[str, str]:
    """Convert an HTML <table> block to a GFM Markdown pipe table when rowspan-free."""
    parser = _SimpleHTMLTableParser()
    try:
        parser.feed(table_html)
        parser.close()
    except Exception:
        return table_html, "unchanged"
    rows = parser.rows
    if not rows:
        return table_html, "unchanged"

    has_rowspan = any(cell["rowspan"] > 1 for row in rows for cell in row)
    has_img = bool(re.search(r"<img\b", table_html, re.I))
    if has_rowspan or has_img:
        if "$" not in table_html:
            return table_html, "unchanged"
        converted_html = re.sub(
            r"\$([^$\n]+)\$",
            lambda mm: _inline_math_to_html(mm.group(1)),
            table_html,
        )
        return converted_html, "html-math-rendered"

    num_cols = max(sum(cell["colspan"] for cell in row) for row in rows)
    if num_cols <= 0:
        return table_html, "unchanged"

    expanded_rows: list[list[str]] = []
    row0_mixed_colspan = (
        any(c["colspan"] > 1 for c in rows[0])
        and any(c["colspan"] == 1 and c["text"].strip() for c in rows[0])
        and not all(c["is_header"] for c in rows[0])
    )
    for row in rows:
        out_row: list[str] = []
        for cell in row:
            cell_txt = _normalize_cell_math_for_markdown(cell["text"])
            if cell["colspan"] > 1 and cell_txt and not cell_txt.startswith("**") and "$" not in cell_txt:
                cell_txt = f"**{cell_txt}**"
            out_row.append(cell_txt)
            for _ in range(cell["colspan"] - 1):
                out_row.append("")
        while len(out_row) < num_cols:
            out_row.append("")
        expanded_rows.append(out_row[:num_cols])

    def _fmt_row(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    sep = "| " + " | ".join(":---" for _ in range(num_cols)) + " |"
    md_lines: list[str] = []
    if row0_mixed_colspan:
        md_lines.append(_fmt_row(["" for _ in range(num_cols)]))
        md_lines.append(sep)
        for r in expanded_rows:
            md_lines.append(_fmt_row(r))
    else:
        md_lines.append(_fmt_row(expanded_rows[0]))
        md_lines.append(sep)
        for r in expanded_rows[1:]:
            md_lines.append(_fmt_row(r))
    return "\n".join(md_lines), "markdown-table"


def _locate_and_crop_missing_equation(
    eq_tag: str,
    pages: dict[int, dict[str, Any]],
    pdf_path: Path | None,
    crop_dir: Path | None,
    poppler_bin: Path | None = None,
    render_backend: str = "auto",
) -> dict[str, Any]:
    """Locate an omitted equation tag (e.g. '(30)') in the source PDF and crop its strip at 300 DPI."""
    exact_tag = f"({eq_tag})"
    tag_pat = re.compile(rf"(?:^|\s)\({re.escape(eq_tag)}\)\s*$")
    hit_page_num: int | None = None
    hit_box: TextBox | None = None

    for page_num in sorted(pages):
        page = pages[page_num]
        page_w = float(page.get("width") or 1.0)
        for box in page.get("texts", []):
            txt = re.sub(r"\s+", " ", box.text).strip()
            if txt == exact_tag and box.rect.right >= page_w * 0.42:
                hit_page_num = page_num
                hit_box = box
                break
        if hit_box is not None:
            break

    if hit_box is None:
        for page_num in sorted(pages):
            page = pages[page_num]
            page_w = float(page.get("width") or 1.0)
            for box in page.get("texts", []):
                txt = re.sub(r"\s+", " ", box.text).strip()
                if (
                    tag_pat.search(txt)
                    and not re.search(r"\bEqs?\.|\bEquation", txt, re.I)
                    and box.rect.right >= page_w * 0.55
                ):
                    hit_page_num = page_num
                    hit_box = box
                    break
            if hit_box is not None:
                break

    if hit_page_num is None or hit_box is None:
        return {}

    page = pages[hit_page_num]
    page_w = float(page["width"])
    page_h = float(page["height"])
    # Restrict horizontal search to the tag's column on two-column pages (avoids bleeding into adjacent column).
    col_left, col_right = 0.0, page_w
    if hit_box.rect.right <= page_w * 0.52:
        col_right = page_w * 0.52
    elif hit_box.rect.left >= page_w * 0.48:
        # Could be right column of a 2-col layout OR right margin of a full-width equation;
        # check if left half has prose overlapping this vertical band.
        left_prose = sum(
            1
            for b in page.get("texts", [])
            if b.rect.right <= page_w * 0.50
            and abs(b.rect.top - hit_box.rect.top) <= 45.0
            and is_paragraph_like_box(b, Rect(0.0, 0.0, page_w * 0.5, page_h))
        )
        if left_prose >= 2:
            col_left = page_w * 0.48

    col_rect = Rect(col_left, 0.0, col_right - col_left, page_h)
    band_top = max(0.0, hit_box.rect.top - 58.0)
    band_bottom = min(page_h, hit_box.rect.bottom + 58.0)

    eq_boxes: list[TextBox] = [hit_box]
    for box in page.get("texts", []):
        if box is hit_box:
            continue
        if box.rect.right < col_left or box.rect.left > col_right:
            continue
        if box.rect.bottom < band_top or box.rect.top > band_bottom:
            continue
        txt = re.sub(r"\s+", " ", box.text).strip()
        if not txt:
            continue
        if is_paragraph_like_box(box, col_rect) and (
            box.rect.bottom < hit_box.rect.top - 8.0 or box.rect.top > hit_box.rect.bottom + 8.0
        ):
            if box.rect.bottom < hit_box.rect.top:
                band_top = max(band_top, box.rect.bottom + 2.0)
            else:
                band_bottom = min(band_bottom, box.rect.top - 2.0)
            continue
        eq_boxes.append(box)

    eq_boxes = [b for b in eq_boxes if b.rect.bottom >= band_top and b.rect.top <= band_bottom]
    min_left = min(b.rect.left for b in eq_boxes)
    max_right = max(b.rect.right for b in eq_boxes)
    min_top = min(b.rect.top for b in eq_boxes)
    max_bottom = max(b.rect.bottom for b in eq_boxes)

    rect = Rect(
        left=max(col_left, min_left - 20.0),
        top=max(band_top, min_top - 16.0),
        width=max(20.0, min(col_right, max_right + 20.0) - max(col_left, min_left - 20.0)),
        height=max(20.0, min(band_bottom, max_bottom + 16.0) - max(band_top, min_top - 16.0)),
    )
    snippet = " ".join(
        re.sub(r"\s+", " ", b.text).strip()
        for b in sorted(eq_boxes, key=lambda b: (round(b.rect.top / 8), b.rect.left))
        if b.text.strip()
    )[:300]

    info: dict[str, Any] = {
        "pageNumber": hit_page_num,
        "pdfTextSnippet": snippet,
    }
    if pdf_path and pdf_path.is_file() and crop_dir:
        try:
            crop_dir.mkdir(parents=True, exist_ok=True)
            safe_tag = re.sub(r"[^A-Za-z0-9]+", "", eq_tag) or "eq"
            eq_crop_path = crop_dir / f"missing_eq_{safe_tag}_p{hit_page_num}.png"
            img, _ = render_cropped_figure(
                pdf_path,
                hit_page_num,
                rect,
                page,
                dpi=300,
                margin_px=16,
                poppler_bin=poppler_bin,
                backend=render_backend,
            )
            img.save(eq_crop_path)
            info["cropPath"] = str(eq_crop_path.resolve())
        except Exception:
            pass
    return info


def extract_pdf_dashed_numeric_ranges(pages: dict[int, dict[str, Any]]) -> dict[tuple[str, str], str]:
    """Extract PDF-verified ascending dashed numeric ranges that never appear space-separated in PDF."""
    pdf_blob = " ".join(
        re.sub(r"\s+", " ", box.text).strip()
        for page in pages.values()
        for box in page.get("texts", [])
        if box.text.strip()
    )
    if not pdf_blob:
        return {}
    dashed: dict[tuple[str, str], str] = {}
    for a, sep, b in re.findall(
        r"\b(\d+(?:\.\d+)?)\s*([\u2013\u2014\-])\s*(\d+(?:\.\d+)?)\b", pdf_blob
    ):
        try:
            if float(a) < float(b):
                dashed.setdefault((a, b), sep)
        except ValueError:
            continue
    if not dashed:
        return {}
    spaced = set(re.findall(r"(?=\b(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\b)", pdf_blob))
    return {k: v for k, v in dashed.items() if k not in spaced}


def _format_nomenclature_symbol(
    left_boxes: list[TextBox],
    desc_text: str,
    raw_section_text: str,
    *,
    plain_group: bool = False,
) -> str:
    """Format PDF left-column symbol boxes into clean Markdown/LaTeX."""
    ordered = sorted(left_boxes, key=lambda b: (b.rect.left, b.rect.top))
    if not ordered:
        return ""
    if plain_group:
        out: list[str] = []
        prev_r: float | None = None
        for b in ordered:
            t = re.sub(r"\s+", " ", b.text).strip()
            if not t:
                continue
            if out and prev_r is not None and (b.rect.left - prev_r) > 2.0:
                out.append(" ")
            out.append(t)
            prev_r = b.rect.right
        return "".join(out).replace("|", r"\|").strip()

    accent_boxes: list[TextBox] = []
    main_boxes: list[TextBox] = []
    for b in ordered:
        t = b.text.strip()
        if t in _NOMENCLATURE_ACCENT_MAP:
            accent_boxes.append(b)
        elif t:
            main_boxes.append(b)
    if not main_boxes:
        return "".join(b.text.strip() for b in ordered).replace("|", r"\|")

    base_h = max(b.rect.height for b in main_boxes)
    tall_boxes = [b for b in main_boxes if b.rect.height >= base_h * 0.88] or main_boxes
    base_top = min(b.rect.top for b in tall_boxes)
    base_center_y = sum(b.rect.top + b.rect.height / 2.0 for b in tall_boxes) / len(tall_boxes)

    accents_by_idx: dict[int, str] = {}
    for ab in accent_boxes:
        acx = ab.rect.left + ab.rect.width / 2.0
        best_i = min(
            range(len(main_boxes)),
            key=lambda idx: abs((main_boxes[idx].rect.left + main_boxes[idx].rect.width / 2.0) - acx),
        )
        accents_by_idx[best_i] = _NOMENCLATURE_ACCENT_MAP[ab.text.strip()]

    parts: list[str] = []
    has_base = False
    for idx, b in enumerate(main_boxes):
        raw_t = _CTRL_CHAR_RE.sub("", re.sub(r"\s+", " ", b.text)).strip()
        if not raw_t:
            continue
        latex_t = _normalize_inline_math_expr_for_markdown(raw_t).strip()
        if not latex_t:
            continue
        is_small = len(main_boxes) > 1 and b.rect.height < base_h * 0.88
        b_center_y = b.rect.top + b.rect.height / 2.0
        if has_base and is_small and b.rect.top >= base_top + 2.5:
            sub_val = f"\\mathrm{{{latex_t}}}" if (len(latex_t) >= 2 and latex_t.isalpha()) else latex_t
            parts.append(f"_{{{sub_val}}}")
        elif has_base and is_small and b_center_y <= base_center_y - 2.0:
            parts.append(f"^{{{latex_t}}}")
        else:
            macro = accents_by_idx.get(idx)
            token = f"{macro}{{{latex_t}}}" if macro else latex_t
            if parts and parts[-1].startswith("\\") and token and token[0].isalpha():
                parts.append(" ")
            parts.append(token)
            has_base = True

    expr = "".join(parts).strip()
    # Guard against invalid KaTeX tokens (bare '^' or '_' without a braced operand).
    expr = re.sub(r"([A-Za-z])\^(?=_|\s|$)", r"\\hat{\1}", expr)
    expr = re.sub(r"[\^_]\s*\{\s*\}", "", expr).strip()
    if not expr or re.search(r"[\^_]$", expr):
        plain_fallback = _CTRL_CHAR_RE.sub("", "".join(b.text.strip() for b in ordered)).strip()
        return plain_fallback.replace("|", r"\|")

    if (
        raw_section_text
        and desc_text
        and re.fullmatch(r"[A-Za-z](?:_\{[^}]+\})?", expr)
        and not any(k in expr for k in (r"\overline", r"\bar", r"\dot", r"\tilde", r"\hat", r"\vec"))
    ):
        base_letter = expr[0]
        desc_words = [w for w in re.findall(r"[A-Za-z0-9-]+", desc_text) if len(w) >= 3][:3]
        if len(desc_words) >= 2:
            desc_pat = r"\s+".join(re.escape(w) for w in desc_words[:2])
            m_acc = re.search(
                rf"\\(overline|bar|dot|tilde|hat|vec)\s*\{{+\s*{re.escape(base_letter)}\s*\}}+\s*\$(?:[^$]{{0,15}}){desc_pat}",
                raw_section_text,
                re.I,
            )
            if m_acc:
                acc_cmd = m_acc.group(1)
                expr = f"\\{acc_cmd}{{{base_letter}}}" + expr[1:]

    return f"${expr}$".replace("|", r"\|")


def _format_nomenclature_desc(right_boxes: list[TextBox]) -> str:
    """Format PDF right-column description boxes with clean units and superscripts."""
    ordered = sorted(right_boxes, key=lambda b: (b.rect.left, b.rect.top))
    if not ordered:
        return ""
    base_h = max(b.rect.height for b in ordered)
    tall = [b for b in ordered if b.rect.height >= base_h * 0.88] or ordered
    base_center_y = sum(b.rect.top + b.rect.height / 2.0 for b in tall) / len(tall)

    tokens: list[tuple[str, str, TextBox]] = []
    for b in ordered:
        txt = _CTRL_CHAR_RE.sub("", re.sub(r"\s+", " ", b.text)).strip()
        if not txt:
            continue
        is_small = b.rect.height < base_h * 0.88
        b_center_y = b.rect.top + b.rect.height / 2.0
        if is_small and b_center_y <= base_center_y - 2.0:
            kind = "sup"
        elif is_small and b_center_y >= base_center_y + 2.5:
            kind = "sub"
        else:
            kind = "text"
        tokens.append((kind, txt, b))

    merged: list[tuple[str, str, TextBox, TextBox]] = []
    for kind, txt, b in tokens:
        if kind in ("sup", "sub") and merged and merged[-1][0] == kind:
            prev_k, prev_t, first_b, _ = merged[-1]
            merged[-1] = (prev_k, prev_t + txt, first_b, b)
        else:
            merged.append((kind, txt, b, b))

    out: list[str] = []
    prev_end_box: TextBox | None = None
    prev_str = ""
    for kind, txt, first_b, last_b in merged:
        if kind == "sup":
            clean_sup = _CTRL_CHAR_RE.sub("", txt.replace("−", "-").replace("–", "-")).strip()
            if not clean_sup:
                continue
            piece = f"$^{{{clean_sup}}}$" if len(clean_sup) > 1 else f"$^{clean_sup}$"
            out.append(piece)
            prev_end_box = last_b
            prev_str = piece
            continue
        if kind == "sub":
            clean_sub = _CTRL_CHAR_RE.sub("", txt).strip()
            if not clean_sub:
                continue
            piece = f"$_{{{clean_sub}}}$" if len(clean_sub) > 1 else f"$_{clean_sub}$"
            out.append(piece)
            prev_end_box = last_b
            prev_str = piece
            continue

        norm_txt = txt.replace("•", "·").replace("⋅", "·")
        need_space = False
        if out and prev_end_box is not None:
            gap = first_b.rect.left - prev_end_box.rect.right
            no_space_before = norm_txt.startswith((")", "]", ",", ".", ";", ":", "/", "·"))
            no_space_after = prev_str.endswith(("(", "[", "/", "·", "-", "−"))
            if not no_space_before and not no_space_after and gap > 1.8:
                need_space = True
        if need_space:
            out.append(" ")
        out.append(norm_txt)
        prev_end_box = last_b
        prev_str = norm_txt

    res = re.sub(r"\s+", " ", "".join(out)).strip()
    res = re.sub(r"\s+([),.;:])", r"\1", res)
    res = re.sub(r"([(])\s+", r"\1", res)
    return res.replace("|", r"\|")


def _extract_pdf_nomenclature_groups(
    pages: dict[int, dict[str, Any]],
    *,
    next_md_heading: str = "",
    raw_section_text: str = "",
) -> list[dict[str, Any]]:
    """Extract structured Nomenclature groups directly from PDF geometry (supports multi-page & sidebars)."""

    def _is_ignored_box(page: dict[str, Any], b: TextBox, ln_rects: set[Rect]) -> bool:
        if b.rect in ln_rects:
            return True
        hdr_bot = float(page.get("header_bottom") or 0.0)
        ftr_top = float(page.get("footer_top") or float(page.get("height") or 1e9))
        if hdr_bot > 0.0 and b.rect.bottom <= hdr_bot + 1.0:
            return True
        if b.rect.top >= ftr_top - 1.0:
            return True
        return False

    start_page_num: int | None = None
    heading_box: TextBox | None = None
    for pnum in sorted(pages):
        pg = pages[pnum]
        ln_rects = set(pg.get("line_numbers", []))
        for b in sorted(pg.get("texts", []), key=lambda x: (x.rect.top, x.rect.left)):
            if _is_ignored_box(pg, b, ln_rects):
                continue
            t = re.sub(r"\s+", " ", b.text).strip()
            if _NOMENCLATURE_HEADING_RE.fullmatch(t):
                start_page_num = pnum
                heading_box = b
                break
        if heading_box is not None:
            break
    if start_page_num is None or heading_box is None:
        return []

    def _page_columns(page: dict[str, Any]) -> list[tuple[float, float]]:
        pw = float(page.get("width") or 600.0)
        mid = pw * 0.495
        ln_rects = set(page.get("line_numbers", []))
        non_furn = [
            b
            for b in page.get("texts", [])
            if not _is_ignored_box(page, b, ln_rects) and b.rect.width < pw * 0.55
        ]
        left_n = sum(1 for b in non_furn if b.rect.right <= pw * 0.52)
        right_n = sum(1 for b in non_furn if b.rect.left >= pw * 0.48)
        if pw >= 480.0 and left_n >= 8 and right_n >= 8:
            return [(0.0, mid), (mid - 8.0, pw)]
        return [(0.0, pw)]

    slices: list[tuple[int, float, float, float, float | None]] = []
    start_cols = _page_columns(pages[start_page_num])
    h_cx = heading_box.rect.left + heading_box.rect.width / 2.0
    start_col_idx = 0
    for ci, (cmin, cmax) in enumerate(start_cols):
        if cmin <= h_cx <= cmax:
            start_col_idx = ci
            break
    slices.append(
        (
            start_page_num,
            start_cols[start_col_idx][0],
            start_cols[start_col_idx][1],
            heading_box.rect.bottom - 1.0,
            heading_box.rect.left,
        )
    )
    for ci in range(start_col_idx + 1, len(start_cols)):
        slices.append((start_page_num, start_cols[ci][0], start_cols[ci][1], 0.0, None))
    # Support Nomenclature spanning across up to 3 pages until a post-Nomenclature stop heading.
    for extra_p in range(start_page_num + 1, start_page_num + 3):
        if extra_p not in pages:
            break
        for cmin, cmax in _page_columns(pages[extra_p]):
            slices.append((extra_p, cmin, cmax, 0.0, None))

    groups: list[dict[str, Any]] = [{"title": None, "entries": []}]
    next_head_prefix = re.sub(r"\s+", " ", next_md_heading).strip().lower()[:24]
    stopped = False
    raw_garble_hits = 0

    for slice_idx, (pnum, cmin, cmax, y_start, explicit_col_left) in enumerate(slices):
        if stopped:
            break
        has_more_cols_same_page = any(
            s_pnum == pnum for s_pnum, *_ in slices[slice_idx + 1 :]
        )
        page = pages[pnum]
        ph = float(page.get("height") or 800.0)
        hdr_bot = float(page.get("header_bottom") or 0.0)
        ftr_top = float(page.get("footer_top") or (ph * 0.945))
        ln_rects = set(page.get("line_numbers", []))
        y_top_min = y_start if y_start > 0 else max(hdr_bot + 1.0, ph * 0.045)
        y_bot_max = min(ftr_top, ph * 0.945)
        col_boxes = [
            b
            for b in page.get("texts", [])
            if not _is_ignored_box(page, b, ln_rects)
            and b.rect.left >= cmin - 2.0
            and b.rect.left < cmax
            and b.rect.top >= y_top_min
            and b.rect.top < y_bot_max
            and b.text.strip()
        ]
        if not col_boxes:
            if slice_idx > 0:
                break
            continue

        heights = sorted(b.rect.height for b in col_boxes if len(b.text.strip()) >= 2)
        median_h = heights[len(heights) // 2] if heights else 14.0
        primary = [b for b in col_boxes if b.rect.height >= median_h * 0.82 or b.rect.width >= 18.0]
        satellites = [b for b in col_boxes if b not in primary]
        if not primary:
            primary = col_boxes
            satellites = []

        rows: list[list[TextBox]] = []
        row_tops: list[float] = []
        for b in sorted(primary, key=lambda x: (x.rect.top, x.rect.left)):
            if rows and abs(b.rect.top - row_tops[-1]) <= max(4.5, median_h * 0.38):
                rows[-1].append(b)
            else:
                rows.append([b])
                row_tops.append(b.rect.top)

        row_centers = [
            sum(x.rect.top + x.rect.height / 2.0 for x in r) / len(r) for r in rows
        ]
        for sb in satellites:
            sc = sb.rect.top + sb.rect.height / 2.0
            best_ri = min(range(len(rows)), key=lambda ri: abs(row_centers[ri] - sc))
            if abs(row_centers[best_ri] - sc) <= max(10.0, median_h * 0.72):
                rows[best_ri].append(sb)
            else:
                rows.append([sb])
                row_tops.append(sb.rect.top)
                row_centers.append(sc)

        row_order = sorted(range(len(rows)), key=lambda ri: row_tops[ri])
        ordered_rows = [sorted(rows[ri], key=lambda b: b.rect.left) for ri in row_order]

        col_left = (
            explicit_col_left
            if explicit_col_left is not None
            else min(r[0].rect.left for r in ordered_rows[:6])
        )

        desc_candidates: list[float] = []
        for r in ordered_rows[:18]:
            row_txt = " ".join(b.text.strip() for b in r)
            if _POST_NOMENCLATURE_STOP_RE.match(row_txt):
                break
            if r[0].rect.left > col_left + 16.0:
                continue
            for b in r[1:]:
                if col_left + 22.0 <= b.rect.left <= col_left + 190.0:
                    if (b.rect.left - r[0].rect.right) >= 8.0:
                        desc_candidates.append(b.rect.left)
                        break

        best_cluster: list[float] = []
        for cx in desc_candidates:
            cluster = [x for x in desc_candidates if abs(x - cx) <= 6.0]
            if len(cluster) > len(best_cluster):
                best_cluster = cluster
        min_needed = 3 if slice_idx == 0 else 2
        if len(best_cluster) < min_needed:
            if slice_idx > 0:
                break
            return []
        best_cluster.sort()
        desc_left = best_cluster[len(best_cluster) // 2]

        for r in ordered_rows:
            full_row_txt = re.sub(r"\s+", " ", " ".join(b.text.strip() for b in r)).strip()
            if _POST_NOMENCLATURE_STOP_RE.match(full_row_txt):
                stopped = True
                break
            if next_head_prefix and full_row_txt.lower().startswith(next_head_prefix):
                stopped = True
                break

            left_boxes = [b for b in r if b.rect.left < desc_left - 8.0]
            right_boxes = [b for b in r if b.rect.left >= desc_left - 8.0]

            if left_boxes and not right_boxes:
                left_txt = re.sub(r"\s+", " ", " ".join(b.text.strip() for b in left_boxes)).strip()
                if _NOMENCLATURE_SUBGROUP_RE.fullmatch(left_txt):
                    groups.append({"title": left_txt, "entries": []})
                    continue
                if any(len(g["entries"]) > 0 for g in groups):
                    if not has_more_cols_same_page:
                        stopped = True
                    break
                continue

            if any(
                b.rect.left <= col_left + 20.0 and b.rect.right > desc_left + 35.0
                for b in left_boxes
            ):
                if not has_more_cols_same_page:
                    stopped = True
                break

            if left_boxes and right_boxes:
                raw_row_joined = " ".join(b.text for b in left_boxes + right_boxes)
                if _LEGACY_SYMBOL_GARBLE_RE.search(raw_row_joined):
                    raw_garble_hits += 1
                cur_title = groups[-1]["title"] or ""
                is_plain = bool(cur_title and _NOMENCLATURE_PLAIN_GROUP_RE.fullmatch(cur_title))
                desc_md = _format_nomenclature_desc(right_boxes)
                sym_md = _format_nomenclature_symbol(
                    left_boxes, desc_md, raw_section_text, plain_group=is_plain
                )
                if sym_md and desc_md:
                    groups[-1]["entries"].append([sym_md, desc_md])
            elif right_boxes and not left_boxes and groups[-1]["entries"]:
                raw_cont_joined = " ".join(b.text for b in right_boxes)
                if _LEGACY_SYMBOL_GARBLE_RE.search(raw_cont_joined):
                    raw_garble_hits += 1
                cont_desc = _format_nomenclature_desc(right_boxes)
                if cont_desc:
                    prev_desc = groups[-1]["entries"][-1][1]
                    if prev_desc.endswith("-") and cont_desc[0].islower():
                        groups[-1]["entries"][-1][1] = prev_desc[:-1] + cont_desc
                    else:
                        groups[-1]["entries"][-1][1] = f"{prev_desc} {cont_desc}".strip()

    nonempty = [g for g in groups if g["entries"]]
    total_rows = sum(len(g["entries"]) for g in nonempty)
    if raw_garble_hits >= 2 and total_rows > 0 and (raw_garble_hits / total_rows) >= 0.10:
        # PDF text layer uses legacy non-Unicode math/symbol fonts; abort PDF-text overwrite.
        return []
    return nonempty


def _is_nomenclature_prose_break(line: str) -> bool:
    """True when a line is normal running body prose rather than a Nomenclature entry."""
    s = line.strip()
    if not s or s.startswith(("#", "|", "<", "-", "*", "$")):
        return False
    if _NOMENCLATURE_SUBGROUP_RE.fullmatch(s):
        return False
    if re.search(r"\$_\s*\{[^}]+\}\$", s):
        return False
    math_spans = len(re.findall(r"\$[^$\n]+\$", s))
    unit_parens = len(re.findall(r"\([A-Za-z0-9/·•⋅μ°%\-\^<> ]{1,20}\)", s))
    if math_spans >= 3 or unit_parens >= 3:
        return False
    # Never misclassify short 'Sym  description' two-space-separated rows as prose.
    if re.match(r"^[A-Za-z0-9_\\^]{1,6}\s{2,}\S", s):
        return False
    words = s.split()
    # Lowercase multi-letter start with >= 8 words is an unmistakable continuation sentence (e.g. 'of He and ...').
    if re.match(r"^[a-z]{2,}\b", s) and len(words) >= 8:
        return True
    # Multi-sentence or long prose paragraph.
    if len(s) >= 110 and len(words) >= 16 and (". " in s or s.endswith(".")):
        return True
    return False


def _is_vlm_nomenclature_div_content(inner_lines: list[str]) -> bool:
    """True when a <div class="mineru-algorithm"> block holds Nomenclature entries (e.g. split 2nd column)."""
    nonblank = [ln.strip() for ln in inner_lines if ln.strip()]
    if len(nonblank) < 4:
        return False
    if any(_NOMENCLATURE_SUBGROUP_RE.fullmatch(s) for s in nonblank):
        return True
    entry_like = 0
    for s in nonblank:
        if (
            re.match(r"^\$[^$\n]{1,36}\$\s+\S", s)
            or re.match(r"^[A-Za-z][A-Za-z0-9,._-]{0,6}\s+[a-zA-Z(“\"‘]", s)
            or re.match(r"^[–\-*]\s+[a-z]", s)
        ):
            entry_like += 1
    return entry_like >= max(4, int(len(nonblank) * 0.6))


def _format_vlm_nomenclature_desc(desc: str) -> str:
    """Normalize inline spacing and superscripts in VLM-extracted Nomenclature descriptions."""
    s = _sanitize_legacy_control_chars(desc).strip()
    s = re.sub(r"\(\s*\$([^$\n]+)\$\s*\)", r"($\1$)", s)
    s = re.sub(r"\s{2,}", " ", s)
    s = s.replace("mol⁻¹", "mol$^{-1}$").replace("m³", "m$^3$").replace("m⁶", "m$^6$").replace("mole²", "mole$^2$")
    return s.replace("|", r"\|").strip()


def _parse_vlm_nomenclature_groups(raw_lines: list[str]) -> list[dict[str, Any]]:
    """Parse MinerU VLM Nomenclature lines (including split multi-entry lines) into clean GFM table groups."""
    expanded: list[str] = []
    # Split concatenated entries like '... $B_{ii} = B$ $B_{ij}$  second virial...' where a pure symbol $...$
    # (without '=' / '\neq' / '/') is followed by 2+ spaces and a description word.
    split_re = re.compile(
        r"(?<=\S)\s+(\$(?:[^$=\n/]|\\(?:bar|overline|hat|dot|tilde|vec|Delta|Omega|varepsilon|theta|lambda|mu|pi|rho|sigma|psi|mathrm|text))+\$)(?=\s{2,}[A-Za-z“\"‘'(])"
    )
    for ln in raw_lines:
        st = ln.strip()
        if not st or st.lower().startswith("<div") or st.lower() == "</div>":
            continue
        # Insert newline before each mid-line entry symbol that does not contain '=', '\neq', or '/'.
        def _split_entry(mm: re.Match[str]) -> str:
            if st[: mm.start()].rstrip().endswith(","):
                return mm.group(0)
            sym_tok = mm.group(1)
            if any(bad in sym_tok for bad in ("=", r"\neq", "/", "+")) or len(sym_tok) > 36:
                return mm.group(0)
            return "\n" + sym_tok

        piece = split_re.sub(_split_entry, st)
        for sub in piece.splitlines():
            sub_s = sub.strip()
            if sub_s:
                expanded.append(sub_s)

    groups: list[dict[str, Any]] = [{"title": None, "entries": []}]
    for st in expanded:
        if _NOMENCLATURE_SUBGROUP_RE.fullmatch(st):
            groups.append({"title": st, "entries": []})
            continue
        cur_title = groups[-1]["title"] or ""
        is_plain = bool(cur_title and _NOMENCLATURE_PLAIN_GROUP_RE.fullmatch(cur_title))

        sym = ""
        desc = ""
        # Case 1: 'B,  $B_{ii}$  description...'
        m_pair = re.match(r"^([A-Za-z])\s*,\s*(\$[^$\n]{1,36}\$)\s+(.+)$", st)
        if m_pair:
            inner = m_pair.group(2).strip("$").strip()
            sym = f"${m_pair.group(1)}, {inner}$"
            desc = m_pair.group(3)
        else:
            # Case 2: '$sym$  description...'
            m_math = re.match(r"^(\$[^$\n]{1,42}\$)\s+(.+)$", st)
            if m_math:
                raw_sym = m_math.group(1)
                desc = m_math.group(2)
                if is_plain and re.fullmatch(r"\$\s*\^\s*\{\s*\\wedge\s*\}\s*\$", raw_sym):
                    sym = "`^`"
                else:
                    sym = raw_sym
            else:
                # Case 3: Plain leading symbol token + description (e.g. 'Z compressibility factor', '* reduced...')
                m_plain = re.match(r"^(\S+)\s+(.+)$", st)
                if not m_plain:
                    continue
                tok, desc = m_plain.group(1), m_plain.group(2)
                if is_plain:
                    sym = r"\*" if tok == "*" else tok.replace("|", r"\|")
                elif re.fullmatch(r"[A-Za-z]", tok):
                    sym = f"${tok}$"
                else:
                    sym = tok.replace("|", r"\|")

        sym = _sanitize_legacy_control_chars(sym).strip()
        desc_fmt = _format_vlm_nomenclature_desc(desc)
        if sym and desc_fmt:
            groups[-1]["entries"].append([sym, desc_fmt])

    return [g for g in groups if g["entries"]]


def _reconstruct_nomenclature_section(
    lines: list[str],
    pages: dict[int, dict[str, Any]] | None,
    prose_loss_warnings: list[dict[str, Any]] | None = None,
) -> tuple[list[str], int]:
    """Reconstruct flattened Nomenclature sections (headed by `#` or plain line) into clean GFM tables."""
    if not pages:
        return lines, 0

    sec_start: int | None = None
    sec_end_override: int | None = None
    heading_level = 2
    for idx, line in enumerate(lines):
        st = line.strip()
        m = re.match(r"^(#{1,4})\s+(.+?)\s*$", st)
        if m and _NOMENCLATURE_HEADING_RE.fullmatch(m.group(2).strip()):
            sec_start = idx
            heading_level = len(m.group(1))
            break
        if _NOMENCLATURE_HEADING_RE.fullmatch(st):
            # Plain-text 'Nomenclature' line followed by symbol-description rows
            next_nonblank = [
                ln.strip() for ln in lines[idx + 1 : idx + 8] if ln.strip()
            ][:3]
            if next_nonblank and not any(s.startswith(("|", "<table")) for s in next_nonblank):
                sec_start = idx
                heading_level = 2
                break
        if re.match(r"^(?:Nomenclature|List\s+of\s+symbols)\s+\S", st, re.I) and len(st) >= 120:
            math_spans = len(re.findall(r"\$[^$\n]+\$", st))
            unit_parens = len(re.findall(r"\([A-Za-z0-9/·•⋅μ°%\-\^<> ]{1,20}\)", st))
            if math_spans >= 3 or unit_parens >= 3:
                sec_start = idx
                sec_end_override = idx + 1
                heading_level = 2
                break
    if sec_start is None:
        return lines, 0

    # Check if MinerU emitted a split 2nd-column Nomenclature <div class="mineru-algorithm"> right BEFORE `## Nomenclature`.
    block_start = sec_start
    preceding_div_lines: list[str] = []
    if sec_end_override is None:
        probe = sec_start - 1
        while probe >= 0 and not lines[probe].strip():
            probe -= 1
        if probe >= 0 and lines[probe].strip().lower() == "</div>":
            div_end = probe
            div_open = div_end - 1
            while div_open >= 0 and not lines[div_open].strip().lower().startswith("<div"):
                div_open -= 1
            if div_open >= 0 and "mineru-algorithm" in lines[div_open].lower():
                candidate_inner = lines[div_open + 1 : div_end]
                if _is_vlm_nomenclature_div_content(candidate_inner):
                    block_start = div_open
                    preceding_div_lines = candidate_inner

    sec_end = sec_end_override if sec_end_override is not None else len(lines)
    next_heading_text = ""
    if sec_end_override is None:
        in_div = False
        saw_div = False
        for idx in range(sec_start + 1, len(lines)):
            st = lines[idx].strip()
            if st.lower().startswith("<div"):
                in_div = True
                saw_div = True
                continue
            if in_div:
                if st.lower() == "</div>":
                    in_div = False
                    # Peek ahead: if next non-blank line is not another Nomenclature subgroup/div/table, stop here.
                    nxt = idx + 1
                    while nxt < len(lines) and not lines[nxt].strip():
                        nxt += 1
                    if nxt < len(lines):
                        nxt_st = lines[nxt].strip()
                        if not (
                            nxt_st.lower().startswith("<div")
                            or _NOMENCLATURE_SUBGROUP_RE.fullmatch(nxt_st)
                            or nxt_st.startswith("|")
                        ):
                            sec_end = idx + 1
                            break
                continue
            m = re.match(r"^(#{1,4})\s+(.+?)\s*$", st)
            if m:
                htxt = m.group(2).strip()
                if _NOMENCLATURE_SUBGROUP_RE.fullmatch(htxt):
                    continue
                sec_end = idx
                next_heading_text = htxt
                break
            if _POST_NOMENCLATURE_STOP_RE.match(st) or re.match(r"^\d+\.\s+[A-Z]", st):
                sec_end = idx
                next_heading_text = st
                break
            if _is_nomenclature_prose_break(st):
                sec_end = idx
                break

    section_lines = lines[sec_start + 1 : sec_end]
    raw_section_text = lines[sec_start] if sec_end_override is not None else "\n".join(section_lines)
    has_flattened = sec_end_override is not None or bool(preceding_div_lines)
    nonblank_sec = [ln.strip() for ln in section_lines if ln.strip()]
    for ln in section_lines:
        s = ln.strip()
        if not s or s.startswith(("|", "-", "*", "<table", "#")):
            continue
        if s.lower().startswith("<div"):
            has_flattened = True
            break
        if re.search(r"\$_\s*\{[^}]+\}\$", s):
            has_flattened = True
            break
        if len(s) >= 100:
            math_spans = len(re.findall(r"\$[^$\n]+\$", s))
            unit_parens = len(re.findall(r"\([A-Za-z0-9/·•⋅μ°%\-\^<> ]{1,20}\)", s))
            if math_spans >= 3 or unit_parens >= 3:
                has_flattened = True
                break
    # Also trigger when MinerU flattened a plain-line Nomenclature into multiple short un-tabled entry lines.
    if not has_flattened and len(nonblank_sec) >= 5 and all(not s.startswith("|") for s in nonblank_sec[:5]):
        has_flattened = True
    if not has_flattened:
        return lines, 0

    groups = _extract_pdf_nomenclature_groups(
        pages,
        next_md_heading=next_heading_text,
        raw_section_text=raw_section_text,
    )
    total_entries = sum(len(g["entries"]) for g in groups)
    if total_entries < 5:
        # Fallback: when PDF text layer is legacy-font garbled or unparseable, parse MinerU's clean VLM lines directly.
        vlm_groups = _parse_vlm_nomenclature_groups(section_lines + preceding_div_lines)
        vlm_total = sum(len(g["entries"]) for g in vlm_groups)
        if vlm_total >= 5:
            groups = vlm_groups
            total_entries = vlm_total
        else:
            return lines, 0

    sub_hashes = "#" * min(4, heading_level + 1)
    rebuilt_sec: list[str] = [""]
    for g_idx, grp in enumerate(groups):
        title = grp["title"]
        if title:
            rebuilt_sec.append(f"{sub_hashes} {title}")
            rebuilt_sec.append("")
            col1_hdr = title.rstrip("s") if _NOMENCLATURE_PLAIN_GROUP_RE.fullmatch(title) else "Symbol"
            if col1_hdr.lower() in ("greek symbol", "subscripts/superscript", "superscripts/subscript"):
                col1_hdr = "Symbol"
        else:
            col1_hdr = "Symbol"
        rebuilt_sec.append(f"| {col1_hdr} | Description |")
        rebuilt_sec.append("| :--- | :--- |")
        for sym, desc in grp["entries"]:
            rebuilt_sec.append(f"| {sym} | {desc} |")
        if g_idx + 1 < len(groups):
            rebuilt_sec.append("")
    rebuilt_sec.append("")

    header_line = lines[sec_start] if lines[sec_start].strip().startswith("#") else "## Nomenclature"
    nomen_block = [header_line] + rebuilt_sec

    # If this Nomenclature box floated mid-sentence (e.g. Elsevier boxed Nomenclature inside Section 1),
    # rejoin the interrupted sentence and place Nomenclature cleanly right before the next section heading!
    prefix_lines = list(lines[:block_start])
    suffix_lines = list(lines[sec_end:])
    prev_nb = len(prefix_lines) - 1
    while prev_nb >= 0 and not prefix_lines[prev_nb].strip():
        prev_nb -= 1
    next_nb = 0
    while next_nb < len(suffix_lines) and not suffix_lines[next_nb].strip():
        next_nb += 1
    if (
        prev_nb >= 0
        and next_nb < len(suffix_lines)
        and not prefix_lines[prev_nb].strip().startswith(("#", "|", "![", "$$"))
        and not re.search(r"[.?!:。？！：;]\s*$", prefix_lines[prev_nb].strip())
        and re.match(r"^[a-z]{2,}\b", suffix_lines[next_nb].strip())
    ):
        joined = prefix_lines[prev_nb].rstrip() + " " + suffix_lines[next_nb].lstrip()
        merged_body = prefix_lines[:prev_nb] + [joined] + suffix_lines[next_nb + 1 :]
        # Insert unified Nomenclature right before the next markdown heading (end of interrupted section).
        insert_at: int | None = None
        for j in range(prev_nb + 1, len(merged_body)):
            if re.match(r"^#{1,4}\s+\S", merged_body[j].strip()):
                insert_at = j
                break
        if insert_at is not None:
            new_lines = merged_body[:insert_at] + [""] + nomen_block + merged_body[insert_at:]
        else:
            new_lines = merged_body + [""] + nomen_block
        return new_lines, total_entries

    new_lines = prefix_lines + nomen_block + suffix_lines
    # Hard prose-loss interlock: never allow Nomenclature reconstruction to swallow body prose!
    before_prose = _count_body_prose_words(lines)
    after_prose = _count_body_prose_words(new_lines)
    if before_prose >= 40 and (before_prose - after_prose) >= 25:
        if prose_loss_warnings is not None:
            prose_loss_warnings.append(
                {
                    "stage": "nomenclature_reconstruct",
                    "lostWords": before_prose - after_prose,
                    "action": "aborted_overwrite_to_preserve_prose",
                }
            )
        return lines, 0
    return new_lines, total_entries


def clean_and_audit_markdown_text(
    md_path: Path,
    pages: dict[int, dict[str, Any]] | None,
    *,
    apply_fixes: bool = False,
    pdf_path: Path | None = None,
    crop_dir: Path | None = None,
    poppler_bin: Path | None = None,
    render_backend: str = "auto",
    pdf_parse_error: str | None = None,
) -> dict[str, Any]:
    """Audit Markdown text/formulas/tables against source PDF; optionally apply safe fixes."""
    original = md_path.read_text(encoding="utf-8", errors="replace")
    lines = original.splitlines()

    # 0. Convert HTML <table> blocks into GFM Markdown pipe tables (respecting code fences).
    converted_html_tables = 0
    if apply_fixes:
        table_rebuilt: list[str] = []
        in_fence = False
        t_idx = 0
        while t_idx < len(lines):
            stripped = lines[t_idx].strip()
            if stripped.startswith(("```", "~~~")):
                in_fence = not in_fence
                table_rebuilt.append(lines[t_idx])
                t_idx += 1
                continue
            if not in_fence and stripped.lower().startswith("<table"):
                block_lines = [lines[t_idx]]
                while t_idx + 1 < len(lines) and "</table>" not in block_lines[-1].lower():
                    t_idx += 1
                    block_lines.append(lines[t_idx])
                raw_table = "\n".join(block_lines)
                converted, mode = _convert_html_table_line(raw_table)
                if mode != "unchanged" and converted != raw_table:
                    converted_html_tables += 1
                    table_rebuilt.extend(converted.splitlines())
                else:
                    table_rebuilt.extend(block_lines)
            else:
                table_rebuilt.append(lines[t_idx])
            t_idx += 1
        lines = table_rebuilt

    # 0b. Sanitize legacy control bytes, reconstruct Nomenclature, repair table unit superscripts, and fix orphan subscripts.
    initial_prose_words = _count_body_prose_words(lines)
    prose_loss_warnings: list[dict[str, Any]] = []
    reconstructed_nomenclature_entries = 0
    repaired_table_unit_superscripts = 0
    repaired_orphan_subscripts = 0
    repaired_garbled_eq_tags: list[dict[str, Any]] = []
    garbled_eq_tag_warnings: list[dict[str, Any]] = []
    if apply_fixes:
        lines = [_sanitize_legacy_control_chars(ln) for ln in lines]
        # Repair broken legacy scientific exponent splits like `$b = 0.204 \times 10^{-}$ 0<sup>-7</sup>is`
        lines = [
            _BROKEN_SCI_EXP_RE.sub(lambda m: f"{m.group(1)}^{{-{m.group(2)}}}$ ", ln)
            for ln in lines
        ]
        # Repair standalone legacy Elsevier garbled equation tags `ð5Þ` -> `(5)` before detached-tag pass.
        for g_idx, ln in enumerate(lines):
            m_geq = _GARBLED_EQ_TAG_RE.fullmatch(ln.strip())
            if m_geq:
                lines[g_idx] = f"({m_geq.group(1)})"
                repaired_garbled_eq_tags.append(
                    {"line": g_idx + 1, "from": ln.strip(), "to": f"({m_geq.group(1)})"}
                )
        lines, reconstructed_nomenclature_entries = _reconstruct_nomenclature_section(
            lines, pages, prose_loss_warnings=prose_loss_warnings
        )
    else:
        for g_idx, ln in enumerate(lines):
            m_geq = _GARBLED_EQ_TAG_RE.fullmatch(ln.strip())
            if m_geq:
                garbled_eq_tag_warnings.append({"line": g_idx + 1, "raw": ln.strip(), "tag": m_geq.group(1)})
    if apply_fixes:
        in_code_fence = False
        fixed_orphan_lines: list[str] = []
        for ln in lines:
            st = ln.strip()
            if st.startswith(("```", "~~~")):
                in_code_fence = not in_code_fence
                fixed_orphan_lines.append(ln)
                continue
            if in_code_fence:
                fixed_orphan_lines.append(ln)
                continue
            if st.startswith("|") and st.endswith("|") and not re.fullmatch(r"[\|\s:\-]+", st):
                ln, u_cnt = _repair_table_unit_superscripts(ln)
                repaired_table_unit_superscripts += u_cnt

            def _orphan_repl(mm: re.Match[str]) -> str:
                nonlocal repaired_orphan_subscripts
                tok = re.sub(r"\s+", "", mm.group(1))
                repaired_orphan_subscripts += 1
                return f"$\\mathrm{{{tok}}}$"

            fixed_orphan_lines.append(_ORPHAN_SUB_RE.sub(_orphan_repl, ln))
        lines = fixed_orphan_lines

    # 1. PDF-backed line-break hyphenation space repair (O(1) dict lookup instead of giant regex).
    hyphen_pairs = extract_pdf_hyphenated_words(pages) if pages else {}
    hyphen_matches: list[dict[str, Any]] = []
    hyphen_fixed_count = 0

    if hyphen_pairs:
        lookup = {f"{l} {r}".lower(): joined for (l, r), joined in hyphen_pairs.items()}
        in_display_math = False
        in_code_fence = False
        html_depth = 0
        new_lines: list[str] = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith(("```", "~~~")):
                in_code_fence = not in_code_fence
                new_lines.append(line)
                continue
            if stripped == "$$":
                in_display_math = not in_display_math
                new_lines.append(line)
                continue
            low = stripped.lower()
            if "<table" in low:
                html_depth += low.count("<table")
            if html_depth > 0:
                new_lines.append(line)
                if "</table" in low:
                    html_depth = max(0, html_depth - low.count("</table"))
                continue
            if in_code_fence or in_display_math or MD_IMAGE_PATTERN.fullmatch(stripped):
                new_lines.append(line)
                continue

            segments = re.split(r"(\$[^$\n]+\$|`[^`\n]+`|https?://\S+|<[^>]+>)", line)
            rebuilt_segs: list[str] = []
            for seg_i, seg in enumerate(segments):
                if seg_i % 2 == 1:
                    rebuilt_segs.append(seg)
                    continue

                def _repl(match: re.Match[str]) -> str:
                    nonlocal hyphen_fixed_count
                    raw_hit = match.group(0)
                    norm_key = f"{match.group(1)} {match.group(2)}".lower()
                    target = lookup.get(norm_key)
                    if not target:
                        return raw_hit
                    if raw_hit[0].isupper() and target[0].islower():
                        target = target[0].upper() + target[1:]
                    hyphen_matches.append({"line": idx + 1, "from": raw_hit, "to": target})
                    if apply_fixes:
                        hyphen_fixed_count += 1
                        return target
                    return raw_hit

                # Use a single pass over overlapping word pairs by walking matches manually
                # so consecutive pairs like 'tran sient thermal perfor mance' never consume 'thermal' before 'perfor mance'.
                pos = 0
                out_seg: list[str] = []
                while pos < len(seg):
                    m_hp = _HYPHEN_SPACE_PAIR_RE.search(seg, pos)
                    if not m_hp:
                        out_seg.append(seg[pos:])
                        break
                    norm_k = f"{m_hp.group(1)} {m_hp.group(2)}".lower()
                    if norm_k in lookup:
                        out_seg.append(seg[pos : m_hp.start()])
                        out_seg.append(_repl(m_hp))
                        pos = m_hp.end()
                    else:
                        out_seg.append(seg[pos : m_hp.start(2)])
                        pos = m_hp.start(2)
                rebuilt_segs.append("".join(out_seg))
            new_lines.append("".join(rebuilt_segs))
        if apply_fixes:
            lines = new_lines

    # 1b. PDF-verified dropped dash repair for ascending numeric ranges.
    dashed_ranges = extract_pdf_dashed_numeric_ranges(pages) if pages else {}
    repaired_numeric_ranges: list[dict[str, Any]] = []
    if dashed_ranges:
        in_display_math = False
        in_code_fence = False
        range_rebuilt: list[str] = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith(("```", "~~~")):
                in_code_fence = not in_code_fence
                range_rebuilt.append(line)
                continue
            if stripped == "$$":
                in_display_math = not in_display_math
                range_rebuilt.append(line)
                continue
            if in_code_fence or in_display_math or MD_IMAGE_PATTERN.fullmatch(stripped):
                range_rebuilt.append(line)
                continue

            segments = re.split(r"(\$[^$\n]+\$|`[^`\n]+`|https?://\S+|<[^>]+>)", line)
            out_segs: list[str] = []
            for seg_i, seg in enumerate(segments):
                if seg_i % 2 == 1:
                    out_segs.append(seg)
                    continue

                def _range_repl(mm: re.Match[str]) -> str:
                    key = (mm.group(1), mm.group(2))
                    sep = dashed_ranges.get(key)
                    if not sep:
                        return mm.group(0)
                    fixed = f"{key[0]}{sep}{key[1]}"
                    repaired_numeric_ranges.append(
                        {"line": idx + 1, "from": mm.group(0), "to": fixed}
                    )
                    return fixed if apply_fixes else mm.group(0)

                out_segs.append(
                    re.sub(r"\b(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\b", _range_repl, seg)
                )
            range_rebuilt.append("".join(out_segs))
        if apply_fixes:
            lines = range_rebuilt

    # 2. Display math block scan (skipping code fences and preserving valid multi-row \begin{align} tags).
    display_blocks: list[dict[str, Any]] = []
    in_code_fence = False
    i = 0
    while i < len(lines):
        st = lines[i].strip()
        if st.startswith(("```", "~~~")):
            in_code_fence = not in_code_fence
            i += 1
            continue
        if in_code_fence:
            i += 1
            continue
        if st == "$$":
            start = i
            j = i + 1
            while j < len(lines) and lines[j].strip() != "$$":
                j += 1
            if j < len(lines):
                body = "\n".join(lines[start + 1 : j])
                all_tags = [t.strip() for t in _TAG_RE.findall(body) if t.strip()]
                display_blocks.append(
                    {
                        "start": start,
                        "end": j,
                        "body": body,
                        "all_tags": all_tags,
                        "tag": all_tags[-1] if len(all_tags) == 1 else None,
                    }
                )
                i = j + 1
                continue
        elif st.startswith("$$") and st.endswith("$$") and len(st) > 4:
            body = st[2:-2]
            all_tags = [t.strip() for t in _TAG_RE.findall(body) if t.strip()]
            display_blocks.append(
                {
                    "start": i,
                    "end": i,
                    "body": body,
                    "all_tags": all_tags,
                    "tag": all_tags[-1] if len(all_tags) == 1 else None,
                }
            )
        i += 1

    repaired_multi_tags: list[dict[str, Any]] = []
    multi_tag_warnings: list[dict[str, Any]] = []
    for bi, blk in enumerate(display_blocks):
        all_tags = blk["all_tags"]
        if len(all_tags) <= 1:
            continue
        # Preserve valid multi-row align/gather/eqnarray blocks where each row has its own distinct tag.
        body = blk["body"]
        if _MULTIROW_MATH_ENV_RE.search(body) and r"\\" in body and len(set(all_tags)) == len(all_tags):
            continue
        prev_num = next(
            (int(display_blocks[k]["tag"]) for k in range(bi - 1, -1, -1) if (display_blocks[k]["tag"] or "").isdigit()),
            None,
        )
        next_num = next(
            (int(display_blocks[k]["tag"]) for k in range(bi + 1, len(display_blocks)) if (display_blocks[k]["tag"] or "").isdigit()),
            None,
        )
        chosen: str | None = None
        for t in all_tags:
            if t.isdigit():
                v = int(t)
                if (prev_num is None or prev_num < v) and (next_num is None or v < next_num):
                    chosen = t
                    break
        if chosen is None:
            chosen = all_tags[-1]
        removed = [t for t in all_tags if t != chosen]
        if apply_fixes:
            kept_once = False

            def _dedup_tag(mm: re.Match[str]) -> str:
                nonlocal kept_once
                val = mm.group(1).strip()
                if val == chosen and not kept_once:
                    kept_once = True
                    return f"\\tag{{{chosen}}}"
                return ""

            for li in range(blk["start"] + 1, blk["end"]):
                lines[li] = _TAG_RE.sub(_dedup_tag, lines[li]).rstrip()
            blk["tag"] = chosen
            blk["all_tags"] = [chosen]
            repaired_multi_tags.append(
                {"line": blk["start"] + 1, "keptTag": chosen, "removedTags": removed}
            )
        else:
            blk["tag"] = chosen
            multi_tag_warnings.append(
                {"line": blk["start"] + 1, "tags": all_tags, "suggestedTag": chosen}
            )

    existing_tags: set[str] = set()
    for b in display_blocks:
        for t in b["all_tags"]:
            existing_tags.add(t)

    detached_warnings: list[dict[str, Any]] = []
    repaired_eq_tags: list[dict[str, Any]] = []
    lines_to_drop: set[int] = set()

    def _near_figure_crop_context(idx_line: int) -> bool:
        for d in (-1, 1):
            p = idx_line + d
            steps = 0
            while 0 <= p < len(lines) and steps < 24:
                st_p = lines[p].strip()
                if not st_p:
                    p += d
                    continue
                if MD_IMAGE_PATTERN.fullmatch(st_p) and "figure_crops/" in st_p:
                    return True
                if re.fullmatch(r"\(\d+[a-z]?\)", st_p):
                    steps += 1
                    p += d
                    continue
                break
        return False

    pending_eq_crops: list[tuple[dict[str, Any], str]] = []
    for idx, line in enumerate(lines):
        m_det = re.fullmatch(r"\((\d+[a-z]?)\)", line.strip())
        if not m_det:
            continue
        eq_num = m_det.group(1)
        if eq_num in existing_tags or _near_figure_crop_context(idx):
            continue
        if not eq_num.isdigit():
            detached_warnings.append({"line": idx + 1, "tag": eq_num})
            continue
        num_val = int(eq_num)
        candidates = [
            (bi, b)
            for bi, b in enumerate(display_blocks)
            if b["tag"] is None and 0 < idx - b["end"] <= 60
        ]
        matched_bi: int | None = None
        # Prefer an untagged display math block ending immediately above `(N)` (blank lines only)
        if candidates and candidates[-1][1]["end"] < idx and idx - candidates[-1][1]["end"] <= 4:
            bi_imm, blk_imm = candidates[-1]
            if all(not lines[k].strip() for k in range(blk_imm["end"] + 1, idx)):
                prev_num = next(
                    (int(display_blocks[k]["tag"]) for k in range(bi_imm - 1, -1, -1) if (display_blocks[k]["tag"] or "").isdigit()),
                    None,
                )
                next_num = next(
                    (int(display_blocks[k]["tag"]) for k in range(bi_imm + 1, len(display_blocks)) if (display_blocks[k]["tag"] or "").isdigit()),
                    None,
                )
                if (prev_num is None or prev_num < num_val) and (next_num is None or num_val < next_num):
                    matched_bi = bi_imm
        if matched_bi is None:
            for bi, b in candidates:
                prev_num = next(
                    (int(display_blocks[k]["tag"]) for k in range(bi - 1, -1, -1) if (display_blocks[k]["tag"] or "").isdigit()),
                    None,
                )
                next_num = next(
                    (int(display_blocks[k]["tag"]) for k in range(bi + 1, len(display_blocks)) if (display_blocks[k]["tag"] or "").isdigit()),
                    None,
                )
                if (prev_num is None or prev_num < num_val) and (next_num is None or num_val < next_num):
                    if matched_bi is not None:
                        matched_bi = None
                        break
                    matched_bi = bi
        # Also match an untagged display math block immediately BELOW a detached `(N)` (e.g. reordered Eq. (5) tag).
        if matched_bi is None:
            below_cands = [
                (bi, b)
                for bi, b in enumerate(display_blocks)
                if b["tag"] is None and 0 < b["start"] - idx <= 12
            ]
            if len(below_cands) == 1:
                bi_b, _blk_b = below_cands[0]
                prev_num = next(
                    (int(display_blocks[k]["tag"]) for k in range(bi_b - 1, -1, -1) if (display_blocks[k]["tag"] or "").isdigit()),
                    None,
                )
                next_num = next(
                    (int(display_blocks[k]["tag"]) for k in range(bi_b + 1, len(display_blocks)) if (display_blocks[k]["tag"] or "").isdigit()),
                    None,
                )
                if (prev_num is None or prev_num < num_val) and (next_num is None or num_val < next_num):
                    matched_bi = bi_b
        if matched_bi is not None and apply_fixes:
            blk = display_blocks[matched_bi]
            target_line = blk["end"] - 1
            while target_line > blk["start"] and not lines[target_line].strip():
                target_line -= 1
            if target_line > blk["start"]:
                lines[target_line] = lines[target_line].rstrip() + f"\\tag{{{eq_num}}}"
                blk["tag"] = eq_num
                existing_tags.add(eq_num)
                lines_to_drop.add(idx)
                repaired_eq_tags.append(
                    {"tag": eq_num, "fromLine": idx + 1, "attachedToLine": target_line + 1}
                )
        else:
            entry: dict[str, Any] = {"line": idx + 1, "tag": eq_num}
            detached_warnings.append(entry)
            if pages:
                pending_eq_crops.append((entry, eq_num))

    if pending_eq_crops and pages:
        if len(pending_eq_crops) == 1:
            e0, t0 = pending_eq_crops[0]
            e0.update(
                _locate_and_crop_missing_equation(
                    t0,
                    pages,
                    pdf_path if apply_fixes else None,
                    crop_dir if apply_fixes else None,
                    poppler_bin=poppler_bin,
                    render_backend=render_backend,
                )
            )
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(pending_eq_crops))) as pool:
                futs = [
                    (
                        entry,
                        pool.submit(
                            _locate_and_crop_missing_equation,
                            eq_num,
                            pages,
                            pdf_path if apply_fixes else None,
                            crop_dir if apply_fixes else None,
                            poppler_bin=poppler_bin,
                            render_backend=render_backend,
                        ),
                    )
                    for entry, eq_num in pending_eq_crops
                ]
                for entry, fut in futs:
                    entry.update(fut.result())

    if apply_fixes and lines_to_drop:
        lines = [line for idx, line in enumerate(lines) if idx not in lines_to_drop]

    # 2b. Repair reversed table captions placed below a table.
    repaired_table_captions: list[dict[str, Any]] = []
    in_code_fence = False
    tc_idx = 0
    while tc_idx < len(lines):
        stripped_tc = lines[tc_idx].strip()
        if stripped_tc.startswith(("```", "~~~")):
            in_code_fence = not in_code_fence
            tc_idx += 1
            continue
        if in_code_fence:
            tc_idx += 1
            continue
        m_tcap = _REVERSED_TABLE_CAP_RE.match(stripped_tc)
        if m_tcap:
            prev_idx = tc_idx - 1
            while prev_idx >= 0 and not lines[prev_idx].strip():
                prev_idx -= 1
            if prev_idx >= 0:
                prev_st = lines[prev_idx].strip()
                is_html_end = prev_st.lower().endswith("</table>")
                is_gfm_end = prev_st.startswith("|") and prev_st.endswith("|")
                if is_html_end or is_gfm_end:
                    table_start = prev_idx
                    if is_html_end:
                        if not prev_st.lower().startswith("<table"):
                            walk = prev_idx - 1
                            while walk >= 0:
                                if lines[walk].strip().lower().startswith("<table"):
                                    table_start = walk
                                    break
                                walk -= 1
                    else:
                        while table_start > 0:
                            up_st = lines[table_start - 1].strip()
                            if up_st.startswith("|") and up_st.endswith("|"):
                                table_start -= 1
                            else:
                                break
                    lbl_text = re.sub(r"\s+", " ", m_tcap.group("lbl")).strip()
                    lbl_text = re.sub(r"(?i)^table", "Table", lbl_text)
                    cap_text = m_tcap.group("cap").strip()
                    repaired_table_captions.append(
                        {"line": tc_idx + 1, "label": lbl_text, "caption": cap_text}
                    )
                    if apply_fixes:
                        lines.pop(tc_idx)
                        lines[table_start:table_start] = [f"{lbl_text}  ", cap_text, ""]
                        tc_idx += 3
                        continue
        tc_idx += 1

    # 3. Headings audit, garbled caption repair (lazy PDF caption lookup), and chemical subscript audit.
    truncated_headings: list[dict[str, Any]] = []
    repaired_headings: list[dict[str, Any]] = []
    repaired_garbled_captions: list[dict[str, Any]] = []
    suspected_subscripts: list[dict[str, Any]] = []

    if pages:
        has_garbled = any(_is_garbled_sub_sup_caption(ln.strip()) for ln in lines)
        pdf_caption_by_label: dict[str, str] = (
            {
                t.label: extract_full_pdf_caption_text(pages[t.page_number], t)
                for t in targets_from_pdf_text(pages)
                if t.page_number in pages and (t.caption_text or t.caption_box)
            }
            if has_garbled
            else {}
        )
        pdf_all_lines = [
            re.sub(r"\s+", " ", box.text).strip()
            for page in pages.values()
            for box in page.get("texts", [])
            if box.text.strip()
        ]
        pdf_full_blob = " ".join(pdf_all_lines)
        chem_pdf_hints = {
            base: m_pdf.group(1)
            for base in ("sCO", "CO", "NO", "SO", "CH")
            if (m_pdf := re.search(rf"\b{re.escape(base)}(\d)\b", pdf_full_blob)) is not None
        }

        in_code_fence = False
        in_display_math = False
        for idx, line in enumerate(lines):
            stripped_line = line.strip()
            if stripped_line.startswith(("```", "~~~")):
                in_code_fence = not in_code_fence
                continue
            if stripped_line == "$$":
                in_display_math = not in_display_math
                continue
            if in_code_fence or in_display_math:
                continue

            if has_garbled and _is_garbled_sub_sup_caption(stripped_line):
                cap_lbl = caption_label(stripped_line)
                if not cap_lbl:
                    m_mid = re.search(
                        r"((?:Extended\s+Data\s+|Supplementary\s+|Appendix\s+)?Fig(?:ure)?\.?\s*(?:[A-Za-z]\s*[.-]\s*\d+|[A-Za-z]?\d+))\s*[.:：]",
                        re.sub(r"<[^>]+>", "", stripped_line),
                        re.I,
                    )
                    if m_mid:
                        cap_lbl = caption_label(m_mid.group(1) + ".")
                clean_cap = pdf_caption_by_label.get(cap_lbl) if cap_lbl else None
                if clean_cap:
                    if apply_fixes:
                        lines[idx] = clean_cap
                    repaired_garbled_captions.append(
                        {"line": idx + 1, "label": cap_lbl, "from": stripped_line, "to": clean_cap}
                    )
                    continue

            m_head = re.match(r"^(#{1,4})\s+(.+)$", stripped_line)
            if m_head:
                hashes = m_head.group(1)
                heading_text = re.sub(r"\s+", " ", m_head.group(2)).strip()
                if len(heading_text) >= 6:
                    norm_h = heading_text.lower()
                    matched_pdf_line: str | None = None
                    for pdf_line in pdf_all_lines:
                        norm_p = pdf_line.lower()
                        if (
                            norm_p.startswith(norm_h)
                            and 1 <= len(norm_p) - len(norm_h) <= 4
                            and re.fullmatch(r"[a-z]+", norm_p[len(norm_h) :])
                        ):
                            matched_pdf_line = pdf_line
                            break
                    if matched_pdf_line:
                        m_sec = re.match(r"^(\d+(?:\.\d+)*\.?)\s+\S", heading_text)
                        missing_len = len(matched_pdf_line) - len(heading_text)
                        unique_prefix = False
                        if m_sec and 1 <= missing_len <= 3 and not heading_text.endswith("."):
                            sec_prefix = m_sec.group(1).lower() + " "
                            same_prefix = {
                                pl.lower()
                                for pl in pdf_all_lines
                                if pl.lower().startswith(sec_prefix)
                            }
                            unique_prefix = len(same_prefix) == 1
                        if apply_fixes and unique_prefix and not matched_pdf_line.endswith("-"):
                            lines[idx] = f"{hashes} {matched_pdf_line}"
                            repaired_headings.append(
                                {"line": idx + 1, "from": heading_text, "to": matched_pdf_line}
                            )
                        else:
                            truncated_headings.append(
                                {"line": idx + 1, "markdown": heading_text, "pdfSuggestion": matched_pdf_line}
                            )

            if not stripped_line.startswith(("#", "|")):
                for m_chem in _CHEM_SUB_RE.finditer(line):
                    base = m_chem.group(1)
                    if base in ("NO", "SO"):
                        continue
                    digit = chem_pdf_hints.get(base)
                    if digit:
                        suspected_subscripts.append(
                            {"line": idx + 1, "found": m_chem.group(0).strip(), "pdfHint": f"{base}{digit}"}
                        )

    katex_syntax_errors = _audit_katex_syntax(lines)
    final_prose_words = _count_body_prose_words(lines)
    prose_retention_ratio = (
        round(final_prose_words / initial_prose_words, 4)
        if initial_prose_words > 0
        else 1.0
    )
    if initial_prose_words >= 100 and prose_retention_ratio < 0.98:
        prose_loss_warnings.append(
            {
                "stage": "overall_clean",
                "beforeWords": initial_prose_words,
                "afterWords": final_prose_words,
                "retentionRatio": prose_retention_ratio,
            }
        )
    # Catch any remaining standalone garbled equation tags after fixes.
    if apply_fixes:
        for g_idx, ln in enumerate(lines):
            m_geq = _GARBLED_EQ_TAG_RE.fullmatch(ln.strip())
            if m_geq:
                garbled_eq_tag_warnings.append({"line": g_idx + 1, "raw": ln.strip(), "tag": m_geq.group(1)})

    cleaned_written = False
    if apply_fixes:
        new_text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).rstrip() + "\n"
        if new_text != original:
            md_path.write_text(new_text, encoding="utf-8")
            cleaned_written = True

    result: dict[str, Any] = {
        "cleaned": cleaned_written,
        "applyFixes": apply_fixes,
        "convertedHtmlTables": converted_html_tables,
        "reconstructedNomenclatureEntries": reconstructed_nomenclature_entries,
        "repairedTableUnitSuperscripts": repaired_table_unit_superscripts,
        "repairedOrphanSubscripts": repaired_orphan_subscripts,
        "hyphenationMatches": len(hyphen_matches),
        "hyphenationFixed": hyphen_fixed_count,
        "repairedNumericRanges": repaired_numeric_ranges if apply_fixes else [],
        "droppedNumericRangeDashes": [] if apply_fixes else repaired_numeric_ranges,
        "repairedEquationTags": repaired_eq_tags,
        "repairedGarbledEquationTags": repaired_garbled_eq_tags,
        "garbledEquationTags": garbled_eq_tag_warnings,
        "repairedMultiTagEquations": repaired_multi_tags,
        "multiTagEquations": multi_tag_warnings,
        "detachedEquationNumbers": detached_warnings,
        "katexSyntaxErrors": katex_syntax_errors,
        "proseRetentionRatio": prose_retention_ratio,
        "proseLossWarnings": prose_loss_warnings,
        "repairedHeadings": repaired_headings,
        "repairedGarbledCaptions": repaired_garbled_captions,
        "repairedTableCaptions": repaired_table_captions,
        "truncatedHeadings": truncated_headings,
        "suspectedDroppedSubscripts": suspected_subscripts[:25],
    }
    if pdf_parse_error:
        result["pdfParseError"] = pdf_parse_error
    return result
