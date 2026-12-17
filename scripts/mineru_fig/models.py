"""Core data models, precompiled patterns, geometry helpers, and label utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

ALGORITHM_VERSION = "mineru-precision-figure-extractor-v2"
MIN_ACCEPTED_CONFIDENCE = 0.40
DEFAULT_DPI = 500
DEFAULT_DETECT_DPI = 108
DEFAULT_COMMAND_TIMEOUT_SECONDS = 120

_FIG_NUM_TOKEN = r"(?:[A-Za-z]\s*[.-]\s*\d+|[A-Za-z]?\d+)"

CAPTION_PATTERN = re.compile(
    r"^\s*("
    rf"(?:Extended\s+Data\s+|Supplementary\s+|Appendix\s+)?Fig(?:ure)?[.,]?\s*{_FIG_NUM_TOKEN}[A-Za-z]?|"
    rf"(?:补充|附录|附)?图\s*{_FIG_NUM_TOKEN}[A-Za-z]?"
    r")\s*(?:\.(?!\d)|:|：|\||—|–|-(?=\s)|$)",
    re.I,
)

# Unpunctuated English captions such as Wiley "FIGURE 1 Symmetry-defined..." or ASME "Fig. 1 TPMS-based...".
# Strictly excludes lowercase prose verb/clause continuations.
ENGLISH_UNPUNCTUATED_CAPTION_PATTERN = re.compile(
    r"^\s*("
    rf"(?:Extended\s+Data\s+|Supplementary\s+|Appendix\s+)?Fig(?:ure)?[.,]?\s*{_FIG_NUM_TOKEN}[A-Za-z]?"
    r")(?=\s+\S)",
    re.I,
)

_PROSE_CONTINUATION_RE = re.compile(
    r"^(?:shows?|illustrates?|presents?|depicts?|compares?|displays?|plots?|"
    r"demonstrates?|reveals?|highlights?|summarizes?|confirms?|indicates?|"
    r"provides?|gives?|reports?|lists?|contains?|represents?|describes?|"
    r"is|are|was|were|has|have|had|can|could|may|might|will|would|"
    r"and|or|as|at|by|for|from|in|into|of|on|to|with|where|which|that|"
    r"et|al\.?|[,;)\]])\b",
    re.I,
)
_LOWERCASE_START_RE = re.compile(r"^[a-z]")

CHINESE_UNPUNCTUATED_CAPTION_PATTERN = re.compile(
    rf"^\s*((?:补充|附录|附)?图\s*{_FIG_NUM_TOKEN}[A-Za-z]?)(?=\s+\S)",
    re.I,
)

LEGEND_ELSEWHERE_PATTERN = re.compile(
    r"\b(?:legend|caption)\s+(?:on|continued\s+on)\s+(?:the\s+)?(?:next|following|previous)\s+page\b",
    re.I,
)

CONTINUED_MARKER_RE = re.compile(
    r"\(\s*(?:continued|cont\.?|续)[.:]?\s*\)|\b(?:continued|cont\.?)\s*[.)]?\s*$",
    re.I,
)

TABLE_CAPTION_PATTERN = re.compile(
    rf"^\s*(?:(?:(?:Supplementary|Extended\s+Data|Appendix)\s+)?Tab(?:le)?\.?\s+{_FIG_NUM_TOKEN}(?:\.\d+)?[A-Za-z]?|"
    rf"(?:附录|附|补充)?表\s*{_FIG_NUM_TOKEN}(?:\.\d+)?[A-Za-z]?)"
    r"\s*(?:\.(?!\d)|:|：|\||—|–|-(?=\s)|$)",
    re.I,
)

_HTML_SUB_SUP_PATTERN = re.compile(r"</?su[bp]\b[^>]*>", re.I)
MD_IMAGE_PATTERN = re.compile(r"!\[([^\]]*)\]\(([^)\n]+)\)")
_GARBLED_MIDLINE_CAPTION_RE = re.compile(
    r"(?:<su[bp]\b[^>]*>[^<]*</su[bp]>\s*){2,}.*?"
    r"(?:Fi(?:g|gure)|图)",
    re.I,
)

LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)


_PUA_SYMBOL_MAP = str.maketrans(
    {
        "\uf02d": "–",
        "\uf03d": "=",
        "\uf028": "(",
        "\uf029": ")",
        "\uf02b": "+",
        "\uf0b0": "°",
        "\uf072": "ρ",
        "\uf06d": "μ",
        "\uf061": "α",
        "\uf062": "β",
        "\uf067": "γ",
        "\uf064": "δ",
        "\uf065": "ε",
        "\uf068": "η",
        "\uf071": "θ",
        "\uf06c": "λ",
        "\uf070": "π",
        "\uf073": "σ",
        "\uf074": "τ",
        "\uf066": "φ",
        "\uf077": "ω",
        "\uf044": "Δ",
        "\uf057": "Ω",
    }
)


def normalize_pua_symbols(text: str) -> str:
    return text.translate(_PUA_SYMBOL_MAP) if text else ""


def normalize_ligatures(text: str) -> str:
    return text.translate(_PUA_SYMBOL_MAP).translate(LIGATURE_MAP) if text else ""


@dataclass(frozen=True)
class Rect:
    left: float
    top: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def bottom(self) -> float:
        return self.top + self.height

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def to_json(self) -> dict[str, float]:
        return {
            "left": round(self.left, 3),
            "top": round(self.top, 3),
            "width": round(self.width, 3),
            "height": round(self.height, 3),
        }


@dataclass(frozen=True)
class TextBox:
    rect: Rect
    text: str


@dataclass(frozen=True)
class Target:
    label: str
    page_number: int
    caption_box: Rect | None
    caption_text: str
    source: str


@dataclass(frozen=True)
class Candidate:
    source: str
    rect: Rect
    confidence: float
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]


def candidate_with_adjusted_score(
    candidate: Candidate,
    *,
    delta: float,
    reason: str,
    warning: str | None = None,
) -> Candidate:
    warnings = list(candidate.warnings)
    if warning:
        warnings.append(warning)
    return Candidate(
        candidate.source,
        candidate.rect,
        max(0.0, min(1.0, candidate.confidence + delta)),
        (*candidate.reasons, reason),
        tuple(warnings),
    )


def rect_union(rects: list[Rect]) -> Rect:
    left = min(r.left for r in rects)
    top = min(r.top for r in rects)
    right = max(r.right for r in rects)
    bottom = max(r.bottom for r in rects)
    return Rect(left, top, right - left, bottom - top)


def intersect_area(left: Rect, right: Rect) -> float:
    x1 = max(left.left, right.left)
    y1 = max(left.top, right.top)
    x2 = min(left.right, right.right)
    y2 = min(left.bottom, right.bottom)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def horizontal_overlap_ratio(left: Rect, right: Rect) -> float:
    overlap = min(left.right, right.right) - max(left.left, right.left)
    return max(0.0, overlap) / max(1.0, min(left.width, right.width))


def vertical_gap(left: Rect, right: Rect) -> float:
    if left.bottom < right.top:
        return right.top - left.bottom
    if right.bottom < left.top:
        return left.top - right.bottom
    return 0.0


def _strip_html_sub_sup(text: str) -> str:
    return _HTML_SUB_SUP_PATTERN.sub("", text)


_SUB_SUP_BLOCK_RE = re.compile(r"<su[bp]\b[^>]*>(.*?)</su[bp]>", re.I | re.S)


def _is_garbled_sub_sup_caption(text: str) -> bool:
    """Detect OCR-corrupted or duplicate-layer captions (spurious <sub>/<sup> or repeated labels)."""
    if not text:
        return False
    plain = re.sub(r"\s+", " ", _strip_html_sub_sup(text)).strip()
    if _HTML_SUB_SUP_PATTERN.search(text):
        if not CAPTION_PATTERN.match(text) and CAPTION_PATTERN.match(plain):
            return True
        for inner in _SUB_SUP_BLOCK_RE.findall(text):
            inner_clean = re.sub(r"\s+", " ", inner).strip()
            if CAPTION_PATTERN.search(inner_clean):
                return True
            if len(inner_clean) >= 24 and len(re.findall(r"[A-Za-z]{2,}", inner_clean)) >= 3:
                return True
        tags = _HTML_SUB_SUP_PATTERN.findall(text)
        if len(tags) >= 6 and re.search(r"[A-Za-z]</?su[bp]\b[^>]*>[A-Za-z]{2,}", text, re.I):
            return True
    m1 = CAPTION_PATTERN.match(plain)
    if m1:
        lbl1 = normalize_label(m1.group(1))
        rest = plain[m1.end() :]
        for m2 in re.finditer(
            r"(Fig(?:ure)?\.?\s*(?:[A-Za-z]\s*[.-]\s*\d+|[A-Za-z]?\d+)\s*[.:：])",
            rest,
            re.I,
        ):
            if normalize_label(m2.group(1)) != lbl1:
                continue
            pre_char = rest[m2.start() - 1] if m2.start() > 0 else " "
            if re.match(r"[A-Za-z0-9,(]", pre_char):
                return True
            head1 = re.findall(r"[A-Za-z0-9]{2,}", rest.lstrip(" .:：—–-"))[:3]
            head2 = re.findall(r"[A-Za-z0-9]{2,}", rest[m2.end() :].lstrip(" .:：—–-"))[:3]
            if len(head1) >= 2 and head1[:2] == head2[:2]:
                return True
    return False


def _normalize_figure_num_token(raw_num: str) -> str:
    token = re.sub(r"\s+", "", raw_num.strip())
    m_sep = re.fullmatch(r"([A-Za-z])[.-](\d+)", token)
    if m_sep:
        return f"{m_sep.group(1).upper()}.{m_sep.group(2)}"
    return token.upper()


def is_continued_caption(text: str) -> bool:
    """True when caption explicitly marks a multi-page continuation such as 'Fig. 4. (continued).'."""
    if not text:
        return False
    head = _strip_html_sub_sup(text).strip()[:100]
    m = CAPTION_PATTERN.match(head) or ENGLISH_UNPUNCTUATED_CAPTION_PATTERN.match(head) or CHINESE_UNPUNCTUATED_CAPTION_PATTERN.match(head)
    if not m:
        return False
    rest = head[m.end() :].strip()
    return bool(rest and CONTINUED_MARKER_RE.match(rest))


def base_figure_label(label: str) -> str:
    return re.sub(r"\s*\(\s*continued(?:\s+\d+)?\s*\)\s*$", "", label or "", flags=re.I).strip()


def normalize_label(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", _strip_html_sub_sup(raw).strip())
    cont_suffix = ""
    m_cont = re.search(r"\(\s*(?:continued|cont\.?|续)[.:]?(?:\s+(\d+))?\s*\)\s*[.:：]?\s*$", cleaned, re.I)
    if m_cont:
        ord_num = int(m_cont.group(1)) if m_cont.group(1) else 1
        cont_suffix = " (continued)" if ord_num <= 1 else f" (continued {ord_num})"
        cleaned = re.sub(r"\s*\(\s*(?:continued|cont\.?|续)[.:]?(?:\s+\d+)?\s*\)\s*[.:：]?\s*$", "", cleaned, flags=re.I).strip()

    zh_match = re.match(
        rf"^(补充|附录|附)?图\s*({_FIG_NUM_TOKEN})([A-Za-z]?)$",
        cleaned,
        re.I,
    )
    if zh_match:
        tag = zh_match.group(1) or ""
        if tag == "附录":
            prefix = "Appendix "
        elif tag:
            prefix = "Supplementary "
        else:
            prefix = ""
        sub_letter = (zh_match.group(3) or "").lower()
        return f"{prefix}Figure {_normalize_figure_num_token(zh_match.group(2))}{sub_letter}{cont_suffix}".strip()

    text = re.sub(r"(?i)\bfig(?:ure)?[.,]?\s*", "Figure ", cleaned)
    text = re.sub(r"(?i)^extended data figure", "Extended Data Figure", text)
    text = re.sub(r"(?i)^supplementary figure", "Supplementary Figure", text)
    text = re.sub(r"(?i)^appendix figure", "Appendix Figure", text)
    match = re.match(
        rf"(?i)^(Extended Data |Supplementary |Appendix )?Figure\s+({_FIG_NUM_TOKEN})([A-Za-z]?)(?![A-Za-z0-9])",
        text,
    )
    if not match:
        return f"{text}{cont_suffix}".strip()
    prefix = match.group(1) or ""
    sub_letter = (match.group(3) or "").lower()
    return f"{prefix}Figure {_normalize_figure_num_token(match.group(2))}{sub_letter}{cont_suffix}".strip()


def label_namespace(label: str) -> str:
    normalized = base_figure_label(normalize_label(label))
    if re.match(r"(?i)^Extended Data Figure\s+\d+", normalized):
        return "extended-data"
    if re.match(r"(?i)^Supplementary Figure\s+", normalized):
        return "supplementary"
    if re.match(r"(?i)^Figure\s+S(?:\.\d+|\d+)", normalized):
        return "supplementary"
    if re.match(r"(?i)^Appendix Figure\s+", normalized):
        return "appendix"
    if re.match(r"(?i)^Figure\s+[A-RT-Z](?:\.\d+|\d+)", normalized):
        return "appendix"
    return "main"


def caption_label(text: str) -> str:
    match = CAPTION_PATTERN.match(text)
    if not match and _HTML_SUB_SUP_PATTERN.search(text[:40]):
        match = CAPTION_PATTERN.match(_strip_html_sub_sup(text))
    if not match:
        return ""
    lbl = normalize_label(match.group(1))
    if is_continued_caption(text):
        return f"{lbl} (continued)"
    return lbl


def unpunctuated_english_caption_label(text: str) -> str:
    """Match Wiley/ASME captions like 'FIGURE 1 Symmetry-defined...' or 'Fig. 1 TPMS-based...'."""
    cleaned = _strip_html_sub_sup(text).strip() if _HTML_SUB_SUP_PATTERN.search(text[:40]) else text.strip()
    match = ENGLISH_UNPUNCTUATED_CAPTION_PATTERN.match(cleaned)
    if not match:
        return ""
    raw_lbl = match.group(1)
    # Reject bare subpanel prose references such as 'Figure 4b ...'
    if re.search(r"\d[A-Za-z]$", raw_lbl.strip()):
        return ""
    rest = cleaned[match.end() :].lstrip()
    if not rest:
        return ""
    # Reject decimal chapter numbers like 'Figure 3.2 ...'
    if rest[0] == "." and len(rest) > 1 and rest[1].isdigit():
        return ""
    if _PROSE_CONTINUATION_RE.match(rest) or _LOWERCASE_START_RE.match(rest):
        return ""
    # Require either uppercase/title-case start, '(' like '(a)', or digit/symbol after label
    if not re.match(r"^(?:[A-Z(\"'“\[]|\d)", rest):
        return ""
    lbl = normalize_label(raw_lbl)
    if is_continued_caption(cleaned):
        return f"{lbl} (continued)"
    return lbl


def unpunctuated_chinese_caption_label(text: str) -> str:
    match = CHINESE_UNPUNCTUATED_CAPTION_PATTERN.match(text)
    if not match:
        return ""
    lbl = normalize_label(match.group(1))
    if is_continued_caption(text):
        return f"{lbl} (continued)"
    return lbl


def markdown_caption_label(line: str) -> str:
    """Extract normalized figure label from a Markdown line (handles bold, unpunctuated, garbled)."""
    stripped = (line or "").strip()
    if not stripped:
        return ""
    # Strip outer Markdown emphasis wrappers like '**Fig. 1.** ...' or '*Figure 1* ...'
    unwrapped = re.sub(r"^\*{1,2}([^*]+)\*{1,2}", r"\1", stripped).strip()
    for cand in (stripped, unwrapped):
        lbl = (
            caption_label(cand)
            or unpunctuated_chinese_caption_label(cand)
            or unpunctuated_english_caption_label(cand)
        )
        if lbl:
            return lbl
    # Handle MinerU corrupted mid-line OCR captions like 're of TPMS ... <sub>Figure</sub> <sub>5.</sub> ...'
    if _HTML_SUB_SUP_PATTERN.search(stripped) and len(_HTML_SUB_SUP_PATTERN.findall(stripped)) >= 6:
        plain = re.sub(r"\s+", " ", _strip_html_sub_sup(stripped)).strip()
        m_mid = re.search(
            rf"((?:Extended\s+Data\s+|Supplementary\s+|Appendix\s+)?Fig(?:ure)?\.?\s*{_FIG_NUM_TOKEN}[A-Za-z]?|"
            rf"(?:补充|附录|附)?图\s*{_FIG_NUM_TOKEN}[A-Za-z]?)\s*(?:\.(?!\d)|:|：)",
            plain,
            re.I,
        )
        if m_mid:
            return normalize_label(m_mid.group(1))
    return ""


def normalize_manifest_label(raw: str) -> str:
    text = re.sub(r"\s+", " ", _strip_html_sub_sup(raw).strip())
    match = re.match(
        r"(?i)^fig(?:ure)?[-_\s]*(?:([A-Za-z])[-.\s]*(\d+)|([A-Za-z]?\d+))([A-Za-z]?)$",
        text,
    )
    if match:
        sub_letter = (match.group(4) or "").lower()
        if match.group(1) and match.group(2):
            return f"Figure {match.group(1).upper()}.{match.group(2)}{sub_letter}"
        return f"Figure {match.group(3).upper()}{sub_letter}"
    return normalize_label(text)


def _figure_sort_key(fig: dict[str, Any]) -> tuple[int, int, int, str, int, int]:
    """Natural academic figure order: Figure 1..N, (continued), Extended Data, Supplementary, Appendix."""
    raw_lbl = normalize_label(str(fig.get("label") or ""))
    m_c = re.search(r"\(\s*continued(?:\s+(\d+))?\s*\)\s*$", raw_lbl, re.I)
    is_cont = (int(m_c.group(1)) if (m_c and m_c.group(1)) else 1) if m_c else 0
    label = base_figure_label(raw_lbl)
    page = int(fig.get("pageNumber") or fig.get("captionPageNumber") or 0)
    m = re.match(
        r"^(Extended Data Figure|Supplementary Figure|Appendix Figure|Figure)\s+"
        r"(?:([A-Za-z])\.?(\d+)|(\d+))([A-Za-z]?)$",
        label,
        re.I,
    )
    if m:
        kind = m.group(1).lower()
        letter = (m.group(2) or "").upper()
        num = int(m.group(3) if m.group(3) is not None else m.group(4))
        suffix = m.group(5).upper()
        if kind == "figure" and not letter:
            return (0, 0, num, suffix, is_cont, page)
        if kind == "extended data figure":
            return (1, 0, num, suffix, is_cont, page)
        if kind == "supplementary figure" or (kind == "figure" and letter == "S"):
            return (2, 0, num, suffix, is_cont, page)
        letter_ord = (ord(letter) - ord("A") + 1) if letter else 0
        return (3, letter_ord, num, suffix, is_cont, page)
    return (4, 999, 999999, label.lower(), is_cont, page)


def safe_stem(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()
    return value[:90] or "figure"


def stable_figure_id(label: str, page_number: int, index: int) -> str:
    norm = normalize_label(label)
    m_cont = re.search(r"\(\s*continued(?:\s+(\d+))?\s*\)\s*$", norm, re.I)
    base = base_figure_label(norm)
    stem = safe_stem(base).replace("_", "-")
    if m_cont:
        ord_sfx = m_cont.group(1) or ""
        stem = f"{stem}-cont{ord_sfx}"
    page = f"p{max(1, int(page_number or 1))}"
    return f"{stem}-{page}" if index <= 1 else f"{stem}-{page}-{index}"


def parse_page_set(raw: str | None) -> set[int]:
    pages: set[int] = set()
    if not raw:
        return pages
    for part in re.split(r"[,;\s]+", raw):
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            try:
                start, end = int(left), int(right)
            except ValueError:
                continue
            if start <= end and end - start <= 500:
                pages.update(range(start, end + 1))
            continue
        try:
            pages.add(int(part))
        except ValueError:
            continue
    return {p for p in pages if p > 0}


def parse_label_set(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {
        normalize_label(part)
        for part in re.split(r"[,;]+", raw)
        if part.strip()
    }


def _normalize_md_path(value: str | Path = "") -> str:
    return (
        str(value)
        .strip()
        .replace("\\", "/")
        .removeprefix("./")
        .strip("/")
    )
