"""Inline LaTeX/HTML math parser and unified rich-text line wrapping."""

from __future__ import annotations

import re
from typing import Any

from PIL import ImageDraw

from .models import (
    CAPTION_PATTERN,
    CHINESE_UNPUNCTUATED_CAPTION_PATTERN,
    ENGLISH_UNPUNCTUATED_CAPTION_PATTERN,
    _is_garbled_sub_sup_caption,
    _strip_html_sub_sup,
    normalize_pua_symbols,
)

_LATEX_SYMBOL_MAP: dict[str, str] = {
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\varepsilon": "ε",
    r"\zeta": "ζ",
    r"\eta": "η",
    r"\theta": "θ",
    r"\kappa": "κ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\nu": "ν",
    r"\xi": "ξ",
    r"\pi": "π",
    r"\rho": "ρ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\Upsilon": "Υ",
    r"\upsilon": "υ",
    r"\phi": "φ",
    r"\varphi": "φ",
    r"\chi": "χ",
    r"\psi": "ψ",
    r"\omega": "ω",
    r"\Delta": "Δ",
    r"\Omega": "Ω",
    r"\Sigma": "Σ",
    r"\Gamma": "Γ",
    r"\Theta": "Θ",
    r"\Phi": "Φ",
    r"\Psi": "Ψ",
    r"\cdot": "·",
    r"\bullet": "·",
    r"\times": "×",
    r"\ast": "*",
    r"\pm": "±",
    r"\mp": "∓",
    r"\leq": "≤",
    r"\le": "≤",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\neq": "≠",
    r"\ne": "≠",
    r"\approx": "≈",
    r"\simeq": "≃",
    r"\equiv": "≡",
    r"\propto": "∝",
    r"\sim": "~",
    r"\colon": ":",
    r"\rightarrow": "→",
    r"\to": "→",
    r"\leftarrow": "←",
    r"\infty": "∞",
    r"\langle": "⟨",
    r"\rangle": "⟩",
    r"\ell": "ℓ",
    r"\perp": "⊥",
    r"\parallel": "∥",
    r"\forall": "∀",
    r"\in": "∈",
    r"\circ": "°",
    r"\degree": "°",
    r"\nabla": "∇",
    r"\partial": "∂",
    r"\sum": "Σ",
    r"\int": "∫",
    r"\sqrt": "√",
}

_LATEX_SYMBOL_RE = re.compile(
    r"("
    + "|".join(re.escape(k) for k in sorted(_LATEX_SYMBOL_MAP, key=len, reverse=True))
    + r")(?![A-Za-z])"
)

_SUB_START = "\x01SUB\x03"
_SUP_START = "\x01SUP\x03"
_OVER_START = "\x01OVR\x03"
_SCRIPT_END = "\x02"

_LATEX_FONT_CMD_HEAD_RE = re.compile(
    r"\\(?:mathrm|mathbf|mathit|mathfrak|mathbb|mathcal|mathscr|mathsf|mathtt|pmb|boldsymbol|bm|rm|bf|it|sf|tt|text|operatorname)\s*\{"
)
_LATEX_BARE_FONT_CMD_RE = re.compile(
    r"\\(?:pmb|boldsymbol|bm|rm|bf|it|sf|tt|mathrm|mathbf|mathit)\b"
)
_LATEX_OVERLINE_HEAD_RE = re.compile(r"\\(?:overline|bar)\s*\{")
_LATEX_DOT_HEAD_RE = re.compile(r"\\dot\s*\{")
_LATEX_ARRAY_ENV_RE = re.compile(
    r"\\(?:begin|end)\s*\{(?:array|aligned|align\*?|matrix|pmatrix|bmatrix|cases)\}(?:\s*\{[^}]*\})?",
    re.I,
)
_LATEX_SPACE_CMD_RE = re.compile(r"\\(?:left|right|quad|qquad|big|Big|bigg|Bigg|,|;|:|!)\b")
_WORD_SPACE_COLLAPSE_RE = re.compile(
    r"(?<![A-Za-z0-9\\])(?:[A-Za-z]\s+){1,14}[A-Za-z](?![A-Za-z0-9])"
)
_UNIT_SPACE_COLLAPSE_RE = re.compile(
    r"(?<![A-Za-z0-9\\])(?:[A-Za-z]\s+){1,8}[A-Za-z](?![A-Za-z0-9])"
)
_TOKEN_ATOM_RE = re.compile(
    r"("
    + re.escape(_SUB_START)
    + r"|"
    + re.escape(_SUP_START)
    + r"|"
    + re.escape(_OVER_START)
    + r")([^\x02]*)"
    + re.escape(_SCRIPT_END)
)


def _extract_braced_arg(s: str, open_brace_idx: int) -> tuple[str, int]:
    """Return (inner_content, end_index_after_closing_brace) starting at '{'."""
    depth = 1
    k = open_brace_idx + 1
    n = len(s)
    while k < n and depth > 0:
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
        k += 1
    inner = s[open_brace_idx + 1 : k - 1] if depth == 0 else s[open_brace_idx + 1 : k]
    return inner, k


def _replace_braced_cmd(
    s: str,
    head_re: re.Pattern[str],
    transform: Any,
) -> str:
    """Brace-aware replacement for LaTeX commands whose argument may contain nested braces."""
    for _ in range(6):
        out: list[str] = []
        pos = 0
        changed = False
        while pos < len(s):
            m = head_re.search(s, pos)
            if not m:
                out.append(s[pos:])
                break
            out.append(s[pos : m.start()])
            inner, end_idx = _extract_braced_arg(s, m.end() - 1)
            out.append(transform(inner))
            pos = end_idx
            changed = True
        s = "".join(out)
        if not changed:
            break
    return s


def _collapse_math_spacing(text: str) -> str:
    s = text.strip()
    s = _WORD_SPACE_COLLAPSE_RE.sub(lambda mm: re.sub(r"\s+", "", mm.group(0)), s)
    s = re.sub(r"(?<=\d)\s+(?=[0-9.,])", "", s)
    s = re.sub(r"(?<=[.,])\s+(?=\d)", "", s)
    s = re.sub(r"(^|[\s(=+\-×·])\-\s+(?=\d)", r"\1-", s)
    s = re.sub(r"\s*,\s*", ",", s) if "," in s and len(s) <= 14 else s
    return re.sub(r"\s+", " ", s).strip()


def _latex_math_to_marked(expr: str) -> str:
    """Convert inline LaTeX math into a marked string preserving sub/sup/overbar spans cleanly."""
    s = _LATEX_ARRAY_ENV_RE.sub(" ", expr)
    s = _LATEX_SPACE_CMD_RE.sub("", s)
    s = re.sub(r"\\\s+", " ", s)
    s = _replace_braced_cmd(
        s,
        _LATEX_FONT_CMD_HEAD_RE,
        lambda inner: _collapse_math_spacing(inner)
        if ("^" not in inner and "_" not in inner and "\\" not in inner)
        else inner,
    )
    s = _LATEX_BARE_FONT_CMD_RE.sub("", s)
    s = _replace_braced_cmd(
        s,
        _LATEX_OVERLINE_HEAD_RE,
        lambda inner: (
            f"{_OVER_START}{_collapse_math_spacing(inner.replace('{', '').replace('}', ''))}{_SCRIPT_END}"
            if inner.replace("{", "").replace("}", "").strip()
            else ""
        ),
    )
    s = _replace_braced_cmd(
        s,
        _LATEX_DOT_HEAD_RE,
        lambda inner: f"{_collapse_math_spacing(inner.replace('{', '').replace('}', ''))}\u0307",
    )
    s = _LATEX_SYMBOL_RE.sub(lambda mm: _LATEX_SYMBOL_MAP[mm.group(1)], s)
    s = re.sub(r"\s*/\s*", "/", s)
    s = _UNIT_SPACE_COLLAPSE_RE.sub(lambda mm: re.sub(r"\s+", "", mm.group(0)), s)

    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ("_", "^"):
            marker = _SUB_START if ch == "_" else _SUP_START
            j = i + 1
            while j < n and s[j].isspace():
                j += 1
            if j < n and s[j] == "{":
                inner, i = _extract_braced_arg(s, j)
            elif j < n:
                inner = s[j]
                i = j + 1
            else:
                i = j
                continue
            while out and out[-1].isspace():
                out.pop()
            cleaned_inner = _collapse_math_spacing(inner.replace("{", "").replace("}", ""))
            cleaned_inner = cleaned_inner.replace("\u2212", "-")
            cleaned_inner = re.sub(r"-\s+(?=\d)", "-", cleaned_inner)
            if cleaned_inner:
                out.append(f"{marker}{cleaned_inner}{_SCRIPT_END}")
            continue
        if ch in ("{", "}"):
            i += 1
            continue
        out.append(ch)
        i += 1

    res = "".join(out)
    res = re.sub(r"(?<=\d)\s+(?=[0-9.,])", "", res)
    res = re.sub(r"(?<=[.,])\s+(?=\d)", "", res)
    res = re.sub(r"\s*~\s*", " ", res)
    res = re.sub(r"\s*:\s*", ":", res)
    res = re.sub(r"\s*·\s*", "·", res)
    res = res.replace("⟨ ", "⟨").replace(" ⟩", "⟩")
    res = re.sub(r"⟨\s+", "⟨", res)
    res = re.sub(r"\s+⟩", "⟩", res)
    return re.sub(r"\s+", " ", res).strip()


def _parse_caption_rich_atoms(caption: str) -> list[tuple[str, Any]]:
    """Parse a figure caption into rich inline atoms: text, sub, sup, overbar, or stacked subsup."""
    text = normalize_pua_symbols((caption or "").strip())
    if not text:
        return []
    text = re.sub(r"(\d)\s*<sup>\s*[\ue000-\uf8ff\ufffd□°]\s*</sup>", r"\1°", text)
    text = re.sub(r"(\d)\s*\^\s*\{?\s*[\ue000-\uf8ff\ufffd□]\s*\}?", r"\1°", text)
    text = re.sub(r"(\d)[\ue920-\ue940\ufffd](?=\s|$|[A-Za-z])", r"\1°", text)
    text = re.sub(r"[\ue000-\uf8ff\ufffd]", "", text)
    if _is_garbled_sub_sup_caption(text):
        text = re.sub(
            r"<su[bp]\b[^>]*>[^<]*(?:Extended\s+Data\s+|Supplementary\s+|Appendix\s+)?Fig(?:ure)?\.?\s*(?:[A-Za-z]\s*[.-]\s*\d+|[A-Za-z]?\d+)[^<]*</su[bp]>",
            " ",
            text,
            flags=re.I | re.S,
        )
        text = _strip_html_sub_sup(text)
    m = CAPTION_PATTERN.match(text)
    if m:
        text = text[m.end() :]
    else:
        m_unp = ENGLISH_UNPUNCTUATED_CAPTION_PATTERN.match(text) or CHINESE_UNPUNCTUATED_CAPTION_PATTERN.match(text)
        if m_unp:
            text = text[m_unp.end() :]
    text = re.sub(r"^[\s.:：—–\-]+", "", text)

    for _ in range(3):
        text = re.sub(r"</sup>\s*<sup>", "", text, flags=re.I)
        text = re.sub(r"</sub>\s*<sub>", "", text, flags=re.I)

    def _html_script(tag: str, marker: str, src: str) -> str:
        return re.sub(
            rf"<{tag}[^>]*>(.*?)</{tag}>",
            lambda mm: (
                f"{marker}{re.sub(r'\s+', '', mm.group(1)).replace('\\*', '*').replace('\u2212', '-')}{_SCRIPT_END}"
                if mm.group(1).strip()
                else ""
            ),
            src,
            flags=re.I | re.S,
        )

    text = _html_script("sup", _SUP_START, text)
    text = _html_script("sub", _SUB_START, text)
    text = re.sub(r"</?(?:i|b|em|strong|span)[^>]*>", "", text, flags=re.I)
    text = re.sub(r"\$([^$]+)\$", lambda mm: _latex_math_to_marked(mm.group(1)), text)

    text = text.replace("\\*", "*").replace("\\_", "_").replace("\\bullet", "·")
    text = text.replace("\u22c5", "·").replace("\u2022", "·").replace("\u2212", "-")
    text = re.sub(r"\s+(?=" + re.escape(_SUP_START) + r"|" + re.escape(_SUB_START) + r")", "", text)
    text = re.sub(r"(\d)\.\s*,\s*(\d{3})\b", r"\1,\2", text)
    text = re.sub(r"(\d),\s+(\d{3})\b", r"\1,\2", text)
    text = re.sub(r"\s*·\s*", "·", text)
    text = re.sub(r"\s+([,.;:)])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"\s+", " ", text).strip()

    raw_atoms: list[tuple[str, str]] = []
    pos = 0
    for tm in _TOKEN_ATOM_RE.finditer(text):
        if tm.start() > pos:
            raw_atoms.append(("text", text[pos : tm.start()]))
        tok_marker = tm.group(1)
        kind = "sub" if tok_marker == _SUB_START else ("sup" if tok_marker == _SUP_START else "overbar")
        val = tm.group(2).strip()
        if val:
            raw_atoms.append((kind, val))
        pos = tm.end()
    if pos < len(text):
        raw_atoms.append(("text", text[pos:]))

    atoms: list[tuple[str, Any]] = []
    idx = 0
    while idx < len(raw_atoms):
        kind, val = raw_atoms[idx]
        if idx + 1 < len(raw_atoms):
            nkind, nval = raw_atoms[idx + 1]
            if (kind == "sub" and nkind == "sup") or (kind == "sup" and nkind == "sub"):
                sub_s = val if kind == "sub" else nval
                sup_s = nval if kind == "sub" else val
                atoms.append(("subsup", (sub_s, sup_s)))
                idx += 2
                continue
        atoms.append((kind, val))
        idx += 1
    return atoms


def _clean_caption_summary(caption: str) -> str:
    """Strip redundant 'Fig. N.' prefix and render inline HTML/LaTeX into crisp readable text."""
    atoms = _parse_caption_rich_atoms(caption)
    parts: list[str] = []
    for kind, val in atoms:
        if kind == "text":
            parts.append(str(val))
        elif kind == "overbar":
            parts.append(f"{val}\u0304")
        elif kind == "sub":
            parts.append(f"_{val}")
        elif kind == "sup":
            parts.append(val if val == "*" else f"^{val}")
        elif kind == "subsup":
            sub_s, sup_s = val
            parts.append(f"_{sub_s}{sup_s if sup_s == '*' else '^' + sup_s}")
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: Any) -> float:
    if not text:
        return 0.0
    try:
        return float(draw.textlength(text, font=font))
    except Exception:
        box = draw.textbbox((0, 0), text, font=font)
        return float(box[2] - box[0])


def _wrap_rich_atoms_with_measurer(
    atoms: list[tuple[str, Any]],
    measure_text: Any,
    measure_script: Any,
    max_width: float,
    max_lines: int = 2,
) -> list[list[tuple[str, Any]]]:
    """Wrap rich inline atoms into lines using caller-provided text/script width functions."""
    if not atoms or max_lines <= 0:
        return []

    def _aw(atom: tuple[str, Any]) -> float:
        kind, val = atom
        if kind in ("text", "overbar"):
            return float(measure_text(str(val)))
        if kind in ("sub", "sup"):
            return float(measure_script(str(val))) + 1.0
        if kind == "subsup":
            sub_s, sup_s = val
            return max(float(measure_script(sub_s)), float(measure_script(sup_s))) + 1.5
        return 0.0

    units: list[list[tuple[str, Any]]] = []
    curr_word: list[tuple[str, Any]] = []

    def _flush_word() -> None:
        nonlocal curr_word
        if curr_word:
            units.append(curr_word)
            curr_word = []

    for kind, val in atoms:
        if kind != "text":
            curr_word.append((kind, val))
            continue
        for chunk in re.findall(r"[\u4e00-\u9fff]|[^\s\u4e00-\u9fff]+|\s+", str(val)):
            if chunk.isspace():
                _flush_word()
                if units and units[-1] != [("text", " ")]:
                    units.append([("text", " ")])
            elif re.fullmatch(r"[\u4e00-\u9fff]", chunk):
                _flush_word()
                units.append([("text", chunk)])
            else:
                curr_word.append(("text", chunk))
    _flush_word()

    def _unit_w(unit: list[tuple[str, Any]]) -> float:
        return sum(_aw(a) for a in unit)

    lines: list[list[tuple[str, Any]]] = []
    line_atoms: list[tuple[str, Any]] = []
    line_w = 0.0
    overflowed = False

    for unit in units:
        is_space = unit == [("text", " ")]
        if is_space and not line_atoms:
            continue
        uw = _unit_w(unit)
        if line_w + uw <= max_width or (is_space and line_w <= max_width):
            line_atoms.extend(unit)
            line_w += uw
            continue
        if line_atoms:
            while line_atoms and line_atoms[-1] == ("text", " "):
                line_atoms.pop()
            lines.append(line_atoms)
            if len(lines) >= max_lines:
                overflowed = True
                line_atoms = []
                line_w = 0.0
                break
            line_atoms = [] if is_space else list(unit)
            line_w = 0.0 if is_space else uw
        else:
            lines.append(list(unit))
            if len(lines) >= max_lines:
                overflowed = True
                line_atoms = []
                line_w = 0.0
                break

    if line_atoms:
        while line_atoms and line_atoms[-1] == ("text", " "):
            line_atoms.pop()
        if line_atoms:
            if len(lines) < max_lines:
                lines.append(line_atoms)
            else:
                overflowed = True

    if overflowed and lines:
        ell_w = float(measure_text("…"))
        last = lines[-1]
        while last and _unit_w(last) + ell_w > max_width:
            k, v = last[-1]
            if k == "text" and len(str(v)) > 1:
                last[-1] = ("text", str(v)[:-1].rstrip(" .,;:-—–"))
                if not last[-1][1]:
                    last.pop()
            else:
                last.pop()
        while last and last[-1][0] == "text" and not str(last[-1][1]).rstrip(" .,;:-—–"):
            last.pop()
        if last and last[-1][0] == "text":
            last[-1] = ("text", str(last[-1][1]).rstrip(" .,;:-—–"))
        last.append(("text", "…"))
    return lines


def _wrap_rich_atoms(
    draw: ImageDraw.ImageDraw,
    atoms: list[tuple[str, Any]],
    normal_font: Any,
    script_font: Any,
    max_width: int,
    max_lines: int = 2,
) -> list[list[tuple[str, Any]]]:
    """Wrap rich inline atoms into lines for PIL rendering (delegates to unified wrapper)."""
    return _wrap_rich_atoms_with_measurer(
        atoms,
        measure_text=lambda s: _text_width(draw, s, normal_font),
        measure_script=lambda s: _text_width(draw, s, script_font),
        max_width=float(max_width),
        max_lines=max_lines,
    )


def _draw_rich_line(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    atoms: list[tuple[str, Any]],
    normal_font: Any,
    script_font: Any,
    fill: tuple[int, int, int],
    *,
    sup_dy: float = -3.5,
    sub_dy: float = 5.5,
) -> None:
    """Draw a single rich-text line with true graphical superscripts and subscripts."""
    cx = x
    for kind, val in atoms:
        if kind == "text":
            s = str(val)
            draw.text((cx, y), s, fill=fill, font=normal_font)
            cx += _text_width(draw, s, normal_font)
        elif kind == "overbar":
            s = str(val)
            w = _text_width(draw, s, normal_font)
            draw.text((cx, y), s, fill=fill, font=normal_font)
            bar_y = y + 1.0
            draw.line(
                [(cx + 0.5, bar_y), (cx + max(2.0, w - 0.5), bar_y)],
                fill=fill,
                width=max(1, int(round(getattr(normal_font, "size", 16) / 16.0))),
            )
            cx += w
        elif kind == "sup":
            s = str(val)
            draw.text((cx, y + sup_dy), s, fill=fill, font=script_font)
            cx += _text_width(draw, s, script_font) + 1.0
        elif kind == "sub":
            s = str(val)
            draw.text((cx, y + sub_dy), s, fill=fill, font=script_font)
            cx += _text_width(draw, s, script_font) + 1.0
        elif kind == "subsup":
            sub_s, sup_s = val
            draw.text((cx, y + sub_dy), sub_s, fill=fill, font=script_font)
            draw.text((cx, y + sup_dy), sup_s, fill=fill, font=script_font)
            cx += max(_text_width(draw, sub_s, script_font), _text_width(draw, sup_s, script_font)) + 1.5


def _wrap_plain_text_with_measurer(
    text: str,
    measure: Any,
    max_width: float,
    max_lines: int = 2,
) -> list[str]:
    """Wrap plain text (Latin or CJK) cleanly into at most max_lines with ellipsis on overflow."""
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if not s or max_lines <= 0:
        return []
    tokens = re.findall(r"[\u4e00-\u9fff]|[^\s\u4e00-\u9fff]+|\s+", s)
    lines: list[str] = []
    cur = ""
    overflowed = False
    for tok in tokens:
        if tok.isspace() and not cur:
            continue
        cand = cur + tok
        if float(measure(cand)) <= max_width or not cur:
            cur = cand
            continue
        lines.append(cur.rstrip())
        if len(lines) >= max_lines:
            overflowed = True
            cur = ""
            break
        cur = "" if tok.isspace() else tok
    if cur.strip():
        if len(lines) < max_lines:
            lines.append(cur.strip())
        else:
            overflowed = True
    if overflowed and lines:
        last = lines[-1].rstrip(" .,;:-—–")
        ell = "…"
        while last and float(measure(last + ell)) > max_width:
            last = last[:-1].rstrip(" .,;:-—–")
        lines[-1] = (last + ell) if last else ell
    return lines
