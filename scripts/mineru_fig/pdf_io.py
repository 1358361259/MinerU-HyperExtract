"""PDF parsing (PyMuPDF in-memory + Poppler XML fallback), rendering, and furniture detection."""

from __future__ import annotations

import html
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .models import (
    DEFAULT_COMMAND_TIMEOUT_SECONDS,
    DEFAULT_DETECT_DPI,
    Rect,
    TextBox,
    intersect_area,
    rect_union,
)

_PAGE_TAG_RE = re.compile(r"<page\b([^>]*)>(.*?)</page>", re.S)
_TEXT_TAG_RE = re.compile(r"<text\b([^>]*)>(.*?)</text>", re.S)
_IMAGE_TAG_RE = re.compile(r"<image\b([^>]*)/>", re.S)
_ATTR_RE = re.compile(r'([A-Za-z_:][\w:.-]*)="([^"]*)"')
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")

_FITZ_DOC_LOCAL = threading.local()


def _try_import_fitz() -> Any | None:
    try:
        import fitz  # type: ignore[import-not-found]

        try:
            fitz.TOOLS.mupdf_display_errors(False)
            fitz.TOOLS.mupdf_display_warnings(False)
        except Exception:
            pass
        return fitz
    except Exception:
        return None


def _has_fitz() -> bool:
    return _try_import_fitz() is not None


def _release_thread_fitz_docs() -> None:
    """Close any thread-local cached fitz documents so temp PDF files can be deleted on Windows."""
    cache: dict[Any, Any] | None = getattr(_FITZ_DOC_LOCAL, "docs", None)
    if not cache:
        return
    for doc in cache.values():
        try:
            doc.close()
        except Exception:
            pass
    cache.clear()
def _get_thread_fitz_doc(pdf_path: Path) -> Any:
    """Return a thread-local cached fitz.Document keyed by (resolved_path, mtime_ns)."""
    fitz = _try_import_fitz()
    if fitz is None:
        raise RuntimeError("PyMuPDF (fitz) is not installed.")
    resolved = pdf_path.resolve()
    st = resolved.stat()
    key = (str(resolved), st.st_mtime_ns, st.st_size)
    cache: dict[tuple[str, int, int], Any] = getattr(_FITZ_DOC_LOCAL, "docs", None)
    if cache is None:
        cache = {}
        _FITZ_DOC_LOCAL.docs = cache
    doc = cache.get(key)
    if doc is not None and not getattr(doc, "is_closed", False):
        return doc
    # Keep cache small per thread to avoid holding many large PDFs open.
    if len(cache) >= 4:
        for old_doc in cache.values():
            try:
                old_doc.close()
            except Exception:
                pass
        cache.clear()
    path_str = str(resolved)
    if os.name == "nt" and not path_str.startswith("\\\\?\\") and len(path_str) >= 240:
        path_str = "\\\\?\\" + path_str
    doc = fitz.open(path_str)
    cache[key] = doc
    return doc


def _resolve_render_backend(requested: str = "auto") -> str:
    req = (requested or "auto").strip().lower()
    if req == "poppler":
        return "poppler"
    if req == "fitz":
        if _try_import_fitz() is None:
            raise RuntimeError("Requested render backend 'fitz' (PyMuPDF) is not installed.")
        return "fitz"
    return "fitz" if _try_import_fitz() is not None else "poppler"


def resolve_poppler_bin(explicit: str | Path | None = None) -> Path:
    """Resolve Poppler bin directory reliably across Windows/macOS/Linux."""
    exe = ".exe" if os.name == "nt" else ""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_bin = os.environ.get("MINERU_POPPLER_BIN") or os.environ.get("POPPLER_BIN")
    if env_bin:
        candidates.append(Path(env_bin).expanduser())
    which_ppm = shutil.which("pdftoppm")
    if which_ppm:
        candidates.append(Path(which_ppm).resolve().parent)
    if os.name == "nt":
        candidates.extend(
            [
                Path(r"D:\poppler\Library\bin"),
                Path(r"C:\poppler\Library\bin"),
                Path(r"C:\Program Files\poppler\Library\bin"),
                Path(r"C:\Program Files (x86)\poppler\Library\bin"),
            ]
        )
    else:
        candidates.extend(
            [
                Path("/opt/homebrew/bin"),
                Path("/usr/local/bin"),
                Path("/usr/bin"),
            ]
        )
    for folder in candidates:
        if (folder / f"pdftoppm{exe}").is_file() and (folder / f"pdftohtml{exe}").is_file():
            return folder
    if explicit:
        raise FileNotFoundError(f"Poppler tools (pdftoppm, pdftohtml) not found in: {explicit}")
    raise FileNotFoundError(
        "Poppler tools (pdftoppm, pdftohtml) not found. Install Poppler or pass --poppler-bin <dir>."
    )


def poppler_tool_path(poppler_bin: Path, tool: str) -> str:
    """Invoke Poppler by full path (Windows searches parent PATH, not child PATH)."""
    path = poppler_bin / f"{tool}{'.exe' if os.name == 'nt' else ''}"
    if not path.is_file():
        raise FileNotFoundError(f"Poppler tool not found: {path}")
    return str(path)


def run_poppler(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    poppler_bin: Path,
    timeout: int = DEFAULT_COMMAND_TIMEOUT_SECONDS,
) -> str:
    env = os.environ.copy()
    env["PATH"] = f"{poppler_bin}{os.pathsep}{env.get('PATH', '')}"
    full_cmd = [poppler_tool_path(poppler_bin, cmd[0]), *cmd[1:]]
    try:
        proc = subprocess.run(
            full_cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            check=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.CalledProcessError as exc:
        stderr_lines = [line.strip() for line in (exc.stderr or "").splitlines() if line.strip()]
        stderr_tail = " ; ".join(stderr_lines[-4:]) if stderr_lines else "(no stderr)"
        raise RuntimeError(
            f"Poppler command failed (exit {exc.returncode}): {cmd[0]} | {stderr_tail}"
        ) from exc
    return proc.stdout


def strip_namespace(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_attrs(raw: str) -> dict[str, str]:
    return dict(_ATTR_RE.findall(raw))


def _filter_and_dedup_page_boxes(page: dict[str, Any]) -> None:
    """Remove out-of-page-bounds boxes and overlapping duplicate OCR/ghost layers."""
    pw = max(1.0, float(page.get("width") or 1.0))
    ph = max(1.0, float(page.get("height") or 1.0))
    page_rect = Rect(0.0, 0.0, pw, ph)
    clean_texts: list[TextBox] = []
    seen_buckets: dict[tuple[str, int, int], list[Rect]] = {}

    for box in page.get("texts", []):
        r = box.rect
        if r.width <= 0.0 or r.height <= 0.0:
            continue
        overlap = intersect_area(r, page_rect)
        if overlap < max(0.5, r.area * 0.45):
            continue
        norm_txt = re.sub(r"\s+", " ", box.text).strip()
        if not norm_txt:
            continue
        key = (norm_txt, int(round(r.top / 4.0)), int(round(r.left / 6.0)))
        dup = False
        for prev_r in seen_buckets.get(key, ()):
            if abs(prev_r.left - r.left) <= 6.0 and abs(prev_r.top - r.top) <= 4.0:
                dup = True
                break
        if dup:
            continue
        seen_buckets.setdefault(key, []).append(r)
        clean_texts.append(TextBox(r, norm_txt))
    page["texts"] = clean_texts

    clean_imgs: list[Rect] = []
    for r in page.get("images", []):
        if r.width <= 0.0 or r.height <= 0.0:
            continue
        cl_l = max(0.0, r.left)
        cl_t = max(0.0, r.top)
        cl_r = min(pw, r.right)
        cl_b = min(ph, r.bottom)
        if cl_r > cl_l + 1.0 and cl_b > cl_t + 1.0:
            clean_imgs.append(Rect(cl_l, cl_t, cl_r - cl_l, cl_b - cl_t))
    page["images"] = clean_imgs


def parse_pdf_xml_loose(xml_text: str) -> dict[int, dict[str, Any]]:
    pages: dict[int, dict[str, Any]] = {}
    for page_match in _PAGE_TAG_RE.finditer(xml_text):
        page_attrs = parse_attrs(page_match.group(1))
        try:
            number = int(page_attrs["number"])
            page: dict[str, Any] = {
                "number": number,
                "width": float(page_attrs["width"]),
                "height": float(page_attrs["height"]),
                "texts": [],
                "images": [],
            }
        except (KeyError, ValueError):
            continue
        body = page_match.group(2)
        for text_match in _TEXT_TAG_RE.finditer(body):
            attrs = parse_attrs(text_match.group(1))
            raw_text = _HTML_TAG_STRIP_RE.sub("", text_match.group(2))
            text = re.sub(r"\s+", " ", html.unescape(raw_text)).strip()
            if not text:
                continue
            try:
                page["texts"].append(
                    TextBox(
                        Rect(
                            float(attrs.get("left", 0)),
                            float(attrs.get("top", 0)),
                            float(attrs.get("width", 0)),
                            float(attrs.get("height", 0)),
                        ),
                        text,
                    )
                )
            except ValueError:
                continue
        for image_match in _IMAGE_TAG_RE.finditer(body):
            attrs = parse_attrs(image_match.group(1))
            try:
                page["images"].append(
                    Rect(
                        float(attrs.get("left", 0)),
                        float(attrs.get("top", 0)),
                        float(attrs.get("width", 0)),
                        float(attrs.get("height", 0)),
                    )
                )
            except ValueError:
                continue
        _filter_and_dedup_page_boxes(page)
        pages[number] = page
    return pages


def parse_pdf_xml(
    pdf_path: Path,
    poppler_bin: Path,
    *,
    need_images: bool = True,
) -> dict[int, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="mineru-fig-xml-") as tmp_name:
        tmp = Path(tmp_name)
        cmd = ["pdftohtml", "-xml", "-hidden"]
        if not need_images:
            cmd.append("-i")
        cmd.extend([str(pdf_path), "out"])
        run_poppler(cmd, cwd=tmp, poppler_bin=poppler_bin)
        xml_path = tmp / "out.xml"
        xml_text = xml_path.read_text(encoding="utf-8", errors="replace")
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            pages = parse_pdf_xml_loose(xml_text)
            mark_running_furniture(pages)
            mark_line_numbers(pages)
            return pages
        pages: dict[int, dict[str, Any]] = {}
        for page_el in root:
            if strip_namespace(page_el.tag) != "page":
                continue
            number = int(page_el.attrib["number"])
            page: dict[str, Any] = {
                "number": number,
                "width": float(page_el.attrib["width"]),
                "height": float(page_el.attrib["height"]),
                "texts": [],
                "images": [],
            }
            for child in page_el:
                tag = strip_namespace(child.tag)
                attrs = child.attrib
                if tag == "text":
                    text = re.sub(
                        r"\s+", " ", html.unescape("".join(child.itertext()))
                    ).strip()
                    if not text:
                        continue
                    page["texts"].append(
                        TextBox(
                            Rect(
                                float(attrs.get("left", 0)),
                                float(attrs.get("top", 0)),
                                float(attrs.get("width", 0)),
                                float(attrs.get("height", 0)),
                            ),
                            text,
                        )
                    )
                elif tag == "image":
                    page["images"].append(
                        Rect(
                            float(attrs.get("left", 0)),
                            float(attrs.get("top", 0)),
                            float(attrs.get("width", 0)),
                            float(attrs.get("height", 0)),
                        )
                    )
            _filter_and_dedup_page_boxes(page)
            pages[number] = page
        mark_running_furniture(pages)
        mark_line_numbers(pages)
        return pages


def parse_pdf_fitz(
    pdf_path: Path,
    *,
    need_images: bool = True,
) -> dict[int, dict[str, Any]]:
    """Fast in-memory PDF text+image geometry parser via PyMuPDF (scaled to 108 DPI)."""
    fitz = _try_import_fitz()
    if fitz is None:
        raise RuntimeError("PyMuPDF (fitz) is not installed.")
    scale = DEFAULT_DETECT_DPI / 72.0  # 1.5x -> exact parity with pdftohtml 108 DPI
    try:
        doc = _get_thread_fitz_doc(pdf_path)
        pages = {}
        text_flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
        for page_idx in range(len(doc)):
            pg = doc[page_idx]
            number = page_idx + 1
            page: dict[str, Any] = {
                "number": number,
                "width": float(pg.rect.width) * scale,
                "height": float(pg.rect.height) * scale,
                "texts": [],
                "images": [],
            }
            d = pg.get_text("dict", clip=pg.rect, flags=text_flags)
            for blk in d.get("blocks", ()):
                if blk.get("type") != 0:
                    continue
                for line in blk.get("lines", ()):
                    spans = [sp for sp in line.get("spans", ()) if str(sp.get("text") or "").strip()]
                    if not spans:
                        continue
                    groups: list[list[dict[str, Any]]] = []
                    for sp in spans:
                        s_bbox = sp["bbox"]
                        s_txt = str(sp["text"])
                        s_size = float(sp.get("size") or 10.0)
                        if not groups:
                            groups.append([sp])
                            continue
                        prev = groups[-1][-1]
                        p_bbox = prev["bbox"]
                        p_size = float(prev.get("size") or 10.0)
                        gap = (s_bbox[0] - p_bbox[2]) * scale
                        p_cy = ((p_bbox[1] + p_bbox[3]) / 2.0) * scale
                        s_cy = ((s_bbox[1] + s_bbox[3]) / 2.0) * scale
                        same_size = abs(s_size - p_size) <= max(1.0, min(s_size, p_size) * 0.14)
                        same_base = abs(s_cy - p_cy) <= max(2.0, min(s_size, p_size) * 0.22)
                        tight_gap = -4.0 <= gap <= max(10.0, s_size * scale * 0.85)
                        if same_size and same_base and tight_gap and not (len(s_txt.strip()) == 1 and ord(s_txt.strip()) >= 0x02B0 and ord(s_txt.strip()) <= 0x036F):
                            groups[-1].append(sp)
                        else:
                            groups.append([sp])

                    for grp in groups:
                        parts: list[str] = []
                        prev_r: float | None = None
                        for sp in grp:
                            raw_t = str(sp["text"])
                            bb = sp["bbox"]
                            if parts and prev_r is not None:
                                gap = (bb[0] - prev_r) * scale
                                if gap > 1.8 and not parts[-1].endswith(" ") and not raw_t.startswith(" "):
                                    parts.append(" ")
                            parts.append(raw_t)
                            prev_r = bb[2]
                        txt = re.sub(r"\s+", " ", "".join(parts)).strip()
                        if not txt:
                            continue
                        x0 = min(sp["bbox"][0] for sp in grp) * scale
                        y0 = min(sp["bbox"][1] for sp in grp) * scale
                        x1 = max(sp["bbox"][2] for sp in grp) * scale
                        y1 = max(sp["bbox"][3] for sp in grp) * scale
                        page["texts"].append(
                            TextBox(Rect(x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)), txt)
                        )

            if need_images:
                try:
                    for info in pg.get_image_info(xrefs=False):
                        bb = info.get("bbox")
                        if not bb or len(bb) < 4:
                            continue
                        ix0, iy0, ix1, iy1 = bb[0] * scale, bb[1] * scale, bb[2] * scale, bb[3] * scale
                        page["images"].append(
                            Rect(ix0, iy0, max(0.0, ix1 - ix0), max(0.0, iy1 - iy0))
                        )
                except Exception:
                    pass
            _filter_and_dedup_page_boxes(page)
            pages[number] = page

        mark_running_furniture(pages)
        mark_line_numbers(pages)
        return pages
    finally:
        _release_thread_fitz_docs()


def parse_pdf_pages(
    pdf_path: Path,
    *,
    poppler_bin: Path | None = None,
    backend: str = "auto",
    need_images: bool = True,
) -> dict[int, dict[str, Any]]:
    """Parse PDF page text/image boxes via PyMuPDF (in-memory) or Poppler fallback."""
    chosen = _resolve_render_backend(backend)
    if chosen == "fitz":
        try:
            return parse_pdf_fitz(pdf_path, need_images=need_images)
        except Exception:
            if (backend or "").strip().lower() == "fitz":
                raise
    resolved_poppler = resolve_poppler_bin(poppler_bin)
    return parse_pdf_xml(pdf_path, resolved_poppler, need_images=need_images)


def text_lines(boxes: list[TextBox]) -> list[Rect]:
    """Group font-split boxes into contiguous horizontal text runs."""
    rows: list[list[Rect]] = []
    for box in sorted(boxes, key=lambda item: (item.rect.top, item.rect.left)):
        center = box.rect.top + box.rect.height / 2
        for row in rows:
            first = row[0]
            if abs(center - (first.top + first.height / 2)) <= max(3.0, first.height * 0.5):
                row.append(box.rect)
                break
        else:
            rows.append([box.rect])
    runs: list[Rect] = []
    for row in rows:
        row.sort(key=lambda rect: rect.left)
        run = [row[0]]
        for rect in row[1:]:
            if rect.left - max(item.right for item in run) > max(6.0, rect.height * 0.8):
                runs.append(rect_union(run))
                run = []
            run.append(rect)
        runs.append(rect_union(run))
    return sorted(runs, key=lambda rect: (rect.top, rect.left))


def mark_running_furniture(pages: dict[int, dict[str, Any]]) -> None:
    """Detect recurring running headers/footers and monotonic page numbers."""
    if len(pages) < 3:
        return

    def furniture_key(text: str) -> str:
        return re.sub(r"[\d\s]+", " ", text).strip().lower()

    def page_number_key(box: TextBox, number: int) -> str | None:
        text = box.text.strip()
        return f"page {int(text) - number}" if re.fullmatch(r"\d{1,4}", text) else None

    bands: dict[str, dict[int, list[TextBox]]] = {"header": {}, "footer": {}}
    recurrence: dict[tuple[str, str], int] = {}

    for number, page in pages.items():
        ph = float(page["height"])
        bands["header"][number] = [
            box
            for box in page["texts"]
            if box.rect.top <= ph * 0.10
            and box.rect.bottom <= ph * 0.16
            and box.rect.height <= ph * 0.08
        ]
        bands["footer"][number] = [
            box
            for box in page["texts"]
            if box.rect.bottom >= ph * 0.90
            and box.rect.top >= ph * 0.84
            and box.rect.height <= ph * 0.08
        ]
        for band, by_page in bands.items():
            for key in {furniture_key(box.text) for box in by_page[number]}:
                if len(re.findall(r"[^\W\d_]", key)) >= 6:
                    recurrence[(band, key)] = recurrence.get((band, key), 0) + 1
            for key in {page_number_key(box, number) for box in by_page[number]} - {None}:
                recurrence[(band, key)] = recurrence.get((band, key), 0) + 1

    needed = max(3, math.ceil(len(pages) * 0.25))
    for band, by_page in bands.items():
        for number, boxes in by_page.items():
            repeated = [
                box.rect
                for box in boxes
                if recurrence.get((band, furniture_key(box.text)), 0) >= needed
                or recurrence.get((band, page_number_key(box, number)), 0) >= needed
            ]
            if not repeated:
                continue
            if band == "header":
                pages[number]["header_bottom"] = max(r.bottom for r in repeated)
            else:
                pages[number]["footer_top"] = min(r.top for r in repeated)


def mark_line_numbers(pages: dict[int, dict[str, Any]]) -> None:
    """Detect preprint margin line numbers (right-aligned sequential integers)."""
    for page in pages.values():
        columns: dict[int, list[TextBox]] = {}
        for box in page["texts"]:
            if not re.fullmatch(r"\d{1,5}", box.text.strip()):
                continue
            outer = (
                box.rect.right <= page["width"] * 0.15
                or box.rect.left >= page["width"] * 0.85
            )
            if outer:
                columns.setdefault(round(box.rect.right / 4.0), []).append(box)
        for column in columns.values():
            column.sort(key=lambda box: box.rect.top)
            steps = [int(b.text) - int(a.text) for a, b in zip(column, column[1:])]
            if len(column) >= 5 and sum(step == 1 for step in steps) >= len(steps) * 0.8:
                page.setdefault("line_numbers", []).extend(box.rect for box in column)


def render_page(
    pdf_path: Path,
    page_number: int,
    dpi: int,
    poppler_bin: Path | None,
    *,
    backend: str = "auto",
) -> Image.Image:
    """Render one PDF page (uses cached thread-local PyMuPDF doc when available)."""
    chosen = _resolve_render_backend(backend)
    if chosen == "fitz":
        fitz = _try_import_fitz()
        if fitz is not None:
            try:
                doc = _get_thread_fitz_doc(pdf_path)
                pg = doc[page_number - 1]
                scale = dpi / 72.0
                pix = pg.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            except Exception:
                if backend == "fitz":
                    raise
    resolved_poppler = resolve_poppler_bin(poppler_bin)
    with tempfile.TemporaryDirectory(prefix="mineru-fig-render-") as tmp_name:
        prefix = Path(tmp_name) / "page"
        run_poppler(
            [
                "pdftoppm",
                "-r",
                str(dpi),
                "-f",
                str(page_number),
                "-l",
                str(page_number),
                str(pdf_path),
                str(prefix),
            ],
            poppler_bin=resolved_poppler,
        )
        paths = sorted(Path(tmp_name).glob("page-*.ppm")) or sorted(
            Path(tmp_name).glob("page-*.png")
        )
        if not paths:
            raise RuntimeError(
                f"pdftoppm did not produce an image for page {page_number}"
            )
        with Image.open(paths[0]) as img:
            img.load()
            return img.convert("RGB")


def render_pages_parallel(
    pdf_path: Path,
    page_numbers: list[int],
    dpi: int,
    poppler_bin: Path | None,
    cache: dict[int, Image.Image],
    *,
    backend: str = "auto",
    max_workers: int | None = None,
) -> None:
    """Render any uncached pages concurrently into cache."""
    missing = [p for p in dict.fromkeys(page_numbers) if p not in cache]
    if not missing:
        return
    cap = max(1, int(max_workers)) if max_workers is not None else 6
    workers = min(cap, len(missing), max(2, os.cpu_count() or 4))
    if workers <= 1:
        try:
            for p in missing:
                cache[p] = render_page(pdf_path, p, dpi, poppler_bin, backend=backend)
        finally:
            _release_thread_fitz_docs()
        return

    def _worker_render(page_num: int) -> Image.Image:
        try:
            return render_page(pdf_path, page_num, dpi, poppler_bin, backend=backend)
        finally:
            _release_thread_fitz_docs()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_worker_render, p): p for p in missing}
        for future, p in futures.items():
            cache[p] = future.result()


def scale_rect(rect: Rect, sx: float, sy: float) -> tuple[int, int, int, int]:
    return (
        int(math.floor(rect.left * sx)),
        int(math.floor(rect.top * sy)),
        int(math.ceil(rect.right * sx)),
        int(math.ceil(rect.bottom * sy)),
    )


def rect_from_pixels(
    bbox: tuple[int, int, int, int],
    sx: float,
    sy: float,
) -> Rect:
    left, top, right, bottom = bbox
    return Rect(left / sx, top / sy, (right - left) / sx, (bottom - top) / sy)


def figure_crop_margin_pixels(dpi: int) -> int:
    return max(4, int(round(dpi * 0.06)))


def compute_crop_bbox(
    img_w: int,
    img_h: int,
    rect: Rect,
    page: dict[str, Any],
    margin_px: int,
) -> tuple[int, int, int, int]:
    """Compute pixel crop bbox with adaptive white margin stopping 1 px short of neighboring text."""
    sx = img_w / page["width"]
    sy = img_h / page["height"]
    left, top, right, bottom = scale_rect(rect, sx, sy)
    room = {
        "left": left,
        "top": top,
        "right": img_w - right,
        "bottom": img_h - bottom,
    }
    for box in page.get("texts", []):
        text = box.rect
        if intersect_area(text, rect) > 0:
            continue
        beside_rows = text.top < rect.bottom and text.bottom > rect.top
        beside_columns = text.left < rect.right and text.right > rect.left
        if beside_columns and text.top >= rect.bottom:
            room["bottom"] = min(room["bottom"], math.floor(text.top * sy) - bottom - 1)
        elif beside_columns and text.bottom <= rect.top:
            room["top"] = min(room["top"], top - math.ceil(text.bottom * sy) - 1)
        elif beside_rows and text.left >= rect.right:
            room["right"] = min(room["right"], math.floor(text.left * sx) - right - 1)
        elif beside_rows and text.right <= rect.left:
            room["left"] = min(room["left"], left - math.ceil(text.right * sx) - 1)
    pad = {side: max(0, min(margin_px, space)) for side, space in room.items()}
    return (
        max(0, left - pad["left"]),
        max(0, top - pad["top"]),
        min(img_w, right + pad["right"]),
        min(img_h, bottom + pad["bottom"]),
    )


def crop_image(
    image: Image.Image,
    rect: Rect,
    page: dict[str, Any],
    margin_px: int,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crop figure rect with white margin that stops short of neighboring text."""
    bbox = compute_crop_bbox(image.width, image.height, rect, page, margin_px)
    return image.crop(bbox), bbox


def render_cropped_figure(
    pdf_path: Path,
    page_number: int,
    rect: Rect,
    page: dict[str, Any],
    *,
    dpi: int,
    margin_px: int,
    poppler_bin: Path | None,
    detect_image: Image.Image | None = None,
    detect_dpi: int = DEFAULT_DETECT_DPI,
    backend: str = "auto",
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Render ONLY the target figure bbox at full DPI (zero full-page 500-DPI PPM I/O)."""
    chosen = _resolve_render_backend(backend)
    if chosen == "fitz":
        fitz = _try_import_fitz()
        if fitz is not None:
            try:
                doc = _get_thread_fitz_doc(pdf_path)
                pg = doc[page_number - 1]
                scale = dpi / 72.0
                full_w = max(1, int(round(pg.rect.width * scale)))
                full_h = max(1, int(round(pg.rect.height * scale)))
                bbox = compute_crop_bbox(full_w, full_h, rect, page, margin_px)
                clip = fitz.Rect(
                    bbox[0] / scale,
                    bbox[1] / scale,
                    bbox[2] / scale,
                    bbox[3] / scale,
                )
                pix = pg.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
                crop = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                return crop, bbox
            except Exception:
                if backend == "fitz":
                    raise

    resolved_poppler = resolve_poppler_bin(poppler_bin)
    if detect_image is not None and detect_dpi > 0:
        full_w = max(1, int(round(detect_image.width * dpi / detect_dpi)))
        full_h = max(1, int(round(detect_image.height * dpi / detect_dpi)))
    else:
        full_w = max(1, int(round(page["width"] * dpi / DEFAULT_DETECT_DPI)))
        full_h = max(1, int(round(page["height"] * dpi / DEFAULT_DETECT_DPI)))
    bbox = compute_crop_bbox(full_w, full_h, rect, page, margin_px)
    left, top, right, bottom = bbox
    crop_w = max(1, right - left)
    crop_h = max(1, bottom - top)
    with tempfile.TemporaryDirectory(prefix="mineru-fig-crop-") as tmp_name:
        prefix = Path(tmp_name) / "crop"
        run_poppler(
            [
                "pdftoppm",
                "-r",
                str(dpi),
                "-f",
                str(page_number),
                "-l",
                str(page_number),
                "-x",
                str(left),
                "-y",
                str(top),
                "-W",
                str(crop_w),
                "-H",
                str(crop_h),
                str(pdf_path),
                str(prefix),
            ],
            poppler_bin=resolved_poppler,
        )
        paths = sorted(Path(tmp_name).glob("crop-*.ppm")) or sorted(
            Path(tmp_name).glob("crop-*.png")
        )
        if not paths:
            raise RuntimeError(
                f"pdftoppm cropped render produced no output for page {page_number}"
            )
        with Image.open(paths[0]) as img:
            img.load()
            return img.convert("RGB"), bbox


def draw_overlay(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    label: str,
) -> Image.Image:
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(bbox, outline=(220, 0, 0), width=max(4, image.width // 300))
    draw.text((bbox[0] + 6, max(0, bbox[1] - 18)), label, fill=(220, 0, 0))
    overlay.thumbnail((900, 1200))
    return overlay
