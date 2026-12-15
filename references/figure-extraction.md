# MinerU HyperExtract — Precision PDF Figure Extraction Architecture

`scripts/extract_pdf_figures.py` is a clean CLI and public-API facade over the modular `scripts/mineru_fig/` package, fixing MinerU's native figure-extraction, caption-binding, and Markdown-formatting weaknesses.

## Modular Package Layout (`scripts/mineru_fig/`)

| Module | Responsibility |
|---|---|
| `models.py` | Data structures (`Rect`, `TextBox`, `Target`, `Candidate`), caption regexes (English/Chinese, punctuated/unpunctuated, OCR `Fig, N`, `Fig.`/`FIGURE`/`Extended Data`/`Supplementary`/`Appendix`/`(continued)`/`(continued 2+)` ordinals), Symbol-font PUA normalization (`normalize_pua_symbols`), label normalization, and garbled duplicate-layer caption detection (`_is_garbled_sub_sup_caption`). |
| `pdf_io.py` | Fast in-memory PDF geometry parser `parse_pdf_fitz` (PyMuPDF at 108 DPI parity with `pdftohtml`, clipping to `page.rect` + ghost-box deduplication + thread-local doc caching), hardened `pdftohtml -xml` fallback (`-i` when images unneeded), cropped rendering (`fitz` / `pdftoppm`), horizontal-bounded running header/footer & margin line-number detection, and adaptive border-padded PNG cropping. |
| `targets.py` | Font-split caption line reassembly (`merged_caption_line`, `caption_line_extent` with two-column gutter guard), `opens_caption_line` (median box height immune to tall `ﬂ` ligatures and short prose-ending refs like `Figure 4b.`), hanging-indent multi-line caption reconstruction (`extract_full_pdf_caption_text`), multi-page continuation ordinal numbering, and MinerU `content_list`/`<stem>.json` parsing with same-page subpanel label propagation. |
| `localize.py` | Thread-safe `_PageAnalysisCache` (NumPy ink masks, columns, table captions, connected components), three localization strategies (`choose_image_candidate` with header/footer clipping, side-by-side caption column guard & horizontal panel band expansion, `choose_caption_region_candidate` with mixed raster+vector panel absorption and visual ink-coverage override, `choose_ink_candidate`), `caption_x_window` / `caption_column_window` with post-pad hard gutter/prose/neighbor clamps, `trim_leading_paragraph_text`, `trim_side_paragraph_text`, and cross-page scoring. |
| `rich_text.py` | Unified LaTeX/HTML math parser (`_latex_math_to_marked`: Greek/`\upsilon`/`\langle`/`\rangle`/math symbols, `\overline`/`\bar`/`\dot`/`\pmb`, PUA degree/glyph cleanup, subscripts/superscripts, `\begin{array}` cleanup, duplicate-layer caption deduplication) and font-metrics rich-line wrapping (`_wrap_rich_atoms_with_measurer`). |
| `overview.py` | Paper metadata extraction (title, cleaned authors without affiliation indices/letters/PUA glyphs, affiliations, journal) and generator for vector `figures_overview.pdf` + 2× HiDPI `figures_overview.jpg` using parallel thread-pool thumbnail preparation and fast encoding. |
| `markdown_rewrite.py` | Shared code/math/table line mask, primary-caption hard boundaries, numbered callout legend tolerance (`1. X, 2. Y, ...`), MinerU block matching, uncaptioned page-image fallback attribution & caption emission, sequential 3+ page continuation matching, VLM duplicate-jitter deduplication, prefixless caption restoration, deep stacked subpanel `(1)..(24)` & leaked legend cleanup (with bullet-list & Chinese-sentence guards), `placementAudit`, and single-walk `clean_mineru_intermediates`. |
| `markdown_clean.py` | PDF-backed `--clean-md`: HTML->GFM table conversion (with LaTeX complex-macro & `\overline` guards), HTML-image preservation (`figure_crops/table_images/`), reversed table-caption lifting, single-line/plain-line/multi-page `Nomenclature` reconstruction from PDF geometry, O(1) dictionary-backed hyphenation repair, multi-row `\begin{align}` `\tag` preservation, immediate-preceding & unambiguous equation tag attachment plus omitted-equation cropping (`missing_eq_*.png`), unique truncated-heading auto-repair, and chemical subscript audit. |

## Core Pipeline Flow

1. **Semantic + Native Targets**: Combines source PDF text-layer captions (punctuated-first ranking, unpunctuated `FIGURE 1` support, `(continued)` multi-page suffixes) with optional `<stem>.json` / `content_list.json` (`table` blocks skipped; sub-panel `(a)/(b)` items propagated to trailing figure captions).
2. **Parallel Page Localization & Cropping**: ThreadPool parallelizes Pass 1 (per-page 108 DPI localization sharing `_PageAnalysisCache` and thread-local `fitz.Document` handles) and Pass 2 (clipped high-DPI rendering via `fitz` or `pdftoppm -x -y -W -H`), releasing Windows file handles via `_release_thread_fitz_docs()`.
3. **Strict QA & Clean Output**: Emits `placementAudit` + `textAudit` JSON on stdout; prunes raw `images/` and intermediate JSONs only when `missingCount == 0`, `placementAudit.ok == true`, and zero unresolved HTML `<img>` paths remain.

## Dependencies

- Python 3.10+ with `numpy`, `pillow`, `scipy`, `pymupdf` (`fitz`, strongly recommended for 3–5× speedup and vector `figures_overview.pdf`)
- Optional Poppler fallback (`pdftohtml`, `pdftoppm`, `pdfinfo`) on `PATH` or `--poppler-bin`
