---
name: mineru-hyperextract
description: >
  MinerU HyperExtract — High-concurrency academic PDF & document extraction pipeline for `mineru-open-api`. Convert PDFs, scanned documents, images, Office files (DOC/DOCX/PPT/PPTX/XLS/XLSX), and web pages into clean Markdown, HTML, LaTeX, or DOCX, AND extract publication-grade 500-DPI academic PDF figures directly from source PDFs with `scripts/mineru_pipeline.py` & `scripts/extract_pdf_figures.py` (fixing split multi-panel crops, missing vector/framed/cross-page figures, caption misplacement, and Markdown artifacts).
  Use when asked to convert PDF/Office/web docs to Markdown, parse academic papers with tables/formulas/figures, OCR scanned documents, or accurately crop figures from PDFs.
  MinerU HyperExtract（MinerU 极速精提引擎）：PDF/Word/PPT/Excel/扫描件/网页转Markdown（支持免登录快速模式、VLM专业模式及项目/无项目双池解耦并行编排），内置原PDF几何与像素级500 DPI裁图、矢量总览图、图注落位门禁与文本质检引擎。
metadata: {"openclaw":{"emoji":"📄","privacy":"Document content is transmitted to the MinerU API (mineru.net) for server-side extraction when using mineru-open-api. Precision PDF figure cropping runs 100% locally via PyMuPDF / Poppler + Python.","requires":{"bins":["mineru-open-api"]},"optional":{"bins":["python","pdftoppm","pdftohtml"],"env":["MINERU_TOKEN","MINERU_POPPLER_BIN"],"config":["~/.mineru/config.yaml"]},"install":[{"id":"npm","kind":"node","package":"mineru-open-api","bins":["mineru-open-api"],"label":"Install via npm"},{"id":"go","kind":"go","bins":["mineru-open-api"],"package":"github.com/opendatalab/MinerU-Ecosystem/cli/mineru-open-api@latest","label":"Install via go install","os":["darwin","linux"]}]}}
allowed-tools: Bash(mineru-open-api:*) Bash(python:*)
---

# MinerU HyperExtract — Precision Academic PDF & Document Pipeline

Convert documents to structured Markdown/HTML/LaTeX/DOCX with [scripts/mineru_pipeline.py](./scripts/mineru_pipeline.py) and extract crisp, intact academic figures directly from source PDFs via [scripts/extract_pdf_figures.py](./scripts/extract_pdf_figures.py).

## 1. Unified Orchestration & Routing (`mineru_pipeline.py`)

Derive `<SKILL_DIR>` directly from the loaded `SKILL.md` path — do **not** probe directories. Always invoke Python with `python -B` (never `python3` on Windows).

| Scenario / Mode | Command | Sandbox Rule |
|---|---|---|
| **无项目模式 / 外部PDF / 批量目录** (1-shot parallel cloud + figures + finalize) | `python -B "<SKILL_DIR>/scripts/mineru_pipeline.py" run "<input>" [-o "<out>"]` | `BypassSandbox: true` |
| **项目模式 / 工作区内PDF** (minimize unsandboxed scope via 2-step parallel launch; batch dir supported) | 1. Launch concurrently:<br>   - `python -B "<SKILL_DIR>/scripts/mineru_pipeline.py" cloud "<input>" -o "<out>"`<br>   - `python -B "<SKILL_DIR>/scripts/mineru_pipeline.py" figures "<input>" -o "<out>"`<br>2. Then finalize locally:<br>   - `python -B "<SKILL_DIR>/scripts/mineru_pipeline.py" finalize "<input>" -o "<out>"` | `cloud`: `true`<br>`figures`: `false`<br>`finalize`: `false` |
| **仅提取原 PDF 插图** (standalone, no cloud upload) | `python -B "<SKILL_DIR>/scripts/mineru_pipeline.py" figures "<pdf>" -o "<out>" --with-overview` | `BypassSandbox: false` |
| **网页转 Markdown** (URL → Markdown) | `python -B "<SKILL_DIR>/scripts/mineru_pipeline.py" crawl "<url>" [-o "<out>"]` | `BypassSandbox: true` |
| **环境与路径自检 (可选)** | `python -B "<SKILL_DIR>/scripts/mineru_pipeline.py" preflight "<input>" [-o "<out>"]` | `BypassSandbox: false` |

**What `mineru_pipeline.py` guarantees automatically (1-shot zero-error prep):**
- **Direct native binary & instant auth**: resolves native `mineru-open-api.exe` Go binary directly (skipping slow npm/PS1 shims) and checks `--token` → `MINERU_TOKEN` → `~/.mineru/config.yaml` locally (<1 ms; never run `auth --show` probes).
- **Proxy hardening & ZIP-EOF recovery**: strips `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` and sets `NO_PROXY` for `.openxlab.org.cn` / `.mineru.net` (auto-falling back to proxy if direct connect fails), retries transient errors, and directly recovers result ZIPs via Python if `cdn-mineru.openxlab.org.cn` throws TLS `EOF`.
- **Smart PDF inspection**: auto-detects scanned PDFs (enabling `--ocr`), selects `--language en` vs `ch` from sample text unless `-l` is set, validates `-o` writability, and resolves default `-o` to `<input.parent>/<stem>_parsed/` (single) or batch subfolders.
- **Zero-waste multi-PDF parallelism**: `run` uses a decoupled Cloud I/O pool (`--concurrency N`, default `4`) + Local CPU process pool (`--local-concurrency`, auto up to `4`) with bounded inner threads to eliminate oversubscription; `figures` & `finalize` also run multi-PDF in parallel on directories (`--local-concurrency`/`--concurrency`), while `crawl` supports `--concurrency 4`.

## 2. Precision Figure Extraction (`extract_pdf_figures.py`)

> **Hard Rule:** Never rely on MinerU's raw `images/` or visual `bbox` for academic PDF figures — they frequently split multi-panel figures, drop vector/framed/cross-page figures, or bleed adjacent prose. Always crop from the source PDF (`figures` / `run` / `extract_pdf_figures.py`).

### Common Tuning Flags (Pipeline & Standalone)
- `--language en|ch|...` (default `auto`), `--model vlm|pipeline|html`, `--pages "2,4-6"`, `--ocr`, `--prefer-flash` (≤10 MB & ≤20 pages without token), `--concurrency 4`, `--local-concurrency N` (auto up to 4)
- `--dpi 500` (default publication DPI; use `--dpi 300` for fast reading notes), `--render-backend auto|fitz|poppler`, `--overlay-sheet`, `--no-contact-sheet`, `--keep-md-backup`, `--save-json`
- Standalone `extract_pdf_figures.py` also supports `--labels "Figure 1,Figure S2"`, `--main-only`, `--rewrite-md`, `--rewrite-only`, `--clean-md`, `--clean-intermediates` (see [references/figure-extraction.md](./references/figure-extraction.md)).

Default final output stays completely clean: `*.md` + `figure_crops/*.png` + `figure_crops/figures_overview.{pdf,jpg}` (+ `figure_crops/table_images/*` when HTML tables contain images). Raw `images/` and intermediate `<stem>.json` are pruned once QA passes.

## 3. Verification & Quality Gate

After `run`, `finalize`, or `extract_pdf_figures.py` completes:
1. Inspect **`qaSummary`** first (1-glance triage): verify exit code `0`, **`status == "ok"`** (or `"no_figures"`), **`qaSummary.ok == true`**, and **`qaSummary.needsReviewCount == 0`** (covers `missingFigures == 0`, `placementIssues == []`, `katexSyntaxErrors == []`, `detachedEquations == []`, `garbledEquationTags == []`, `proseRetentionRatio >= 0.98`, `proseLossWarnings == []`, and any low-confidence `flaggedFigures`).
2. If `qaSummary` flags any items:
   - For `detachedEquations` listing a `cropPath` (e.g. `figure_crops/missing_eq_30_p6.png` where cloud VLM omitted a wide equation body), read that image via `read_file` alongside `pdfTextSnippet`, transcribe `$$ ... \tag{N} $$` into the Markdown replacing `(N)`, and delete the temporary `missing_eq_*.png`.
   - For `katexSyntaxErrors`, `garbledEquationTags`, or `proseLossWarnings`, jump directly to the reported line numbers and fix; for fast local re-runs after rule/text tweaks without re-calling cloud, pass `--keep-md-backup`.
   - Briefly mention any remaining `truncatedHeadings` or `suspectedDroppedSubscripts` in `textAudit`.
3. On failure (`rc == 2`), intermediates are kept automatically — report failing labels or re-run with `--overlay-sheet`.
4. Run full regression suites anytime (sandboxed):
   ```powershell
   python -B "<SKILL_DIR>/scripts/test_extract_pdf_figures.py"
   python -B "<SKILL_DIR>/scripts/test_mineru_pipeline.py"
   ```

## 4. Operational Rules

- **Never hand-roll proxy env chains or `auth --show`**: let `mineru_pipeline.py` manage `NO_PROXY`, quoting, and tokens.
- **Always quote paths & multi-format flags** containing spaces, Chinese characters, parentheses, or commas (`-f "md,json"`).
- **Cite precision assets only**: in notes/replies, link `figure_crops/*.png`, `figure_crops/table_images/*`, and `figure_crops/figures_overview.{pdf,jpg}` — never raw `images/`.
- **Flash fallback**: on >10 MB, >20 pages, or HTTP 429 with `--prefer-flash`, `mineru_pipeline.py` automatically falls back to `extract` when a token is configured.

## 5. References (Read Only When Needed)

- CLI install, auth, `mineru_pipeline.py` workflow, format matrix & language packs: [references/cli-reference.md](./references/cli-reference.md)
- Modular `mineru_fig/` architecture, localization algorithms & Markdown cleanup spec: [references/figure-extraction.md](./references/figure-extraction.md)
