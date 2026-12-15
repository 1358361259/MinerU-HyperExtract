# MinerU HyperExtract — CLI & Pipeline Reference

## Unified Pipeline Wrapper (`scripts/mineru_pipeline.py`)

`scripts/mineru_pipeline.py` wraps `mineru-open-api` and `scripts/extract_pdf_figures.py` to guarantee one-shot preparation, proxy immunity, and parallel execution in both **project mode** and **no-project mode**.

| Subcommand | Purpose | Network |
|---|---|---|
| `preflight` | Resolve native `mineru-open-api` Go binary, check local auth token (`--token` > `MINERU_TOKEN` > `~/.mineru/config.yaml`), probe output writability, inspect PDF page count / size / scanned status / auto-language (`en`/`ch`), and check `fitz`/Poppler availability. | No |
| `cloud` | Run `preflight` + proxy-hardened `mineru-open-api extract` (or `flash-extract`) across 1 or more files/directories (`--concurrency 4` default). Includes transient retry, proxy-strip -> proxy-fallback switching, flash->extract fallback, and direct Python ZIP-EOF recovery if `cdn-mineru.openxlab.org.cn` drops TLS. | Yes |
| `figures` | Run standalone local PDF figure localization & cropping across 1 or more PDFs/directories (`--local-concurrency` / `--concurrency` multi-process batch). Add `--with-overview` for pure-local figure extraction without MinerU. | No |
| `finalize` | Parallel multi-PDF merge across batch directories (`--local-concurrency` / `--concurrency`): reuse `figure_crops/*.png`, enrich PDF captions if missing, incrementally crop `<stem>.json`-only targets, rewrite Markdown, run `--clean-md`, build `figures_overview.{pdf,jpg}`, and prune when QA passes. | No |
| `run` | One-shot pipeline: parallel `preflight` → decoupled Cloud I/O pool (`--concurrency 4`) + Local CPU process pool (`--local-concurrency`, auto up to `4`, bounded inner threads) executing `cloud` || `figures` → streaming `finalize`. | Yes |
| `crawl` | Proxy-hardened `mineru-open-api crawl` for HTTP/HTTPS URLs (`--concurrency 4` default for multiple URLs). | Yes |

### Automatic Safeguards in `mineru_pipeline.py`

1. **Native Binary Bypass**: On Windows, prefers `node_modules/mineru-open-api-win32-x64/bin/mineru-open-api.exe` directly over the `.ps1`/Node wrapper (~58 ms vs ~230 ms startup, immune to PowerShell argument-splitting quirks).
2. **Instant Local Auth Lookup**: Reads `~/.mineru/config.yaml` / `MINERU_TOKEN` / `--token` directly without spawning `mineru-open-api auth --show`.
3. **Proxy Stripping & Direct ZIP Recovery**: Clears `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` (upper/lowercase) and sets `NO_PROXY` for `.openxlab.org.cn,cdn-mineru.openxlab.org.cn,.mineru.net,mineru.net` by default; falls back to parent proxy if direct connect fails. If server parsing completes (`status=done`) and CDN download fails with `EOF`, extracts the CDN ZIP URL from CLI output and downloads/extracts it directly in Python (blocking `../` traversal).
4. **Parallel Batch Preflight, Decoupled Pools & Dependency Gate**: When checking multi-PDF directories, runs `inspect_pdf_fast` concurrently across threads, verifies core figure dependencies (`numpy`, `PIL`, `scipy`, plus `fitz`/Poppler) upfront, auto-detects `en` vs `ch`, and enables `--ocr` when extracted text is near-empty. Multi-PDF `run`, `figures`, and `finalize` use `ProcessPoolExecutor` (auto up to 4 workers) with dynamically capped per-PDF inner threads so nested concurrency never oversubscribes CPU cores, while `run` streams completed cloud items straight into `finalize` without stalling cloud slots.
5. **Default Output Directories**: Single file `<dir>/paper.pdf` → `<dir>/paper_parsed/`; batch folder `<out>/<stem>/` (or `<dir>_parsed/<stem>/` when `-o` is omitted).

## Installation & Upgrade

```bash
# Install or upgrade via npm
npm install -g mineru-open-api

# Or via Go (macOS/Linux)
go install github.com/opendatalab/MinerU-Ecosystem/cli/mineru-open-api@latest

# Verify
mineru-open-api version
```

## Authentication

Only required for `extract` and `crawl` (not `flash-extract`).

```bash
mineru-open-api auth              # Interactive token setup (create token at https://mineru.net/apiManage/token)
mineru-open-api auth --verify     # Verify current token
export MINERU_TOKEN="your-token"  # Or set via environment variable
```

Token resolution order: `--token` flag > `MINERU_TOKEN` env > `~/.mineru/config.yaml`.

## Supported Input Formats

| Format | `flash-extract` | `extract` |
|--------|:---------------:|:---------:|
| PDF (`.pdf`) | Yes | Yes |
| Images (`.png`, `.jpg`, `.jpeg`, `.jp2`, `.webp`, `.gif`, `.bmp`) | Yes | Yes |
| Word (`.docx`) | Yes | Yes |
| Word (`.doc`) | No | Yes |
| PowerPoint (`.pptx`) | Yes | Yes |
| PowerPoint (`.ppt`) | No | Yes |
| Excel (`.xlsx`) | Yes | Yes |
| Excel (`.xls`) | No | Yes |
| HTML (`.html`) | No | Yes |
| URLs (remote files) | Yes | Yes |

`mineru-open-api crawl` accepts any HTTP/HTTPS URL and converts web content to Markdown/HTML/JSON.

## Raw CLI Flags Reference

### `flash-extract`
`--output`/`-o`, `--language` (default `ch`), `--pages` (page range), `--timeout` (default `900s`).
Limits: 10 MB / 20 pages per file.

### `extract`
`--output`/`-o`, `--format`/`-f` (`md`/`json`/`html`/`latex`/`docx`), `--model` (`vlm`/`pipeline`/`html`), `--ocr`, `--formula`, `--table`, `--language`, `--pages`, `--timeout`, `--list`, `--concurrency`.

- `--model vlm`: higher accuracy on complex layouts; rare hallucination risk.
- `--model pipeline`: zero-hallucination reliability.

### `crawl`
`--output`/`-o`, `--format`/`-f` (`md`/`json`/`html`), `--timeout`, `--list`, `--concurrency`.

## Supported `--language` Values

### Standalone Language Packs

| Value | Included Languages | Notes |
|-------|--------------------|-------|
| `ch` | Chinese, English, Chinese Traditional | 中英文（默认） |
| `ch_server` | Chinese, English, Chinese Traditional, Japanese | 繁体、手写体 |
| `en` | English | 纯英文 |
| `japan` | Chinese, English, Chinese Traditional, Japanese | 日文为主 |
| `korean` | Korean, English | 韩文 |
| `chinese_cht` | Chinese, English, Chinese Traditional, Japanese | 繁体中文为主 |
| `ta` | Tamil, English | 泰米尔文 |
| `te` | Telugu, English | 泰卢固文 |
| `ka` | Kannada | 卡纳达文 |
| `el` | Greek, English | 希腊文 |
| `th` | Thai, English | 泰文 |

### Language Family Packs

| Value | Script / Family | Included Languages |
|-------|-----------------|--------------------|
| `latin` | Latin script | French, German, Afrikaans, Italian, Spanish, Portuguese, Dutch, Polish, Swedish, Turkish, Vietnamese, etc. |
| `arabic` | Arabic script | Arabic, Persian, Uyghur, Urdu, Pashto, Kurdish, Sindhi, Balochi, English |
| `cyrillic` | Cyrillic script | Russian, Belarusian, Ukrainian, Serbian (Cyrillic), Bulgarian, Mongolian, Kazakh, etc. |
| `east_slavic` | East Slavic | Russian, Belarusian, Ukrainian, English |
| `devanagari` | Devanagari script | Hindi, Marathi, Nepali, Sanskrit, English |

Upstream CLI docs: https://github.com/opendatalab/MinerU-Ecosystem/tree/main/cli
