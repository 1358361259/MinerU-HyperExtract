#!/usr/bin/env python3
"""Unified preflight, auth, proxy-hardened cloud extraction, and parallel pipeline for MinerU.

Supports both execution modes cleanly with zero manual shell env/quoting setup:
- Unsandboxed / No-project / Batch mode (`run`): preflight + parallel cloud & local
  figure extraction + unified finalize (rewrite, clean-md, overview, prune).
- Project split mode (`cloud` || `figures` -> `finalize`): runs cloud extraction
  unsandboxed while local figure extraction and finalize stay inside the sandbox.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

NO_PROXY_DOMAINS = (
    "127.0.0.1,localhost,::1,.openxlab.org.cn,cdn-mineru.openxlab.org.cn,"
    ".mineru.net,mineru.net,.aliyuncs.com,.volces.com"
)
PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)

FLASH_MAX_BYTES = 10 * 1024 * 1024
FLASH_MAX_PAGES = 20
FLASH_SUPPORTED_EXTS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".bmp",
    ".docx",
    ".pptx",
    ".xls",
    ".xlsx",
}
EXTRACT_SUPPORTED_EXTS = FLASH_SUPPORTED_EXTS | {".jp2", ".doc", ".ppt", ".html", ".htm"}

ZIP_URL_RE = re.compile(r'https://[^\s"\'<>]+\.zip(?:\?[^\s"\'<>]+)?', re.I)
CONNECT_ERROR_RE = re.compile(
    r"(?:dial\s+tcp|no\s+such\s+host|connection\s+refused|network\s+is\s+unreachable|"
    r"proxyconnect|context\s+deadline\s+exceeded|i/o\s+timeout)",
    re.I,
)
ZIP_EOF_ERROR_RE = re.compile(
    r"(?:download\s+zip|unexpected\s+EOF|:\s*EOF\b|TLS\s+handshake\s+timeout|http2:\s+client\s+connection)",
    re.I,
)
NON_RETRYABLE_ERROR_RE = re.compile(
    r"(?:\[-?401\]|unauthorized|invalid\s+token|token\s+expired|authentication\s+failed|"
    r"file\s+not\s+found|unsupported\s+format|\[-10002\]|exceeds\s+limit|pages\s+exceed)",
    re.I,
)
FLASH_LIMIT_RE = re.compile(
    r"(?:429|rate\s*limit|too\s+many\s+requests|exceeds?\s+(?:10\s*MB|20\s*pages|limit)|"
    r"file\s+too\s+large|too\s+many\s+pages)",
    re.I,
)
TRANSIENT_ERROR_RE = re.compile(
    r"(?:429|500|502|503|504|timeout|timed\s+out|temporary|connection\s+reset|EOF|try\s+again)",
    re.I,
)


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


def _win_long_path(path: Path) -> str:
    raw = str(path)
    if os.name == "nt" and not raw.startswith("\\\\?\\") and len(raw) >= 240:
        if raw.startswith("\\\\"):
            return "\\\\?\\UNC\\" + raw.lstrip("\\")
        return "\\\\?\\" + raw
    return raw


def _is_url(value: str) -> bool:
    return bool(re.match(r"^https?://", value.strip(), re.I))


def resolve_mineru_cli() -> dict[str, Any]:
    """Resolve native platform binary directly (skipping slow Node/PS1 wrappers when found)."""
    exe = ".exe" if os.name == "nt" else ""
    env_bin = os.environ.get("MINERU_CLI_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file():
            return {"bin": str(p), "kind": "env"}

    arch_raw = platform.machine().lower()
    arch = "arm64" if arch_raw in ("arm64", "aarch64") else "x64"
    plat = "win32" if os.name == "nt" else ("darwin" if sys.platform == "darwin" else "linux")
    pkg_name = f"mineru-open-api-{plat}-{arch}"
    bin_name = f"mineru-open-api{exe}"

    which_cli = shutil.which("mineru-open-api")
    search_roots: list[Path] = []
    if which_cli:
        which_path = Path(which_cli).resolve()
        search_roots.extend([which_path.parent, which_path.parent.parent])
    if os.name == "nt":
        for candidate_dir in (
            Path(os.environ.get("APPDATA", "")) / "npm",
            Path(r"D:\nodejs\node_global"),
            Path(r"C:\Program Files\nodejs"),
        ):
            if str(candidate_dir).strip():
                search_roots.append(candidate_dir)
    else:
        search_roots.extend(
            [
                Path.home() / ".npm-global" / "bin",
                Path("/usr/local/bin"),
                Path("/opt/homebrew/bin"),
            ]
        )

    for root in search_roots:
        for base in (root, root / "node_modules" / "mineru-open-api", root / "lib" / "node_modules" / "mineru-open-api"):
            native = base / "node_modules" / pkg_name / "bin" / bin_name
            if native.is_file():
                return {"bin": str(native), "kind": "native"}
            # Also check direct sibling package in flat npm layouts
            flat = base.parent / pkg_name / "bin" / bin_name
            if flat.is_file():
                return {"bin": str(flat), "kind": "native"}

    if which_cli:
        resolved = Path(which_cli).resolve()
        if resolved.suffix.lower() == ".exe" or os.name != "nt":
            return {"bin": str(resolved), "kind": "path"}
        # On Windows, avoid .ps1 overhead if .cmd exists or keep resolved
        cmd_sib = resolved.with_suffix(".cmd")
        if cmd_sib.is_file():
            return {"bin": str(cmd_sib), "kind": "cmd"}
        return {"bin": str(resolved), "kind": "wrapper"}

    return {"bin": None, "kind": "missing"}


def detect_auth_token(explicit_token: str | None = None) -> dict[str, Any]:
    """Read token locally in <1ms without spawning subprocesses; never exposes secret value."""
    if explicit_token and explicit_token.strip():
        return {"available": True, "source": "flag"}
    env_tok = os.environ.get("MINERU_TOKEN", "").strip()
    if env_tok:
        return {"available": True, "source": "env"}

    cfg_candidates = [
        Path.home() / ".mineru" / "config.yaml",
        Path.home() / ".mineru" / "config.yml",
    ]
    for cfg in cfg_candidates:
        if not cfg.is_file():
            continue
        try:
            text = cfg.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            m = re.match(r'^token\s*:\s*(.+)$', stripped, re.I)
            if m:
                val = m.group(1).strip().strip("\"'")
                if val and val.lower() not in ("null", "none", "~"):
                    return {"available": True, "source": "config", "configPath": str(cfg)}
    return {"available": False, "source": None}


def inspect_pdf_fast(pdf_path: Path) -> dict[str, Any]:
    """Inspect PDF page count, text layer, CJK ratio, and rotation pages in <50ms."""
    size_bytes = pdf_path.stat().st_size
    info: dict[str, Any] = {
        "sizeBytes": size_bytes,
        "sizeMB": round(size_bytes / (1024 * 1024), 2),
        "pageCount": None,
        "totalTextChars": None,
        "scanned": False,
        "detectedLanguage": "ch",
        "rotatedPages": [],
    }
    fitz = _try_import_fitz()
    if fitz is not None:
        try:
            with fitz.open(_win_long_path(pdf_path)) as doc:
                n_pages = len(doc)
                total_chars = 0
                cjk_chars = 0
                latin_chars = 0
                rotated: list[int] = []
                for idx, page in enumerate(doc):
                    if page.rotation:
                        rotated.append(idx + 1)
                    txt = page.get_text()
                    total_chars += len(txt.strip())
                    if idx < 3:
                        for ch in txt:
                            if "\u4e00" <= ch <= "\u9fff":
                                cjk_chars += 1
                            elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                                latin_chars += 1
                scanned = n_pages > 0 and total_chars < max(40, n_pages * 8)
                detected_lang = "ch" if cjk_chars >= 20 or cjk_chars > latin_chars * 0.12 else "en"
                info.update(
                    {
                        "pageCount": n_pages,
                        "totalTextChars": total_chars,
                        "scanned": scanned,
                        "detectedLanguage": detected_lang,
                        "rotatedPages": rotated,
                    }
                )
                return info
        except Exception as exc:
            info["inspectWarning"] = str(exc)

    # Lightweight fallback using pdfinfo if fitz isn't available
    pdfinfo = shutil.which("pdfinfo")
    if not pdfinfo and os.name == "nt":
        cand = Path(r"D:\poppler\Library\bin\pdfinfo.exe")
        if cand.is_file():
            pdfinfo = str(cand)
    if pdfinfo:
        try:
            proc = subprocess.run(
                [pdfinfo, str(pdf_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            m = re.search(r"^Pages:\s*(\d+)", proc.stdout, re.M)
            if m:
                info["pageCount"] = int(m.group(1))
        except Exception:
            pass
    return info


def _resolve_input_items(inputs: list[str]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for raw in inputs:
        cleaned = raw.strip()
        if not cleaned:
            continue
        if _is_url(cleaned):
            items.append({"kind": "url", "raw": cleaned, "stem": _url_stem(cleaned)})
            continue
        p = Path(cleaned).expanduser()
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        else:
            p = p.resolve()
        if p.is_dir():
            pdfs = sorted(p.glob("*.pdf"))
            if not pdfs:
                raise FileNotFoundError(f"No PDF files found in directory: {p}")
            for pdf in pdfs:
                items.append({"kind": "file", "path": pdf, "stem": pdf.stem})
        elif p.is_file():
            items.append({"kind": "file", "path": p, "stem": p.stem})
        else:
            raise FileNotFoundError(f"Input path not found: {p}")
    if not items:
        raise ValueError("No valid input files or URLs provided.")
    return items


def _url_stem(url: str) -> str:
    tail = url.split("?")[0].rstrip("/").rsplit("/", 1)[-1]
    stem = Path(tail).stem if tail else "document"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem) or "document"


def _resolve_out_dir(
    item: dict[str, Any],
    explicit_out: Path | None,
    *,
    is_batch: bool,
) -> Path:
    if explicit_out is not None:
        out = explicit_out.expanduser().resolve()
        return (out / item["stem"]) if is_batch else out
    if item["kind"] == "file":
        src: Path = item["path"]
        return src.parent / f"{src.stem}_parsed"
    return Path.cwd() / f"{item['stem']}_parsed"


def _verify_writable_dir(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    probe = target_dir / f".mineru_write_probe_{os.getpid()}"
    probe.write_text("ok", encoding="utf-8")
    probe.unlink()


def _resolve_local_concurrency(item_count: int, requested: int | None) -> int:
    """Choose local CPU process/worker concurrency across multi-PDF batches."""
    if item_count <= 1:
        return 1
    if requested is not None:
        return max(1, min(int(requested), item_count))
    cpu = os.cpu_count() or 4
    auto_cap = min(4, max(2, cpu // 4))
    return min(item_count, auto_cap)


def _inner_workers_for_batch(local_workers: int) -> int | None:
    """Cap per-PDF inner threads during multi-PDF runs to prevent thread oversubscription."""
    if local_workers <= 1:
        return None
    cpu = os.cpu_count() or 4
    budget = min(12, max(4, cpu))
    return max(1, min(4, budget // local_workers))


def _create_local_executor(max_workers: int, *, use_processes: bool = True) -> Any:
    """Create a multi-process CPU executor with clean fallback to threads if spawning is restricted."""
    if use_processes:
        if sys.dont_write_bytecode:
            os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        try:
            return ProcessPoolExecutor(max_workers=max_workers)
        except (PermissionError, OSError, NotImplementedError, RuntimeError):
            pass
    return ThreadPoolExecutor(max_workers=max_workers)


def run_preflight(
    inputs: list[str],
    *,
    out: Path | None = None,
    language: str = "auto",
    formats: str = "md,json",
    model: str | None = None,
    pages: str | None = None,
    ocr: bool = False,
    token: str | None = None,
    base_url: str | None = None,
    prefer_flash: bool = False,
    need_figures: bool = True,
) -> dict[str, Any]:
    """Validate CLI, auth, paths, permissions, PDF metadata, and routing before execution."""
    cli = resolve_mineru_cli()
    auth = detect_auth_token(token)
    fitz_ok = _try_import_fitz() is not None
    poppler_ok = False
    poppler_error: str | None = None
    core_deps_error: str | None = None
    if need_figures:
        for mod_name in ("numpy", "PIL", "scipy"):
            try:
                __import__(mod_name)
            except Exception as exc:
                core_deps_error = f"Missing Python figure dependency `{mod_name}`: {exc}"
                break
        try:
            import extract_pdf_figures as epf

            poppler_ok = epf.resolve_poppler_bin() is not None
        except Exception as exc:
            poppler_error = str(exc)

    items = _resolve_input_items(inputs)
    is_batch = len(items) > 1 or (len(inputs) == 1 and not _is_url(inputs[0]) and Path(inputs[0]).expanduser().is_dir())

    pdf_info_by_idx: dict[int, dict[str, Any]] = {}
    pdf_indices = [
        idx
        for idx, it in enumerate(items)
        if it["kind"] == "file" and it["path"].suffix.lower() == ".pdf"
    ]
    if len(pdf_indices) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(pdf_indices))) as pool:
            futs = {idx: pool.submit(inspect_pdf_fast, items[idx]["path"]) for idx in pdf_indices}
            for idx, fut in futs.items():
                pdf_info_by_idx[idx] = fut.result()
    elif len(pdf_indices) == 1:
        idx0 = pdf_indices[0]
        pdf_info_by_idx[idx0] = inspect_pdf_fast(items[idx0]["path"])

    planned: list[dict[str, Any]] = []
    errors: list[str] = []

    for item_idx, item in enumerate(items):
        out_dir = _resolve_out_dir(item, out, is_batch=is_batch)
        try:
            _verify_writable_dir(out_dir)
        except Exception as exc:
            errors.append(f"Output directory not writable ({out_dir}): {exc}")
            continue

        entry: dict[str, Any] = {
            "kind": item["kind"],
            "stem": item["stem"],
            "outDir": str(out_dir),
        }
        if item["kind"] == "file":
            src: Path = item["path"]
            ext = src.suffix.lower()
            entry["input"] = str(src)
            entry["ext"] = ext
            if ext == ".pdf":
                entry.update(pdf_info_by_idx.get(item_idx) or inspect_pdf_fast(src))
            else:
                size_bytes = src.stat().st_size
                entry.update(
                    {
                        "sizeBytes": size_bytes,
                        "sizeMB": round(size_bytes / (1024 * 1024), 2),
                        "pageCount": None,
                        "scanned": False,
                        "detectedLanguage": "ch",
                        "rotatedPages": [],
                    }
                )
        else:
            entry.update(
                {
                    "input": item["raw"],
                    "ext": Path(item["raw"].split("?")[0]).suffix.lower(),
                    "sizeBytes": None,
                    "sizeMB": None,
                    "pageCount": None,
                    "scanned": False,
                    "detectedLanguage": "ch",
                    "rotatedPages": [],
                }
            )

        chosen_lang = entry["detectedLanguage"] if language == "auto" else language
        use_ocr = bool(ocr or entry.get("scanned"))
        can_flash = (
            entry["ext"] in FLASH_SUPPORTED_EXTS
            and (entry["sizeBytes"] is None or entry["sizeBytes"] <= FLASH_MAX_BYTES)
            and (entry["pageCount"] is None or entry["pageCount"] <= FLASH_MAX_PAGES)
        )

        if prefer_flash and can_flash and not model and formats in ("md", "md,json") and not auth["available"]:
            route = "flash-extract"
        elif auth["available"]:
            route = "extract"
        elif can_flash:
            route = "flash-extract"
        else:
            route = "blocked_no_auth"
            errors.append(
                f"{item['stem']}: exceeds flash-extract limits (10 MB / 20 pages) or unsupported format and no MinerU API token is configured. "
                "Run `mineru-open-api auth` or set `MINERU_TOKEN`."
            )

        if entry["kind"] == "file" and entry["ext"] not in EXTRACT_SUPPORTED_EXTS:
            route = "unsupported_format"
            errors.append(f"{item['stem']}: unsupported file format {entry['ext']}")

        entry["route"] = route
        entry["language"] = chosen_lang
        entry["ocr"] = use_ocr
        entry["formats"] = "md" if route == "flash-extract" else formats
        entry["model"] = model
        entry["pages"] = pages
        entry["baseUrl"] = base_url
        planned.append(entry)

    if cli["bin"] is None:
        errors.append("`mineru-open-api` CLI not found on PATH. Install via `npm install -g mineru-open-api`.")
    if core_deps_error:
        errors.append(core_deps_error)
    if need_figures and not (fitz_ok or poppler_ok):
        errors.append(poppler_error or "Neither PyMuPDF (`fitz`) nor Poppler (`pdftohtml`, `pdftoppm`) is available.")

    return {
        "ok": len(errors) == 0,
        "cli": cli,
        "auth": auth,
        "proxyEnvDetected": any(bool(os.environ.get(k)) for k in PROXY_ENV_KEYS),
        "fitzAvailable": fitz_ok,
        "popplerAvailable": poppler_ok,
        "isBatch": is_batch,
        "items": planned,
        "errors": errors,
    }


def build_clean_proxy_env(*, strip_proxies: bool = True, token: str | None = None) -> dict[str, str]:
    """Construct subprocess env that bypasses local HTTP proxies for MinerU/CDN hosts."""
    env = os.environ.copy()
    if strip_proxies:
        for key in PROXY_ENV_KEYS:
            env.pop(key, None)
    existing_np = env.get("NO_PROXY") or env.get("no_proxy") or ""
    merged_parts: list[str] = []
    for part in [*NO_PROXY_DOMAINS.split(","), *existing_np.split(",")]:
        item = part.strip()
        if item and item not in merged_parts:
            merged_parts.append(item)
    no_proxy_val = ",".join(merged_parts)
    env["NO_PROXY"] = no_proxy_val
    env["no_proxy"] = no_proxy_val
    if token:
        env["MINERU_TOKEN"] = token
    return env


def extract_zip_url_from_error(output_text: str) -> str | None:
    """Extract MinerU result ZIP download URL from CLI error output."""
    m = ZIP_URL_RE.search(output_text or "")
    return m.group(0) if m else None


def download_and_extract_result_zip(
    zip_url: str,
    out_dir: Path,
    stem: str,
    *,
    timeout: int = 180,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Recover from `mineru-open-api` TLS EOF by downloading the result ZIP directly without proxies."""
    out_dir.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_err: Exception | None = None
    zip_bytes: bytes | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(
                zip_url,
                headers={"User-Agent": "MinerU-Pipeline/1.0"},
            )
            with opener.open(req, timeout=timeout) as resp:
                zip_bytes = resp.read()
            break
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                time.sleep(2.0 * attempt)

    if zip_bytes is None:
        raise RuntimeError(f"Direct ZIP recovery download failed after {max_attempts} attempts: {last_err}")

    extracted: list[str] = []
    out_resolved = out_dir.resolve()
    import io

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename.replace("\\", "/").lstrip("/"))
            if not rel.parts or ".." in rel.parts:
                continue
            name_low = rel.name.lower()
            # Map MinerU ZIP internal filenames to mineru-open-api's <stem>.* convention
            if rel.name == "full.md":
                dest_rel = Path(f"{stem}.md")
            elif name_low.endswith("_content_list.json") or name_low == "content_list.json":
                dest_rel = Path(f"{stem}.json")
            else:
                dest_rel = rel
            dest = (out_resolved / dest_rel).resolve()
            if out_resolved not in dest.parents and dest != out_resolved:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            extracted.append(str(dest_rel.as_posix()))

    return {"recovered": True, "zipUrl": zip_url, "filesCount": len(extracted)}


def _build_cli_args(
    cli_bin: str,
    item: dict[str, Any],
    *,
    route: str,
    timeout: int,
    token: str | None = None,
) -> list[str]:
    cmd = [cli_bin, route, item["input"], "-o", item["outDir"]]
    if route == "extract":
        cmd.extend(["-f", item.get("formats") or "md,json"])
        if item.get("model"):
            cmd.extend(["--model", item["model"]])
    if item.get("language"):
        cmd.extend(["--language", item["language"]])
    if item.get("ocr"):
        cmd.append("--ocr")
    if item.get("pages"):
        cmd.extend(["--pages", item["pages"]])
    if timeout > 0:
        cmd.extend(["--timeout", str(timeout)])
    if item.get("baseUrl"):
        cmd.extend(["--base-url", item["baseUrl"]])
    if token:
        cmd.extend(["--token", token])
    return cmd


def _find_extracted_outputs(out_dir: Path) -> dict[str, Any]:
    mds = [
        p
        for p in sorted(out_dir.glob("*.md"))
        if not p.name.endswith(".raw.md")
    ]
    if not mds:
        mds = [
            p
            for p in sorted(out_dir.rglob("*.md"))
            if not p.name.endswith(".raw.md") and "figure_crops" not in p.parts
        ]
    jsons = [
        p
        for p in sorted(out_dir.glob("*.json"))
        if p.name.lower() not in ("figures.json", "manifest.json", "layout.json", "_meta.json")
    ]
    return {
        "mdFile": str(mds[0]) if mds else None,
        "jsonFile": str(jsons[0]) if jsons else None,
        "hasRawImages": (out_dir / "images").is_dir(),
    }


def run_cloud_item(
    cli_bin: str,
    item: dict[str, Any],
    *,
    auth_available: bool,
    timeout: int = 600,
    token: str | None = None,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Execute mineru-open-api on one item with proxy stripping, transient retries, and ZIP-EOF recovery."""
    t0 = time.perf_counter()
    route = item["route"]
    out_dir = Path(item["outDir"])
    stem = item["stem"]

    if route not in ("extract", "flash-extract"):
        return {
            "stem": stem,
            "ok": False,
            "route": route,
            "error": f"Cannot run cloud extraction for route '{route}'",
            "elapsedSec": round(time.perf_counter() - t0, 2),
        }

    proxy_detected = any(bool(os.environ.get(k)) for k in PROXY_ENV_KEYS)
    strip_modes = [True, False] if proxy_detected else [True]
    last_output = ""
    last_rc = 1

    for strip_proxies in strip_modes:
        env = build_clean_proxy_env(strip_proxies=strip_proxies, token=token)
        attempt = 0
        while attempt <= max_retries:
            cmd = _build_cli_args(cli_bin, item, route=route, timeout=timeout, token=token)
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(timeout + 60, 120),
            )
            last_rc = proc.returncode
            last_output = proc.stdout or ""
            if last_rc == 0:
                outputs = _find_extracted_outputs(out_dir)
                return {
                    "stem": stem,
                    "ok": True,
                    "route": route,
                    "language": item.get("language"),
                    "ocr": bool(item.get("ocr")),
                    "proxyStripped": strip_proxies,
                    "attempts": attempt + 1,
                    "zipRecovered": False,
                    "elapsedSec": round(time.perf_counter() - t0, 2),
                    **outputs,
                }

            # Check ZIP-EOF failure after server parse finished: recover ZIP directly!
            zip_url = extract_zip_url_from_error(last_output)
            if zip_url and ZIP_EOF_ERROR_RE.search(last_output):
                try:
                    rec = download_and_extract_result_zip(zip_url, out_dir, stem)
                    outputs = _find_extracted_outputs(out_dir)
                    if outputs["mdFile"]:
                        return {
                            "stem": stem,
                            "ok": True,
                            "route": route,
                            "language": item.get("language"),
                            "ocr": bool(item.get("ocr")),
                            "proxyStripped": strip_proxies,
                            "attempts": attempt + 1,
                            "zipRecovered": True,
                            "recovery": rec,
                            "elapsedSec": round(time.perf_counter() - t0, 2),
                            **outputs,
                        }
                except Exception as rec_exc:
                    last_output = f"{last_output}\nZIP recovery error: {rec_exc}"

            # Auto-fallback from flash-extract -> extract if token is available
            if route == "flash-extract" and auth_available and FLASH_LIMIT_RE.search(last_output):
                route = "extract"
                item = {**item, "route": "extract", "formats": item.get("formats") or "md,json"}
                continue

            if NON_RETRYABLE_ERROR_RE.search(last_output):
                break

            # If clean env failed to connect at all and parent had a proxy, try fallback env mode
            if strip_proxies and len(strip_modes) > 1 and CONNECT_ERROR_RE.search(last_output):
                break

            if TRANSIENT_ERROR_RE.search(last_output) and attempt < max_retries:
                time.sleep(3.0 if attempt == 0 else 8.0)
                attempt += 1
                continue
            break

        if not (strip_proxies and len(strip_modes) > 1 and CONNECT_ERROR_RE.search(last_output)):
            break

    tail_lines = [ln.strip() for ln in last_output.splitlines() if ln.strip()][-8:]
    return {
        "stem": stem,
        "ok": False,
        "route": route,
        "exitCode": last_rc,
        "error": " | ".join(tail_lines) or f"mineru-open-api exited with code {last_rc}",
        "elapsedSec": round(time.perf_counter() - t0, 2),
    }


def _finalize_one(
    item: dict[str, Any],
    *,
    dpi: int = 500,
    render_backend: str = "auto",
    poppler_bin: Path | None = None,
    clean_md: bool = True,
    clean_intermediates: bool = True,
    keep_backup: bool = False,
    save_json: bool = False,
    no_contact_sheet: bool = False,
    overlay_sheet: bool = False,
    parsed_pages: dict[int, dict[str, Any]] | None = None,
    pre_extracted_figures: list[dict[str, Any]] | None = None,
    inner_workers: int | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run finalize on one PDF/output directory in-process (reusing crops & parsed_pages)."""
    import extract_pdf_figures as epf

    t0 = time.perf_counter()
    out_dir = Path(item["outDir"]).resolve()
    pdf_path = Path(item["input"]).resolve() if item.get("kind") == "file" and item.get("ext") == ".pdf" else None
    try:
        manifest_path, content_path = epf.find_mineru_semantic_files(out_dir)
        mineru_dir = out_dir if (manifest_path or content_path or epf.find_primary_markdown_file(out_dir)) else None

        existing_figures: list[dict[str, Any]] = []
        if pre_extracted_figures:
            existing_figures = [
                dict(fig)
                for fig in pre_extracted_figures
                if isinstance(fig, dict) and fig.get("label") and fig.get("cropPath") and Path(str(fig["cropPath"])).is_file()
            ]
        if not existing_figures:
            existing_figures = epf.load_existing_figure_crops(out_dir)
        pages: dict[int, dict[str, Any]] = parsed_pages if parsed_pages is not None else {}
        pdf_parse_error: str | None = None

        def _ensure_pages() -> dict[int, dict[str, Any]]:
            nonlocal pages, pdf_parse_error
            if pages or not pdf_path or not pdf_path.is_file():
                return pages
            try:
                resolved_poppler = None
                try:
                    resolved_poppler = epf.resolve_poppler_bin(poppler_bin)
                except Exception:
                    resolved_poppler = None
                pages = epf.parse_pdf_pages(pdf_path, poppler_bin=resolved_poppler, backend=render_backend)
            except Exception as exc:
                pdf_parse_error = str(exc)
                pages = {}
            return pages

        def _enrich_missing_captions(figs: list[dict[str, Any]]) -> None:
            if not figs or not pdf_path or not pdf_path.is_file():
                return
            if all((f.get("captionText") or "").strip() for f in figs):
                return
            pgs = _ensure_pages()
            if not pgs:
                return
            cap_targets = epf.build_case_targets(
                pgs,
                mineru_dir=mineru_dir,
                semantic_files=(manifest_path, content_path),
            )
            by_page_label: dict[tuple[str, int], str] = {}
            by_label: dict[str, str] = {}
            for tgt in cap_targets:
                norm = epf.normalize_label(tgt.label)
                cap_txt = (tgt.caption_text or "").strip()
                if not cap_txt:
                    continue
                by_page_label.setdefault((norm, tgt.page_number), cap_txt)
                by_label.setdefault(norm, cap_txt)
            for fig in figs:
                if (fig.get("captionText") or "").strip():
                    continue
                norm = epf.normalize_label(str(fig.get("label") or ""))
                pno = int(fig.get("captionPageNumber") or fig.get("pageNumber") or 0)
                filled = by_page_label.get((norm, pno)) or by_label.get(norm)
                if filled:
                    fig["captionText"] = filled

        # Incremental check: if MinerU semantic JSON reports labels missing from existing crops
        # (for instance on scanned PDFs where --no-mineru found 0 targets), crop ONLY missing labels.
        missing_from_json: list[str] = []
        if existing_figures and content_path and pdf_path and pdf_path.is_file():
            existing_labels = {epf.normalize_label(str(f.get("label") or "")) for f in existing_figures}
            json_targets = epf.targets_from_content_list(content_path)
            missing_from_json = sorted(
                {epf.normalize_label(t.label) for t in json_targets if epf.normalize_label(t.label) not in existing_labels}
            )

        payload: dict[str, Any]
        if not existing_figures and pdf_path and pdf_path.is_file():
            # Either 0-figure paper OR scanned PDF where initial --no-mineru found nothing;
            # run full extraction WITH MinerU dir (fast when 0 targets).
            payload = epf.extract_figures_from_pdf(
                pdf_path=pdf_path,
                out_dir=out_dir,
                mineru_dir=mineru_dir,
                dpi=dpi,
                poppler_bin=poppler_bin,
                make_overview=False,
                make_overlays=overlay_sheet,
                render_backend=render_backend,
                parsed_pages_out=pages,
                max_workers=inner_workers,
            )
        elif missing_from_json and pdf_path and pdf_path.is_file():
            inc_payload = epf.extract_figures_from_pdf(
                pdf_path=pdf_path,
                out_dir=out_dir,
                mineru_dir=mineru_dir,
                dpi=dpi,
                requested_labels=set(missing_from_json),
                poppler_bin=poppler_bin,
                make_overview=False,
                make_overlays=overlay_sheet,
                render_backend=render_backend,
                parsed_pages_out=pages,
                max_workers=inner_workers,
            )
            merged_figs = epf.load_existing_figure_crops(out_dir)
            if pre_extracted_figures:
                cap_by_id = {
                    str(f.get("id") or ""): f.get("captionText")
                    for f in pre_extracted_figures
                    if isinstance(f, dict) and (f.get("captionText") or "").strip()
                }
                for mf in merged_figs:
                    if not (mf.get("captionText") or "").strip() and str(mf.get("id") or "") in cap_by_id:
                        mf["captionText"] = cap_by_id[str(mf.get("id") or "")]
            _enrich_missing_captions(merged_figs)
            payload = {
                "status": "ok" if not inc_payload.get("missingFigures") else inc_payload.get("status", "partial"),
                "algorithmVersion": epf.ALGORITHM_VERSION,
                "mode": "finalize-incremental",
                "pdfPath": str(pdf_path),
                "mineruDir": str(mineru_dir) if mineru_dir else None,
                "cropDir": str((out_dir / "figure_crops").resolve()),
                "targetCount": len(merged_figs) + len(inc_payload.get("missingFigures", [])),
                "cropCount": len(merged_figs),
                "missingCount": len(inc_payload.get("missingFigures", [])),
                "figures": merged_figs,
                "missingFigures": inc_payload.get("missingFigures", []),
                "contactSheet": None,
                "overviewPdf": None,
                "overlaySheet": inc_payload.get("overlaySheet"),
            }
        else:
            if existing_figures:
                _enrich_missing_captions(existing_figures)
            if clean_md and pdf_path and pdf_path.is_file():
                _ensure_pages()
            payload = {
                "status": "ok" if existing_figures else "no_figures",
                "algorithmVersion": epf.ALGORITHM_VERSION,
                "mode": "finalize",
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

        md_file = epf.find_primary_markdown_file(mineru_dir or out_dir)
        placement_ok = True
        allow_strip_raw = bool(clean_intermediates and (payload.get("missingCount", 0) == 0))

        if md_file and payload.get("figures"):
            rewrite_res = epf.rewrite_mineru_markdown(
                md_file,
                payload["figures"],
                content_list_path=content_path,
                keep_backup=keep_backup,
                strip_remaining_raw_images=allow_strip_raw,
            )
            payload["markdownRewrite"] = rewrite_res
            placement_ok = bool(rewrite_res.get("placementAudit", {}).get("ok", True))

        if md_file and clean_md:
            if pdf_path and pdf_path.is_file() and not pages and pdf_parse_error is None:
                _ensure_pages()
            resolved_poppler_for_text = None
            if pdf_path and pages:
                try:
                    resolved_poppler_for_text = epf.resolve_poppler_bin(poppler_bin)
                except Exception:
                    resolved_poppler_for_text = None
            payload["textAudit"] = epf.clean_and_audit_markdown_text(
                md_file,
                pages or None,
                apply_fixes=True,
                pdf_path=pdf_path,
                crop_dir=Path(payload["cropDir"]),
                poppler_bin=resolved_poppler_for_text,
                render_backend=render_backend,
                pdf_parse_error=pdf_parse_error,
            )

        if not no_contact_sheet and payload.get("figures"):
            md_caps = epf._markdown_caption_map(md_file)
            overview_path = Path(payload["cropDir"]) / "figures_overview.jpg"
            paper_meta = epf._extract_paper_metadata(
                md_path=md_file,
                pdf_path=pdf_path,
                parsed_pages=pages or None,
            )
            payload["contactSheet"] = epf.build_figures_overview_sheet(
                payload["figures"],
                overview_path,
                caption_overrides=md_caps,
                paper_meta=paper_meta,
                max_workers=inner_workers,
            )
            pdf_candidate = overview_path.with_suffix(".pdf")
            if pdf_candidate.is_file():
                payload["overviewPdf"] = str(pdf_candidate.resolve())

        if md_file:
            payload["preservedHtmlImages"] = epf.preserve_markdown_html_images(
                md_file, mineru_dir or out_dir, Path(payload["cropDir"])
            )

        if clean_intermediates:
            unresolved_html = (
                payload.get("preservedHtmlImages", {}).get("unresolved", []) if md_file else []
            )
            can_clean = payload.get("missingCount", 0) == 0 and placement_ok and not unresolved_html
            if can_clean:
                payload["cleanedIntermediates"] = epf.clean_mineru_intermediates(
                    mineru_dir or out_dir, source_pdf=pdf_path
                )
            else:
                payload["cleanedIntermediates"] = []

        exit_code = 0
        if md_file and payload.get("figures") and not placement_ok:
            payload["status"] = "audit_failed"
            exit_code = 2
        elif payload.get("missingCount", 0) > 0:
            payload["status"] = "partial" if payload.get("cropCount", 0) > 0 else "failed"
            exit_code = 2
        elif payload.get("status") not in ("ok", "no_figures"):
            exit_code = 2

        payload["qaSummary"] = epf.build_qa_summary(payload)

        if save_json:
            json_path = Path(payload["cropDir"]) / "figures.json"
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            payload["jsonPath"] = str(json_path)

        payload["finalizeSec"] = round(time.perf_counter() - t0, 2)
        if item.get("stem"):
            payload["stem"] = item["stem"]
        compact = {k: v for k, v in payload.items() if k != "expectedFigures"}
        return exit_code, compact
    finally:
        epf._release_thread_fitz_docs()


def _figures_batch_worker(job: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Top-level picklable worker for batch `figures` and `run` phase-1 local cropping."""
    import extract_pdf_figures as epf

    it = job["item"]
    t0 = time.perf_counter()
    poppler_bin = Path(job["poppler_bin"]) if job.get("poppler_bin") else None
    try:
        payload = epf.extract_figures_from_pdf(
            pdf_path=Path(it["input"]),
            out_dir=Path(it["outDir"]),
            mineru_dir=None,
            dpi=int(job["dpi"]),
            poppler_bin=poppler_bin,
            make_overview=bool(job.get("make_overview", False)),
            make_overlays=bool(job.get("overlay_sheet", False)),
            render_backend=str(job.get("render_backend", "auto")),
            max_workers=job.get("inner_workers"),
        )
        rc = 0 if payload.get("status") in ("ok", "no_figures") else 2
    except Exception as exc:
        payload = {"status": "error", "error": str(exc), "pdfPath": it.get("input")}
        rc = 1
    finally:
        epf._release_thread_fitz_docs()
    payload["elapsedSec"] = round(time.perf_counter() - t0, 2)
    return rc, {k: v for k, v in payload.items() if k != "expectedFigures"}


def _finalize_batch_worker(job: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Top-level picklable worker for batch `finalize` and `run` phase-2 merging."""
    it = job["item"]
    poppler_bin = Path(job["poppler_bin"]) if job.get("poppler_bin") else None
    try:
        return _finalize_one(
            it,
            dpi=int(job["dpi"]),
            render_backend=str(job.get("render_backend", "auto")),
            poppler_bin=poppler_bin,
            clean_md=bool(job.get("clean_md", True)),
            clean_intermediates=bool(job.get("clean_intermediates", True)),
            keep_backup=bool(job.get("keep_backup", False)),
            save_json=bool(job.get("save_json", False)),
            no_contact_sheet=bool(job.get("no_contact_sheet", False)),
            overlay_sheet=bool(job.get("overlay_sheet", False)),
            pre_extracted_figures=job.get("pre_extracted_figures"),
            inner_workers=job.get("inner_workers"),
        )
    except Exception as exc:
        return 1, {
            "stem": it.get("stem"),
            "pdfPath": it.get("input"),
            "status": "error",
            "error": str(exc),
        }


def _run_one_parallel(
    cli_bin: str,
    item: dict[str, Any],
    *,
    auth_available: bool,
    timeout: int,
    token: str | None,
    dpi: int,
    render_backend: str,
    poppler_bin: Path | None,
    clean_md: bool,
    clean_intermediates: bool,
    keep_backup: bool,
    save_json: bool,
    no_contact_sheet: bool,
    overlay_sheet: bool,
) -> tuple[int, dict[str, Any]]:
    """Run cloud extraction and local PDF figure cropping in parallel, then finalize."""
    import extract_pdf_figures as epf

    t_start = time.perf_counter()
    out_dir = Path(item["outDir"])
    is_pdf = item.get("kind") == "file" and item.get("ext") == ".pdf"
    is_scanned = bool(item.get("scanned"))
    parsed_pages: dict[int, dict[str, Any]] = {}

    cloud_res: dict[str, Any] = {}
    fig_res: dict[str, Any] = {}
    fig_err: str | None = None

    def _do_cloud() -> dict[str, Any]:
        return run_cloud_item(
            cli_bin,
            item,
            auth_available=auth_available,
            timeout=timeout,
            token=token,
        )

    def _do_figures() -> dict[str, Any]:
        assert is_pdf
        return epf.extract_figures_from_pdf(
            pdf_path=Path(item["input"]),
            out_dir=out_dir,
            mineru_dir=None,
            dpi=dpi,
            poppler_bin=poppler_bin,
            make_overview=False,
            make_overlays=overlay_sheet,
            render_backend=render_backend,
            parsed_pages_out=parsed_pages,
        )

    t_fig_sec = 0.0
    if is_pdf and not is_scanned:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_cloud = pool.submit(_do_cloud)
            f_figs = pool.submit(_do_figures)
            cloud_res = f_cloud.result()
            t_f0 = time.perf_counter()
            try:
                fig_res = f_figs.result()
            except Exception as exc:
                fig_err = str(exc)
            t_fig_sec = round(time.perf_counter() - t_f0, 2)
    else:
        cloud_res = _do_cloud()

    if not cloud_res.get("ok"):
        return 1, {
            "stem": item["stem"],
            "status": "cloud_failed",
            "cloud": cloud_res,
            "figuresPreExtracted": bool(fig_res),
            "figureError": fig_err,
            "totalSec": round(time.perf_counter() - t_start, 2),
        }

    if is_pdf:
        rc, fin_payload = _finalize_one(
            item,
            dpi=dpi,
            render_backend=render_backend,
            poppler_bin=poppler_bin,
            clean_md=clean_md,
            clean_intermediates=clean_intermediates,
            keep_backup=keep_backup,
            save_json=save_json,
            no_contact_sheet=no_contact_sheet,
            overlay_sheet=overlay_sheet,
            parsed_pages=parsed_pages if parsed_pages else None,
            pre_extracted_figures=fig_res.get("figures") if isinstance(fig_res, dict) else None,
        )
        fin_payload["cloud"] = cloud_res
        fin_payload["figuresPreExtractError"] = fig_err
        fin_payload["totalSec"] = round(time.perf_counter() - t_start, 2)
        return rc, fin_payload

    return 0, {
        "stem": item["stem"],
        "status": "ok",
        "cloud": cloud_res,
        "totalSec": round(time.perf_counter() - t_start, 2),
    }


def _run_batch_pipelined(
    cli_bin: str,
    items: list[dict[str, Any]],
    *,
    auth_available: bool,
    timeout: int,
    token: str | None,
    dpi: int,
    render_backend: str,
    poppler_bin: Path | None,
    clean_md: bool,
    clean_intermediates: bool,
    keep_backup: bool,
    save_json: bool,
    no_contact_sheet: bool,
    overlay_sheet: bool,
    cloud_workers: int,
    local_workers: int,
    use_processes: bool = True,
) -> list[tuple[int, dict[str, Any]]]:
    """Run batch `run` with decoupled Cloud I/O pool and Local CPU pool."""
    n = len(items)
    if n == 0:
        return []
    inner_workers = _inner_workers_for_batch(local_workers)
    has_pdfs = any(it.get("kind") == "file" and it.get("ext") == ".pdf" for it in items)
    poppler_str = str(poppler_bin) if poppler_bin else None

    events: queue.Queue[tuple[str, int, Future[Any]]] = queue.Queue()
    item_t0 = [time.perf_counter() for _ in range(n)]
    cloud_done = [False] * n
    cloud_results: list[dict[str, Any] | None] = [None] * n
    fig_done = [False] * n
    fig_results: list[dict[str, Any] | None] = [None] * n
    fig_errors: list[str | None] = [None] * n
    fin_submitted = [False] * n
    final_results: list[tuple[int, dict[str, Any]] | None] = [None] * n
    fig_futs: list[Future[Any] | None] = [None] * n
    completed_count = 0

    def _complete(idx: int, rc: int, payload: dict[str, Any]) -> None:
        nonlocal completed_count
        if final_results[idx] is not None:
            return
        final_results[idx] = (rc, payload)
        completed_count += 1

    def _cloud_failed_payload(idx: int) -> dict[str, Any]:
        return {
            "stem": items[idx]["stem"],
            "status": "cloud_failed",
            "cloud": cloud_results[idx] or {},
            "figuresPreExtracted": bool(fig_results[idx]),
            "figureError": fig_errors[idx],
            "totalSec": round(time.perf_counter() - item_t0[idx], 2),
        }

    def _submit_finalize(idx: int, local_pool: Any) -> None:
        fin_submitted[idx] = True
        f_res = fig_results[idx]
        job = {
            "item": items[idx],
            "dpi": dpi,
            "render_backend": render_backend,
            "poppler_bin": poppler_str,
            "clean_md": clean_md,
            "clean_intermediates": clean_intermediates,
            "keep_backup": keep_backup,
            "save_json": save_json,
            "no_contact_sheet": no_contact_sheet,
            "overlay_sheet": overlay_sheet,
            "pre_extracted_figures": f_res.get("figures") if isinstance(f_res, dict) else None,
            "inner_workers": inner_workers,
        }
        fin_fut = local_pool.submit(_finalize_batch_worker, job)
        fin_fut.add_done_callback(lambda fut, i=idx: events.put(("finalize", i, fut)))

    local_pool = _create_local_executor(local_workers, use_processes=use_processes) if has_pdfs else None
    cloud_pool = ThreadPoolExecutor(max_workers=cloud_workers)
    try:
        for idx, it in enumerate(items):
            is_pdf = it.get("kind") == "file" and it.get("ext") == ".pdf"
            is_scanned = bool(it.get("scanned"))
            if is_pdf and not is_scanned and local_pool is not None:
                fig_job = {
                    "item": it,
                    "dpi": dpi,
                    "render_backend": render_backend,
                    "poppler_bin": poppler_str,
                    "make_overview": False,
                    "overlay_sheet": overlay_sheet,
                    "inner_workers": inner_workers,
                }
                ff = local_pool.submit(_figures_batch_worker, fig_job)
                fig_futs[idx] = ff
                ff.add_done_callback(lambda fut, i=idx: events.put(("figures", i, fut)))
            else:
                fig_done[idx] = True

            cf = cloud_pool.submit(
                run_cloud_item,
                cli_bin,
                it,
                auth_available=auth_available,
                timeout=timeout,
                token=token,
            )
            cf.add_done_callback(lambda fut, i=idx: events.put(("cloud", i, fut)))

        while completed_count < n:
            kind, idx, fut = events.get()
            if final_results[idx] is not None:
                continue

            if kind == "cloud":
                try:
                    c_res = fut.result()
                except Exception as exc:
                    c_res = {"stem": items[idx]["stem"], "ok": False, "error": str(exc)}
                cloud_done[idx] = True
                cloud_results[idx] = c_res

                it = items[idx]
                is_pdf = it.get("kind") == "file" and it.get("ext") == ".pdf"
                if not c_res.get("ok"):
                    ff = fig_futs[idx]
                    if ff is not None and not fig_done[idx] and ff.cancel():
                        fig_done[idx] = True
                        fig_errors[idx] = "canceled"
                    if fig_done[idx]:
                        _complete(idx, 1, _cloud_failed_payload(idx))
                elif not is_pdf:
                    _complete(
                        idx,
                        0,
                        {
                            "stem": it["stem"],
                            "status": "ok",
                            "cloud": c_res,
                            "totalSec": round(time.perf_counter() - item_t0[idx], 2),
                        },
                    )
                elif fig_done[idx] and not fin_submitted[idx]:
                    _submit_finalize(idx, local_pool)

            elif kind == "figures":
                f_res: dict[str, Any] | None = None
                f_err: str | None = None
                if fut.cancelled():
                    f_err = "canceled"
                else:
                    try:
                        f_rc, payload = fut.result()
                        if f_rc in (0, 2) and payload.get("status") != "error":
                            f_res = payload
                        else:
                            f_err = str(payload.get("error") or f"figures exited {f_rc}")
                    except Exception as exc:
                        f_err = str(exc)
                fig_done[idx] = True
                fig_results[idx] = f_res
                fig_errors[idx] = f_err

                if cloud_done[idx]:
                    c_res = cloud_results[idx] or {}
                    if not c_res.get("ok"):
                        _complete(idx, 1, _cloud_failed_payload(idx))
                    elif not fin_submitted[idx]:
                        _submit_finalize(idx, local_pool)

            elif kind == "finalize":
                try:
                    rc, fin_payload = fut.result()
                except Exception as exc:
                    rc = 1
                    fin_payload = {"stem": items[idx]["stem"], "status": "error", "error": str(exc)}
                fin_payload = dict(fin_payload)
                fin_payload["cloud"] = cloud_results[idx]
                fin_payload["figuresPreExtractError"] = fig_errors[idx]
                fin_payload["totalSec"] = round(time.perf_counter() - item_t0[idx], 2)
                _complete(idx, rc, fin_payload)
    finally:
        cloud_pool.shutdown(wait=True)
        if local_pool is not None:
            local_pool.shutdown(wait=True)

    return [res for res in final_results if res is not None]


def _add_common_cloud_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("inputs", nargs="+", help="PDF/document paths, directory, or HTTP(S) URLs.")
    p.add_argument("-o", "--out", type=Path, default=None, help="Output directory.")
    p.add_argument("-l", "--language", default="auto", help="Language pack or 'auto' (default: auto).")
    p.add_argument("-f", "--formats", default="md,json", help="MinerU output formats (default: md,json).")
    p.add_argument("--model", default=None, help="Optional MinerU model: vlm, pipeline, html.")
    p.add_argument("--pages", default=None, help="1-based page range, e.g. '1-10,15'.")
    p.add_argument("--ocr", action="store_true", help="Force OCR on cloud extraction.")
    p.add_argument("--token", default=None, help="Explicit MinerU API token.")
    p.add_argument("--base-url", default=None, help="Custom API base URL.")
    p.add_argument("--timeout", type=int, default=600, help="Per-document cloud timeout seconds.")
    p.add_argument("--concurrency", type=int, default=4, help="Max concurrent batch documents (default: 4).")
    p.add_argument("--prefer-flash", action="store_true", help="Use flash-extract when eligible and no token is set.")


def _add_common_fig_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dpi", type=int, default=500, help="Crop DPI (default: 500).")
    p.add_argument("--render-backend", choices=("auto", "fitz", "poppler"), default="auto")
    p.add_argument("--poppler-bin", type=Path, default=None)
    p.add_argument("--no-clean-md", action="store_true", help="Skip --clean-md text/table/nomenclature cleanup.")
    p.add_argument("--no-clean-intermediates", action="store_true", help="Keep raw images/ and <stem>.json.")
    p.add_argument("--keep-md-backup", action="store_true")
    p.add_argument("--save-json", action="store_true")
    p.add_argument("--no-contact-sheet", action="store_true")
    p.add_argument("--overlay-sheet", action="store_true")
    p.add_argument(
        "--local-concurrency",
        type=int,
        default=None,
        help="Max concurrent local CPU PDF workers for batch figures/finalize/run (default: auto, up to 4).",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified preflight, proxy-hardened cloud extract, and parallel figure pipeline for MinerU."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="Check CLI, auth, paths, writability, and PDF metadata.")
    _add_common_cloud_args(p_pre)
    p_pre.add_argument("--no-figures", action="store_true")

    p_cloud = sub.add_parser("cloud", help="Run preflight + proxy-hardened cloud extraction only.")
    _add_common_cloud_args(p_cloud)

    p_fig = sub.add_parser("figures", help="Run local precision figure extraction only (sandbox-safe).")
    p_fig.add_argument("inputs", nargs="+", help="PDF path or directory.")
    p_fig.add_argument("-o", "--out", type=Path, default=None, help="Output directory.")
    p_fig.add_argument("--with-overview", action="store_true", help="Build overview immediately (standalone mode).")
    p_fig.add_argument("--concurrency", type=int, default=None, help="Alias for --local-concurrency on batch figures.")
    _add_common_fig_args(p_fig)

    p_fin = sub.add_parser("finalize", help="Rewrite Markdown, clean text, build overview, and prune.")
    p_fin.add_argument("inputs", nargs="+", help="PDF path or directory.")
    p_fin.add_argument("-o", "--out", type=Path, default=None, help="Output directory.")
    p_fin.add_argument("--concurrency", type=int, default=None, help="Alias for --local-concurrency on batch finalize.")
    _add_common_fig_args(p_fin)

    p_run = sub.add_parser("run", help="One-shot parallel cloud + local figures + finalize pipeline.")
    _add_common_cloud_args(p_run)
    _add_common_fig_args(p_run)

    p_crawl = sub.add_parser("crawl", help="Proxy-hardened web page extraction via mineru-open-api crawl.")
    p_crawl.add_argument("urls", nargs="+", help="HTTP/HTTPS URLs to crawl.")
    p_crawl.add_argument("-o", "--out", type=Path, default=None, help="Output directory.")
    p_crawl.add_argument("-f", "--formats", default="md", help="Formats: md,json,html (default: md).")
    p_crawl.add_argument("--token", default=None)
    p_crawl.add_argument("--base-url", default=None)
    p_crawl.add_argument("--timeout", type=int, default=300)
    p_crawl.add_argument("--concurrency", type=int, default=4, help="Max concurrent crawl URLs (default: 4).")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.command == "crawl":
        cli = resolve_mineru_cli()
        auth = detect_auth_token(args.token)
        if not cli["bin"]:
            print(json.dumps({"status": "error", "error": "`mineru-open-api` CLI not found."}))
            return 1
        if not auth["available"]:
            print(json.dumps({"status": "error", "error": "MinerU API token required for `crawl`."}))
            return 1
        t_crawl = time.perf_counter()
        crawl_jobs: list[tuple[str, Path]] = []
        for url in args.urls:
            out_dir = (args.out.expanduser().resolve() if args.out else Path.cwd() / f"{_url_stem(url)}_crawled")
            _verify_writable_dir(out_dir)
            crawl_jobs.append((url, out_dir))

        def _crawl_one(pair: tuple[str, Path]) -> dict[str, Any]:
            url, out_dir = pair
            cmd = [cli["bin"], "crawl", url, "-o", str(out_dir), "-f", args.formats, "--timeout", str(args.timeout)]
            if args.base_url:
                cmd.extend(["--base-url", args.base_url])
            if args.token:
                cmd.extend(["--token", args.token])
            env = build_clean_proxy_env(strip_proxies=True, token=args.token)
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            ok = proc.returncode == 0
            return {
                "url": url,
                "outDir": str(out_dir),
                "ok": ok,
                "elapsedSec": round(time.perf_counter() - t0, 2),
                "outputTail": proc.stdout.splitlines()[-5:] if not ok else [],
            }

        crawl_workers = max(1, min(int(args.concurrency), len(crawl_jobs)))
        if len(crawl_jobs) <= 1 or crawl_workers <= 1:
            results = [_crawl_one(j) for j in crawl_jobs]
        else:
            with ThreadPoolExecutor(max_workers=crawl_workers) as pool:
                results = list(pool.map(_crawl_one, crawl_jobs))
        all_ok = all(r.get("ok") for r in results)
        print(
            json.dumps(
                {
                    "status": "ok" if all_ok else "error",
                    "totalSec": round(time.perf_counter() - t_crawl, 2),
                    "results": results,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if all_ok else 1

    if args.command == "preflight":
        try:
            pre = run_preflight(
                args.inputs,
                out=args.out,
                language=args.language,
                formats=args.formats,
                model=args.model,
                pages=args.pages,
                ocr=args.ocr,
                token=args.token,
                base_url=args.base_url,
                prefer_flash=args.prefer_flash,
                need_figures=not args.no_figures,
            )
        except Exception as exc:
            print(json.dumps({"ok": False, "errors": [str(exc)]}, indent=2, ensure_ascii=False))
            return 1
        print(json.dumps(pre, indent=2, ensure_ascii=False))
        return 0 if pre["ok"] else 1

    if args.command in ("figures", "finalize"):
        t_local_all = time.perf_counter()
        try:
            items = _resolve_input_items(args.inputs)
        except Exception as exc:
            print(json.dumps({"status": "error", "error": str(exc)}, indent=2, ensure_ascii=False))
            return 1
        is_batch = len(items) > 1 or (len(args.inputs) == 1 and not _is_url(args.inputs[0]) and Path(args.inputs[0]).expanduser().is_dir())
        planned_items = []
        for item in items:
            if item["kind"] != "file" or item["path"].suffix.lower() != ".pdf":
                continue
            out_dir = _resolve_out_dir(item, args.out, is_batch=is_batch)
            _verify_writable_dir(out_dir)
            planned_items.append({"kind": "file", "input": str(item["path"]), "ext": ".pdf", "stem": item["stem"], "outDir": str(out_dir)})

        if not planned_items:
            print(json.dumps({"status": "no_figures", "count": 0, "results": []}, indent=2, ensure_ascii=False))
            return 0

        req_local = args.local_concurrency if args.local_concurrency is not None else args.concurrency
        local_workers = _resolve_local_concurrency(len(planned_items), req_local)
        inner_workers = _inner_workers_for_batch(local_workers)
        poppler_str = str(args.poppler_bin.expanduser().resolve()) if args.poppler_bin else None

        if args.command == "figures":
            jobs = [
                {
                    "item": it,
                    "dpi": args.dpi,
                    "render_backend": args.render_backend,
                    "poppler_bin": poppler_str,
                    "make_overview": bool(args.with_overview and not args.no_contact_sheet),
                    "overlay_sheet": bool(args.overlay_sheet),
                    "inner_workers": inner_workers,
                }
                for it in planned_items
            ]
            if len(jobs) == 1 or local_workers == 1:
                pairs = [_figures_batch_worker(j) for j in jobs]
            else:
                with _create_local_executor(local_workers, use_processes=True) as pool:
                    pairs = list(pool.map(_figures_batch_worker, jobs))
            max_rc = max((rc for rc, _ in pairs), default=0)
            results = [res for _, res in pairs]
            out_payload = (
                results[0]
                if len(results) == 1
                else {
                    "status": "ok" if max_rc == 0 else "partial",
                    "count": len(results),
                    "localConcurrency": local_workers,
                    "totalSec": round(time.perf_counter() - t_local_all, 2),
                    "results": results,
                }
            )
            print(json.dumps(out_payload, indent=2, ensure_ascii=False))
            return max_rc

        # finalize
        jobs = [
            {
                "item": it,
                "dpi": args.dpi,
                "render_backend": args.render_backend,
                "poppler_bin": poppler_str,
                "clean_md": not args.no_clean_md,
                "clean_intermediates": not args.no_clean_intermediates,
                "keep_backup": bool(args.keep_md_backup),
                "save_json": bool(args.save_json),
                "no_contact_sheet": bool(args.no_contact_sheet),
                "overlay_sheet": bool(args.overlay_sheet),
                "inner_workers": inner_workers,
            }
            for it in planned_items
        ]
        if len(jobs) == 1 or local_workers == 1:
            pairs = [_finalize_batch_worker(j) for j in jobs]
        else:
            with _create_local_executor(local_workers, use_processes=True) as pool:
                pairs = list(pool.map(_finalize_batch_worker, jobs))
        max_rc = max((rc for rc, _ in pairs), default=0)
        results = [res for _, res in pairs]
        out_payload = (
            results[0]
            if len(results) == 1
            else {
                "status": "ok" if max_rc == 0 else "partial",
                "count": len(results),
                "localConcurrency": local_workers,
                "totalSec": round(time.perf_counter() - t_local_all, 2),
                "results": results,
            }
        )
        print(json.dumps(out_payload, indent=2, ensure_ascii=False))
        return max_rc

    # cloud or run
    t_all = time.perf_counter()
    try:
        pre = run_preflight(
            args.inputs,
            out=args.out,
            language=args.language,
            formats=args.formats,
            model=args.model,
            pages=args.pages,
            ocr=args.ocr,
            token=args.token,
            base_url=args.base_url,
            prefer_flash=args.prefer_flash,
            need_figures=(args.command == "run"),
        )
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2, ensure_ascii=False))
        return 1

    if not pre["ok"]:
        print(json.dumps({"status": "preflight_failed", "preflight": pre}, indent=2, ensure_ascii=False))
        return 1

    cli_bin = pre["cli"]["bin"]
    auth_ok = pre["auth"]["available"]
    items = pre["items"]
    concurrency = max(1, min(int(args.concurrency), len(items)))

    if args.command == "cloud":
        def _cloud_job(it: dict[str, Any]) -> dict[str, Any]:
            return run_cloud_item(cli_bin, it, auth_available=auth_ok, timeout=args.timeout, token=args.token)

        if concurrency == 1:
            cloud_results = [_cloud_job(it) for it in items]
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                cloud_results = list(pool.map(_cloud_job, items))
        all_ok = all(r.get("ok") for r in cloud_results)
        payload: dict[str, Any] = {
            "status": "ok" if all_ok else "partial",
            "totalSec": round(time.perf_counter() - t_all, 2),
            "results": cloud_results,
        }
        if len(cloud_results) == 1:
            payload = {**cloud_results[0], "status": "ok" if cloud_results[0].get("ok") else "error"}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if all_ok else 1

    # command == "run"
    poppler_bin = args.poppler_bin.expanduser().resolve() if args.poppler_bin else None
    pdf_count = sum(1 for it in items if it.get("kind") == "file" and it.get("ext") == ".pdf")
    local_workers = _resolve_local_concurrency(pdf_count, args.local_concurrency)

    if len(items) == 1:
        pairs = [
            _run_one_parallel(
                cli_bin,
                items[0],
                auth_available=auth_ok,
                timeout=args.timeout,
                token=args.token,
                dpi=args.dpi,
                render_backend=args.render_backend,
                poppler_bin=poppler_bin,
                clean_md=not args.no_clean_md,
                clean_intermediates=not args.no_clean_intermediates,
                keep_backup=args.keep_md_backup,
                save_json=args.save_json,
                no_contact_sheet=args.no_contact_sheet,
                overlay_sheet=args.overlay_sheet,
            )
        ]
    else:
        pairs = _run_batch_pipelined(
            cli_bin,
            items,
            auth_available=auth_ok,
            timeout=args.timeout,
            token=args.token,
            dpi=args.dpi,
            render_backend=args.render_backend,
            poppler_bin=poppler_bin,
            clean_md=not args.no_clean_md,
            clean_intermediates=not args.no_clean_intermediates,
            keep_backup=args.keep_md_backup,
            save_json=args.save_json,
            no_contact_sheet=args.no_contact_sheet,
            overlay_sheet=args.overlay_sheet,
            cloud_workers=concurrency,
            local_workers=local_workers,
            use_processes=True,
        )

    max_rc = max((rc for rc, _ in pairs), default=0)
    results = [res for _, res in pairs]
    if len(results) == 1:
        print(json.dumps(results[0], indent=2, ensure_ascii=False))
        return max_rc

    summary = {
        "status": "ok" if max_rc == 0 else ("partial" if any(r.get("status") in ("ok", "no_figures") for r in results) else "failed"),
        "count": len(results),
        "cloudConcurrency": concurrency,
        "localConcurrency": local_workers if pdf_count else 0,
        "totalSec": round(time.perf_counter() - t_all, 2),
        "results": results,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return max_rc


if __name__ == "__main__":
    raise SystemExit(main())
