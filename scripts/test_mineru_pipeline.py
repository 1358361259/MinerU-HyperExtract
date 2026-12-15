#!/usr/bin/env python3
"""Deterministic unit & regression tests for scripts/mineru_pipeline.py (no network calls)."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import mineru_pipeline as mp  # noqa: E402


class MinerUPipelineTests(unittest.TestCase):
    def test_1_resolve_mineru_cli_prefers_env_and_native_binary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_env = root / ("custom-mineru.exe" if os.name == "nt" else "custom-mineru")
            fake_env.write_text("bin", encoding="utf-8")
            with mock.patch.dict(os.environ, {"MINERU_CLI_BIN": str(fake_env)}):
                res = mp.resolve_mineru_cli()
                self.assertEqual(res["kind"], "env")
                self.assertEqual(Path(res["bin"]).resolve(), fake_env.resolve())

            # Without env var, discover native binary next to wrapper on PATH
            wrapper = root / ("mineru-open-api.ps1" if os.name == "nt" else "mineru-open-api")
            wrapper.write_text("shim", encoding="utf-8")
            plat = "win32" if os.name == "nt" else ("darwin" if sys.platform == "darwin" else "linux")
            import platform

            arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
            bin_name = "mineru-open-api.exe" if os.name == "nt" else "mineru-open-api"
            native = (
                root
                / "node_modules"
                / "mineru-open-api"
                / "node_modules"
                / f"mineru-open-api-{plat}-{arch}"
                / "bin"
                / bin_name
            )
            native.parent.mkdir(parents=True)
            native.write_text("native", encoding="utf-8")
            with mock.patch.dict(os.environ, {"MINERU_CLI_BIN": ""}), mock.patch(
                "shutil.which", return_value=str(wrapper)
            ):
                res = mp.resolve_mineru_cli()
                self.assertEqual(res["kind"], "native")
                self.assertEqual(Path(res["bin"]).resolve(), native.resolve())

    def test_2_detect_auth_token_precedence_no_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            cfg_dir = fake_home / ".mineru"
            cfg_dir.mkdir()
            (cfg_dir / "config.yaml").write_text('token: "cfg-secret-123"\n', encoding="utf-8")

            with mock.patch("pathlib.Path.home", return_value=fake_home), mock.patch.dict(
                os.environ, {"MINERU_TOKEN": "env-secret-456"}
            ):
                r_flag = mp.detect_auth_token("flag-secret-789")
                self.assertTrue(r_flag["available"])
                self.assertEqual(r_flag["source"], "flag")

                r_env = mp.detect_auth_token(None)
                self.assertTrue(r_env["available"])
                self.assertEqual(r_env["source"], "env")

            with mock.patch("pathlib.Path.home", return_value=fake_home), mock.patch.dict(
                os.environ, {"MINERU_TOKEN": ""}
            ):
                r_cfg = mp.detect_auth_token(None)
                self.assertTrue(r_cfg["available"])
                self.assertEqual(r_cfg["source"], "config")

                (cfg_dir / "config.yaml").write_text("token: null\n", encoding="utf-8")
                r_none = mp.detect_auth_token(None)
                self.assertFalse(r_none["available"])
                self.assertIsNone(r_none["source"])

    def test_3_build_clean_proxy_env_strips_proxies_and_preserves_custom_no_proxy(self) -> None:
        dirty = {
            "HTTP_PROXY": "http://127.0.0.1:9177",
            "HTTPS_PROXY": "http://127.0.0.1:9177",
            "ALL_PROXY": "socks5://127.0.0.1:9178",
            "http_proxy": "http://127.0.0.1:9177",
            "https_proxy": "http://127.0.0.1:9177",
            "all_proxy": "socks5://127.0.0.1:9178",
            "NO_PROXY": "corp.internal,127.0.0.1",
        }
        with mock.patch.dict(os.environ, dirty, clear=False):
            clean = mp.build_clean_proxy_env(strip_proxies=True, token="tok-abc")
            for k in mp.PROXY_ENV_KEYS:
                self.assertNotIn(k, clean)
            self.assertIn("cdn-mineru.openxlab.org.cn", clean["NO_PROXY"])
            self.assertIn(".mineru.net", clean["NO_PROXY"])
            self.assertIn("corp.internal", clean["NO_PROXY"])
            self.assertEqual(clean["NO_PROXY"], clean["no_proxy"])
            self.assertEqual(clean["MINERU_TOKEN"], "tok-abc")

            fallback = mp.build_clean_proxy_env(strip_proxies=False, token=None)
            self.assertEqual(fallback["HTTPS_PROXY"], "http://127.0.0.1:9177")
            self.assertIn(".openxlab.org.cn", fallback["NO_PROXY"])

    def test_4_zip_eof_url_extract_and_mock_recovery_blocks_traversal(self) -> None:
        err_log = (
            'Task done. Downloading...\n'
            'Error: download zip: Get "https://cdn-mineru.openxlab.org.cn/pdf/abc123/result.zip?Expires=999": EOF\n'
        )
        url = mp.extract_zip_url_from_error(err_log)
        self.assertEqual(url, "https://cdn-mineru.openxlab.org.cn/pdf/abc123/result.zip?Expires=999")
        self.assertTrue(mp.ZIP_EOF_ERROR_RE.search(err_log))

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("full.md", "# Title\n\n![](images/fig1.jpg)\n")
            zf.writestr("abc_content_list.json", json.dumps([{"type": "text", "page_idx": 0}]))
            zf.writestr("images/fig1.jpg", b"JPEGDATA")
            zf.writestr("../../evil.txt", b"SHOULD_NOT_ESCAPE")
        payload = buf.getvalue()

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _FakeOpener:
            def open(self, req, timeout=180):
                return _FakeResp(payload)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            with mock.patch("urllib.request.build_opener", return_value=_FakeOpener()):
                rec = mp.download_and_extract_result_zip(url, out_dir, "My Paper (TPMS)")
            self.assertTrue(rec["recovered"])
            self.assertEqual(rec["filesCount"], 3)
            self.assertTrue((out_dir / "My Paper (TPMS).md").is_file())
            self.assertTrue((out_dir / "My Paper (TPMS).json").is_file())
            self.assertTrue((out_dir / "images" / "fig1.jpg").is_file())
            self.assertFalse((out_dir.parent / "evil.txt").exists())
            self.assertFalse((out_dir.parent.parent / "evil.txt").exists())

    def test_5_inspect_pdf_fast_language_and_scanned_detection(self) -> None:
        fitz = mp._try_import_fitz()
        if fitz is None:
            self.skipTest("PyMuPDF (fitz) required for synthetic PDF inspection test")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            en_pdf = root / "en.pdf"
            with fitz.open() as doc:
                pg = doc.new_page(width=595, height=842)
                pg.insert_text(
                    fitz.Point(72, 100),
                    "Forced convection heat transfer performance of TPMS heat exchangers under turbulent flow conditions.",
                    fontsize=12,
                )
                doc.save(str(en_pdf))
            info_en = mp.inspect_pdf_fast(en_pdf)
            self.assertEqual(info_en["pageCount"], 1)
            self.assertFalse(info_en["scanned"])
            self.assertEqual(info_en["detectedLanguage"], "en")

            scanned_pdf = root / "scanned.pdf"
            with fitz.open() as doc:
                doc.new_page(width=595, height=842)
                doc.new_page(width=595, height=842)
                doc.save(str(scanned_pdf))
            info_scan = mp.inspect_pdf_fast(scanned_pdf)
            self.assertEqual(info_scan["pageCount"], 2)
            self.assertTrue(info_scan["scanned"])

    def test_6_resolve_out_dir_single_batch_and_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "folder (中文)" / "paper one.pdf"
            item = {"kind": "file", "path": pdf, "stem": pdf.stem}
            self.assertEqual(
                mp._resolve_out_dir(item, None, is_batch=False),
                pdf.parent / "paper one_parsed",
            )
            explicit = root / "custom_out"
            self.assertEqual(
                mp._resolve_out_dir(item, explicit, is_batch=False),
                explicit.resolve(),
            )
            self.assertEqual(
                mp._resolve_out_dir(item, explicit, is_batch=True),
                explicit.resolve() / "paper one",
            )

    def test_7_preflight_contract_and_missing_input_exit(self) -> None:
        fitz = mp._try_import_fitz()
        if fitz is None:
            self.skipTest("PyMuPDF (fitz) required")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "Sample Paper (Test).pdf"
            with fitz.open() as doc:
                pg = doc.new_page(width=595, height=842)
                pg.insert_text(fitz.Point(72, 100), "Triply periodic minimal surfaces thermal analysis.", fontsize=12)
                doc.save(str(pdf))
            out_dir = root / "out"
            with mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9177"}), mock.patch(
                "mineru_pipeline.resolve_mineru_cli",
                return_value={"bin": "mineru-open-api", "kind": "native"},
            ), mock.patch(
                "mineru_pipeline.detect_auth_token",
                return_value={"available": True, "source": "config"},
            ):
                pre = mp.run_preflight([str(pdf)], out=out_dir)
                self.assertTrue(pre["ok"], pre["errors"])
                self.assertTrue(pre["proxyEnvDetected"])
                self.assertEqual(len(pre["items"]), 1)
                self.assertEqual(pre["items"][0]["language"], "en")
                self.assertEqual(pre["items"][0]["route"], "extract")
                self.assertEqual(Path(pre["items"][0]["outDir"]).resolve(), out_dir.resolve())

            import contextlib

            with contextlib.redirect_stdout(io.StringIO()):
                rc_missing = mp.main(["preflight", str(root / "does_not_exist.pdf")])
            self.assertEqual(rc_missing, 1)

    def test_8_batch_parallel_preflight_and_missing_dep_check(self) -> None:
        fitz = mp._try_import_fitz()
        if fitz is None:
            self.skipTest("PyMuPDF (fitz) required")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "batch_pdfs"
            in_dir.mkdir()
            for idx, txt in enumerate(
                [
                    "Heat transfer in TPMS structures.",
                    "三周期极小曲面换热器传热与压降特性研究。",
                ],
                1,
            ):
                p = in_dir / f"paper_{idx}.pdf"
                with fitz.open() as doc:
                    pg = doc.new_page(width=595, height=842)
                    if idx == 2:
                        pg.insert_font(fontname="zh", fontfile=r"C:\Windows\Fonts\msyh.ttc") if os.path.isfile(r"C:\Windows\Fonts\msyh.ttc") else None
                        fname = "zh" if os.path.isfile(r"C:\Windows\Fonts\msyh.ttc") else "china-s"
                        pg.insert_text(fitz.Point(72, 100), txt, fontname=fname, fontsize=12)
                    else:
                        pg.insert_text(fitz.Point(72, 100), txt, fontsize=12)
                    doc.save(str(p))

            out_dir = root / "batch_out"
            with mock.patch(
                "mineru_pipeline.resolve_mineru_cli",
                return_value={"bin": "mineru-open-api", "kind": "native"},
            ), mock.patch(
                "mineru_pipeline.detect_auth_token",
                return_value={"available": True, "source": "config"},
            ):
                pre = mp.run_preflight([str(in_dir)], out=out_dir)
                self.assertTrue(pre["ok"], pre["errors"])
                self.assertTrue(pre["isBatch"])
                self.assertEqual(len(pre["items"]), 2)
                self.assertEqual(pre["items"][0]["language"], "en")
                self.assertEqual(pre["items"][1]["language"], "ch")
                self.assertEqual(Path(pre["items"][0]["outDir"]).name, "paper_1")
                self.assertEqual(Path(pre["items"][1]["outDir"]).name, "paper_2")

                orig_import = __import__

                def _fake_import(name, *args, **kwargs):
                    if name == "scipy":
                        raise ImportError("mocked missing scipy")
                    return orig_import(name, *args, **kwargs)

                with mock.patch("builtins.__import__", side_effect=_fake_import):
                    pre_dep = mp.run_preflight([str(in_dir / "paper_1.pdf")], out=root / "dep_out")
                    self.assertFalse(pre_dep["ok"])
                    self.assertTrue(any("scipy" in err for err in pre_dep["errors"]))

    @staticmethod
    def _write_sample_figure_pdf(pdf_path: Path, fig_caption: str) -> None:
        fitz = mp._try_import_fitz()
        assert fitz is not None
        with fitz.open() as doc:
            page = doc.new_page(width=595, height=842)
            page.insert_text(fitz.Point(72, 72), "Introduction to TPMS heat transfer.", fontsize=11)
            page.draw_rect(fitz.Rect(110, 120, 480, 340), color=(0.1, 0.2, 0.7), fill=(0.85, 0.92, 0.98), width=2.0)
            page.insert_text(fitz.Point(130, 220), "Curve Data (Re vs Nu)", fontsize=12, color=(0, 0, 0))
            page.insert_text(fitz.Point(110, 362), fig_caption, fontsize=10.5)
            page.insert_text(fitz.Point(72, 410), "Section 2 discusses the experimental measurements in detail.", fontsize=11)
            doc.save(str(pdf_path))

    def test_9_batch_figures_and_finalize_parallel_and_caption_enrich(self) -> None:
        if mp._try_import_fitz() is None:
            self.skipTest("PyMuPDF (fitz) required")
        import contextlib

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "pdfs"
            out_dir = root / "out"
            in_dir.mkdir()
            caps = [
                "Fig. 1. Velocity contour for primitive TPMS.",
                "Fig. 1. Nusselt number comparison across Reynolds numbers.",
                "Fig. 1. Pressure drop variation with flow rate.",
            ]
            stems = ["p1_alpha", "p2_beta", "p3_gamma"]
            for stem, cap in zip(stems, caps):
                self._write_sample_figure_pdf(in_dir / f"{stem}.pdf", cap)

            buf_fig = io.StringIO()
            with contextlib.redirect_stdout(buf_fig):
                rc_fig = mp.main(["figures", str(in_dir), "-o", str(out_dir), "--dpi", "150", "--concurrency", "2"])
            self.assertEqual(rc_fig, 0, buf_fig.getvalue())
            fig_summary = json.loads(buf_fig.getvalue())
            self.assertEqual(fig_summary["status"], "ok")
            self.assertEqual(fig_summary["count"], 3)
            self.assertEqual(fig_summary["localConcurrency"], 2)
            self.assertEqual([Path(r["pdfPath"]).stem for r in fig_summary["results"]], stems)

            # Simulate cloud outputs landed in <out_dir>/<stem>/ (with p3 omitting caption from MD)
            for idx, (stem, cap) in enumerate(zip(stems, caps)):
                pdir = out_dir / stem
                raw_img = pdir / "images" / "raw.jpg"
                raw_img.parent.mkdir(parents=True, exist_ok=True)
                raw_img.write_bytes(b"fakejpg")
                content_entries = [
                    {
                        "type": "image",
                        "img_path": "images/raw.jpg",
                        "page_idx": 0,
                        "image_caption": [cap] if idx < 2 else [],
                    }
                ]
                (pdir / f"{stem}.json").write_text(json.dumps(content_entries), encoding="utf-8")
                md_body = (
                    "Introduction to TPMS heat transfer.\n\n"
                    "![](images/raw.jpg)\n\n"
                    + (f"{cap}\n\n" if idx < 2 else "")
                    + "Section 2 discusses the experimental measurements in detail.\n"
                )
                (pdir / f"{stem}.md").write_text(md_body, encoding="utf-8")

            buf_fin = io.StringIO()
            with contextlib.redirect_stdout(buf_fin):
                rc_fin = mp.main(["finalize", str(in_dir), "-o", str(out_dir), "--dpi", "150", "--concurrency", "2"])
            self.assertEqual(rc_fin, 0, buf_fin.getvalue())
            fin_summary = json.loads(buf_fin.getvalue())
            self.assertEqual(fin_summary["status"], "ok")
            self.assertEqual(fin_summary["count"], 3)
            self.assertEqual(fin_summary["localConcurrency"], 2)
            for stem, cap, res in zip(stems, caps, fin_summary["results"]):
                self.assertEqual(res["status"], "ok")
                self.assertTrue(res["markdownRewrite"]["placementAudit"]["ok"])
                self.assertEqual(res["figures"][0]["captionText"], cap)
                self.assertTrue((out_dir / stem / "figure_crops" / "figures_overview.jpg").is_file())
                self.assertFalse((out_dir / stem / "images").exists())
                self.assertFalse((out_dir / stem / f"{stem}.json").exists())

    def test_10_run_batch_decoupled_cloud_local_pipeline(self) -> None:
        if mp._try_import_fitz() is None:
            self.skipTest("PyMuPDF (fitz) required")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "run_pdfs"
            out_dir = root / "run_out"
            in_dir.mkdir()
            items: list[dict[str, object]] = []
            for idx in range(1, 5):
                stem = f"doc_{idx}"
                pdf = in_dir / f"{stem}.pdf"
                cap = f"Fig. 1. Decoupled sample {idx}."
                self._write_sample_figure_pdf(pdf, cap)
                items.append(
                    {
                        "kind": "file",
                        "input": str(pdf),
                        "ext": ".pdf",
                        "stem": stem,
                        "outDir": str(out_dir / stem),
                        "route": "extract",
                        "language": "en",
                        "ocr": False,
                        "scanned": False,
                        "formats": "md,json",
                    }
                )

            def _fake_cloud(cli_bin, item, *, auth_available, timeout=600, token=None, max_retries=2):
                stem = item["stem"]
                if stem == "doc_3":
                    time.sleep(0.02)
                    return {"stem": stem, "ok": False, "route": "extract", "error": "simulated failure", "elapsedSec": 0.02}
                # Stagger completion times to test out-of-order streaming into finalize
                time.sleep(0.12 if stem == "doc_1" else 0.02)
                od = Path(item["outDir"])
                (od / "images").mkdir(parents=True, exist_ok=True)
                (od / "images" / "raw.jpg").write_bytes(b"fakejpg")
                (od / f"{stem}.json").write_text("[]", encoding="utf-8")
                (od / f"{stem}.md").write_text(
                    f"Intro.\n\n![](images/raw.jpg)\n\nFig. 1. Decoupled sample {stem.split('_')[1]}.\n",
                    encoding="utf-8",
                )
                return {
                    "stem": stem,
                    "ok": True,
                    "route": "extract",
                    "mdFile": str(od / f"{stem}.md"),
                    "jsonFile": str(od / f"{stem}.json"),
                    "elapsedSec": 0.05,
                }

            with mock.patch("mineru_pipeline.run_cloud_item", side_effect=_fake_cloud):
                pairs = mp._run_batch_pipelined(
                    "mineru-open-api",
                    items,
                    auth_available=True,
                    timeout=60,
                    token="tok",
                    dpi=150,
                    render_backend="fitz",
                    poppler_bin=None,
                    clean_md=True,
                    clean_intermediates=True,
                    keep_backup=False,
                    save_json=False,
                    no_contact_sheet=False,
                    overlay_sheet=False,
                    cloud_workers=4,
                    local_workers=2,
                    use_processes=False,
                )
            self.assertEqual(len(pairs), 4)
            self.assertEqual([res["stem"] for _, res in pairs], ["doc_1", "doc_2", "doc_3", "doc_4"])
            for idx in (0, 1, 3):
                rc, res = pairs[idx]
                self.assertEqual(rc, 0, res)
                self.assertEqual(res["status"], "ok")
                self.assertTrue(res["markdownRewrite"]["placementAudit"]["ok"])
            self.assertEqual(pairs[2][0], 1)
            self.assertEqual(pairs[2][1]["status"], "cloud_failed")

    def test_11_batch_crawl_parallel_and_inner_worker_budget(self) -> None:
        self.assertEqual(mp._resolve_local_concurrency(1, None), 1)
        self.assertGreaterEqual(mp._resolve_local_concurrency(8, None), 2)
        self.assertLessEqual(mp._resolve_local_concurrency(8, None), 4)
        self.assertIsNone(mp._inner_workers_for_batch(1))
        for lw in (2, 3, 4):
            iw = mp._inner_workers_for_batch(lw)
            assert iw is not None
            self.assertLessEqual(lw * iw, 12)

        import contextlib

        urls = ["https://example.com/a", "https://example.com/b", "https://example.com/c"]
        seen_threads: set[int] = set()
        seen_lock = __import__("threading").Lock()

        def _fake_run(cmd, env=None, stdout=None, stderr=None, text=None, encoding=None, errors=None, **kw):
            with seen_lock:
                seen_threads.add(__import__("threading").get_ident())
            time.sleep(0.05)
            return __import__("types").SimpleNamespace(returncode=0, stdout="ok\n")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "crawl_out"
            buf = io.StringIO()
            with mock.patch("mineru_pipeline.resolve_mineru_cli", return_value={"bin": "mineru-open-api", "kind": "native"}), mock.patch(
                "mineru_pipeline.detect_auth_token", return_value={"available": True, "source": "config"}
            ), mock.patch("subprocess.run", side_effect=_fake_run), contextlib.redirect_stdout(buf):
                rc = mp.main(["crawl", *urls, "-o", str(out_dir), "--concurrency", "3"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["status"], "ok")
            self.assertEqual([r["url"] for r in payload["results"]], urls)
            self.assertGreaterEqual(len(seen_threads), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
