#!/usr/bin/env python3
"""Unit and end-to-end verification tests for extract_pdf_figures.py.

Covers all 7 academic PDF figure-extraction pain points plus MinerU Markdown
rewriting, raw-image pruning, and a live Poppler end-to-end extraction test.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw


def load_extractor():
    script_path = Path(__file__).resolve().parent / "extract_pdf_figures.py"
    spec = importlib.util.spec_from_file_location("extract_pdf_figures", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load extractor from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["extract_pdf_figures"] = module
    spec.loader.exec_module(module)
    return module


def build_vector_chart_pdf(path: Path) -> None:
    """Build a valid 1-page PDF with body text, a pure vector chart, and caption."""
    def text_ops(lines: list[str], x: float, y: float, size: float) -> str:
        ops = [f"BT /F1 {size} Tf {size * 1.4} TL {x} {y} Td"]
        for line in lines:
            esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"({esc}) Tj T*")
        ops.append("ET")
        return "\n".join(ops)

    body = [
        "Introduction. Neurons in prefrontal cortex hold information across",
        "delays of several seconds. We recorded population activity during",
        "a delayed match task and measured how stable the code remains.",
    ]
    after = [
        "Results. The firing rate rises during the cue and decays over time,",
        "while decoded stimulus identity stays well above chance throughout.",
    ]
    chart = [
        "0 0 0 RG 1.5 w",
        "120 400 m 120 620 l S",
        "120 400 m 480 400 l S",
    ]
    for idx, height in enumerate([60, 140, 200, 170, 110, 80]):
        shade = 0.2 + 0.1 * idx
        chart.append(f"{shade:.2f} 0.35 0.75 rg {140 + idx * 55} 400 40 {height} re f")
    chart.append("0 0 0 rg")
    chart.append(text_ops(["Rate (Hz)"], 60, 630, 9))
    chart.append(text_ops(["Time from cue (s)"], 260, 385, 9))

    content = "\n".join([
        text_ops(body, 72, 720, 11),
        "\n".join(chart),
        text_ops(["Figure 1: Population firing rate across the delay period."], 72, 360, 10),
        text_ops(after, 72, 320, 11),
    ]).encode("latin-1")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for num, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % num + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += (
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (len(objects) + 1, xref)
    )
    path.write_bytes(bytes(out))


class PrecisionFigureExtractorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ex = load_extractor()

    def tb(self, left, top, width, height, text):
        return self.ex.TextBox(self.ex.Rect(left, top, width, height), text)

    def img(self, boxes, size=(820, 1180)):
        image = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(image)
        for left, top, right, bottom in boxes:
            draw.rectangle((left, top, right, bottom), fill="black")
        return image

    def two_col_body(self, left_top=584, right_top=390):
        return [
            *[self.tb(83, left_top + i * 18, 351, 13, "Left column body text that defines the left column.") for i in range(8)],
            *[self.tb(461, right_top + i * 18, 351, 13, "Right column body text that defines the right column.") for i in range(8)],
        ]

    # Pain Point 1: Compound multi-panel figure + outer labels
    def test_1_compound_multipanel_and_outer_labels_preserved(self):
        page = {
            "width": 820.0,
            "height": 1180.0,
            "images": [self.ex.Rect(120, 160, 260, 220), self.ex.Rect(420, 160, 260, 220)],
            "texts": [
                self.tb(100, 150, 12, 12, "A"),
                self.tb(400, 150, 12, 12, "B"),
                self.tb(100, 420, 580, 12, "Figure 1. Multi-panel comparison."),
            ],
        }
        target = self.ex.Target("Figure 1", 1, page["texts"][2].rect, "Figure 1. Multi-panel comparison.", "pdf-text")
        image = self.img([(100, 150, 112, 162), (120, 160, 380, 380), (400, 150, 412, 162), (420, 160, 680, 380)])
        img_cand = self.ex.choose_image_candidate(page, target)
        reg_cand = self.ex.choose_caption_region_candidate(image, page, target, [target])
        self.assertIsNotNone(img_cand)
        self.assertIsNotNone(reg_cand)
        self.assertTrue(self.ex.should_caption_region_override(img_cand, reg_cand, page))
        self.assertLessEqual(reg_cand.rect.left, 100)
        self.assertGreaterEqual(reg_cand.rect.right, 680)

    # Pain Point 2: Pure vector, outlined fonts, and framed algorithms
    def test_2_framed_algorithm_and_outlined_vector_labels(self):
        lines = [self.tb(210, 230 + i * 30, 480, 16, "Compute weights reconstructing each data point from its neighbors.") for i in range(5)]
        cap = self.tb(189, 409, 538, 15, "Figure 2: Summary of the LLE algorithm.")
        page = {"width": 918.0, "height": 1188.0, "images": [], "texts": [*lines, cap]}
        target = self.ex.Target("Figure 2", 5, cap.rect, cap.text, "pdf-text")
        image = Image.new("RGB", (918, 1188), "white")
        draw = ImageDraw.Draw(image)
        for box in lines:
            draw.rectangle((box.rect.left, box.rect.top, box.rect.right, box.rect.bottom), fill="black")
        draw.rectangle((188, 194, 723, 393), outline="black", width=2)
        cand = self.ex.choose_ink_candidate(image, page, target)
        self.assertIsNotNone(cand)
        self.assertGreaterEqual(cand.confidence, self.ex.MIN_ACCEPTED_CONFIDENCE)
        self.assertLessEqual(cand.rect.left, 189)
        self.assertGreaterEqual(cand.rect.right, 722)

    # Pain Point 3: Cross-page Cell/Nature figure + caption split
    def test_3_cross_page_figure_with_vector_labels_and_legend_elsewhere_filtered(self):
        page = {
            "width": 820.0,
            "height": 1180.0,
            "images": [],
            "footer_top": 1130.0,
            "texts": [
                self.tb(600, 1090, 120, 10, "(legend on next page)"),
                self.tb(500, 1135, 150, 11, "Cell 170, 986-999, 2017"),
            ],
        }
        target = self.ex.Target("Figure 1", 3, None, "Figure 1. Overview.", "pdf-text")
        glyphs = [(300 + i * 9, 1050, 306 + i * 9, 1060) for i in range(8)]
        image = self.img([(700, 0, 819, 90), (200, 160, 760, 1030), *glyphs, (500, 1137, 650, 1146)])
        cand = self.ex.choose_ink_candidate(image, page, target)
        self.assertIsNotNone(cand)
        self.assertGreater(cand.rect.top, 100)
        self.assertGreaterEqual(cand.rect.bottom, 1060)
        self.assertLess(cand.rect.bottom, 1088)

    # Pain Point 4: Two-column gutter & side-caption layout
    def test_4_two_column_gutter_and_side_caption(self):
        # 4a: gutter clamp
        texts = [
            *self.two_col_body(left_top=400, right_top=100),
            self.tb(92, 353, 350, 11, "FIG. 3. Mean response amplitude."),
            self.tb(470, 1043, 350, 11, "FIG. 4. Orientation tuning width."),
        ]
        page = {"width": 820.0, "height": 1180.0, "images": [], "texts": texts}
        t3 = self.ex.Target("Figure 3", 4, texts[-2].rect, "FIG. 3.", "pdf-text")
        t4 = self.ex.Target("Figure 4", 4, texts[-1].rect, "FIG. 4.", "pdf-text")
        _, right = self.ex.caption_x_window(page, t3, [t3, t4], 79.0, 815.0)
        self.assertLess(right, 461)

        # 4b: side caption (Neuron/Cell Press)
        cap = [self.tb(560, 150, 220, 11, "Figure 3. Saccadic Eye Movements")] + [
            self.tb(560, 150 + i * 14, 220, 11, "(A) Time course of gaze.") for i in range(1, 10)
        ]
        body = self.two_col_body(left_top=520, right_top=520)
        spage = {"width": 820.0, "height": 1180.0, "images": [], "texts": cap + body}
        starget = self.ex.Target("Figure 3", 7, cap[0].rect, cap[0].text, "pdf-text")
        panels = [(90, 150, 300, 300), (320, 160, 520, 300), (90, 330, 520, 470)]
        text_ink = [(b.rect.left, b.rect.top, b.rect.right, b.rect.bottom) for b in cap + body]
        scand = self.ex.choose_caption_region_candidate(self.img(panels + text_ink), spage, starget, [starget])
        self.assertIsNotNone(scand)
        self.assertLess(scand.rect.right, 560)
        self.assertGreaterEqual(scand.rect.bottom, 470)
        self.assertLess(scand.rect.bottom, 520)

    # Pain Point 5: Headers, footers, page numbers, line numbers, mastheads
    def test_5_furniture_line_numbers_and_masthead_stripped(self):
        pages = {
            n: {
                "number": n,
                "width": 892.0,
                "height": 1174.0,
                "images": [],
                "texts": [
                    self.tb(60, 40, 280, 14, "Nature Reviews Neuroscience | Vol 25"),
                    self.tb(440, 1120, 8, 14, str(n)),
                ],
            }
            for n in range(1, 6)
        }
        self.ex.mark_running_furniture(pages)
        self.assertEqual(pages[3]["header_bottom"], 54)
        self.assertEqual(pages[3]["footer_top"], 1120)

        ln_texts = [self.tb(53, 110 + i * 24, 33, 18, str(476 + i)) for i in range(6)]
        ln_texts.append(self.tb(108, 109, 225, 20, "Figures and Figure Captions"))
        ln_page = {"width": 918.0, "height": 1188.0, "images": [], "texts": ln_texts}
        self.ex.mark_line_numbers({15: ln_page})
        self.assertEqual(len(ln_page["line_numbers"]), 6)
        target = self.ex.Target("Figure 1", 15, self.ex.Rect(108, 833, 700, 20), "Fig. 1| Drift.", "pdf-text")
        top, _ = self.ex.caption_y_window(ln_page, target, [target], (88.0, 833.0))
        self.assertGreater(top, 129)

    # Pain Point 6: False caption refs, small-caps, chapter numbers, tight crop margin
    def test_6_caption_disambiguation_small_caps_and_tight_crop(self):
        body = [self.tb(60, 100 + i * 16, 372, 14, "Body text of the paper that fills a whole line of its column.") for i in range(3)]
        page = {
            "number": 2,
            "width": 931.0,
            "height": 1201.0,
            "images": [],
            "texts": [
                *body,
                self.tb(60, 148, 372, 14, "Fig. 3a. The proportion of trials in which observer said taller"),
                self.tb(60, 300, 120, 14, "units in cluster ("),
                self.tb(180, 300, 60, 14, "Figure 2"),
                self.tb(240, 300, 190, 14, "). Third, automated methods"),
                self.tb(500, 700, 120, 12, "Figure 3.2: Network implementation"),
                self.tb(488, 978, 14, 8, "FIG"),
                self.tb(502, 976, 15, 11, ". 2."),
                self.tb(529, 976, 325, 11, "Distribution of preferred orientation."),
            ],
        }
        targets = self.ex.targets_from_pdf_text({2: page})
        self.assertEqual([t.label for t in targets], ["Figure 2"])

        rect = self.ex.Rect(100, 90, 330, 264)
        cpage = {
            "width": 820.0,
            "height": 1180.0,
            "texts": [self.tb(100, 358, 330, 11, "FIG. 1. Distribution of simple cells.")],
        }
        _, (_, _, _, bottom) = self.ex.crop_image(Image.new("RGB", (1640, 2360), "white"), rect, cpage, margin_px=13)
        self.assertLess(bottom, 358 * 2)
        self.assertGreaterEqual(bottom, 354 * 2)

    # Pain Point 7: Numeric axis tick row & page-edge axis labels
    def test_7_axis_ticks_not_prose_and_edge_ticks_survive(self):
        target = self.ex.Target("Figure 2", 9, self.ex.Rect(162, 300, 594, 13), "Figure 2: Results.", "pdf-text")
        rect = self.ex.Rect(168, 115, 580, 176)
        ticks = {"width": 918, "height": 1188, "texts": [self.tb(209, 239, 224, 18, "0.75 1.00 1.25 1.50 1.75 2.00 2.25")]}
        self.assertEqual(self.ex.paragraph_text_overlap_ratio(rect, ticks, target), 0.0)

        tick_row = [self.tb(470 + i * 30, 650, 10, 11, str(i * 10)) for i in range(11)]
        y_labels = [self.tb(30, 120, 10, 11, "2π"), self.tb(48, 120, 10, 11, "θ")]
        epage = {"width": 820.0, "height": 1180.0, "texts": [*tick_row, *y_labels]}
        etarget = self.ex.Target("Figure 2", 4, self.ex.Rect(80, 700, 500, 12), "Figure 2. Full-width.", "pdf-text")
        eimg = self.img([(30, 90, 785, 640), *[(470 + i * 30, 650, 480 + i * 30, 661) for i in range(11)]])
        cand = self.ex.choose_caption_region_candidate(eimg, epage, etarget, [etarget])
        self.assertIsNotNone(cand)
        self.assertGreaterEqual(cand.rect.right, 780)
        self.assertLessEqual(cand.rect.left, 32)

    # MinerU Markdown rewrite + raw image pruning
    def test_mineru_markdown_rewrite_and_pruning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_img_dir = root / "images"
            raw_img_dir.mkdir()
            (raw_img_dir / "a.jpg").write_bytes(b"raw")
            crop_dir = root / "figure_crops"
            crop_dir.mkdir()
            crop1 = crop_dir / "figure-1-p2.png"
            crop2 = crop_dir / "figure-2-p4.png"
            crop1.write_bytes(b"png1")
            crop2.write_bytes(b"png2")

            md_path = root / "full.md"
            md_path.write_text(
                "# Paper\n\n"
                "![](images/a.jpg)\n\n"
                "![](images/b.jpg)\n\n"
                "Figure 1. Multi-panel figure split by MinerU.\n\n"
                "Some body text.\n\n"
                "Figure 2. Pure vector chart missed by MinerU.\n",
                encoding="utf-8",
            )
            res = self.ex.rewrite_mineru_markdown(
                md_path,
                [
                    {"label": "Figure 1", "cropPath": str(crop1)},
                    {"label": "Figure 2", "cropPath": str(crop2)},
                ],
                keep_backup=True,
            )
            self.assertTrue(res["rewritten"])
            self.assertEqual(res["replacedBlocks"], 1)
            self.assertEqual(res["insertedMissing"], 1)
            updated = md_path.read_text(encoding="utf-8")
            self.assertIn("![Figure 1](figure_crops/figure-1-p2.png)", updated)
            self.assertNotIn("images/a.jpg", updated)
            self.assertNotIn("images/b.jpg", updated)
            self.assertIn("![Figure 2](figure_crops/figure-2-p4.png)", updated)
            self.assertTrue((root / "full.raw.md").is_file())

            pruned = self.ex.prune_raw_mineru_images(root)
            self.assertEqual(len(pruned), 1)
            self.assertFalse(raw_img_dir.exists())

    # Live end-to-end test using real Poppler on a synthesized vector-chart PDF
    def test_end_to_end_live_poppler_vector_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "fixture.pdf"
            out_dir = root / "out"
            build_vector_chart_pdf(pdf_path)
            payload = self.ex.extract_figures_from_pdf(
                pdf_path=pdf_path,
                out_dir=out_dir,
                dpi=144,
                make_sheets=True,
                render_backend="poppler",
            )
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["renderBackend"], "poppler")
            self.assertEqual(payload["cropCount"], 1)
            self.assertFalse((out_dir / "figure_crops" / "figures.json").exists())
            fig = payload["figures"][0]
            self.assertEqual(fig["label"], "Figure 1")
            self.assertTrue(Path(fig["cropPath"]).is_file())
            self.assertGreater(fig["width"], 200)
            self.assertGreater(fig["height"], 150)
            self.assertTrue(Path(payload["contactSheet"]).is_file())

    # Regression 8: Consecutive separate figures without intervening body text (no JSON)
    def test_8_consecutive_figures_no_cross_merge_and_subpanel_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crop_dir = root / "figure_crops"
            crop_dir.mkdir()
            figs = []
            for num, page in [(5, 9), (6, 9), (7, 9), (8, 11), (9, 11)]:
                p = crop_dir / f"figure-{num}-p{page}.png"
                p.write_bytes(b"png")
                figs.append({"label": f"Figure {num}", "cropPath": str(p)})

            md_path = root / "paper.md"
            md_path.write_text(
                "Some results paragraph.\n\n"
                "(a)\n\n"
                "![](images/f5a.jpg)\n\n"
                "(b)\n\n"
                "![](images/f5b.jpg)\n\n"
                "Fig. 5. Comparisons with experimental data.\n\n"
                "![](images/f6.jpg)\n\n"
                "Fig. 6. Verification of grid independence.\n\n"
                "![](images/f7.jpg)\n\n"
                "Fig. 7. Schematic of the geometry.\n\n"
                "(a)\n\n"
                "![](images/f8a.jpg)\n\n"
                "(b)\n\n"
                "![](images/f8b.jpg)\n\n"
                "(c)\n\n"
                "(d)\n\n"
                "![](images/f8d.jpg)\n\n"
                "Fig. 8. Effect of geometry size.\n\n"
                "(a)\n\n"
                "(b)\n\n"
                "Fig. 9. Effect of heat transfer parameters.\n",
                encoding="utf-8",
            )
            res = self.ex.rewrite_mineru_markdown(
                md_path,
                figs,
                strip_remaining_raw_images=True,
            )
            self.assertTrue(res["rewritten"])
            audit = res["placementAudit"]
            self.assertTrue(audit["ok"], f"placementAudit failed: {audit}")
            self.assertEqual(audit["misplacedLabels"], [])
            self.assertEqual(audit["duplicateLabels"], [])
            self.assertEqual(audit["unplacedLabels"], [])
            self.assertEqual(audit["residualRawImages"], 0)
            self.assertEqual(audit["orphanSubpanelLines"], 0)
            self.assertGreaterEqual(res["removedSubpanelMarkers"], 6)

            text = md_path.read_text(encoding="utf-8")
            # Every Figure N must appear strictly BEFORE Fig. N. and in exact caption order.
            for num in (5, 6, 7, 8, 9):
                img_pos = text.index(f"![Figure {num}](figure_crops/")
                cap_pos = text.index(f"Fig. {num}.")
                self.assertLess(img_pos, cap_pos)
            self.assertLess(text.index("Fig. 5."), text.index("![Figure 6]"))
            self.assertLess(text.index("Fig. 6."), text.index("![Figure 7]"))
            self.assertLess(text.index("Fig. 8."), text.index("![Figure 9]"))

    # Regression 9: Out-of-order captions (Fig. 13 before Fig. 12) + duplicate VLM jitter blocks
    def test_9_out_of_order_captions_and_duplicate_jitter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crop_dir = root / "figure_crops"
            crop_dir.mkdir()
            figs = []
            for num, page in [(1, 3), (12, 13), (13, 13)]:
                p = crop_dir / f"figure-{num}-p{page}.png"
                p.write_bytes(b"png")
                figs.append({"label": f"Figure {num}", "cropPath": str(p)})

            md_path = root / "paper.md"
            md_path.write_text(
                "![](images/f1a.jpg)\n\n"
                "(b)\n\n"
                "![](images/f1b.jpg)\n\n"
                "Fig. 1. Schematic.\n\n"
                "![](images/f1_dup.jpg)\n\n"
                "Body paragraph.\n\n"
                "![](images/f13.jpg)\n\n"
                "Fig. 13. Relationship between rtotal and tf*.\n\n"
                "(a)\n\n"
                "![](images/f12a.jpg)\n\n"
                "(b)\n\n"
                "![](images/f12b.jpg)\n\n"
                "Fig. 12. 3D surface plot.\n",
                encoding="utf-8",
            )
            res = self.ex.rewrite_mineru_markdown(
                md_path,
                figs,
                strip_remaining_raw_images=True,
            )
            audit = res["placementAudit"]
            self.assertTrue(audit["ok"], f"placementAudit failed: {audit}")
            text = md_path.read_text(encoding="utf-8")
            self.assertEqual(text.count("![Figure 1]("), 1)
            self.assertLess(text.index("![Figure 13]("), text.index("Fig. 13."))
            self.assertLess(text.index("Fig. 13."), text.index("![Figure 12]("))
            self.assertLess(text.index("![Figure 12]("), text.index("Fig. 12."))

    # Regression 10: placementAudit catches misplacement and gates cleanup
    def test_10_placement_audit_detects_misplacement_and_blocks_prune(self):
        figs = [
            {"label": "Figure 5", "cropPath": "/tmp/figure_crops/figure-5-p9.png"},
            {"label": "Figure 7", "cropPath": "/tmp/figure_crops/figure-7-p9.png"},
        ]
        bad_md = (
            "(a)\n"
            "![Figure 7](figure_crops/figure-7-p9.png)\n\n"
            "![Figure 5](figure_crops/figure-5-p9.png)\n\n"
            "Fig. 5. Experimental results.\n\n"
            "Fig. 7. Simulation geometry.\n"
        )
        audit = self.ex.audit_markdown_figure_placement(bad_md, figs)
        self.assertFalse(audit["ok"])
        self.assertEqual(len(audit["misplacedLabels"]), 1)
        self.assertEqual(audit["misplacedLabels"][0]["label"], "Figure 7")
        self.assertGreaterEqual(audit["orphanSubpanelLines"], 1)

    # Regression 11: <stem>.json discovery, same-page subpanel propagation, and cleanup
    def test_11_stem_json_discovery_propagation_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            (root / "images" / "a.jpg").write_bytes(b"raw")
            crop_dir = root / "figure_crops"
            crop_dir.mkdir()
            (crop_dir / "figures.json").write_text('{"status": "ok"}', encoding="utf-8")

            stem_json = root / "MyPaper_2025.json"
            stem_json.write_text(
                json.dumps(
                    [
                        {"type": "image", "page_idx": 2, "img_path": "images/p1.jpg", "image_caption": []},
                        {"type": "image", "page_idx": 2, "img_path": "images/p2.jpg", "image_caption": ["(b)"]},
                        {"type": "image", "page_idx": 2, "img_path": "images/p3.jpg", "image_caption": ["(c)"]},
                        {
                            "type": "image",
                            "page_idx": 2,
                            "img_path": "images/p4.jpg",
                            "image_caption": ["Fig. 1. Schematic diagram."],
                        },
                        {"type": "text", "page_idx": 2, "text": "Normal body paragraph."},
                        {"type": "chart", "page_idx": 8, "img_path": "images/c5a.jpg", "chart_caption": ["(a)"]},
                        {
                            "type": "chart",
                            "page_idx": 8,
                            "img_path": "images/c5b.jpg",
                            "chart_caption": ["(b)", "Fig. 5. Experimental comparisons."],
                        },
                        {"type": "chart", "page_idx": 8, "img_path": "images/c6.jpg", "chart_caption": ["Fig. 6. Grid test."]},
                        {"type": "image", "page_idx": 8, "img_path": "images/i7.jpg", "image_caption": ["Fig. 7. Geometry."]},
                    ]
                ),
                encoding="utf-8",
            )

            manifest, content_path = self.ex.find_mineru_semantic_files(root)
            self.assertIsNone(manifest)
            self.assertEqual(content_path, stem_json)

            img_map = self.ex._content_list_image_label_map(content_path)
            for name in ("p1.jpg", "p2.jpg", "p3.jpg", "p4.jpg"):
                self.assertEqual(img_map.get(name), "Figure 1")
            self.assertEqual(img_map.get("c5a.jpg"), "Figure 5")
            self.assertEqual(img_map.get("c5b.jpg"), "Figure 5")
            self.assertEqual(img_map.get("c6.jpg"), "Figure 6")
            self.assertEqual(img_map.get("i7.jpg"), "Figure 7")

            cleaned = self.ex.clean_mineru_intermediates(root)
            self.assertFalse(stem_json.exists())
            self.assertTrue((crop_dir / "figures.json").exists())
            self.assertTrue(any("MyPaper_2025.json" in c for c in cleaned))

    # Regression 12: --clean-md tables, hyphenation, detached equation tags, and heading repair/audit
    def test_12_clean_md_and_text_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pages = {
                1: {
                    "width": 800.0,
                    "height": 1100.0,
                    "texts": [
                        self.tb(60, 100, 350, 14, "steady-state and tran-"),
                        self.tb(60, 116, 350, 14, "sient thermal perfor-"),
                        self.tb(60, 132, 350, 14, "mance of sCO2 in PCHE (2300–4200, 309–950 K)."),
                        self.tb(440, 200, 180, 16, "2.1. Geometric model"),
                        self.tb(440, 260, 140, 16, "Conclusions"),
                        self.tb(700, 500, 40, 14, "(30)"),
                        self.tb(120, 495, 520, 24, "g = (10 m^2 + 4) / (5 m + 4)"),
                    ],
                    "images": [],
                }
            }
            md_path = root / "paper.md"
            md_path.write_text(
                "<table><tr><td colspan=\"2\">Nomenclature</td><td>S</td><td>shape factor</td></tr>"
                "<tr><td> $T_1,T_2$ </td><td>base temp</td><td> $η_f$ </td><td>fin efficiency</td></tr></table>\n\n"
                "<table><tr><td rowspan=\"2\">A</td><td> $T_1$ </td></tr><tr><td> $m^{-2}$ </td></tr></table>\n\n"
                "## 2.1. Geometric mode\n\n"
                "## Conclusio\n\n"
                "We study tran sient thermal perfor mance of sCO in a PCHE across 2300 4200 and 309 950 K.\n\n"
                "$$\na = b\\tag{2}\n$$\n\n"
                "$$\n\\eta_f = c + d\n$$\n\n"
                "$$\nm = e\\tag {2300}\\tag{4}\n$$\n\n"
                "$$\np = q\\tag{5}\n$$\n\n"
                "(3)\n\n"
                "(30)\n",
                encoding="utf-8",
            )
            audit = self.ex.clean_and_audit_markdown_text(md_path, pages, apply_fixes=True)
            self.assertTrue(audit["cleaned"])
            self.assertEqual(audit["convertedHtmlTables"], 2)
            self.assertEqual(audit["hyphenationFixed"], 2)
            self.assertEqual(len(audit["repairedEquationTags"]), 1)
            self.assertEqual(audit["repairedEquationTags"][0]["tag"], "3")
            # KaTeX-breaking Multiple \tag (\tag {2300}\tag{4}) is repaired monotonically to \tag{4}.
            self.assertEqual(len(audit["repairedMultiTagEquations"]), 1)
            self.assertEqual(audit["repairedMultiTagEquations"][0]["keptTag"], "4")
            self.assertEqual(audit["repairedMultiTagEquations"][0]["removedTags"], ["2300"])
            # Missing Eq. (30) is located in PDF pages.
            self.assertEqual(len(audit["detachedEquationNumbers"]), 1)
            self.assertEqual(audit["detachedEquationNumbers"][0]["tag"], "30")
            self.assertEqual(audit["detachedEquationNumbers"][0]["pageNumber"], 1)
            # High-confidence numbered heading is auto-repaired; unnumbered heading stays warning-only.
            self.assertEqual(len(audit["repairedHeadings"]), 1)
            self.assertEqual(audit["repairedHeadings"][0]["to"], "2.1. Geometric model")
            self.assertEqual(len(audit["truncatedHeadings"]), 1)
            self.assertEqual(audit["truncatedHeadings"][0]["pdfSuggestion"], "Conclusions")
            self.assertGreaterEqual(len(audit["suspectedDroppedSubscripts"]), 1)
            self.assertEqual(audit["suspectedDroppedSubscripts"][0]["pdfHint"], "sCO2")

            cleaned_text = md_path.read_text(encoding="utf-8")
            self.assertIn("transient thermal performance", cleaned_text)
            self.assertIn("2300–4200 and 309–950 K", cleaned_text)
            self.assertEqual(len(audit["repairedNumericRanges"]), 2)
            self.assertIn("\\eta_f = c + d\\tag{3}", cleaned_text)
            self.assertNotIn("\n(3)\n", cleaned_text)
            self.assertIn("## 2.1. Geometric model", cleaned_text)
            self.assertIn("## Conclusio", cleaned_text)
            # Rowspan-free Nomenclature became a GFM pipe table with normalized LaTeX \eta_f.
            self.assertIn("| **Nomenclature** |  | S | shape factor |", cleaned_text)
            self.assertIn("| $T_1,T_2$ | base temp | $\\eta_f$ | fin efficiency |", cleaned_text)
            # Rowspan table stayed HTML with native <sub>/<sup> instead of raw '$'.
            self.assertIn("<td> T<sub>1</sub> </td>", cleaned_text)
            self.assertIn("<td> m<sup>-2</sup> </td>", cleaned_text)

    # Regression 13: Relative --pdf path + --rewrite-only workflow + auto render backend
    def test_13_relative_pdf_path_and_rewrite_only_cli(self):
        import io
        import os
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "rel_fixture.pdf"
            out_dir = root / "out"
            build_vector_chart_pdf(pdf_path)

            prev_cwd = Path.cwd()
            try:
                os.chdir(root)
                # Step 1: relative --pdf path with --no-mineru (simulates parallel local crop).
                buf1 = io.StringIO()
                with redirect_stdout(buf1):
                    rc1 = self.ex.main(["--pdf", "rel_fixture.pdf", "--out", "out", "--dpi", "144", "--no-mineru"])
                self.assertEqual(rc1, 0, buf1.getvalue())
                res1 = json.loads(buf1.getvalue())
                self.assertEqual(res1["status"], "ok")
                self.assertEqual(res1["cropCount"], 1)

                # Step 2: MinerU finishes and writes paper.md + images/ + paper.json -> run --rewrite-only.
                (out_dir / "images").mkdir()
                (out_dir / "images" / "raw1.jpg").write_bytes(b"raw")
                (out_dir / "rel_fixture.md").write_text(
                    "(a)\n\n![](images/raw1.jpg)\n\nFigure 1: Population firing rate across the delay period.\n",
                    encoding="utf-8",
                )
                (out_dir / "rel_fixture.json").write_text(
                    json.dumps([{"type": "image", "page_idx": 0, "img_path": "images/raw1.jpg", "image_caption": ["Figure 1: Population firing rate."]}]),
                    encoding="utf-8",
                )
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = self.ex.main(["--pdf", "rel_fixture.pdf", "--out", "out", "--rewrite-only", "--clean-intermediates"])
                self.assertEqual(rc2, 0, buf2.getvalue())
                res2 = json.loads(buf2.getvalue())
                self.assertEqual(res2["mode"], "rewrite-only")
                self.assertTrue(res2["markdownRewrite"]["placementAudit"]["ok"])
                self.assertFalse((out_dir / "images").exists())
                self.assertFalse((out_dir / "rel_fixture.json").exists())
                final_md = (out_dir / "rel_fixture.md").read_text(encoding="utf-8")
                self.assertIn("![Figure 1](figure_crops/figure-1-p1.png)", final_md)
                self.assertNotIn("(a)", final_md)
            finally:
                os.chdir(prev_cwd)

    # Regression 14: Detached standalone '(a)' in prose and leaked chart legend line between figure & caption
    def test_14_detached_orphan_subpanel_and_leaked_chart_legend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crop_dir = root / "figure_crops"
            crop_dir.mkdir()
            for name in ("figure-10-p12.png", "figure-11-p12.png"):
                (crop_dir / name).write_bytes(b"png")
            md_path = root / "paper.md"
            raw_md = (
                "![Figure 10](figure_crops/figure-10-p12.png)\n\n"
                "Fig. 10. Effect of convective heat transfer rate.\n\n"
                "![Figure 11](figure_crops/figure-11-p12.png)\n\n"
                "- Our model - Lumped model - 2D simulation\n\n"
                "Fig. 11. Comparison between transient models and 2D simulation.\n\n"
                "Paragraph one ends here.\n\n"
                "(a)\n\n"
                "Paragraph two starts here.\n"
            )
            md_path.write_text(raw_md, encoding="utf-8")
            figures = [
                {"label": "Figure 10", "cropPath": str(crop_dir / "figure-10-p12.png")},
                {"label": "Figure 11", "cropPath": str(crop_dir / "figure-11-p12.png")},
            ]

            # Before cleanup: audit must NOT misreport Figure 11 as Figure 10,
            # AND must fail because of both the leaked chart legend and detached '(a)'.
            pre_audit = self.ex.audit_markdown_figure_placement(raw_md, figures)
            self.assertFalse(pre_audit["ok"])
            self.assertEqual(pre_audit["misplacedLabels"], [])
            self.assertEqual(pre_audit["residualChartLegendLines"], 1)
            self.assertEqual(pre_audit["orphanSubpanelLines"], 1)

            # After rewrite: both leaked chart legend and detached '(a)' are stripped cleanly.
            res = self.ex.rewrite_mineru_markdown(md_path, figures)
            self.assertTrue(res["rewritten"])
            self.assertEqual(res["removedChartLegendLines"], 1)
            self.assertEqual(res["removedSubpanelMarkers"], 1)
            self.assertTrue(res["placementAudit"]["ok"], res["placementAudit"])
            cleaned = md_path.read_text(encoding="utf-8")
            self.assertNotIn("- Our model - Lumped model - 2D simulation", cleaned)
            self.assertNotIn("\n(a)\n", cleaned)
            self.assertIn("Paragraph one ends here.\n\nParagraph two starts here.", cleaned)

    # Regression 15: Top-level status and CLI exit code must reflect placementAudit failure (no false 'ok')
    def test_15_status_and_exit_code_reflect_audit_failure(self):
        import io
        from contextlib import redirect_stdout
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crop_dir = root / "figure_crops"
            crop_dir.mkdir()
            Image.new("RGB", (120, 80), (200, 200, 200)).save(crop_dir / "figure-1-p1.png")
            Image.new("RGB", (120, 80), (180, 200, 220)).save(crop_dir / "figure-2-p1.png")
            (root / "images").mkdir()
            (root / "images" / "raw.jpg").write_bytes(b"raw")
            # Intentionally already-misplaced figure_crops markdown (Figure 2 placed right above Fig. 1.)
            md_path = root / "bad.md"
            md_path.write_text(
                "![Figure 2](figure_crops/figure-2-p1.png)\n\n"
                "Fig. 1. First figure.\n\n"
                "![Figure 1](figure_crops/figure-1-p1.png)\n\n"
                "Fig. 2. Second figure.\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = self.ex.main(["--out", str(root), "--rewrite-only", "--clean-intermediates"])
            res = json.loads(buf.getvalue())
            self.assertEqual(rc, 2)
            self.assertEqual(res["status"], "audit_failed")
            self.assertFalse(res["markdownRewrite"]["placementAudit"]["ok"])
            # Intermediates must still be preserved on audit failure.
            self.assertTrue((root / "images").exists())

    # Regression 16: Default figures_overview.jpg deliverable (natural order, caption summaries, no debug overlays)
    def test_16_default_figures_overview_deliverable(self):
        import io
        from contextlib import redirect_stdout
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crop_dir = root / "figure_crops"
            crop_dir.mkdir()
            # Create valid tiny PNGs for Figure 1, Figure 2, Figure 10 (tests natural numeric order).
            for name, color in (
                ("figure-1-p2.png", (220, 60, 60)),
                ("figure-2-p4.png", (60, 160, 60)),
                ("figure-10-p9.png", (60, 100, 220)),
            ):
                Image.new("RGB", (320, 200), color).save(crop_dir / name)

            md_path = root / "2026_Thermal Performance of PCHE_Appl. Therm. Eng._Zhang.md"
            md_path.write_text(
                "# Thermal Performance of Printed Circuit Heat Exchangers\n\n"
                "Alice Zhang <sup>1</sup>, Bob Chen *\n\n"
                "School of Energy Engineering, Test University, China\n\n"
                "![Figure 1](figure_crops/figure-1-p2.png)\n\n"
                "Fig. 1. Schematic diagram of the PCHE core.\n\n"
                "![Figure 2](figure_crops/figure-2-p4.png)\n\n"
                "Fig. 2. Relationship between $r _ { \\mathrm { t o t a l } }$ and $t _ { \\mathrm { f } } ^ { \\ast }$.\n\n"
                "![Figure 10](figure_crops/figure-10-p9.png)\n\n"
                "Fig. 10. Convective heat transfer effect.\n",
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = self.ex.main(["--out", str(root), "--rewrite-only"])
            self.assertEqual(rc, 0, buf.getvalue())
            res = json.loads(buf.getvalue())
            self.assertEqual(res["status"], "ok")
            # Natural order: Figure 1, Figure 2, Figure 10 (not Figure 1, Figure 10, Figure 2).
            self.assertEqual([f["label"] for f in res["figures"]], ["Figure 1", "Figure 2", "Figure 10"])
            overview = Path(res["contactSheet"])
            self.assertEqual(overview.name, "figures_overview.jpg")
            self.assertTrue(overview.is_file())
            with Image.open(overview) as ov_img:
                # 2x HiDPI overview sheet (3 cards across -> > 4000 px wide)
                self.assertGreaterEqual(ov_img.width, 3500)
            if self.ex._has_fitz():
                ov_pdf = Path(res["overviewPdf"])
                self.assertEqual(ov_pdf.name, "figures_overview.pdf")
                self.assertTrue(ov_pdf.is_file())
                import fitz
                with fitz.open(ov_pdf) as doc:
                    pdf_txt = " ".join(doc[0].get_text().split())
                    self.assertIn("Figures Overview", pdf_txt)
                    self.assertIn("Thermal Performance of Printed Circuit Heat Exchangers", pdf_txt)
                    self.assertIn("Alice Zhang, Bob Chen*", pdf_txt)
                    self.assertIn("School of Energy Engineering, Test University, China", pdf_txt)
                    self.assertIn("Appl. Therm. Eng. (2026)", pdf_txt)
                    self.assertIn("Figure 1", pdf_txt)
                    self.assertIn("Figure 10", pdf_txt)
            self.assertIsNone(res["overlaySheet"])
            self.assertFalse((crop_dir / "_overlays").exists())
            self.assertFalse((crop_dir / "overlay_sheet.jpg").exists())
            # Verify caption cleaner and rich sup/sub/subsup/overbar atom parser.
            self.assertEqual(
                self.ex._clean_caption_summary("Fig. 2. Relationship between $r _ { \\mathrm { t o t a l } }$ and $t _ { \\mathrm { f } } ^ { \\ast }$."),
                "Relationship between r_total and t_f*.",
            )
            self.assertEqual(
                self.ex._clean_caption_summary("Fig. 6. Under $R e = 2 0 0$ and $q _ { \\mathrm { w } } = 3 0 0 \\mathrm { W / c m ^ { 2 } } .$"),
                "Under Re = 200 and q_w = 300 W/cm^2.",
            )
            atoms_ov = self.ex._parse_caption_rich_atoms("Fig. 5. Enstrophy $( { \\overline { { E } } } )$")
            self.assertIn(("overbar", "E"), atoms_ov)
            atoms = self.ex._parse_caption_rich_atoms(
                "Fig. 17. When $k _ { \\mathrm { f l u i d , h } }$ and $t _ { \\mathrm { f } } ^ { \\ast }$ at 0.025 W•m $^ { - 1 } \\bullet \\mathbb { K } ^ { - 1 }$ and W⋅m<sup>−</sup> <sup>2</sup>."
            )
            self.assertIn(("sub", "fluid,h"), atoms)
            self.assertIn(("subsup", ("f", "*")), atoms)
            self.assertIn(("sup", "-1"), atoms)
            self.assertIn(("sup", "-2"), atoms)
            self.assertFalse(any("mathbb" in str(v) for _, v in atoms))

    # Regression 17: Elsevier split hyperlink prose ref ('Fig. 3' + 'illustrates...') must not shadow 'Fig. 3.' caption
    def test_17_split_hyperlink_prose_ref_does_not_shadow_caption(self):
        pages = {
            4: {
                "width": 890.0,
                "height": 1190.0,
                "texts": [
                    # Body paragraph starting with a split blue hyperlink box "Fig. 3"
                    self.tb(478, 314, 29, 17, "Fig. 3"),
                    self.tb(511, 314, 300, 17, "illustrates the thermal physical attributes."),
                    # Real punctuated caption at the bottom of the same column
                    self.tb(460, 1086, 31, 16, "Fig. 3."),
                    self.tb(494, 1086, 320, 16, "Thermal Properties of the He-Xe mixture."),
                ],
                "images": [],
            }
        }
        targets = self.ex.targets_from_pdf_text(pages)
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].label, "Figure 3")
        self.assertIn("Thermal Properties", targets[0].caption_text)
        self.assertGreater(targets[0].caption_box.top, 1000.0)

    # Regression 18: Compound-word hyphenation guard, PDF-backed Nomenclature reconstruction,
    # orphan-base subscript repair, and leaked '(a) Label' subpanel caption cleanup.
    def test_18_hyphenation_compound_guard_nomenclature_and_subpanel_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pages = {
                1: {
                    "width": 890.0,
                    "height": 1190.0,
                    "texts": [
                        # Left column prose with both true word wraps and compound line breaks
                        self.tb(56, 100, 380, 17, "The model exhibi-"),
                        self.tb(56, 116, 380, 17, "ted superior heat transfer and heat flux for three-dimensional flow."),
                        self.tb(56, 132, 380, 17, "Detailed analysis of convective heat-"),
                        self.tb(56, 148, 380, 17, "transfer and high heat-"),
                        self.tb(56, 164, 380, 17, "flux near the bottom-"),
                        self.tb(56, 180, 380, 17, "wall under three-"),
                        self.tb(56, 196, 380, 17, "dimensional laminar conditions with bottom wall heating."),
                        # Left column Nomenclature start
                        self.tb(56, 915, 80, 17, "Nomenclature"),
                        self.tb(259, 944, 5, 13, "2"),
                        self.tb(56, 946, 8, 17, "A"),
                        self.tb(110, 946, 149, 17, "inlet cross-sectional area (m"),
                        self.tb(264, 946, 4, 17, ")"),
                        self.tb(64, 951, 8, 13, "in"),
                        self.tb(56, 962, 7, 17, "E"),
                        self.tb(110, 962, 160, 17, "volume-averaged enstrophy (s"),
                        self.tb(270, 963, 2, 8, "−"),
                        self.tb(277, 960, 5, 13, "2"),
                        self.tb(282, 962, 4, 17, ")"),
                        self.tb(56, 978, 6, 17, "S"),
                        self.tb(110, 978, 122, 17, "heat transfer area (mm"),
                        self.tb(236, 976, 5, 13, "2"),
                        self.tb(241, 978, 4, 17, ")"),
                        # Right column Nomenclature continuation
                        self.tb(460, 79, 21, 17, "PEC"),
                        self.tb(514, 79, 185, 17, "performance evaluation coefficient"),
                        self.tb(460, 95, 8, 17, "V"),
                        self.tb(464, 96, 3, 11, "˙"),
                        self.tb(514, 95, 146, 17, "volume flow rate (mL/min)"),
                        self.tb(460, 111, 6, 17, "v"),
                        self.tb(465, 117, 17, 13, "max"),
                        self.tb(514, 111, 159, 17, "maximum flow velocity (m/s)"),
                        self.tb(460, 127, 9, 12, "Δ"),
                        self.tb(469, 124, 7, 17, "P"),
                        self.tb(514, 124, 98, 17, "pressure drop (Pa)"),
                        self.tb(460, 156, 72, 17, "Greek symbols"),
                        self.tb(460, 187, 6, 13, "μ"),
                        self.tb(514, 184, 115, 17, "dynamic viscosity (Pa"),
                        self.tb(629, 187, 3, 12, "⋅"),
                        self.tb(633, 184, 9, 17, "s)"),
                        self.tb(460, 203, 7, 13, "ψ"),
                        self.tb(514, 200, 94, 17, "vorticity vector (s"),
                        self.tb(608, 201, 2, 8, "−"),
                        self.tb(615, 198, 5, 13, "1"),
                        self.tb(620, 200, 4, 17, ")"),
                        self.tb(460, 232, 45, 17, "Subscript"),
                        self.tb(460, 252, 22, 17, "ave."),
                        self.tb(514, 252, 41, 17, "average"),
                        self.tb(460, 268, 10, 17, "in"),
                        self.tb(514, 268, 24, 17, "inlet"),
                        self.tb(460, 300, 240, 17, "Declaration of competing interest"),
                        self.tb(460, 320, 360, 17, "The authors declare no competing interests."),
                    ],
                    "images": [],
                }
            }
            md_path = root / "paper.md"
            md_path.write_text(
                "## 1. Results\n\n"
                "The model exhibi ted superior heat transfer and heat flux near the bottom wall "
                "in three dimensional flow with $_ { P E C }$ = 5.15.\n\n"
                "| Mesh | $V_1$ (mm3) | S (mm2) | $q$ (W/cm2) | $\\rho$ (kg/m3) | Gas | Model |\n"
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
                "| M2 | 10–20 | 316–362 | 300 | 998 | CO2 | KMTSS-020 |\n\n"
                "(a) RMCHS\n"
                "(b) D-TPMS MCHS\n\n"
                "![Figure 1](figure_crops/figure-1-p1.png)\n"
                "(c) G-TPMS MCHS\n\n"
                "Fig. 1. Geometric model of (a) RMCHS, (b) D-TPMS MCHS, and (c) G-TPMS MCHS.\n\n"
                "## Nomenclature\n\n"
                "$A _ { \\mathrm { i n } }$ inlet cross-sectional area $( \\mathbf { m } ^ { 2 } )$ "
                "$\\overline { E }$ volume-averaged enstrophy $( s ^ { - 2 } )$ "
                "$s$ heat transfer area (mm<sup>2</sup>) $_ { P E C }$ performance evaluation coefficient "
                "$\\dot { V }$ volume flow rate (mL/min) $\\nu _ { \\mathrm { m a x } }$ maximum flow velocity (m/s)\n\n"
                "Greek symbols\n\n"
                "μ dynamic viscosity (Pa⋅s) $\\psi$ vorticity vector $( s ^ { - 1 } )$\n\n"
                "Subscript\n\n"
                "| ave. | average |\n"
                "| :--- | :--- |\n"
                "| in | inlet |\n\n"
                "## Declaration of competing interest\n\n"
                "The authors declare no competing interests.\n",
                encoding="utf-8",
            )
            figs = [{"label": "Figure 1", "cropPath": str(root / "figure_crops" / "figure-1-p1.png")}]
            rw = self.ex.rewrite_mineru_markdown(md_path, figs)
            self.assertTrue(rw["placementAudit"]["ok"])
            self.assertGreaterEqual(rw["removedSubpanelMarkers"], 3)

            audit = self.ex.clean_and_audit_markdown_text(md_path, pages, apply_fixes=True)
            self.assertEqual(audit["hyphenationFixed"], 1)
            self.assertEqual(audit["reconstructedNomenclatureEntries"], 11)
            self.assertEqual(audit["repairedOrphanSubscripts"], 1)

            out_text = md_path.read_text(encoding="utf-8")
            # True broken word fixed, compound phrases NOT over-merged.
            self.assertIn("exhibited superior heat transfer and heat flux near the bottom wall", out_text)
            self.assertIn("three dimensional flow", out_text)
            self.assertNotIn("heattransfer", out_text)
            self.assertNotIn("heatflux", out_text)
            self.assertNotIn("bottomwall", out_text)
            self.assertNotIn("threedimensional", out_text)
            # Leaked '(a) RMCHS' / '(b) D-TPMS MCHS' / '(c) G-TPMS MCHS' lines stripped.
            self.assertNotIn("\n(a) RMCHS\n", out_text)
            self.assertNotIn("\n(b) D-TPMS MCHS\n", out_text)
            self.assertNotIn("\n(c) G-TPMS MCHS\n", out_text)
            # Orphan subscript fixed in prose & table unit superscripts fixed without touching M2/CO2/KMTSS-020.
            self.assertIn("$\\mathrm{PEC}$ = 5.15", out_text)
            self.assertEqual(audit["repairedTableUnitSuperscripts"], 4)
            self.assertIn("| Mesh | $V_1$ (mm$^3$) | S (mm$^2$) | $q$ (W/cm$^2$) | $\\rho$ (kg/m$^3$) | Gas | Model |", out_text)
            self.assertIn("| M2 | 10–20 | 316–362 | 300 | 998 | CO2 | KMTSS-020 |", out_text)
            # Reconstructed Nomenclature tables contain accurate symbols, overline, overdot, and units.
            self.assertIn("| $A_{\\mathrm{in}}$ | inlet cross-sectional area (m$^2$) |", out_text)
            self.assertIn("| $\\overline{E}$ | volume-averaged enstrophy (s$^{-2}$) |", out_text)
            self.assertIn("| $S$ | heat transfer area (mm$^2$) |", out_text)
            self.assertIn("| $PEC$ | performance evaluation coefficient |", out_text)
            self.assertIn("| $\\dot{V}$ | volume flow rate (mL/min) |", out_text)
            self.assertIn("| $v_{\\mathrm{max}}$ | maximum flow velocity (m/s) |", out_text)
            self.assertIn("| $\\Delta P$ | pressure drop (Pa) |", out_text)
            self.assertIn("### Greek symbols", out_text)
            self.assertIn("| $\\mu$ | dynamic viscosity (Pa·s) |", out_text)
            self.assertIn("| $\\psi$ | vorticity vector (s$^{-1}$) |", out_text)
            self.assertIn("### Subscript", out_text)
            self.assertIn("| ave. | average |", out_text)

    def test_19_appendix_figures_garbled_captions_and_compact_legends(self) -> None:
        # 1. Label parsing, normalization, namespace, and false-positive guard.
        self.assertEqual(self.ex.caption_label("Figure A.1. Temperature data."), "Figure A.1")
        self.assertEqual(self.ex.caption_label("Fig. A. 1 . Temperature data."), "Figure A.1")
        self.assertEqual(self.ex.caption_label("Fig. A-2: Pressure data."), "Figure A.2")
        self.assertEqual(self.ex.caption_label("Figure B1. Setup."), "Figure B1")
        self.assertEqual(self.ex.caption_label("Appendix Fig. A.1. Setup."), "Appendix Figure A.1")
        self.assertEqual(self.ex.caption_label("Appendix Figure 2. Setup."), "Appendix Figure 2")
        self.assertEqual(self.ex.caption_label("附录图 A.1. 温度变化曲线。"), "Appendix Figure A.1")
        self.assertEqual(self.ex.caption_label("图 A.1. 湿度变化曲线。"), "Figure A.1")
        # Chapter-numbered "Figure 3.2" must still NOT be truncated to "Figure 3".
        self.assertEqual(self.ex.caption_label("Figure 3.2. Chapter figure."), "")
        # Garbled OCR <sub>/<sup> caption from rotated appendix pages.
        garbled = (
            "Fi<sub>gure</sub> A. 1 . T<sub>empera</sub>t<sub>ure</sub> "
            "<sub>an</sub>d <sub>re</sub>l<sub>a</sub>ti<sub>ve</sub> h<sub>um</sub>idit<sub>y</sub> "
            "d<sub>a</sub>t<sub>a</sub> f<sub>or</sub> l<sub>a</sub>tti<sub>ce</sub> Y-G<sub>yr</sub>- 1 t<sub>es</sub>t"
        )
        self.assertEqual(self.ex.caption_label(garbled), "Figure A.1")
        self.assertTrue(self.ex._is_garbled_sub_sup_caption(garbled))
        self.assertFalse(
            self.ex._is_garbled_sub_sup_caption("Fig. 1. CO<sub>2</sub> flux per m<sup>2</sup>.")
        )

        # 2. Namespaces & natural ordering.
        self.assertEqual(self.ex.label_namespace("Figure A.1"), "appendix")
        self.assertEqual(self.ex.label_namespace("Figure B1"), "appendix")
        self.assertEqual(self.ex.label_namespace("Appendix Figure 1"), "appendix")
        self.assertEqual(self.ex.label_namespace("Figure S1"), "supplementary")
        self.assertEqual(self.ex.label_namespace("Figure S.1"), "supplementary")
        self.assertEqual(self.ex.label_namespace("Figure 1"), "main")

        ordered = sorted(
            [
                {"label": "Figure B.1", "pageNumber": 22},
                {"label": "Figure A.2", "pageNumber": 21},
                {"label": "Figure S1", "pageNumber": 19},
                {"label": "Figure 1", "pageNumber": 2},
                {"label": "Extended Data Figure 1", "pageNumber": 18},
                {"label": "Figure A.1", "pageNumber": 20},
            ],
            key=self.ex._figure_sort_key,
        )
        self.assertEqual(
            [f["label"] for f in ordered],
            [
                "Figure 1",
                "Extended Data Figure 1",
                "Figure S1",
                "Figure A.1",
                "Figure A.2",
                "Figure B.1",
            ],
        )

        # 3. Round-trip crop filenames in --rewrite-only mode, compact Unicode legend cleanup,
        # and PDF-verified garbled caption repair.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crop_dir = root / "figure_crops"
            crop_dir.mkdir(parents=True)
            img = Image.new("RGB", (60, 40), (255, 255, 255))
            id_17 = self.ex.stable_figure_id("Figure 17", 18, 1)
            id_a1 = self.ex.stable_figure_id("Figure A.1", 20, 1)
            id_b1 = self.ex.stable_figure_id("Figure B1", 21, 1)
            id_app1 = self.ex.stable_figure_id("Appendix Figure 1", 22, 1)
            self.assertEqual(id_a1, "figure-a-1-p20")
            self.assertEqual(id_b1, "figure-b1-p21")
            self.assertEqual(id_app1, "appendix-figure-1-p22")
            for stem in (id_17, id_a1, id_b1, id_app1):
                img.save(crop_dir / f"{stem}.png")

            loaded = self.ex.load_existing_figure_crops(root)
            self.assertEqual(
                [f["label"] for f in loaded],
                ["Figure 17", "Appendix Figure 1", "Figure A.1", "Figure B1"],
            )

            # merge_targets must prefer clean PDF caption over garbled MinerU caption.
            clean_a1 = "Figure A.1. Temperature and relative humidity data for lattice Y-Gyr-1 test."
            pages = {
                20: {
                    "number": 20,
                    "width": 1190.0,
                    "height": 892.0,
                    "texts": [
                        self.ex.TextBox(self.ex.Rect(411.0, 693.0, 364.0, 16.0), clean_a1),
                    ],
                    "images": [self.ex.Rect(103.0, 57.0, 978.0, 625.0)],
                }
            }
            merged = self.ex.merge_targets(
                [self.ex.Target("Figure A.1", 20, self.ex.Rect(411.0, 693.0, 364.0, 16.0), clean_a1, "pdf-text")],
                [self.ex.Target("Figure A.1", 20, None, garbled, "mineru-content-list")],
                pages,
            )
            self.assertEqual(len(merged), 1)
            self.assertEqual(merged[0].caption_text, clean_a1)

            md_path = root / "paper.md"
            md_path.write_text(
                "## 4. Results\n\n"
                "![](images/raw17.jpg)\n"
                "▲Y-GYR-2Y-SCH-2ΔY-GYR-1Y-SCH-1▲R-GYR-2R-SCH-2\n\n"
                "Fig. 17. Relationship between evaporative surface area and cooling power.\n\n"
                "## Appendix A\n\n"
                "![](images/rawA1.jpg)\n\n"
                f"{garbled}\n",
                encoding="utf-8",
            )
            rw = self.ex.rewrite_mineru_markdown(
                md_path,
                [f for f in loaded if f["label"] in {"Figure 17", "Figure A.1"}],
            )
            self.assertTrue(rw["placementAudit"]["ok"], rw["placementAudit"])
            self.assertEqual(rw["removedChartLegendLines"], 1)

            audit = self.ex.clean_and_audit_markdown_text(md_path, pages, apply_fixes=True)
            self.assertEqual(len(audit["repairedGarbledCaptions"]), 1)
            self.assertEqual(audit["repairedGarbledCaptions"][0]["label"], "Figure A.1")
            out_md = md_path.read_text(encoding="utf-8")
            self.assertIn("![Figure 17](figure_crops/figure-17-p18.png)", out_md)
            self.assertIn("![Figure A.1](figure_crops/figure-a-1-p20.png)", out_md)
            self.assertIn(clean_a1, out_md)
            self.assertNotIn("▲Y-GYR-2", out_md)
            self.assertNotIn("Fi<sub>gure</sub>", out_md)

    def test_20_table_html_images_preserved_and_reversed_table_caption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "images"
            raw_dir.mkdir(parents=True)
            Image.new("RGB", (32, 32), (120, 140, 160)).save(raw_dir / "a.jpg")

            md_path = root / "paper.md"
            md_path.write_text(
                "## 2. Methods\n\n"
                '<table><tr><td>ID</td><td><img src="images/a.jpg"/></td></tr></table>\n\n'
                "Design Configurations Analysed. Table 2\n\n"
                "Following paragraph.\n",
                encoding="utf-8",
            )

            crop_dir = root / "figure_crops"
            res = self.ex.preserve_markdown_html_images(md_path, root, crop_dir)
            self.assertEqual(len(res["preserved"]), 1)
            self.assertEqual(res["unresolved"], [])
            copied = crop_dir / "table_images" / "a.jpg"
            self.assertTrue(copied.is_file())
            self.assertIn('src="figure_crops/table_images/a.jpg"', md_path.read_text(encoding="utf-8"))

            self.ex.prune_raw_mineru_images(root)
            self.assertFalse(raw_dir.exists())
            self.assertTrue(copied.is_file())

            audit = self.ex.clean_and_audit_markdown_text(md_path, None, apply_fixes=True)
            self.assertEqual(len(audit["repairedTableCaptions"]), 1)
            self.assertEqual(audit["repairedTableCaptions"][0]["label"], "Table 2")
            out_md = md_path.read_text(encoding="utf-8")
            self.assertIn(
                "Table 2  \nDesign Configurations Analysed.\n\n<table>",
                out_md,
            )
            self.assertNotIn("Analysed. Table 2", out_md)

    def test_21_wiley_unpunctuated_caption_and_prefixless_restore(self) -> None:
        pages = {
            3: {
                "number": 3,
                "width": 918.0,
                "height": 1199.0,
                "texts": [
                    self.ex.TextBox(self.ex.Rect(80.0, 631.0, 56.0, 12.0), "FIGURE 1"),
                    self.ex.TextBox(
                        self.ex.Rect(156.0, 631.0, 620.0, 12.0),
                        "Symmetry-defined TPMS architecture and its crystallographic skeleton.",
                    ),
                    self.ex.TextBox(
                        self.ex.Rect(80.0, 120.0, 390.0, 12.0),
                        "For clarity, the topological unit cell is shown on the left",
                    ),
                    self.ex.TextBox(
                        self.ex.Rect(80.0, 136.0, 310.0, 12.0),
                        "Figure 1 shows the resulting skeletal network clearly.",
                    ),
                ],
                "images": [self.ex.Rect(180.0, 80.0, 540.0, 520.0)],
            }
        }
        tgts = self.ex.targets_from_pdf_text(pages)
        self.assertEqual([t.label for t in tgts], ["Figure 1"])
        self.assertIn("Symmetry-defined TPMS architecture", tgts[0].caption_text)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crop_dir = root / "figure_crops"
            crop_dir.mkdir()
            c2 = crop_dir / "figure-2-p5.png"
            Image.new("RGB", (100, 60), (240, 240, 240)).save(c2)
            md_path = root / "paper.md"
            md_path.write_text(
                "## 2. Results\n\n"
                "![](images/raw2.jpg)\n\n"
                "Transport efficiency in four architectures. (a) Pressure drop comparison across Re.\n",
                encoding="utf-8",
            )
            loaded = [
                {
                    "id": "figure-2-p5",
                    "label": "Figure 2",
                    "pageNumber": 5,
                    "captionPageNumber": 5,
                    "captionText": "FIGURE 2 Transport efficiency in four architectures. (a) Pressure drop comparison across Re.",
                    "cropPath": str(c2),
                }
            ]
            rw = self.ex.rewrite_mineru_markdown(md_path, loaded)
            self.assertTrue(rw["placementAudit"]["ok"], rw["placementAudit"])
            out_md = md_path.read_text(encoding="utf-8")
            self.assertIn("![Figure 2](figure_crops/figure-2-p5.png)", out_md)
            self.assertIn("Figure 2. Transport efficiency", out_md)

    def test_22_asme_tall_ligature_height_median_and_subpanel_reject(self) -> None:
        pages = {
            4: {
                "number": 4,
                "width": 900.0,
                "height": 1200.0,
                "texts": [
                    self.ex.TextBox(
                        self.ex.Rect(50.0, 200.0, 380.0, 11.0),
                        "These channels induce secondary vortices and improve overall",
                    ),
                    self.ex.TextBox(
                        self.ex.Rect(50.0, 215.0, 58.0, 11.0),
                        "Fig. 4b.",
                    ),
                    self.ex.TextBox(
                        self.ex.Rect(465.0, 620.0, 58.0, 18.0),
                        "Fig. 1. Flow",
                    ),
                    self.ex.TextBox(
                        self.ex.Rect(526.0, 622.0, 310.0, 11.0),
                        "contours (ﬂow) of temperature and velocity inside the domain.",
                    ),
                ],
                "images": [],
            }
        }
        tgts = self.ex.targets_from_pdf_text(pages)
        self.assertEqual([t.label for t in tgts], ["Figure 1"])
        self.assertIn("Flow contours (flow) of temperature", tgts[0].caption_text)

    def test_23_two_column_gutter_no_jump_and_post_pad_clamp(self) -> None:
        col_left_boxes = [
            self.ex.TextBox(self.ex.Rect(56.0, 150.0 + i * 20.0, 385.0, 13.0), f"Left column prose line {i} explaining the experimental methodology.")
            for i in range(6)
        ]
        col_right_boxes = [
            self.ex.TextBox(self.ex.Rect(468.0, 150.0 + i * 20.0, 385.0, 13.0), f"Right column prose line {i} discussing thermal hydraulic results.")
            for i in range(6)
        ]
        cap_label_box = self.ex.TextBox(self.ex.Rect(56.0, 600.0, 54.0, 13.0), "Fig. 3.")
        cap_body_box = self.ex.TextBox(self.ex.Rect(114.0, 600.0, 327.0, 13.0), "Velocity magnitude contours on the midplane.")
        right_at_600 = self.ex.TextBox(self.ex.Rect(468.0, 600.0, 350.0, 13.0), "where k is thermal conductivity in the solid wall.")
        page = {
            "number": 5,
            "width": 900.0,
            "height": 1200.0,
            "texts": col_left_boxes + col_right_boxes + [cap_label_box, cap_body_box, right_at_600],
            "images": [],
        }
        merged = self.ex.merged_caption_line(cap_label_box, page)
        self.assertEqual(merged, "Fig. 3. Velocity magnitude contours on the midplane.")
        self.assertNotIn("thermal conductivity", merged)
        extent = self.ex.caption_line_extent(cap_label_box.rect, page)
        self.assertLessEqual(extent.right, 445.0)

        t3 = self.ex.Target("Figure 3", 5, extent, merged, "pdf-text")
        xw = self.ex.caption_x_window(page, t3, [t3], 50.0, 856.0)
        self.assertLessEqual(xw[1], 468.0)

    def test_24_mdpi_watermark_header_clip_and_garbled_caption(self) -> None:
        pages = {
            p: {
                "number": p,
                "width": 890.0,
                "height": 1260.0,
                "texts": [
                    self.ex.TextBox(self.ex.Rect(40.0, 50.0, 180.0, 12.0), "Energies 2022, 15, 7994"),
                    self.ex.TextBox(
                        self.ex.Rect(12.0, 20.0, 14.0, 1150.0),
                        "Downloaded from https://example.org copyright notice",
                    ),
                    self.ex.TextBox(self.ex.Rect(200.0, 420.0, 480.0, 14.0), "Figure 2. TPMS minimal surface examples."),
                ],
                "images": [self.ex.Rect(80.0, 30.0, 720.0, 370.0)],
            }
            for p in (1, 2, 3, 4)
        }
        self.ex.mark_running_furniture(pages)
        self.assertLess(pages[3].get("header_bottom", 0.0), 100.0)
        self.assertNotIn("footer_top", pages[3])

        # Caption-bounded region overrides giant padded PDF image box when it holds >=92% of rendered ink.
        page_img = Image.new("RGB", (890, 1260), (255, 255, 255))
        draw = ImageDraw.Draw(page_img)
        draw.text((40, 50), "Energies 2022, 15, 7994", fill=(0, 0, 0))
        draw.rectangle([120, 130, 760, 380], fill=(40, 90, 160))
        t2 = self.ex.Target("Figure 2", 3, self.ex.Rect(200.0, 420.0, 480.0, 14.0), "Figure 2. TPMS minimal surface examples.", "pdf-text")
        cand, _ = self.ex.resolve_candidate_on_page(
            pdf_path=Path("dummy.pdf"),
            pages=pages,
            render_cache={3: page_img},
            target=t2,
            all_targets=[t2],
            page_number=3,
            dpi=108,
            poppler_bin=None,
        )
        self.assertIsNotNone(cand)
        self.assertGreaterEqual(cand.rect.top, pages[3]["header_bottom"])

        garbled_short = "Figure 2. TPMS minimal surface limi<sub>Figure 2. TPMS minimal surface</sub> examples."
        self.assertTrue(self.ex._is_garbled_sub_sup_caption(garbled_short))
        self.assertTrue(
            self.ex._is_garbled_sub_sup_caption("Figure 2. TPMS created on the basis of limiFigure 2. TPMS created on the basis")
        )
        self.assertFalse(
            self.ex._is_garbled_sub_sup_caption("Figure 2. Temperature V<sub>f</sub> distribution for Re = 500.")
        )

    def test_25_continued_multipage_figure_preserved_separately(self) -> None:
        t1 = self.ex.Target("Figure 4", 9, self.ex.Rect(100.0, 600.0, 300.0, 14.0), "Fig. 4. Part one streamlines.", "pdf-text")
        t2 = self.ex.Target("Figure 4 (continued)", 10, self.ex.Rect(100.0, 600.0, 340.0, 14.0), "Fig. 4. (continued). Part two contours.", "pdf-text")
        self.assertEqual(self.ex.normalize_label("Fig. 4. (continued)."), "Figure 4 (continued)")
        self.assertEqual(self.ex.stable_figure_id(t1.label, t1.page_number, 1), "figure-4-p9")
        self.assertEqual(self.ex.stable_figure_id(t2.label, t2.page_number, 1), "figure-4-cont-p10")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cd = root / "figure_crops"
            cd.mkdir()
            p1, p2 = cd / "figure-4-p9.png", cd / "figure-4-cont-p10.png"
            Image.new("RGB", (60, 40), (220, 220, 220)).save(p1)
            Image.new("RGB", (60, 40), (220, 220, 220)).save(p2)
            md_path = root / "paper.md"
            md_path.write_text(
                "![](images/r1.jpg)\n\nFig. 4. Part one streamlines.\n\n"
                "![](images/r2.jpg)\n\nFig. 4. (continued). Part two contours.\n",
                encoding="utf-8",
            )
            rw = self.ex.rewrite_mineru_markdown(
                md_path,
                [
                    {"id": "figure-4-p9", "label": "Figure 4", "pageNumber": 9, "cropPath": str(p1)},
                    {"id": "figure-4-cont-p10", "label": "Figure 4 (continued)", "pageNumber": 10, "cropPath": str(p2)},
                ],
            )
            self.assertTrue(rw["placementAudit"]["ok"], rw["placementAudit"])
            out = md_path.read_text(encoding="utf-8")
            self.assertIn("figure-4-p9.png", out)
            self.assertIn("figure-4-cont-p10.png", out)

    def test_26_horizontal_panels_and_leading_side_trimming(self) -> None:
        panels = [
            self.ex.Rect(60.0 + i * 200.0, 160.0, 180.0, 160.0)
            for i in range(4)
        ]
        cap = self.ex.Rect(340.0, 340.0, 210.0, 13.0)
        page = {
            "number": 6,
            "width": 900.0,
            "height": 1200.0,
            "texts": [
                self.ex.TextBox(self.ex.Rect(60.0, 110.0, 780.0, 14.0), "q = h * A * dT + radiation loss term (12)"),
                self.ex.TextBox(cap, "Fig. 1. Four-panel performance map."),
            ],
            "images": panels,
        }
        tgt = self.ex.Target("Figure 1", 6, cap, "Fig. 1. Four-panel performance map.", "pdf-text")
        cand = self.ex.choose_image_candidate(page, tgt, [tgt])
        self.assertIsNotNone(cand)
        self.assertLessEqual(cand.rect.left, 65.0)
        self.assertGreaterEqual(cand.rect.right, 835.0)

        dirty_rect = self.ex.Rect(55.0, 102.0, 795.0, 230.0)
        trimmed = self.ex.trim_leading_paragraph_text(dirty_rect, page, tgt)
        self.assertGreater(trimmed.top, 122.0)

        side_page = {
            "number": 7,
            "width": 900.0,
            "height": 1200.0,
            "texts": [
                self.ex.TextBox(self.ex.Rect(56.0, 500.0, 240.0, 13.0), "Fig. 5. Local velocity profile."),
                *[
                    self.ex.TextBox(
                        self.ex.Rect(470.0, 220.0 + k * 24.0, 370.0, 13.0),
                        f"Body paragraph sentence {k} describing the secondary flow behavior.",
                    )
                    for k in range(4)
                ],
            ],
            "images": [],
        }
        t5 = self.ex.Target("Figure 5", 7, self.ex.Rect(56.0, 500.0, 240.0, 13.0), "Fig. 5. Local velocity profile.", "pdf-text")
        side_trimmed = self.ex.trim_side_paragraph_text(self.ex.Rect(56.0, 200.0, 790.0, 290.0), side_page, t5)
        self.assertLess(side_trimmed.right, 470.0)

    def test_27_below_vs_above_caption_ownership(self) -> None:
        t18 = self.ex.Target("Figure 18", 12, self.ex.Rect(100.0, 220.0, 600.0, 14.0), "Fig. 18. Top schematic diagram.", "pdf-text")
        t19 = self.ex.Target("Figure 19", 12, self.ex.Rect(100.0, 880.0, 600.0, 14.0), "Fig. 19. Bottom experimental curves.", "pdf-text")
        page = {
            "number": 12,
            "width": 900.0,
            "height": 1200.0,
            "texts": [
                self.ex.TextBox(t18.caption_box, t18.caption_text),
                self.ex.TextBox(t19.caption_box, t19.caption_text),
            ],
            "images": [
                self.ex.Rect(120.0, 50.0, 560.0, 150.0),
                self.ex.Rect(120.0, 520.0, 560.0, 340.0),
            ],
        }
        c18 = self.ex.choose_image_candidate(page, t18, [t18, t19])
        self.assertIsNotNone(c18)
        self.assertLessEqual(c18.rect.bottom, 210.0)

    def test_28_align_multitag_numeric_subpanels_bullet_chinese_nomenclature_zero_fig(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cd = root / "figure_crops"
            cd.mkdir()
            fig1 = cd / "figure-1-p2.png"
            Image.new("RGB", (80, 60), (230, 230, 230)).save(fig1)

            md_path = root / "paper.md"
            md_path.write_text(
                "Nomenclature\n\n"
                "Nu  Nusselt number\n"
                "Re  Reynolds number\n"
                "Pr  Prandtl number\n"
                "k   Thermal conductivity (W/m K)\n"
                "p   Pressure (Pa)\n\n"
                "## 2. Equations\n\n"
                "$$\n\\begin{align}\n a &= b \\tag{1} \\\\\n c &= d \\tag{2}\n\\end{align}\n$$\n\n"
                "![](images/p1.jpg)\n\n"
                "(1)\n\n"
                "(2)\n\n"
                "Fig. 1. Subpanel curves.\n\n"
                "- (a) First bullet item preserved\n\n"
                "(a) 实验结果表明该结构在雷诺数升高时具有更低的压降与更高的综合传热因子。\n\n"
                "<table><tr><td>Metric</td><td>$\\overline{Nu}$</td></tr></table>\n",
                encoding="utf-8",
            )
            rw = self.ex.rewrite_mineru_markdown(
                md_path,
                [{"id": "figure-1-p2", "label": "Figure 1", "pageNumber": 2, "cropPath": str(fig1)}],
            )
            self.assertTrue(rw["placementAudit"]["ok"], rw["placementAudit"])
            audit = self.ex.clean_and_audit_markdown_text(
                md_path,
                {
                    1: {
                        "number": 1,
                        "width": 900.0,
                        "height": 1200.0,
                        "texts": [
                            self.ex.TextBox(self.ex.Rect(56.0, 100.0, 90.0, 13.0), "Nomenclature"),
                            self.ex.TextBox(self.ex.Rect(56.0, 125.0, 20.0, 12.0), "Nu"),
                            self.ex.TextBox(self.ex.Rect(115.0, 125.0, 110.0, 12.0), "Nusselt number"),
                            self.ex.TextBox(self.ex.Rect(56.0, 145.0, 20.0, 12.0), "Re"),
                            self.ex.TextBox(self.ex.Rect(115.0, 145.0, 120.0, 12.0), "Reynolds number"),
                            self.ex.TextBox(self.ex.Rect(56.0, 165.0, 20.0, 12.0), "Pr"),
                            self.ex.TextBox(self.ex.Rect(115.0, 165.0, 115.0, 12.0), "Prandtl number"),
                            self.ex.TextBox(self.ex.Rect(56.0, 185.0, 20.0, 12.0), "k"),
                            self.ex.TextBox(self.ex.Rect(115.0, 185.0, 150.0, 12.0), "Thermal conductivity"),
                            self.ex.TextBox(self.ex.Rect(56.0, 205.0, 20.0, 12.0), "p"),
                            self.ex.TextBox(self.ex.Rect(115.0, 205.0, 100.0, 12.0), "Pressure"),
                        ],
                        "images": [],
                    }
                },
                apply_fixes=True,
            )
            self.assertEqual(audit["repairedMultiTagEquations"], [])
            self.assertEqual(audit["detachedEquationNumbers"], [])
            self.assertEqual(audit["reconstructedNomenclatureEntries"], 5)

            out_md = md_path.read_text(encoding="utf-8")
            self.assertIn(r"\tag{1}", out_md)
            self.assertIn(r"\tag{2}", out_md)
            self.assertIn("- (a) First bullet item preserved", out_md)
            self.assertIn("(a) 实验结果表明该结构在雷诺数升高时具有更低的压降与更高的综合传热因子。", out_md)
            self.assertIn("| Metric | $\\overline{Nu}$ |", out_md)

            zero_dir = root / "zero"
            zero_dir.mkdir()
            (zero_dir / "zero.md").write_text("# No figs\n\nPlain text only.\n", encoding="utf-8")
            fitz = self.ex._try_import_fitz()
            if fitz is not None:
                zpdf = zero_dir / "zero.pdf"
                with fitz.open() as doc:
                    doc.new_page(width=595, height=842).insert_text(fitz.Point(72, 100), "Just text.")
                    doc.save(str(zpdf))
                rc = self.ex.main(["--pdf", str(zpdf), "--out", str(zero_dir), "--rewrite-only"])
                self.assertEqual(rc, 0)

    def test_29_rich_text_latex_fonts_and_overview_author_cleanup(self) -> None:
        atoms = self.ex._parse_caption_rich_atoms(
            r"Fig. 3. Distribution of $\pmb{Q}$ at $x\sim 0.5\colon \begin{array}{c}Re=100\end{array}$."
        )
        rendered = "".join(str(v) for _, v in atoms)
        self.assertIn("Q", rendered)
        self.assertNotIn("pmb", rendered)
        self.assertNotIn("array", rendered)
        self.assertNotIn("\\sim", rendered)
        self.assertNotIn("\\colon", rendered)

        self.assertEqual(self.ex._clean_author_line("Yinxi Lu a Guangzhi Li b*"), "Yinxi Lu, Guangzhi Li*")
        self.assertEqual(self.ex._clean_author_line("Jiajian Huang a, Yuan Zhou a, *"), "Jiajian Huang, Yuan Zhou*")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cd = root / "figure_crops"
            cd.mkdir()
            img1 = cd / "figure-1-p2.png"
            Image.new("RGB", (240, 160), (245, 248, 252)).save(img1)
            ov = cd / "figures_overview.jpg"
            self.ex.build_figures_overview_sheet(
                [
                    {
                        "id": "figure-1-p2",
                        "label": "Figure 1",
                        "pageNumber": 2,
                        "captionText": "Figure 1. Clean PDF caption for single-figure layout.",
                        "cropPath": str(img1),
                    }
                ],
                ov,
                caption_overrides={"Figure 1": "Figure 1. Bad<sub>Figure 1. Bad</sub>."},
                paper_meta={"title": "Single Figure Test Paper", "authors": "Alice Smith*"},
            )
            self.assertTrue(ov.is_file())
            self.assertTrue((cd / "figures_overview.pdf").is_file())

    def test_30_parse_pdf_fitz_parity_and_clip(self) -> None:
        fitz = self.ex._try_import_fitz()
        if fitz is None:
            self.skipTest("PyMuPDF (fitz) required")
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "geom.pdf"
            with fitz.open() as doc:
                pg = doc.new_page(width=600, height=800)
                pg.insert_text(fitz.Point(60, 400), "Fig. 1. Vector and image test caption.", fontsize=11)
                pg.insert_text(fitz.Point(-200, 100), "Off-page ghost text", fontsize=11)
                doc.save(str(pdf_path))
            pages = self.ex.parse_pdf_fitz(pdf_path)
            self.assertIn(1, pages)
            self.assertAlmostEqual(pages[1]["width"], 900.0, delta=2.0)
            self.assertAlmostEqual(pages[1]["height"], 1200.0, delta=2.0)
            texts = " | ".join(b.text for b in pages[1]["texts"])
            self.assertIn("Fig. 1.", texts)
            self.assertNotIn("Off-page ghost text", texts)

    def test_31_ocr_comma_caption_and_3page_continued_ordinals(self) -> None:
        self.assertEqual(self.ex.caption_label("Fig, 12. Heat transfer results."), "Figure 12")
        self.assertEqual(self.ex.markdown_caption_label("Fig, 12 Heat transfer results"), "Figure 12")

        merged = self.ex.merge_targets(
            [
                self.ex.Target("Figure 7", 12, self.ex.Rect(80, 900, 300, 12), "FIG. 7. Contours part 1.", "pdf-text"),
                self.ex.Target("Figure 7 (continued)", 13, self.ex.Rect(400, 900, 120, 12), "FIG. 7. (Continued.)", "pdf-text"),
                self.ex.Target("Figure 7 (continued)", 14, self.ex.Rect(400, 900, 120, 12), "FIG. 7. (Continued.)", "pdf-text"),
            ],
            [],
            {},
        )
        self.assertEqual([t.label for t in merged], ["Figure 7", "Figure 7 (continued)", "Figure 7 (continued 2)"])
        self.assertEqual(self.ex.stable_figure_id("Figure 7 (continued 2)", 14, 1), "figure-7-cont2-p14")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cd = root / "figure_crops"
            cd.mkdir()
            for name in ("figure-7-p12.png", "figure-7-cont-p13.png", "figure-7-cont2-p14.png"):
                Image.new("RGB", (60, 40), (220, 220, 220)).save(cd / name)
            loaded = self.ex.load_existing_figure_crops(root)
            self.assertEqual([f["label"] for f in loaded], ["Figure 7", "Figure 7 (continued)", "Figure 7 (continued 2)"])

            md_path = root / "paper.md"
            md_path.write_text(
                "![](images/c1.jpg)\n\nFIG. 7. Contours part 1.\n\n"
                "![](images/c2.jpg)\n\nFIG. 7. (Continued.)\n\n"
                "![](images/c3.jpg)\n\nFIG. 7. (Continued.)\n",
                encoding="utf-8",
            )
            rw = self.ex.rewrite_mineru_markdown(md_path, loaded)
            self.assertTrue(rw["placementAudit"]["ok"], rw["placementAudit"])
            out = md_path.read_text(encoding="utf-8")
            self.assertIn("figure-7-cont-p13.png", out)
            self.assertIn("figure-7-cont2-p14.png", out)

    def test_32_uncaptioned_page_image_attribution_and_hanging_indent_caption(self) -> None:
        page6 = {
            "number": 6,
            "width": 900.0,
            "height": 1200.0,
            "texts": [
                self.ex.TextBox(self.ex.Rect(653.0, 760.0, 30.0, 12.0), "FIG."),
                self.ex.TextBox(self.ex.Rect(685.0, 760.0, 140.0, 12.0), "2. Computational"),
                self.ex.TextBox(self.ex.Rect(685.0, 776.0, 160.0, 12.0), "domain and boundary conditions."),
            ],
            "images": [self.ex.Rect(80.0, 490.0, 520.0, 560.0)],
        }
        tgts = self.ex.merge_targets(self.ex.targets_from_pdf_text({6: page6}), [], {6: page6})
        self.assertEqual(len(tgts), 1)
        self.assertIn("boundary conditions.", tgts[0].caption_text)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cd = root / "figure_crops"
            cd.mkdir()
            c2 = cd / "figure-2-p6.png"
            Image.new("RGB", (60, 40), (230, 230, 230)).save(c2)
            clist = root / "paper.json"
            clist.write_text(
                json.dumps([{"type": "image", "page_idx": 5, "img_path": "images/uncap2.jpg", "image_caption": []}]),
                encoding="utf-8",
            )
            md_path = root / "paper.md"
            md_path.write_text("Intro text.\n\n![](images/uncap2.jpg)\n\nNext paragraph.\n", encoding="utf-8")
            rw = self.ex.rewrite_mineru_markdown(
                md_path,
                [
                    {
                        "id": "figure-2-p6",
                        "label": "Figure 2",
                        "pageNumber": 6,
                        "captionPageNumber": 6,
                        "captionText": tgts[0].caption_text,
                        "cropPath": str(c2),
                    }
                ],
                content_list_path=clist,
            )
            self.assertTrue(rw["placementAudit"]["ok"], rw["placementAudit"])
            out = md_path.read_text(encoding="utf-8")
            self.assertIn("![Figure 2](figure_crops/figure-2-p6.png)", out)
            self.assertIn("boundary conditions.", out)

    def test_33_numbered_callout_legend_allowed_in_placement_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cd = root / "figure_crops"
            cd.mkdir()
            c7 = cd / "figure-7-p8.png"
            Image.new("RGB", (60, 40), (230, 230, 230)).save(c7)
            md_path = root / "paper.md"
            md_path.write_text(
                "![](images/setup7.jpg)\n"
                "1. Fan, 2. Heater, 3. Hot side static pressure probe, 4. Valve.\n\n"
                "Fig. 7 Experimental test system.\n",
                encoding="utf-8",
            )
            rw = self.ex.rewrite_mineru_markdown(
                md_path,
                [{"id": "figure-7-p8", "label": "Figure 7", "pageNumber": 8, "cropPath": str(c7)}],
            )
            self.assertTrue(rw["placementAudit"]["ok"], rw["placementAudit"])
            out = md_path.read_text(encoding="utf-8")
            self.assertIn("1. Fan, 2. Heater", out)

    def test_34_immediate_eq_tag_attach_deep_subpanels_and_single_line_nomen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cd = root / "figure_crops"
            cd.mkdir()
            c9 = cd / "figure-9-p8.png"
            Image.new("RGB", (60, 40), (230, 230, 230)).save(c9)
            md_path = root / "paper.md"
            subpanels = "\n\n".join(f"({k})" for k in range(1, 13))
            md_path.write_text(
                "Nomenclature $k$ thermal conductivity (W/m K) $\\mu$ dynamic viscosity (Pa s) $\\rho$ fluid density (kg/m3) $Nu$ Nusselt number (-)\n\n"
                "$$\n\\frac{u_p u^*}{\\tau_w} = A\n$$\n\n"
                "where $u_p$ is wall velocity.\n\n"
                "$$\n\\Delta B = C\n$$\n\n"
                "(5)\n\n"
                "$$\nK_s = 5.863 R_a \\tag{6}\n$$\n\n"
                f"{subpanels}\n\n"
                f"![Figure 9](figure_crops/figure-9-p8.png)\n\n"
                "Fig. 9. Cross sections (1)-(12).\n",
                encoding="utf-8",
            )
            pages = {
                2: {
                    "number": 2,
                    "width": 900.0,
                    "height": 1200.0,
                    "texts": [
                        self.ex.TextBox(self.ex.Rect(56.0, 100.0, 90.0, 13.0), "Nomenclature"),
                        *[
                            b
                            for idx_n, (sym, desc) in enumerate(
                                [("k", "Thermal conductivity"), ("mu", "Dynamic viscosity"), ("rho", "Density"), ("Nu", "Nusselt number"), ("Re", "Reynolds number")]
                            )
                            for b in (
                                self.ex.TextBox(self.ex.Rect(56.0, 125.0 + idx_n * 18.0, 20.0, 12.0), sym),
                                self.ex.TextBox(self.ex.Rect(115.0, 125.0 + idx_n * 18.0, 140.0, 12.0), desc),
                            )
                        ],
                    ],
                    "images": [],
                }
            }
            audit = self.ex.clean_and_audit_markdown_text(md_path, pages, apply_fixes=True)
            self.assertEqual(audit["detachedEquationNumbers"], [])
            self.assertEqual(len(audit["repairedEquationTags"]), 1)
            self.assertEqual(audit["reconstructedNomenclatureEntries"], 5)
            out = md_path.read_text(encoding="utf-8")
            self.assertIn(r"\Delta B = C\tag{5}", out)
            self.assertIn("## Nomenclature", out)

    def test_35_mixed_raster_above_vector_and_side_by_side_3line_guard(self) -> None:
        # Side-by-side 3-line Fig. 8 caption (left) vs 1-line Fig. 8 Continued (right, top shifted +39pt)
        page12 = {
            "number": 12,
            "width": 900.0,
            "height": 1200.0,
            "texts": [
                self.ex.TextBox(self.ex.Rect(76.0, 1050.0, 360.0, 12.0), "Fig. 8 Local velocity distribution in hybrid models."),
                self.ex.TextBox(self.ex.Rect(583.0, 1090.0, 103.0, 12.0), "Fig. 8 Continued"),
            ],
            "images": [
                self.ex.Rect(85.0, 140.0, 340.0, 880.0),
                self.ex.Rect(465.0, 140.0, 340.0, 880.0),
            ],
        }
        tgts = self.ex.targets_from_pdf_text({12: page12})
        t_left = [t for t in tgts if t.label == "Figure 8"][0]
        cand = self.ex.choose_image_candidate(page12, t_left, tgts)
        self.assertIsNotNone(cand)
        self.assertLessEqual(cand.rect.right, 440.0)

        # Mixed raster panels directly above vector plot band must absorb raster box
        page11 = {
            "number": 11,
            "width": 900.0,
            "height": 1200.0,
            "texts": [self.ex.TextBox(self.ex.Rect(56.0, 836.0, 360.0, 11.0), "Fig. 8. Velocity profiles and slices.")],
            "images": [self.ex.Rect(124.0, 102.0, 620.0, 188.0)],
        }
        img11 = Image.new("RGB", (900, 1200), (255, 255, 255))
        draw = ImageDraw.Draw(img11)
        draw.rectangle([130, 108, 735, 285], fill=(60, 110, 170))
        draw.rectangle([120, 330, 760, 815], fill=(30, 80, 150))
        t11 = self.ex.Target("Figure 8", 11, self.ex.Rect(56.0, 836.0, 360.0, 11.0), "Fig. 8. Velocity profiles and slices.", "pdf-text")
        reg = self.ex.choose_caption_region_candidate(img11, page11, t11, [t11])
        self.assertIsNotNone(reg)
        self.assertLessEqual(reg.rect.top, 108.0)

    def test_36_pua_symbols_latex_angles_upsilon_and_author_comma_digits(self) -> None:
        atoms = self.ex._parse_caption_rich_atoms(
            "Fig. 6. Normalized by $\\upsilon_{avg}$ and $\\langle l \\rangle$ for $90^{\ue923}$ bend."
        )
        txt = "".join(str(v) for _, v in atoms)
        self.assertIn("υ", txt)
        self.assertIn("⟨l⟩", txt)
        self.assertIn("90°", txt)
        self.assertEqual(self.ex.normalize_pua_symbols("2186\uf02d2204"), "2186–2204")
        self.assertEqual(
            self.ex._clean_author_line("Daniel A. Clarke \ue923; Tisha Dixit, 1, Ebrahim Al-Hajri"),
            "Daniel A. Clarke*, Tisha Dixit, Ebrahim Al-Hajri",
        )

    def test_37_absorbed_above_raster_panel_overrides_image_object(self) -> None:
        from mineru_fig import localize

        page11 = {
            "number": 11,
            "width": 900.0,
            "height": 1200.0,
            "texts": [self.ex.TextBox(self.ex.Rect(56.0, 836.0, 360.0, 11.0), "Fig. 8. Velocity profiles and slices.")],
            "images": [self.ex.Rect(124.0, 102.0, 620.0, 188.0)],
        }
        img11 = Image.new("RGB", (900, 1200), (255, 255, 255))
        draw = ImageDraw.Draw(img11)
        draw.rectangle([130, 108, 735, 285], fill=(60, 110, 170))
        draw.rectangle([120, 330, 760, 815], fill=(30, 80, 150))
        t11 = self.ex.Target("Figure 8", 11, self.ex.Rect(56.0, 836.0, 360.0, 11.0), "Fig. 8. Velocity profiles and slices.", "pdf-text")
        img_cand = self.ex.choose_image_candidate(page11, t11, [t11])
        reg = self.ex.choose_caption_region_candidate(img11, page11, t11, [t11])
        self.assertIsNotNone(img_cand)
        self.assertIsNotNone(reg)
        self.assertEqual(reg.warnings, ())
        self.assertIn("absorbed above raster panel", reg.reasons)
        self.assertTrue(localize.should_caption_region_override(img_cand, reg, page11))
        self.assertGreaterEqual(reg.rect.height, 680.0)

    def test_38_extract_full_pdf_caption_ignores_vertical_watermark(self) -> None:
        from mineru_fig import targets as mod_targets

        page4 = {
            "number": 4,
            "width": 891.0,
            "height": 1188.0,
            "texts": [
                self.ex.TextBox(self.ex.Rect(854.4, 236.7, 9.0, 714.5), "Downloaded vertical sidebar watermark"),
                self.ex.TextBox(self.ex.Rect(160.0, 236.5, 45.0, 12.0), "u) = -div"),
                self.ex.TextBox(self.ex.Rect(379.9, 237.9, 131.3, 12.0), "Fig. 3 Physical model"),
                self.ex.TextBox(self.ex.Rect(454.5, 270.2, 363.4, 13.5), "to the inlet and outlet body text."),
            ],
            "images": [],
        }
        t3 = self.ex.Target("Figure 3", 4, self.ex.Rect(379.9, 237.9, 131.3, 12.0), "Fig. 3 Physical model", "pdf-text")
        self.assertEqual(mod_targets.extract_full_pdf_caption_text(page4, t3), "Fig. 3 Physical model")

        page6 = {
            "number": 6,
            "width": 891.0,
            "height": 1188.0,
            "texts": [
                self.ex.TextBox(self.ex.Rect(653.2, 759.7, 185.1, 12.0), "FIG. 2. Computational domain and"),
                self.ex.TextBox(self.ex.Rect(685.4, 773.2, 152.9, 12.0), "boundary conditions of the TPMS HX."),
            ],
            "images": [],
        }
        t2 = self.ex.Target("Figure 2", 6, self.ex.Rect(653.2, 759.7, 185.1, 12.0), "FIG. 2. Computational domain and", "pdf-text")
        self.assertEqual(
            mod_targets.extract_full_pdf_caption_text(page6, t2),
            "FIG. 2. Computational domain and boundary conditions of the TPMS HX.",
        )

    def test_39_subletter_figures_vlm_nomenclature_and_prose_preservation(self) -> None:
        # 1. Separate sub-numbered captions (Fig. 8a / Fig. 8b) must stay distinct end-to-end.
        self.assertEqual(self.ex.normalize_label("Fig. 8a."), "Figure 8a")
        self.assertEqual(self.ex.normalize_label("Fig. 8b."), "Figure 8b")
        self.assertEqual(self.ex.caption_label("Fig. 8a. Viscosity of argon at low T."), "Figure 8a")
        self.assertEqual(self.ex.caption_label("Fig. 8b. Viscosity of argon at high T."), "Figure 8b")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cd = root / "figure_crops"
            cd.mkdir()
            c8a = cd / "figure-8a-p9.png"
            c8b = cd / "figure-8b-p9.png"
            Image.new("RGB", (80, 60), (220, 230, 240)).save(c8a)
            Image.new("RGB", (80, 60), (240, 230, 220)).save(c8b)

            loaded = self.ex.load_existing_figure_crops(root)
            self.assertEqual([f["label"] for f in loaded], ["Figure 8a", "Figure 8b"])

            md_path = root / "paper.md"
            md_path.write_text(
                "## 1. Introduction\n\n"
                "Recently, El-Genk and Tournier [1] have shown that binary mixtures\n\n"
                '<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">\n'
                "$V_{ii}^{*}$  characteristic molar volume ( $m^{3}/mole$ ),  $V_{ii}^{*} = V^{*}$ $V_{ij}^{*}$  interaction molar volume ( $m^{3}/mole$ ),  $i \\neq j$\n\n"
                "Greek symbols\n\n"
                " $\\mu$  dynamic viscosity (Pa s)\n\n"
                "Subscripts/Superscripts\n\n"
                " $^{\\wedge}$  molar property (per mole)\n\n"
                "* reduced, critical or “pseudo-critical”\n"
                "</div>\n\n"
                "## Nomenclature\n\n"
                '<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">\n'
                "$A_{\\mu}$  coefficient used in viscosity correlation\n"
                " $A_{12}^{*}$  ratio of collision integrals,  $A_{12}^{*} = \\Omega^{(2,2)*}/\\Omega^{(1,1)*}$\n"
                "B,  $B_{ii}$  second virial coefficient (mole/m³),  $B_{ii} = B$ $B_{ij}$  interaction coefficient (mole/m³),  $i \\neq j$\n"
                " $\\hat{C}_{P}$  specific heat capacity at constant pressure (J/mole K)\n"
                " $\\hat{H}$  molar enthalpy (J/mole)\n"
                "</div>\n\n"
                "of He and the heavier gases of Krypton (Kr) and Xenon (Xe) have higher heat transfer coefficients.\n\n"
                "At the pressures and temperatures of interest in space power systems, dilute gas theory may not be accurate.\n\n"
                "## 2. Theory\n\n"
                "The constant $b = 0.204 \\times 10^{-7}$ at 25 \x03C and \x0478.5 \x03C.\n\n"
                "![](images/raw8a.jpg)\n\n"
                "Fig. 8a. Viscosity of argon at low temperature.\n\n"
                "![](images/raw8b.jpg)\n\n"
                "Fig. 8b. Viscosity of argon at high temperature.\n",
                encoding="utf-8",
            )
            rw = self.ex.rewrite_mineru_markdown(md_path, loaded, strip_remaining_raw_images=True)
            self.assertTrue(rw["placementAudit"]["ok"], rw["placementAudit"])
            self.assertEqual(rw["placementAudit"]["placedCount"], 2)

            # Simulate legacy Elsevier non-Unicode PDF text layer (control bytes + Mojibake) in Nomenclature.
            garbled_pages = {
                2: {
                    "number": 2,
                    "width": 890.0,
                    "height": 1190.0,
                    "texts": [
                        self.tb(64, 118, 88, 15, "Nomenclature"),
                        self.tb(64, 154, 10, 15, "A"),
                        self.tb(74, 152, 5, 10, "\x03"),
                        self.tb(118, 154, 220, 15, "ratio of collision integrals, A¼ Xð2;2Þ\x03=Xð1;1Þ\x03"),
                        self.tb(64, 174, 10, 15, "B"),
                        self.tb(118, 174, 210, 15, "second virial interaction coefficient, i 5 j"),
                        self.tb(64, 194, 10, 15, "C"),
                        self.tb(74, 192, 6, 10, "^"),
                        self.tb(118, 194, 200, 15, "specific heat capacity"),
                        self.tb(64, 214, 10, 15, "H"),
                        self.tb(74, 212, 6, 10, "^"),
                        self.tb(118, 214, 180, 15, "molar enthalpy"),
                        self.tb(64, 234, 10, 15, "U"),
                        self.tb(74, 232, 6, 10, "^"),
                        self.tb(118, 234, 180, 15, "molar internal energy"),
                    ],
                    "images": [],
                }
            }
            audit = self.ex.clean_and_audit_markdown_text(md_path, garbled_pages, apply_fixes=True)
            out = md_path.read_text(encoding="utf-8")

            # Figure 8a and Figure 8b both preserved with exact labels.
            self.assertIn("![Figure 8a](figure_crops/figure-8a-p9.png)", out)
            self.assertIn("![Figure 8b](figure_crops/figure-8b-p9.png)", out)
            # Introduction continuation prose preserved and rejoined seamlessly!
            self.assertIn("binary mixtures of He and the heavier gases of Krypton (Kr)", out)
            self.assertIn("At the pressures and temperatures of interest in space power systems", out)
            # Legacy control bytes repaired cleanly (degree sign and minus sign).
            self.assertIn("25 °C and -78.5 °C", out)
            self.assertNotIn("\x03", out)
            self.assertNotIn("\x04", out)
            # Nomenclature built from clean VLM entries (no Mojibake, no invalid KaTeX, unified groups).
            self.assertGreaterEqual(audit["reconstructedNomenclatureEntries"], 10)
            self.assertIn("| $B, B_{ii}$ | second virial coefficient (mole/m$^3$), $B_{ii} = B$ |", out)
            self.assertIn("| $A_{12}^{*}$ | ratio of collision integrals, $A_{12}^{*} = \\Omega^{(2,2)*}/\\Omega^{(1,1)*}$ |", out)
            self.assertIn("### Greek symbols", out)
            self.assertIn("### Subscripts/Superscripts", out)
            self.assertIn("| `^` | molar property (per mole) |", out)
            self.assertIn("| \\* | reduced, critical or “pseudo-critical” |", out)
            self.assertNotIn("mineru-algorithm", out)
            self.assertNotIn("ð2;2Þ", out)
            self.assertNotIn("$C^_", out)

    def test_40_qa_summary_katex_gate_garbled_eq_and_prose_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. KaTeX syntax gate detects invalid ^_, empty ^{}, unbalanced braces, and unclosed $.
            bad_md = root / "bad.md"
            bad_md.write_text(
                "# Paper\n\n"
                "Valid $a^2 + b_1 = c$ and currency $100 ok.\n\n"
                "Broken caret $C^_{P}$ and empty $A^{}$ and braces $\\frac{1{2}$ here.\n\n"
                "Unclosed math $x + y = z here.\n\n"
                "ð5Þ\n",
                encoding="utf-8",
            )
            audit_readonly = self.ex.clean_and_audit_markdown_text(bad_md, None, apply_fixes=False)
            self.assertGreaterEqual(len(audit_readonly["katexSyntaxErrors"]), 4)
            self.assertEqual(len(audit_readonly["garbledEquationTags"]), 1)
            self.assertEqual(audit_readonly["garbledEquationTags"][0]["tag"], "5")

            # 2. Auto-repair converts `ð5Þ` -> `(5)` and attaches to untagged equation below,
            #    and repairs broken scientific exponent `$b = 0.204 \times 10^{-}$ 0<sup>-7</sup>`.
            fix_md = root / "fix.md"
            fix_md.write_text(
                "## 4.1 Viscosity\n\n"
                "$$\n\\Delta \\mu^* = 0.221 \\rho_r.\\tag{4}\n$$\n\n"
                "Critical viscosity:\n\n"
                "ð5Þ\n\n"
                "The constant $b = 0 . 2 0 4 \\times 1 0 ^ { - }$ 0<sup>\x047</sup>is determined from data.\n\n"
                "$$\n\\mu_{\\mathrm{cr}}^* = b \\frac{\\sqrt{M T_{\\mathrm{cr}}}}{V_{\\mathrm{cr}}^{2/3}}.\n$$\n\n"
                "$$\n\\mu = \\mu^o + \\Delta \\mu.\\tag{6}\n$$\n",
                encoding="utf-8",
            )
            audit_fix = self.ex.clean_and_audit_markdown_text(fix_md, None, apply_fixes=True)
            out_fix = fix_md.read_text(encoding="utf-8")
            self.assertEqual(audit_fix["katexSyntaxErrors"], [])
            self.assertEqual(audit_fix["garbledEquationTags"], [])
            self.assertEqual(len(audit_fix["repairedGarbledEquationTags"]), 1)
            self.assertEqual(len(audit_fix["repairedEquationTags"]), 1)
            self.assertEqual(audit_fix["proseRetentionRatio"], 1.0)
            self.assertEqual(audit_fix["proseLossWarnings"], [])
            self.assertIn(r"\tag{5}", out_fix)
            self.assertIn("1 0 ^{-7}$ is determined", out_fix)
            self.assertNotIn("ð5Þ", out_fix)

            # 3. build_qa_summary aggregates red-light issues concisely.
            qa_bad = self.ex.build_qa_summary(
                {
                    "missingCount": 0,
                    "figures": [
                        {"label": "Figure 1", "pageNumber": 3, "confidence": 0.65, "warnings": ["low contrast"]},
                        {"label": "Figure 2", "pageNumber": 4, "confidence": 0.95, "warnings": []},
                    ],
                    "markdownRewrite": {"placementAudit": {"ok": True}},
                    "textAudit": audit_readonly,
                }
            )
            self.assertFalse(qa_bad["ok"])
            self.assertGreaterEqual(qa_bad["needsReviewCount"], 6)
            self.assertEqual(len(qa_bad["flaggedFigures"]), 1)
            self.assertEqual(qa_bad["flaggedFigures"][0]["label"], "Figure 1")

            qa_good = self.ex.build_qa_summary(
                {
                    "missingCount": 0,
                    "figures": [{"label": "Figure 2", "pageNumber": 4, "confidence": 0.95, "warnings": []}],
                    "markdownRewrite": {"placementAudit": {"ok": True}},
                    "textAudit": audit_fix,
                }
            )
            self.assertTrue(qa_good["ok"])
            self.assertEqual(qa_good["needsReviewCount"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
