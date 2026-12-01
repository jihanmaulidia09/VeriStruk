import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps, PngImagePlugin
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from modules.ai_forensics import execute_ai_forensics_pipeline, scan_c2pa_and_ai_signatures
from modules.constants import SCORE_AUTHENTIC_MIN, SCORE_CLEAN, SCORE_SUSPICIOUS_MIN
from modules.core_forensics import execute_full_pipeline
from modules.metadata_check import extract_exif_metadata
from modules.report_generator import (
    create_heatmap_overlay,
    create_unified_annotated_image,
    generate_unified_pdf_report,
)
from modules.scoring import evaluate_unified_result


def _make_clean_receipt(width: int = 420, height: int = 680) -> tuple[Image.Image, bytes]:
    """Membuat citra struk digital sintetis seragam sebagai sampel uji bersih."""
    img = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 40, width - 20, 120], fill=(30, 64, 175))
    draw.text((38, 68), "TRANSAKSI BERHASIL", fill=(255, 255, 255))
    rows = [
        (160, "Nominal Transfer   : Rp 250.000"),
        (205, "Penerima           : BUDI SANTOSO"),
        (250, "Bank Tujuan        : BANK MANDIRI"),
        (295, "Tanggal            : 25 NOV 2026"),
        (340, "No. Referensi      : 881203948120"),
    ]
    for y_pos, text in rows:
        draw.text((34, y_pos), text, fill=(15, 23, 42))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()
    reloaded = Image.open(io.BytesIO(raw_bytes))
    reloaded.load()
    return reloaded, raw_bytes


def _default_params() -> dict:
    return {
        "is_auto": True,
        "ela_quality": 90,
        "thresh_val": None,
        "kernel_size": 7,
        "min_area": None,
    }


class TestVeriStrukForensics(unittest.TestCase):
    """Kumpulan pengujian otomatis alur forensik, metadata, skor, PDF, dan UI VeriStruk."""

    def test_clean_receipt_full_pipeline(self) -> None:
        pil_img, raw_bytes = _make_clean_receipt()
        meta_res = extract_exif_metadata(pil_img, raw_bytes=raw_bytes)
        ela_res = execute_full_pipeline(pil_img, _default_params(), metadata_flag=meta_res["is_edited_by_software"])
        ai_res = execute_ai_forensics_pipeline(pil_img, raw_bytes)
        eval_res = evaluate_unified_result(ela_res, ai_res, meta_res)

        self.assertEqual(eval_res["ela_count"], 0)
        self.assertEqual(eval_res["ai_count"], 0)
        self.assertFalse(eval_res["has_meta_flag"])
        self.assertEqual(eval_res["unified_score"], SCORE_CLEAN)
        self.assertEqual(eval_res["status_label"], "TERINDIKASI ASLI (OTENTIK)")

    def test_manual_splicing_pipeline_schema(self) -> None:
        base_img, _ = _make_clean_receipt(width=600, height=900)
        base_img = base_img.filter(ImageFilter.GaussianBlur(radius=0.8))
        jpg_buf = io.BytesIO()
        base_img.save(jpg_buf, format="JPEG", quality=85, subsampling=0)
        reloaded = Image.open(io.BytesIO(jpg_buf.getvalue())).convert("RGB")

        # Sisipkan patch berfrekuensi tinggi yang belum terkompresi JPEG ke dalam struk
        arr = np.array(reloaded)
        rng = np.random.default_rng(42)
        arr[520:580, 160:380] = rng.integers(0, 255, size=(60, 220, 3), dtype=np.uint8)
        spliced_img = Image.fromarray(arr)

        ela_res = execute_full_pipeline(spliced_img, _default_params(), metadata_flag=False)
        for key in (
            "annotated_img", "anomalies", "authenticity_score",
            "anomaly_ratio", "dimensions", "applied_threshold",
            "applied_min_area", "ela_enhanced", "morph_final", "rgb_img",
        ):
            self.assertIn(key, ela_res)
        self.assertEqual(ela_res["dimensions"], (600, 900))
        self.assertEqual(len(ela_res["anomalies"]), 1)
        self.assertLess(ela_res["authenticity_score"], SCORE_AUTHENTIC_MIN)
        bx, by, _, _ = ela_res["anomalies"][0]["bbox"]
        self.assertLess(abs(bx - 160), 25)
        self.assertLess(abs(by - 520), 25)

    def test_metadata_detection_png_info_and_binary(self) -> None:
        base_img, clean_bytes = _make_clean_receipt()
        clean_res = extract_exif_metadata(base_img, raw_bytes=clean_bytes)
        self.assertFalse(clean_res["is_edited_by_software"])

        for editor in ("Canva", "Affinity Photo"):
            pnginfo = PngImagePlugin.PngInfo()
            pnginfo.add_text("Software", editor)
            buf = io.BytesIO()
            base_img.save(buf, format="PNG", pnginfo=pnginfo)
            ed_bytes = buf.getvalue()
            ed_img = Image.open(io.BytesIO(ed_bytes))
            ed_img.load()
            res = extract_exif_metadata(ed_img, raw_bytes=ed_bytes)
            self.assertTrue(res["is_edited_by_software"])
            self.assertIn(editor, res["editor_name"])

        binary_res = extract_exif_metadata(base_img, raw_bytes=clean_bytes + b" Adobe Photoshop CC ")
        self.assertTrue(binary_res["is_edited_by_software"])
        self.assertEqual(binary_res["data"].get("Binary_Editor_Trace"), "Adobe Photoshop")

    def test_ai_signature_scanner_excludes_canva(self) -> None:
        sig_ai = scan_c2pa_and_ai_signatures(b"header c2pa synthid adobe firefly trailer")
        self.assertTrue(sig_ai["has_signature"])
        self.assertGreaterEqual(len(sig_ai["signatures"]), 3)

        sig_canva = scan_c2pa_and_ai_signatures(b"PNG dummy canva export metadata chunk")
        self.assertFalse(sig_canva["has_signature"])
        self.assertEqual(sig_canva["signatures"], [])

    def test_global_ai_without_local_boxes_regression(self) -> None:
        """Regresi Bug #2: AI global (tanpa kotak lokal/signature) tidak boleh menghasilkan skor 98.5%."""
        ela_res = {"anomalies": [], "authenticity_score": 100.0}
        ai_res = {
            "ai_regions": [],
            "has_signature": False,
            "signatures": [],
            "ai_probability": 70.0,
            "authenticity_score": 30.0,
            "fft_spike_score": 3.5,
            "base_noise": 1.2,
        }
        meta_res = {"is_edited_by_software": False, "editor_name": None}

        eval_res = evaluate_unified_result(ela_res, ai_res, meta_res)
        self.assertLess(eval_res["unified_score"], SCORE_SUSPICIOUS_MIN)
        self.assertEqual(eval_res["status_label"], "TERINDIKASI PALSU / DIMANIPULASI")
        self.assertTrue(eval_res["has_global_ai_flag"])
        self.assertTrue(eval_res["reasons_plain"])

    def test_pdf_generation_stress_long_findings_and_unicode(self) -> None:
        pil_img, raw_bytes = _make_clean_receipt()
        rgb_img = pil_img.convert("RGB")
        ela_anomalies = [
            {
                "bbox": (30, 60 + i * 70, 220, 45),
                "area": 9900,
                "mean_error": 18.4,
                "max_error": 75,
                "z_score": 3.15,
                "severity": "TINGGI - Indikasi Splicing / Tempelan Teks Baru",
                "reason": "Simpangan >= +3.15\u03c3 selisih kompresi piksel 220\u00d745 px (luas 9900 px\u00b2).",
                "color": (220, 38, 38),
            }
            for i in range(6)
        ]
        ai_regions = [
            {
                "bbox": (40, 80 + i * 80, 200, 50),
                "area": 10000,
                "noise_score": 2.45,
                "z_score": 3.6,
                "severity": "TINGGI - Indikasi Kuat AI Inpainting / Generative Fill",
                "reason": "Residu difusi stokastik > +3.6\u03c3 pada area datar 200\u00d750 px.",
                "color": (147, 51, 234),
            }
            for i in range(4)
        ]
        ela_res = {
            "rgb_img": rgb_img,
            "anomalies": ela_anomalies,
            "applied_threshold": 54,
            "applied_min_area": 450,
            "anomaly_ratio": 12.4,
            "authenticity_score": 32.0,
            "ela_enhanced": rgb_img,
        }
        ai_res = {
            "ai_regions": ai_regions,
            "ai_probability": 94.5,
            "fft_spike_score": 3.8,
            "base_noise": 1.12,
            "has_signature": True,
            "signatures": [
                "C2PA Content Credentials (Watermark AI Standar)",
                "Google DeepMind SynthID Watermark",
                "Adobe Firefly / Photoshop Generative Fill",
            ],
        }
        meta_res = {
            "is_edited_by_software": True,
            "editor_name": "Adobe Photoshop 2026 Enterprise (Metadata Biner File)",
            "data": {
                "Software": "Adobe Photoshop 2026 Enterprise Edition Extended Build 2026.11",
                "Binary_Editor_Trace": "Adobe Photoshop",
            },
        }
        unified = create_unified_annotated_image(rgb_img, ela_anomalies, ai_regions)
        heatmap = create_heatmap_overlay(rgb_img, rgb_img)

        pdf_bytes = generate_unified_pdf_report(
            filename="bukti_transfer_splicing_panjang_sekali_2026.png",
            dimensions=rgb_img.size,
            unified_score=14.5,
            status_label="TERINDIKASI PALSU / DIMANIPULASI",
            ela_res=ela_res,
            ai_res=ai_res,
            meta_res=meta_res,
            unified_annotated=unified,
            heatmap_overlay=heatmap,
            params=_default_params(),
            raw_bytes=raw_bytes,
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 5000)

    def test_top_edge_manual_box_label_flip(self) -> None:
        rgb_arr = np.full((180, 240, 3), 240, dtype=np.uint8)
        ela_anomalies = [{"bbox": (20, 2, 90, 30)}]
        annotated = create_unified_annotated_image(rgb_arr, ela_anomalies, [])
        self.assertEqual(annotated.shape, (180, 240, 3))
        self.assertFalse(np.array_equal(annotated, rgb_arr))

    def test_exif_orientation_extracted_before_transpose(self) -> None:
        img = Image.new("RGB", (100, 60), (200, 220, 240))
        exif = img.getexif()
        exif[0x0112] = 6  # Orientation: Rotate 90 CW (274)
        exif[0x0131] = "Canva"  # Software (305)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif.tobytes())
        raw_bytes = buf.getvalue()

        pil_raw = Image.open(io.BytesIO(raw_bytes))
        pil_raw.load()
        meta_res = extract_exif_metadata(pil_raw, raw_bytes=raw_bytes)
        transposed = ImageOps.exif_transpose(pil_raw)

        self.assertTrue(meta_res["is_edited_by_software"])
        self.assertEqual(meta_res["editor_name"], "Canva")
        self.assertEqual(pil_raw.size, (100, 60))
        self.assertEqual(transposed.size, (60, 100))

    def test_streamlit_app_smoke_test(self) -> None:
        at = AppTest.from_file(str(ROOT_DIR / "app.py"))
        at.run(timeout=20)
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.sidebar), 1)
        self.assertLess(len(at.error), 1)
        self.assertTrue(SCORE_AUTHENTIC_MIN > SCORE_SUSPICIOUS_MIN)


if __name__ == "__main__":
    unittest.main()
