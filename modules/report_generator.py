import hashlib
import io
from datetime import datetime
from typing import Any
import cv2
import numpy as np
from PIL import Image
from fpdf import FPDF
from modules.constants import (
    AI_FFT_THRESHOLD_MID,
    AI_GLOBAL_NOISE_LIMIT,
    AI_SCORE_MIN_DISPLAY,
    APP_NAME,
    COLOR_AI_BOX,
    COLOR_MANUAL_BOX,
    SCORE_AUTHENTIC_MIN,
    SCORE_SUSPICIOUS_MIN,
)


def _draw_box_tag(
    canvas: np.ndarray,
    bbox: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
    font_scale: float = 0.58,
) -> None:
    """Menggambar bingkai kotak deteksi dan label ID agar tidak terpotong di tepi atas citra."""
    x, y, w, h = bbox
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 3)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    y_label_top = y + h if y < 24 else y - th - 8
    y_text = y + h + th + 4 if y < 24 else y - 4
    cv2.rectangle(
        canvas,
        (x, max(0, y_label_top)),
        (x + tw + 10, max(th + 8, y_label_top + th + 8)),
        color,
        -1,
    )
    cv2.putText(canvas, label, (x + 5, y_text), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)


def create_unified_annotated_image(
    rgb_img: Image.Image | np.ndarray,
    ela_anomalies: list[dict[str, Any]],
    ai_regions: list[dict[str, Any]],
) -> np.ndarray:
    """
    Menggambar seluruh Bounding Box dari jalur ELA (M#1, M#2) dan jalur AI (AI#1, AI#2)
    secara bersamaan di atas satu citra hasil akhir dengan sorotan semi-transparan.
    """
    canvas = np.array(rgb_img).copy()
    overlay = canvas.copy()

    for reg in ela_anomalies:
        x, y, w, h = reg["bbox"]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), COLOR_MANUAL_BOX, -1)

    for reg in ai_regions:
        x, y, w, h = reg["bbox"]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), COLOR_AI_BOX, -1)

    cv2.addWeighted(overlay, 0.26, canvas, 0.74, 0, canvas)

    for idx, reg in enumerate(ela_anomalies, start=1):
        _draw_box_tag(canvas, reg["bbox"], f"M#{idx}", COLOR_MANUAL_BOX)

    for idx, reg in enumerate(ai_regions, start=1):
        _draw_box_tag(canvas, reg["bbox"], f"AI#{idx}", COLOR_AI_BOX)

    return canvas


def create_heatmap_overlay(
    rgb_img: Image.Image | np.ndarray,
    ela_enhanced: Image.Image | np.ndarray,
    alpha: float = 0.50,
) -> np.ndarray:
    """Menghasilkan citra overlay Heatmap ELA di atas citra asli."""
    img_np = np.array(rgb_img)
    ela_np = np.array(ela_enhanced)
    if len(ela_np.shape) == 3:
        ela_gray = cv2.cvtColor(ela_np, cv2.COLOR_RGB2GRAY)
    else:
        ela_gray = ela_np

    norm_ela = cv2.normalize(ela_gray, None, 0, 255, cv2.NORM_MINMAX)
    heatmap = cv2.applyColorMap(norm_ela, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_np, 1.0 - alpha, heatmap_rgb, alpha, 0)


def extract_cropped_roi(
    rgb_img: Image.Image | np.ndarray,
    bbox: tuple[int, int, int, int],
    padding: int = 20,
) -> Image.Image:
    """Memotong area anomali (Region of Interest) dengan padding untuk pratinjau zoom."""
    img_np = np.array(rgb_img)
    img_h, img_w = img_np.shape[:2]
    x, y, w, h = bbox

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(img_w, x + w + padding)
    y2 = min(img_h, y + h + padding)
    return Image.fromarray(img_np[y1:y2, x1:x2])


def encode_image_to_png_bytes(img_data: Image.Image | np.ndarray) -> bytes:
    """Mengonversi NumPy array atau PIL Image menjadi bytes PNG siap unduh."""
    pil_obj = Image.fromarray(img_data) if isinstance(img_data, np.ndarray) else img_data
    buf = io.BytesIO()
    pil_obj.save(buf, format="PNG")
    return buf.getvalue()


# ==============================================================================
# GENERATOR LAPORAN AUDIT PDF TERPADU
# ==============================================================================
def _safe_text(val: Any) -> str:
    """Menyaring karakter non-Latin-1 agar font Helvetica bawaan FPDF tidak error."""
    text = str(val)
    replacements = {
        "\u03c3": "sigma",
        "\u00b2": "2",
        "\u00d7": "x",
        "\u2014": "-",
        "\u2013": "-",
        "\u2022": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2265": ">=",
        "\u2264": "<=",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def _fit_image_size(img_w: int, img_h: int, max_w: float, max_h: float) -> tuple[float, float]:
    """Menghitung ukuran gambar dalam mm dengan menjaga rasio aspek asli."""
    if img_w <= 0 or img_h <= 0:
        return max_w, max_h
    ratio = min(max_w / float(img_w), max_h / float(img_h))
    return img_w * ratio, img_h * ratio


def _to_png_stream(img_data: Image.Image | np.ndarray) -> tuple[io.BytesIO, int, int]:
    """Mengonversi PIL Image atau NumPy array menjadi BytesIO PNG beserta dimensi pikselnya."""
    if isinstance(img_data, np.ndarray):
        pil_obj = Image.fromarray(img_data.astype(np.uint8))
    else:
        pil_obj = img_data
    if pil_obj.mode not in ("RGB", "L"):
        pil_obj = pil_obj.convert("RGB")
    buf = io.BytesIO()
    pil_obj.save(buf, format="PNG")
    buf.seek(0)
    return buf, pil_obj.size[0], pil_obj.size[1]


class _ForensicPDF(FPDF):
    """Subkelas FPDF dengan header dan footer audit forensik standar A4."""

    def header(self) -> None:
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(30, 58, 138)
        self.cell(
            0,
            6,
            _safe_text(f"{APP_NAME.upper()} - LAPORAN PEMERIKSAAN FORENSIK CITRA DIGITAL"),
            new_x="LMARGIN",
            new_y="NEXT",
            align="C",
        )
        self.set_draw_color(30, 58, 138)
        self.set_line_width(0.35)
        self.line(10, self.get_y() + 1, 200, self.get_y() + 1)
        self.ln(4)
        self.set_text_color(15, 23, 42)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            6,
            _safe_text(
                f"Dokumen Audit Otomatis {APP_NAME} - Sistem Forensik Bukti Transaksi Digital | "
                f"Halaman {self.page_no()}/{{nb}}"
            ),
            align="C",
        )


def _pdf_section_heading(pdf: _ForensicPDF, title: str) -> None:
    """Menampilkan judul sub-bagian berwarna biru lembut pada PDF."""
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_fill_color(239, 246, 255)
    pdf.set_text_color(30, 58, 138)
    pdf.set_draw_color(191, 219, 254)
    pdf.cell(0, 8, _safe_text(f"  {title}"), border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(15, 23, 42)
    pdf.ln(2)


def _build_global_ai_reason(ai_res: dict[str, Any]) -> str:
    """Menyusun deskripsi temuan AI global bila tidak ada kotak ROI lokal maupun signature."""
    high_noise = float(ai_res.get("base_noise", 0.0)) > AI_GLOBAL_NOISE_LIMIT
    high_fft = float(ai_res.get("fft_spike_score", 0.0)) > AI_FFT_THRESHOLD_MID
    if high_noise and high_fft:
        return "anomali spektrum 2D FFT dan noise difusi AI global"
    if high_noise:
        return "noise difusi AI global merata"
    return "lonjakan frekuensi periodik 2D FFT"


def _render_pdf_header_and_verdict(
    pdf: _ForensicPDF,
    filename: str,
    dimensions: tuple[int, int],
    unified_score: float,
    status_label: str,
    ela_res: dict[str, Any],
    ai_res: dict[str, Any],
    meta_res: dict[str, Any],
    params: dict[str, Any] | None,
    raw_bytes: bytes | None,
) -> None:
    """Merender judul dokumen, tabel identitas uji, dan banner kesimpulan dengan tinggi dinamis."""
    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
    audit_id = f"FRN-{now.strftime('%Y%m%d-%H%M%S')}"
    sha_short = hashlib.sha256(raw_bytes).hexdigest()[:32].upper() if raw_bytes else "-"
    is_auto = params.get("is_auto", True) if isinstance(params, dict) else True
    mode_str = "Otomatis (Standar Baku Z-Score)" if is_auto else "Manual (Simulasi Parameter)"

    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, "BERITA ACARA PEMERIKSAAN FORENSIK CITRA", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(
        0,
        5,
        "Metode Dual-Engine: Error Level Analysis (ELA), 2D FFT, Residu Difusi AI & Metadata",
        new_x="LMARGIN",
        new_y="NEXT",
        align="C",
    )
    pdf.ln(3)

    pdf.set_draw_color(203, 213, 225)
    pdf.set_fill_color(248, 250, 252)
    id_rows = [
        ("ID Dokumen Audit", audit_id, "Waktu Pemeriksaan", timestamp),
        ("Nama Berkas Uji", _safe_text(filename)[:42], "Resolusi Citra", f"{dimensions[0]} x {dimensions[1]} piksel"),
        ("Mode Kalibrasi", mode_str, "Digest SHA-256", sha_short),
    ]
    for l1, v1, l2, v2 in id_rows:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(34, 6.5, _safe_text(f" {l1}"), border=1, fill=True)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(61, 6.5, _safe_text(f" {v1}"), border=1)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(34, 6.5, _safe_text(f" {l2}"), border=1, fill=True)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(61, 6.5, _safe_text(f" {v2}"), border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)

    if unified_score >= SCORE_AUTHENTIC_MIN:
        v_fill, v_border, v_text = (236, 253, 245), (16, 185, 129), (6, 95, 70)
    elif unified_score >= SCORE_SUSPICIOUS_MIN:
        v_fill, v_border, v_text = (255, 251, 235), (245, 158, 11), (146, 64, 14)
    else:
        v_fill, v_border, v_text = (254, 242, 242), (239, 68, 68), (153, 27, 27)

    ela_count = len(ela_res["anomalies"])
    ai_count = len(ai_res["ai_regions"])
    has_meta_flag = meta_res["is_edited_by_software"] or ai_res["has_signature"]
    has_global_ai_flag = float(ai_res["ai_probability"]) > AI_SCORE_MIN_DISPLAY

    summary_parts: list[str] = []
    if ela_count > 0:
        summary_parts.append(f"{ela_count} area indikasi editan manual (ELA)")
    if ai_count > 0:
        summary_parts.append(f"{ai_count} area residu difusi AI")
    if meta_res["is_edited_by_software"]:
        summary_parts.append(f"jejak editor {meta_res['editor_name']}")
    if ai_res["has_signature"]:
        summary_parts.append(f"signature AI ({', '.join(ai_res['signatures'])})")
    if ela_count == 0 and ai_count == 0 and not has_meta_flag and has_global_ai_flag and unified_score < SCORE_AUTHENTIC_MIN:
        summary_parts.append(_build_global_ai_reason(ai_res))

    summary_line = (
        "Temuan utama: " + "; ".join(summary_parts) + "."
        if summary_parts
        else "Struktur kompresi piksel, spektrum frekuensi, dan metadata file konsisten tanpa tanda manipulasi."
    )
    safe_summary = _safe_text(summary_line)

    pdf.set_font("Helvetica", "", 8.5)
    summary_lines = pdf.multi_cell(184, 4.5, safe_summary, dry_run=True, output="LINES")
    banner_h = max(17.0, 2.0 + 6.0 + max(1, len(summary_lines)) * 4.5 + 3.0)

    pdf.set_fill_color(*v_fill)
    pdf.set_draw_color(*v_border)
    pdf.set_text_color(*v_text)
    pdf.set_line_width(0.5)
    y_v = pdf.get_y()
    pdf.rect(10, y_v, 190, banner_h, style="DF")
    pdf.set_xy(13, y_v + 2.0)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(125, 6, _safe_text(f"KESIMPULAN: {status_label}"))
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(59, 6, _safe_text(f"Skor Keaslian: {unified_score}%"), align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(13)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.multi_cell(184, 4.5, safe_summary)
    pdf.set_y(y_v + banner_h + 3.0)
    pdf.set_line_width(0.2)
    pdf.set_text_color(15, 23, 42)


def _render_pdf_metrics_section(
    pdf: _ForensicPDF,
    ela_res: dict[str, Any],
    ai_res: dict[str, Any],
    meta_res: dict[str, Any],
) -> None:
    """Merender tabel metrik Dual-Engine dan metadata EXIF dengan wrapping otomatis."""
    _pdf_section_heading(pdf, "1. RINGKASAN METRIK JALUR DETEKSI & METADATA")

    ela_count = len(ela_res["anomalies"])
    ai_count = len(ai_res["ai_regions"])
    metrics_rows = [
        ("Jalur 1: Manual (ELA & Morfologi)", "Area Terdeteksi (M#)", f"{ela_count} area"),
        (
            "Jalur 1: Manual (ELA & Morfologi)",
            "Ambang Batas Adaptif / Min. Area",
            f"{ela_res['applied_threshold']} / 255  |  {ela_res['applied_min_area']} px2",
        ),
        (
            "Jalur 1: Manual (ELA & Morfologi)",
            "Rasio Piksel Anomali / Skor ELA",
            f"{ela_res['anomaly_ratio']}%  |  Skor Jalur: {ela_res['authenticity_score']}%",
        ),
        ("Jalur 2: Sintetis AI (FFT & Difusi)", "Area Terdeteksi (AI#)", f"{ai_count} area"),
        ("Jalur 2: Sintetis AI (FFT & Difusi)", "Probabilitas Manipulasi AI", f"{ai_res['ai_probability']}%"),
        (
            "Jalur 2: Sintetis AI (FFT & Difusi)",
            "Skor Puncak 2D FFT / Base Noise",
            f"{ai_res['fft_spike_score']}  |  Base Noise: {ai_res.get('base_noise', 0.0)}",
        ),
        (
            "Jalur 2: Sintetis AI (FFT & Difusi)",
            "Signature Kriptografi AI (C2PA/IPTC)",
            ", ".join(ai_res["signatures"]) if ai_res["has_signature"] else "Tidak Ditemukan",
        ),
        (
            "Jalur 3: Metadata File (EXIF/Biner)",
            "Jejak Aplikasi Penyunting",
            meta_res["editor_name"] if meta_res["is_edited_by_software"] else "Bersih (Tidak Ditemukan)",
        ),
    ]

    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(203, 213, 225)
    pdf.cell(62, 6.5, " Jalur Pemeriksaan", border=1, fill=True)
    pdf.cell(62, 6.5, " Parameter Evaluasi", border=1, fill=True)
    pdf.cell(66, 6.5, " Hasil Pengukuran", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 8.5)
    for jalur, param, val in metrics_rows:
        safe_jalur = _safe_text(f" {jalur}")
        safe_param = _safe_text(f" {param}")
        safe_val = _safe_text(val)
        val_lines = pdf.multi_cell(64, 4.5, safe_val, dry_run=True, output="LINES")
        row_h = max(6.0, max(1, len(val_lines)) * 4.5 + 1.5)

        if pdf.get_y() + row_h > pdf.page_break_trigger:
            pdf.add_page()

        row_y = pdf.get_y()
        pdf.rect(10, row_y, 62, row_h)
        pdf.rect(72, row_y, 62, row_h)
        pdf.rect(134, row_y, 66, row_h)

        pdf.set_xy(10, row_y + 0.75)
        pdf.cell(62, 4.5, safe_jalur)
        pdf.set_xy(72, row_y + 0.75)
        pdf.cell(62, 4.5, safe_param)
        pdf.set_xy(135, row_y + 0.75)
        pdf.multi_cell(64, 4.5, safe_val)
        pdf.set_y(row_y + row_h)

    if meta_res["data"]:
        pdf.ln(1.5)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(0, 5.5, "Properti Metadata EXIF / Info File:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 8)
        for key, val in list(meta_res["data"].items())[:6]:
            raw_val = str(val)
            trimmed_val = raw_val[:177] + "..." if len(raw_val) > 180 else raw_val
            safe_k = _safe_text(f"  - {key}")
            safe_v = _safe_text(trimmed_val)
            v_lines = pdf.multi_cell(136, 4.2, safe_v, dry_run=True, output="LINES")
            row_h = max(5.2, max(1, len(v_lines)) * 4.2 + 1.0)
            if pdf.get_y() + row_h > pdf.page_break_trigger:
                pdf.add_page()
            row_y = pdf.get_y()
            pdf.rect(10, row_y, 50, row_h)
            pdf.rect(60, row_y, 140, row_h)
            pdf.set_xy(10, row_y + 0.5)
            pdf.cell(50, 4.2, safe_k)
            pdf.set_xy(62, row_y + 0.5)
            pdf.multi_cell(136, 4.2, safe_v)
            pdf.set_y(row_y + row_h)

    pdf.ln(4)


def _render_pdf_visual_comparison(
    pdf: _ForensicPDF,
    ela_res: dict[str, Any],
    unified_annotated: np.ndarray,
    heatmap_overlay: np.ndarray | None,
) -> None:
    """Merender panel perbandingan Citra Input, Deteksi Terpadu, dan Heatmap ELA."""
    if pdf.get_y() > 172:
        pdf.add_page()

    _pdf_section_heading(pdf, "2. BUKTI VISUAL PERBANDINGAN CITRA")

    panels: list[tuple[str, Image.Image | np.ndarray]] = [
        ("1. Citra Input (Asli)", ela_res["rgb_img"]),
        ("2. Deteksi Terpadu (M# / AI#)", unified_annotated),
    ]
    if heatmap_overlay is not None:
        panels.append(("3. Peta Panas ELA (Heatmap)", heatmap_overlay))

    num_panels = len(panels)
    gap = 3.0
    col_w = (190.0 - gap * (num_panels - 1)) / num_panels
    box_h = 92.0
    img_max_h = 80.0
    y_panel = pdf.get_y()

    for idx, (title_txt, img_obj) in enumerate(panels):
        col_x = 10.0 + idx * (col_w + gap)
        pdf.set_draw_color(203, 213, 225)
        pdf.set_fill_color(248, 250, 252)
        pdf.rect(col_x, y_panel, col_w, box_h, style="DF")

        pdf.set_xy(col_x + 1, y_panel + 1.5)
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(col_w - 2, 5, _safe_text(title_txt), align="C")

        stream, iw, ih = _to_png_stream(img_obj)
        dw, dh = _fit_image_size(iw, ih, col_w - 4, img_max_h)
        ix = col_x + (col_w - dw) / 2.0
        iy = y_panel + 8.0 + (img_max_h - dh) / 2.0
        pdf.image(stream, x=ix, y=iy, w=dw, h=dh)

    pdf.set_y(y_panel + box_h + 5)


def _render_pdf_findings_section(
    pdf: _ForensicPDF,
    unified_score: float,
    ela_res: dict[str, Any],
    ai_res: dict[str, Any],
    meta_res: dict[str, Any],
) -> None:
    """Merender rincian kartu temuan per area beserta potongan zoom (Cropped ROI)."""
    if pdf.get_y() > 215:
        pdf.add_page()

    _pdf_section_heading(pdf, "3. RINCIAN TEMUAN PER AREA & POTONGAN ZOOM (CROPPED ROI)")

    findings: list[tuple[str, str, dict[str, Any]]] = []
    for idx, item in enumerate(ela_res["anomalies"], start=1):
        findings.append(("manual", f"JALUR 1: MANIPULASI MANUAL (ELA) - M#{idx}", item))
    for idx, item in enumerate(ai_res["ai_regions"], start=1):
        findings.append(("ai", f"JALUR 2: MANIPULASI SINTETIS AI - AI#{idx}", item))

    has_meta_flag = meta_res["is_edited_by_software"] or ai_res["has_signature"]
    has_global_ai_flag = float(ai_res["ai_probability"]) > AI_SCORE_MIN_DISPLAY

    if not findings:
        if has_meta_flag or (has_global_ai_flag and unified_score < SCORE_AUTHENTIC_MIN):
            pdf.set_fill_color(255, 251, 235)
            pdf.set_draw_color(245, 158, 11)
            pdf.set_text_color(146, 64, 14)
            detail_items: list[str] = []
            if meta_res["is_edited_by_software"]:
                detail_items.append(f"Editor: {meta_res['editor_name']}")
            if ai_res["has_signature"]:
                detail_items.append(f"Signature AI: {', '.join(ai_res['signatures'])}")
            if not has_meta_flag and has_global_ai_flag:
                detail_items.append(_build_global_ai_reason(ai_res))
            msg = (
                "Anomali terdeteksi pada level global/metadata berkas ("
                + "; ".join(detail_items)
                + "), namun tidak ditemukan kotak anomali piksel lokal di atas ambang batas."
            )
        else:
            pdf.set_fill_color(236, 253, 245)
            pdf.set_draw_color(16, 185, 129)
            pdf.set_text_color(6, 95, 70)
            msg = (
                "Tidak ditemukan area anomali manipulasi manual (ELA) maupun residu difusi AI. "
                "Seluruh elemen teks, angka nominal, dan latar belakang dinyatakan konsisten."
            )
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(190, 5.5, _safe_text(msg), border=1, fill=True)
        pdf.set_text_color(15, 23, 42)
        pdf.ln(3)
        return

    card_x = 10.0
    card_w = 190.0
    left_w = 48.0
    text_x = card_x + left_w + 3.0
    text_w = card_w - left_w - 6.0

    for kind, badge_txt, item in findings:
        x, y, w, h = item["bbox"]
        roi_crop = extract_cropped_roi(ela_res["rgb_img"], item["bbox"])
        stream, rw, rh = _to_png_stream(roi_crop)
        dw, dh = _fit_image_size(rw, rh, 44.0, 28.0)

        if kind == "manual":
            metric_line = (
                f"Metrik ELA: Rata-rata {item['mean_error']}/255 | Puncak {item['max_error']}/255 | "
                f"Z-Score +{item['z_score']} sigma | Risiko: {item['severity']}"
            )
        else:
            metric_line = (
                f"Metrik AI: Energi Residu {item['noise_score']} | "
                f"Z-Score +{item['z_score']} sigma | Kategori: {item['severity']}"
            )

        safe_metric = _safe_text(metric_line)
        safe_reason = _safe_text(f"Alasan Teknis: {item['reason']}")
        pdf.set_font("Helvetica", "", 8)
        metric_lines = pdf.multi_cell(text_w, 4.2, safe_metric, dry_run=True, output="LINES")
        reason_lines = pdf.multi_cell(text_w, 4.2, safe_reason, dry_run=True, output="LINES")
        est_card_h = max(34.0, 2.5 + 5.5 + 5.0 + (max(1, len(metric_lines)) + max(1, len(reason_lines))) * 4.2 + 3.5)

        if pdf.get_y() + est_card_h > pdf.page_break_trigger:
            pdf.add_page()

        card_y = pdf.get_y()
        pdf.set_xy(text_x, card_y + 2.5)
        if kind == "manual":
            pdf.set_fill_color(254, 226, 226)
            pdf.set_text_color(153, 27, 27)
        else:
            pdf.set_fill_color(243, 232, 255)
            pdf.set_text_color(107, 33, 168)

        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(text_w, 5.5, _safe_text(f" {badge_txt}"), fill=True, new_x="LMARGIN", new_y="NEXT")

        pdf.set_x(text_x)
        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "B", 8)
        pdf.cell(
            text_w,
            5,
            _safe_text(f"Koordinat: (X:{x}, Y:{y}) | Dimensi: {w} x {h} px | Luas: {item['area']} px2"),
            new_x="LMARGIN",
            new_y="NEXT",
        )

        pdf.set_x(text_x)
        pdf.set_font("Helvetica", "", 8)
        pdf.multi_cell(text_w, 4.2, safe_metric)

        pdf.set_x(text_x)
        pdf.set_text_color(51, 65, 85)
        pdf.multi_cell(text_w, 4.2, safe_reason)

        card_bottom = max(card_y + 34.0, pdf.get_y() + 2.5)
        card_h = card_bottom - card_y

        pdf.set_draw_color(203, 213, 225)
        pdf.rect(card_x, card_y, card_w, card_h)
        pdf.line(card_x + left_w, card_y, card_x + left_w, card_bottom)

        ix = card_x + (left_w - dw) / 2.0
        iy = card_y + (card_h - dh) / 2.0
        pdf.image(stream, x=ix, y=iy, w=dw, h=dh)

        pdf.set_y(card_bottom + 3.5)
        pdf.set_text_color(15, 23, 42)


def _render_pdf_methodology_notes(pdf: _ForensicPDF) -> None:
    """Merender catatan metodologi dan legenda penanda di akhir laporan PDF."""
    if pdf.get_y() > 245:
        pdf.add_page()

    _pdf_section_heading(pdf, "4. CATATAN METODOLOGI & LEGENDA PENANDA")
    pdf.set_font("Helvetica", "", 8.2)
    pdf.set_text_color(51, 65, 85)
    notes = (
        "- Penanda Merah [M#]: Area dengan anomali kompresi JPEG (Error Level Analysis) di atas baseline teks dokumen, "
        "mengindikasikan penyisipan atau penimpaan elemen secara manual (Image Splicing).\n"
        "- Penanda Ungu [AI#]: Area dengan residu mikro-noise difusi dan anomali spektrum frekuensi, "
        "mengindikasikan modifikasi berbasis AI Inpainting / Generative Fill.\n"
        "- Batasan Pengujian: Kompresi sekunder oleh aplikasi pesan (WhatsApp/Telegram) atau pengambilan foto layar "
        "menggunakan kamera fisik lain dapat menurunkan ketajaman jejak blok kompresi asli."
    )
    pdf.multi_cell(190, 4.5, _safe_text(notes), border=1)


def generate_unified_pdf_report(
    filename: str,
    dimensions: tuple[int, int],
    unified_score: float,
    status_label: str,
    ela_res: dict[str, Any],
    ai_res: dict[str, Any],
    meta_res: dict[str, Any],
    unified_annotated: np.ndarray,
    heatmap_overlay: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
    raw_bytes: bytes | None = None,
) -> bytes:
    """Menyusun laporan audit forensik terpadu berformat PDF (A4)."""
    pdf = _ForensicPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(10, 12, 10)
    pdf.add_page()

    _render_pdf_header_and_verdict(
        pdf, filename, dimensions, unified_score, status_label,
        ela_res, ai_res, meta_res, params, raw_bytes,
    )
    _render_pdf_metrics_section(pdf, ela_res, ai_res, meta_res)
    _render_pdf_visual_comparison(pdf, ela_res, unified_annotated, heatmap_overlay)
    _render_pdf_findings_section(pdf, unified_score, ela_res, ai_res, meta_res)
    _render_pdf_methodology_notes(pdf)

    return bytes(pdf.output())
