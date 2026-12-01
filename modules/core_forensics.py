import io
from typing import Any
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
from modules.constants import (
    ELA_DEFAULT_QUALITY, ELA_SCALE_MAX,
    AUTO_THRESH_MULTIPLIER, AUTO_THRESH_MIN, AUTO_THRESH_MAX,
    DEFAULT_KERNEL_SIZE,
    AUTO_MIN_AREA_RATIO, AUTO_MIN_AREA_FLOOR,
    PENALTY_AREA_COEFF, PENALTY_AREA_MAX,
    PENALTY_CLUSTER_COEFF, PENALTY_CLUSTER_MAX,
    PENALTY_METADATA, SCORE_CLEAN,
    COLOR_RED, COLOR_ORANGE, COLOR_YELLOW,
)


# ============================================================
# TAHAP 1 - Error Level Analysis (Luminance + 4:4:4 Subsampling)
# ============================================================
def run_ela_analysis(rgb_img: Image.Image, quality: int = ELA_DEFAULT_QUALITY) -> tuple[Image.Image, np.ndarray]:
    """
    Mengekstrak peta error luminansi murni (raw_error_map) menggunakan subsampling=0 (4:4:4)
    agar tombol/ikon berwarna tidak memicu ringing kroma palsu, serta menghasilkan visualisasi ELA.
    """
    buffer = io.BytesIO()
    rgb_img.save(buffer, format='JPEG', quality=quality, subsampling=0)
    buffer.seek(0)
    compressed_img = Image.open(buffer).convert("RGB")

    y_orig = cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    y_comp = cv2.cvtColor(np.array(compressed_img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    raw_error_map = np.abs(y_orig - y_comp)

    ela_diff     = ImageChops.difference(rgb_img, compressed_img)
    extrema      = ela_diff.getextrema()
    max_diff     = max([ex[1] for ex in extrema]) or 1
    scale        = min(255.0 / max_diff, ELA_SCALE_MAX)
    ela_enhanced = ImageEnhance.Brightness(ela_diff).enhance(scale)

    return ela_enhanced, raw_error_map


# ============================================================
# TAHAP 2 - Morfologi & Threshold Adaptif
# ============================================================
def run_morphology_operations(
    raw_error_map: np.ndarray,
    is_auto: bool = True,
    manual_thresh: int = 65,
    kernel_size: int = DEFAULT_KERNEL_SIZE,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Menghitung peta luminansi terkalibrasi dari raw_error_map, menentukan ambang batas adaptif,
    lalu menjalankan Closing horizontal lebih dulu sebelum Opening agar goresan tipis teks editan
    menyatu sebelum pembersihan bintik noise.
    """
    max_y    = max(float(raw_error_map.max()), 1.0)
    y_scale  = min(255.0 / max_y, ELA_SCALE_MAX)
    gray_ela = np.clip(raw_error_map * y_scale, 0, 255).astype(np.uint8)

    active_mask = gray_ela > 8
    if np.any(active_mask):
        mean_val = float(np.mean(gray_ela[active_mask]))
        std_val  = float(np.std(gray_ela[active_mask]))
    else:
        mean_val = 0.0
        std_val  = 1.0

    if is_auto:
        effective_thresh = int(np.clip(
            mean_val + AUTO_THRESH_MULTIPLIER * std_val,
            AUTO_THRESH_MIN, AUTO_THRESH_MAX
        ))
    else:
        effective_thresh = int(manual_thresh)

    _, binary_thresh = cv2.threshold(gray_ela, effective_thresh, 255, cv2.THRESH_BINARY)

    # Closing horizontal lebih dulu agar garis teks tipis (1-2 px) pada nominal editan menyatu
    kw = max(kernel_size + 6, 13)
    kh = max(kernel_size, 5)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    morph_closed = cv2.morphologyEx(binary_thresh, cv2.MORPH_CLOSE, close_kernel, iterations=2)

    # Opening setelah Closing untuk membuang bintik noise terisolasi
    morph_clean = cv2.morphologyEx(morph_closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    morph_final = cv2.dilate(morph_clean, np.ones((3, 3), np.uint8), iterations=1)

    return gray_ela, morph_final, effective_thresh


# ============================================================
# TAHAP 3 - Deteksi Kontur & Penilaian Baseline MAD Dokumen
# ============================================================
def _compute_document_baseline(y_orig, raw_error_map, width, height):
    """Membangun baseline distribusi error (Median & MAD) dari seluruh elemen teks/grafis dokumen."""
    total_pixels = width * height
    gx = cv2.Sobel(y_orig, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_orig, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)
    _, edge_bin = cv2.threshold(gmag, 40.0, 255, cv2.THRESH_BINARY)

    k_line = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    elem_mask = cv2.morphologyEx(edge_bin.astype(np.uint8), cv2.MORPH_CLOSE, k_line, iterations=2)
    elem_cnts, _ = cv2.findContours(elem_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    elem_means = []
    for ec in elem_cnts:
        ea = cv2.contourArea(ec)
        if ea < 250 or ea > total_pixels * 0.25:
            continue
        ex, ey, ebw, ebh = cv2.boundingRect(ec)
        if ey < height * 0.04 or ey > height * 0.92:
            continue
        re = edge_bin[ey:ey+ebh, ex:ex+ebw] > 0
        halo = cv2.dilate(re.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        vr = raw_error_map[ey:ey+ebh, ex:ex+ebw][halo]
        if len(vr) >= 50:
            elem_means.append(float(np.mean(vr)))

    if len(elem_means) >= 3:
        arr = np.array(elem_means, dtype=np.float32)
        med_mr = float(np.median(arr))
        mad_mr = max(float(np.median(np.abs(arr - med_mr))) * 1.4826, 0.30)
    else:
        act_r = raw_error_map[raw_error_map > 0.5]
        med_mr = float(np.median(act_r)) if len(act_r) else 0.0
        mad_mr = max(float(np.std(act_r)) if len(act_r) else 1.0, 0.35)

    return edge_bin, med_mr, mad_mr


def detect_anomalies_and_score(
    rgb_img: Image.Image,
    gray_ela: np.ndarray,
    raw_error_map: np.ndarray,
    morph_final: np.ndarray,
    effective_thresh: int,
    is_auto: bool = True,
    manual_min_area: int = 220,
    metadata_flag: bool = False,
) -> dict[str, Any]:
    """
    Memvalidasi setiap kontur terhadap baseline Median/MAD seluruh elemen teks dokumen.
    """
    width, height      = rgb_img.size
    total_pixels       = width * height
    effective_min_area = (
        max(AUTO_MIN_AREA_FLOOR, int(total_pixels * AUTO_MIN_AREA_RATIO))
        if is_auto else manual_min_area
    )

    y_orig = cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    edge_bin, med_mr, mad_mr = _compute_document_baseline(y_orig, raw_error_map, width, height)

    contours, _      = cv2.findContours(morph_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated_img    = np.array(rgb_img).copy()
    anomaly_regions  = []
    suspicious_count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < effective_min_area or area > total_pixels * 0.25:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        # Abaikan bar navigasi bawah ponsel dan status bar atas
        if (y > (height * 0.92) or y < (height * 0.04)) and h <= 35:
            continue

        roi_e = edge_bin[y:y+h, x:x+w] > 0
        halo  = cv2.dilate(roi_e.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        vr    = raw_error_map[y:y+h, x:x+w][halo] if np.any(halo) else raw_error_map[y:y+h, x:x+w].ravel()
        vg    = gray_ela[y:y+h, x:x+w]
        act_g = vg[vg > 8]
        if len(vr) < 30 or len(act_g) == 0:
            continue

        m_r        = float(np.mean(vr))
        p95_r      = float(np.percentile(vr, 95))
        mx_r       = float(np.max(vr))
        local_mean = float(np.mean(act_g))
        local_max  = float(np.max(vg))
        rz         = (m_r - med_mr) / mad_mr
        ratio      = m_r / max(med_mr, 0.5)

        if is_auto:
            cond_a = (rz >= 1.50 and ratio >= 1.30 and mx_r >= 16.0 and p95_r >= 6.0)
            cond_b = (rz >= 2.80 and ratio >= 1.75 and mx_r >= 12.0)
            if not (cond_a or cond_b):
                continue

        suspicious_count += area
        aspect_ratio = round(w / float(h), 2)

        if rz >= 2.0 or mx_r >= 18.0:
            severity  = "TINGGI - Indikasi Splicing / Tempelan Teks Baru"
            box_color = COLOR_RED
            reason    = (
                f"Terdeteksi lonjakan energi kompresi ELA yang menyimpang tajam dibanding elemen lain "
                f"(Z-Score: +{round(rz, 2)} sigma, Puncak Error: {int(local_max)}/255). "
                "Menunjukkan karakter/angka ini disisipkan atau ditimpa setelah citra utama dibuat (Image Splicing)."
            )
        elif aspect_ratio > 1.8:
            severity  = "SEDANG-TINGGI - Anomali Baris Teks / Nominal"
            box_color = COLOR_ORANGE
            reason    = (
                f"Klaster teks/angka horizontal (rasio {aspect_ratio}:1) menunjukkan ketidakseragaman "
                f"kualitas kompresi font (Z-Score: +{round(rz, 2)} sigma) dibanding teks standar di sekitarnya."
            )
        else:
            severity  = "SEDANG - Ketidakwajaran Kompresi Lokal"
            box_color = COLOR_YELLOW
            reason    = (
                f"Perbedaan pola degradasi blok kompresi pada area ini (Puncak Error: {int(local_max)}/255, "
                f"Z-Score: +{round(rz, 2)} sigma) terhadap elemen latar sekitarnya."
            )

        anomaly_regions.append({
            "bbox":       (x, y, w, h),
            "area":       int(area),
            "mean_error": round(local_mean, 2),
            "max_error":  int(local_max),
            "z_score":    round(rz, 2),
            "severity":   severity,
            "reason":     reason,
            "color":      box_color,
        })

    anomaly_regions.sort(key=lambda r: r["area"], reverse=True)

    for idx, region in enumerate(anomaly_regions, start=1):
        x, y, w, h = region["bbox"]
        c = region["color"]
        cv2.rectangle(annotated_img, (x, y), (x+w, y+h), c, 2)
        label = f"M#{idx}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        cv2.rectangle(annotated_img, (x, max(0, y-th-8)), (x+tw+8, y), c, -1)
        cv2.putText(annotated_img, label, (x+4, max(15, y-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)

    anomaly_ratio = (suspicious_count / total_pixels) * 100.0
    n             = len(anomaly_regions)
    penalty       = (
        min(anomaly_ratio * PENALTY_AREA_COEFF, PENALTY_AREA_MAX) +
        min(n * PENALTY_CLUSTER_COEFF,          PENALTY_CLUSTER_MAX) +
        (PENALTY_METADATA if metadata_flag else 0.0)
    )
    score = max(0.0, round(100.0 - penalty, 2))
    if n == 0 and not metadata_flag:
        score = SCORE_CLEAN

    return {
        "annotated_img":      annotated_img,
        "anomalies":          anomaly_regions,
        "authenticity_score": score,
        "anomaly_ratio":      round(anomaly_ratio, 3),
        "dimensions":         (width, height),
        "applied_threshold":  effective_thresh,
        "applied_min_area":   effective_min_area,
        "ela_enhanced":       None,
        "morph_final":        None,
        "rgb_img":            None,
    }


# ============================================================
# WRAPPER - Jalankan seluruh pipeline ELA
# ============================================================
def execute_full_pipeline(
    pil_img: Image.Image,
    params: dict[str, Any],
    metadata_flag: bool = False,
) -> dict[str, Any]:
    """Menjalankan seluruh pipeline forensik Editan Manual (ELA, Morfologi, dan Skor Baseline)."""
    rgb_img = pil_img.convert("RGB")
    ela_enhanced, raw_error_map = run_ela_analysis(rgb_img, quality=params["ela_quality"])

    gray_ela, morph_final, effective_thresh = run_morphology_operations(
        raw_error_map,
        is_auto=params["is_auto"],
        manual_thresh=params["thresh_val"] or 65,
        kernel_size=params["kernel_size"],
    )

    result = detect_anomalies_and_score(
        rgb_img, gray_ela, raw_error_map, morph_final, effective_thresh,
        is_auto=params["is_auto"],
        manual_min_area=params["min_area"] or 220,
        metadata_flag=metadata_flag,
    )

    result["ela_enhanced"] = ela_enhanced
    result["morph_final"]  = morph_final
    result["rgb_img"]      = rgb_img
    return result
