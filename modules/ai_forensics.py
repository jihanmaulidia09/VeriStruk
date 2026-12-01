from typing import Any
import cv2
import numpy as np
from PIL import Image
from modules.constants import (
    FFT_RING_INNER_RATIO, FFT_RING_OUTER_RATIO,
    FFT_CROSS_BAND_RATIO, FFT_SPIKE_SIGMA,
    DIFF_ADAPTIVE_LIMIT_MIN, DIFF_ADAPTIVE_SIGMA,
    DIFF_MIN_AREA_RATIO, DIFF_Z_FILTER, DIFF_MAX_FILTER,
    DIFF_Z_HIGH, DIFF_MAX_HIGH,
    AI_PENALTY_SIGNATURE, AI_PENALTY_REGION_COEFF,
    AI_PENALTY_AREA_COEFF, AI_PENALTY_REGION_MAX,
    AI_PENALTY_FFT_HIGH, AI_PENALTY_FFT_MID,
    AI_FFT_THRESHOLD_HIGH, AI_FFT_THRESHOLD_MID,
    AI_PENALTY_GLOBAL_NOISE, AI_GLOBAL_NOISE_LIMIT,
    AI_SCORE_MIN_DISPLAY,
    COLOR_PURPLE, COLOR_PINK,
)


# ============================================================
# LAPISAN 1 - Pemindaian Tanda Tangan Kriptografi AI (C2PA, dll.)
# ============================================================
AI_MARKERS = {
    b'c2pa':                                'C2PA Content Credentials (Watermark AI Standar)',
    b'jumbf':                               'JUMBF Cryptographic Manifest',
    b'trainedalgorithmicmedia':             'IPTC Trained Algorithmic Media (AI Generated)',
    b'compositewithtrainedalgorithmicmedia': 'IPTC AI Inpainting / Generative Edit',
    b'firefly':                             'Adobe Firefly / Photoshop Generative Fill',
    b'dall-e':                              'OpenAI DALL-E Generator',
    b'midjourney':                          'Midjourney AI',
    b'stable diffusion':                    'Stable Diffusion Engine',
    b'sdxl':                                'Stable Diffusion XL',
    b'imagen':                              'Google Imagen / SynthID',
    b'synthid':                             'Google DeepMind SynthID Watermark',
    b'comfyui':                             'ComfyUI Node Workflow',
}


def scan_c2pa_and_ai_signatures(raw_bytes: bytes) -> dict[str, Any]:
    """Memindai header dan tail biner berkas untuk mendeteksi watermark kriptografi generator AI."""
    header_slice = raw_bytes[:300_000].lower()
    tail_slice   = raw_bytes[-150_000:].lower() if len(raw_bytes) > 300_000 else b""
    combined     = header_slice + b" " + tail_slice
    detected     = [desc for marker, desc in AI_MARKERS.items() if marker in combined]
    return {"has_signature": bool(detected), "signatures": detected}


# ============================================================
# LAPISAN 2 - Analisis Spektrum 2D FFT (Hann Window)
# ============================================================
def analyze_fft_spectrum(gray_img: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Mendeteksi pola kisi periodik (checkerboard artifacts) dari generator AI
    melalui lonjakan energi di cincin frekuensi menengah-tinggi dengan jendela Hann.
    """
    h, w    = gray_img.shape
    min_dim = min(h, w)
    sy, sx  = (h - min_dim) // 2, (w - min_dim) // 2
    cropped = gray_img[sy:sy+min_dim, sx:sx+min_dim].astype(np.float32)

    win       = np.outer(np.hanning(min_dim), np.hanning(min_dim)).astype(np.float32)
    f_shift   = np.fft.fftshift(np.fft.fft2((cropped - float(np.mean(cropped))) * win))
    log_spec  = np.log1p(np.abs(f_shift))
    norm_spec = cv2.normalize(log_spec, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    spectrum_visual = cv2.cvtColor(
        cv2.applyColorMap(norm_spec, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB
    )

    center = min_dim // 2
    yi, xi = np.ogrid[:min_dim, :min_dim]
    dist   = np.sqrt((xi - center)**2 + (yi - center)**2)

    ring_mask = (
        (dist > min_dim * FFT_RING_INNER_RATIO) &
        (dist < min_dim * FFT_RING_OUTER_RATIO)
    )
    band = max(4, int(min_dim * FFT_CROSS_BAND_RATIO))
    ring_mask[center-band:center+band, :] = False
    ring_mask[:, center-band:center+band] = False

    ring_vals = log_spec[ring_mask]
    if len(ring_vals):
        rm, rs      = float(np.mean(ring_vals)), float(np.std(ring_vals))
        spikes      = np.sum(ring_vals > (rm + FFT_SPIKE_SIGMA * max(rs, 1e-4)))
        spike_ratio = (spikes / float(len(ring_vals))) * 1000.0
    else:
        spike_ratio = 0.0

    return spectrum_visual, round(spike_ratio, 3)


# ============================================================
# LAPISAN 3 - Deteksi AI Inpainting (Gaussian Edge-Masked Diffusion Residue)
# ============================================================
def detect_diffusion_inpainting(
    rgb_img: Image.Image,
    gray_img: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int, float]:
    """
    Mendeteksi residu mikro-noise difusi pada citra menggunakan masker tepi struktural
    berbasis Gaussian smoothing sehingga teks asli tipis maupun abu-abu tersaring sempurna,
    sementara noise stokastik model difusi/inpainting tetap terukur akurat.
    """
    rgb_np       = np.array(rgb_img, dtype=np.float32)
    h, w         = gray_img.shape
    total_pixels = h * w
    gray_f       = gray_img.astype(np.float32)

    # 1. Masker tepi struktural yang dihaluskan Gaussian (menjaga teks abu-abu tipis tetap tersaring)
    smooth   = cv2.GaussianBlur(gray_f, (5, 5), 1.2)
    gx       = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy       = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    _, struct_edges = cv2.threshold(grad_mag, 22.0, 255, cv2.THRESH_BINARY)
    edge_mask       = cv2.dilate(struct_edges.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1)

    # 2. Residu noise frekuensi tinggi pada skala luminansi dan rata-rata 3 channel RGB
    denoised = cv2.medianBlur(gray_img, 3).astype(np.float32)
    residual = np.abs(gray_f - denoised)

    r_res     = np.abs(rgb_np[:, :, 0] - cv2.medianBlur(rgb_np[:, :, 0].astype(np.uint8), 3).astype(np.float32))
    g_res     = np.abs(rgb_np[:, :, 1] - cv2.medianBlur(rgb_np[:, :, 1].astype(np.uint8), 3).astype(np.float32))
    b_res     = np.abs(rgb_np[:, :, 2] - cv2.medianBlur(rgb_np[:, :, 2].astype(np.uint8), 3).astype(np.float32))
    color_res = (r_res + g_res + b_res) / 3.0

    noise_map = np.maximum(residual, color_res)
    noise_map[edge_mask > 0] = 0.0

    # 3. Konvolusi ternormalisasi khusus pada piksel non-tepi
    valid              = (edge_mask == 0).astype(np.float32)
    sum_noise          = cv2.blur(noise_map, (11, 11))
    sum_valid          = cv2.blur(valid, (11, 11))
    local_noise_energy = np.where(sum_valid > 0.30, sum_noise / np.maximum(sum_valid, 1e-5), 0.0)

    flat_vals = local_noise_energy[sum_valid > 0.30]
    if len(flat_vals):
        gn_mean = float(np.mean(flat_vals))
        gn_std  = float(np.std(flat_vals))
    else:
        gn_mean, gn_std = 0.0, 0.0

    adaptive_limit = max(DIFF_ADAPTIVE_LIMIT_MIN, gn_mean + DIFF_ADAPTIVE_SIGMA * max(gn_std, 0.25))
    binary_mask    = np.where(local_noise_energy >= adaptive_limit, 255, 0).astype(np.uint8)

    k_open  = np.ones((3, 3), np.uint8)
    k_close = np.ones((15, 15), np.uint8)
    morph   = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN,  k_open,  iterations=1)
    morph   = cv2.morphologyEx(morph,       cv2.MORPH_CLOSE, k_close, iterations=2)

    min_area    = max(350, int(total_pixels * DIFF_MIN_AREA_RATIO))
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    annotated_img = np.array(rgb_img).copy()
    candidates    = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > (total_pixels * 0.35):
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)

        # Abaikan status bar atas dan navigation bar bawah ponsel
        if y < (h * 0.05) or y > (h * 0.90):
            continue
        if bh < 14 or bw < 28 or (bw / float(bh) > 16.0):
            continue

        roi_noise = local_noise_energy[y:y+bh, x:x+bw]
        roi_valid = roi_noise[roi_noise > 0]
        if len(roi_valid) == 0:
            continue

        mean_patch = float(np.mean(roi_valid))
        max_patch  = float(np.max(roi_valid))
        z          = (mean_patch - gn_mean) / max(gn_std, 0.25)

        if not (z >= DIFF_Z_FILTER and max_patch >= DIFF_MAX_FILTER):
            continue

        if z >= DIFF_Z_HIGH or max_patch >= DIFF_MAX_HIGH:
            severity = "TINGGI - Indikasi Kuat AI Inpainting / Generative Fill"
            color    = COLOR_PURPLE
            reason   = (
                f"Ditemukan residu mikro-noise difusi padat pada latar area ini "
                f"(Simpangan Z-Score: +{round(z, 2)} sigma, Energi Residu: {round(mean_patch, 2)}). "
                "Pada struk asli area non-tepi bersifat konstan, sedangkan bagian ini memuat tekstur stokastik model difusi AI."
            )
        else:
            severity = "SEDANG - Anomali Tekstur / Inpainting Lokal"
            color    = COLOR_PINK
            reason   = (
                f"Ketidakkonsistenan variansi frekuensi tinggi lokal (Skor Residu: {round(mean_patch, 2)}, "
                f"Z-Score: +{round(z, 2)} sigma) mengindikasikan penghapusan objek atau modifikasi teks berbasis AI."
            )

        candidates.append({
            "bbox":        (x, y, bw, bh),
            "area":        int(area),
            "noise_score": round(mean_patch, 2),
            "z_score":     round(z, 2),
            "severity":    severity,
            "reason":      reason,
            "color":       color,
        })

    candidates.sort(key=lambda r: (r["z_score"], r["area"]), reverse=True)
    ai_regions  = candidates[:6]
    affected_px = sum(r["area"] for r in ai_regions)

    for idx, reg in enumerate(ai_regions, start=1):
        x, y, bw, bh = reg["bbox"]
        c = reg["color"]
        cv2.rectangle(annotated_img, (x, y), (x+bw, y+bh), c, 2)
        label = f"AI#{idx}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(annotated_img, (x, max(0, y-th-8)), (x+tw+8, y), c, -1)
        cv2.putText(annotated_img, label, (x+4, max(15, y-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return morph, annotated_img, ai_regions, affected_px, round(gn_mean, 3)


# ============================================================
# WRAPPER - Pipeline AI Forensics Lengkap
# ============================================================
def execute_ai_forensics_pipeline(pil_img: Image.Image, raw_bytes: bytes) -> dict[str, Any]:
    """Menjalankan seluruh pipeline forensik AI (C2PA/Signature, 2D FFT, dan Residu Difusi)."""
    rgb_img       = pil_img.convert("RGB")
    width, height = rgb_img.size
    gray_img      = cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2GRAY)

    sig_result            = scan_c2pa_and_ai_signatures(raw_bytes)
    fft_visual, fft_score = analyze_fft_spectrum(gray_img)
    morph_ai, ann, regions, affected_px, base_noise = detect_diffusion_inpainting(
        rgb_img, gray_img
    )

    affected_ratio = (affected_px / float(width * height)) * 100.0
    n              = len(regions)

    p_sig    = AI_PENALTY_SIGNATURE if sig_result["has_signature"] else 0.0
    p_region = min(n * AI_PENALTY_REGION_COEFF + affected_ratio * AI_PENALTY_AREA_COEFF,
                   AI_PENALTY_REGION_MAX)
    p_fft    = (AI_PENALTY_FFT_HIGH if fft_score > AI_FFT_THRESHOLD_HIGH else
                AI_PENALTY_FFT_MID  if fft_score > AI_FFT_THRESHOLD_MID  else 0.0)
    p_noise  = AI_PENALTY_GLOBAL_NOISE if base_noise > AI_GLOBAL_NOISE_LIMIT else 0.0

    ai_prob = min(99.5, round(p_sig + p_region + p_fft + p_noise, 2))
    if ai_prob == 0.0:
        ai_prob = AI_SCORE_MIN_DISPLAY

    return {
        "rgb_img":            rgb_img,
        "fft_visual":         fft_visual,
        "morph_ai":           morph_ai,
        "annotated_img":      ann,
        "ai_regions":         regions,
        "signatures":         sig_result["signatures"],
        "has_signature":      sig_result["has_signature"],
        "fft_spike_score":    fft_score,
        "affected_ratio":     round(affected_ratio, 3),
        "ai_probability":     ai_prob,
        "authenticity_score": round(100.0 - ai_prob, 2),
        "dimensions":         (width, height),
        "base_noise":         base_noise,
    }
