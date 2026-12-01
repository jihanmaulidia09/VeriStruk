from typing import Any
from modules.constants import (
    AI_FFT_THRESHOLD_MID,
    AI_GLOBAL_NOISE_LIMIT,
    AI_SCORE_MIN_DISPLAY,
    SCORE_AUTHENTIC_MIN,
    SCORE_CLEAN,
    SCORE_SUSPICIOUS_MIN,
)


def evaluate_unified_result(
    ela_res: dict[str, Any],
    ai_res: dict[str, Any],
    meta_res: dict[str, Any],
) -> dict[str, Any]:
    """Menggabungkan hasil jalur ELA manual, jalur AI, dan metadata menjadi skor serta kesimpulan terpadu."""
    ela_count = len(ela_res["anomalies"])
    ai_count = len(ai_res["ai_regions"])
    has_meta_flag = bool(meta_res["is_edited_by_software"] or ai_res["has_signature"])
    has_global_ai_flag = bool(float(ai_res["ai_probability"]) > AI_SCORE_MIN_DISPLAY)

    if ela_count == 0 and ai_count == 0 and not has_meta_flag and not has_global_ai_flag:
        unified_score = SCORE_CLEAN
    else:
        penalty_manual = 100.0 - float(ela_res["authenticity_score"])
        penalty_ai = 100.0 - float(ai_res["authenticity_score"])
        combined_penalty = max(penalty_manual, penalty_ai) + (0.35 * min(penalty_manual, penalty_ai))
        unified_score = max(0.5, round(100.0 - min(99.5, combined_penalty), 2))

    if unified_score >= SCORE_AUTHENTIC_MIN:
        status_label = "TERINDIKASI ASLI (OTENTIK)"
    elif unified_score >= SCORE_SUSPICIOUS_MIN:
        status_label = "MENCURIGAKAN (PERLU VERIFIKASI MANUAL)"
    else:
        status_label = "TERINDIKASI PALSU / DIMANIPULASI"

    reasons_plain: list[str] = []
    reasons_md: list[str] = []

    if ela_count > 0:
        reasons_plain.append(f"{ela_count} area indikasi editan manual (ELA)")
        reasons_md.append(f"**{ela_count} area** indikasi editan manual (ELA)")
    if ai_count > 0:
        reasons_plain.append(f"{ai_count} area anomali residu sintetis AI")
        reasons_md.append(f"**{ai_count} area** anomali residu sintetis AI")
    if meta_res["is_edited_by_software"]:
        editor_name = meta_res["editor_name"]
        reasons_plain.append(f"jejak editor {editor_name}")
        reasons_md.append(f"jejak editor **{editor_name}**")
    if ai_res["has_signature"]:
        sigs_joined = ", ".join(ai_res["signatures"])
        reasons_plain.append(f"signature AI ({sigs_joined})")
        reasons_md.append(f"signature AI (**{sigs_joined}**)")

    if (
        ai_count == 0
        and not ai_res["has_signature"]
        and has_global_ai_flag
        and unified_score < SCORE_AUTHENTIC_MIN
    ):
        high_noise = float(ai_res.get("base_noise", 0.0)) > AI_GLOBAL_NOISE_LIMIT
        high_fft = float(ai_res.get("fft_spike_score", 0.0)) > AI_FFT_THRESHOLD_MID
        if high_noise and high_fft:
            global_plain = "anomali spektrum 2D FFT dan noise difusi AI global"
            global_md = "**anomali spektrum 2D FFT dan noise difusi AI global**"
        elif high_noise:
            global_plain = "noise difusi AI global merata"
            global_md = "**noise difusi AI global merata**"
        else:
            global_plain = "lonjakan frekuensi periodik 2D FFT"
            global_md = "**lonjakan frekuensi periodik 2D FFT**"
        reasons_plain.append(global_plain)
        reasons_md.append(global_md)

    return {
        "unified_score": unified_score,
        "status_label": status_label,
        "ela_count": ela_count,
        "ai_count": ai_count,
        "has_meta_flag": has_meta_flag,
        "has_global_ai_flag": has_global_ai_flag,
        "reasons_plain": reasons_plain,
        "reasons_md": reasons_md,
    }
