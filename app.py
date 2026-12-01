import hashlib
import io
from typing import Any
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from modules.ai_forensics import execute_ai_forensics_pipeline
from modules.constants import APP_NAME, SCORE_AUTHENTIC_MIN, SCORE_SUSPICIOUS_MIN
from modules.core_forensics import execute_full_pipeline
from modules.metadata_check import extract_exif_metadata
from modules.report_generator import (
    create_heatmap_overlay,
    create_unified_annotated_image,
    encode_image_to_png_bytes,
    extract_cropped_roi,
    generate_unified_pdf_report,
)
from modules.scoring import evaluate_unified_result
from modules.ui_components import (
    apply_custom_css,
    render_finding_card,
    render_header,
    render_kpi_cards,
    render_landing_page,
    render_metadata_inspection_tab,
    render_score_bar,
    render_sidebar,
)


@st.cache_data(show_spinner=False, max_entries=16)
def _run_cached_forensic_analysis(
    raw_bytes: bytes,
    ela_quality: int,
    is_auto: bool,
    thresh_val: int | None,
    kernel_size: int,
    min_area: int | None,
) -> dict[str, Any]:
    """Menjalankan pipeline forensik terpadu dengan cache agar klik tombol unduh tidak menghitung ulang."""
    pil_raw = Image.open(io.BytesIO(raw_bytes))
    pil_raw.load()

    # Ekstrak metadata EXIF sebelum ImageOps.exif_transpose karena rotasi piksel menghapus tag orientasi asli
    meta_res = extract_exif_metadata(pil_raw, raw_bytes=raw_bytes)
    pil_image = ImageOps.exif_transpose(pil_raw)

    params: dict[str, Any] = {
        "is_auto": is_auto,
        "ela_quality": ela_quality,
        "thresh_val": thresh_val,
        "kernel_size": kernel_size,
        "min_area": min_area,
    }
    ela_res = execute_full_pipeline(
        pil_img=pil_image,
        params=params,
        metadata_flag=meta_res["is_edited_by_software"],
    )
    ai_res = execute_ai_forensics_pipeline(
        pil_img=pil_image,
        raw_bytes=raw_bytes,
    )
    eval_res = evaluate_unified_result(ela_res, ai_res, meta_res)
    unified_annotated = create_unified_annotated_image(
        rgb_img=ela_res["rgb_img"],
        ela_anomalies=ela_res["anomalies"],
        ai_regions=ai_res["ai_regions"],
    )
    heatmap_overlay = create_heatmap_overlay(
        rgb_img=ela_res["rgb_img"],
        ela_enhanced=ela_res["ela_enhanced"],
    )
    annotated_png_bytes = encode_image_to_png_bytes(unified_annotated)

    return {
        "meta_res": meta_res,
        "ela_res": ela_res,
        "ai_res": ai_res,
        "eval_res": eval_res,
        "unified_annotated": unified_annotated,
        "heatmap_overlay": heatmap_overlay,
        "annotated_png_bytes": annotated_png_bytes,
    }


@st.cache_data(show_spinner=False, max_entries=8)
def _build_cached_pdf_report(
    cache_key: tuple[str, int, bool, int | None, int, int | None, str],
    filename: str,
    _raw_bytes: bytes,
    _analysis: dict[str, Any],
    _params: dict[str, Any],
) -> bytes:
    """Menyusun bytes laporan PDF A4 dengan cache berbasis hash SHA-256 berkas dan parameter aktif."""
    del cache_key  # Digunakan oleh cache Streamlit sebagai kunci unik parameter & hash berkas
    ela_res = _analysis["ela_res"]
    eval_res = _analysis["eval_res"]
    return generate_unified_pdf_report(
        filename=filename,
        dimensions=ela_res["dimensions"],
        unified_score=eval_res["unified_score"],
        status_label=eval_res["status_label"],
        ela_res=ela_res,
        ai_res=_analysis["ai_res"],
        meta_res=_analysis["meta_res"],
        unified_annotated=_analysis["unified_annotated"],
        heatmap_overlay=_analysis["heatmap_overlay"],
        params=_params,
        raw_bytes=_raw_bytes,
    )


def _render_conclusion_banner(eval_res: dict[str, Any]) -> None:
    """Menampilkan banner kesimpulan utama sesuai ambang skor keaslian."""
    unified_score = eval_res["unified_score"]
    status_label = eval_res["status_label"]
    reasons_md = eval_res["reasons_md"]

    if unified_score >= SCORE_AUTHENTIC_MIN:
        st.success(
            f"**KESIMPULAN: {status_label}.** Struktur kompresi piksel dan teks bukti transaksi "
            "seragam dan konsisten (tidak ditemukan penimpaan huruf/angka maupun tanda tangan AI)."
        )
    elif unified_score >= SCORE_SUSPICIOUS_MIN:
        st.warning(
            f"**KESIMPULAN: {status_label}.** Ditemukan indikasi pada: "
            + (", ".join(reasons_md) if reasons_md else "anomali frekuensi lokal")
            + ". Silakan periksa potongan area di bawah ini."
        )
    else:
        st.error(
            f"**KESIMPULAN: {status_label}.** Sistem mendeteksi bukti manipulasi pada: "
            + (", ".join(reasons_md) if reasons_md else "struktur piksel dan metadata berkas")
            + "."
        )


def main() -> None:
    """Titik masuk utama antarmuka Streamlit VeriStruk."""
    st.set_page_config(
        page_title=f"{APP_NAME}: Verifikasi Keaslian Bukti Transaksi Digital",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_custom_css()
    render_header()
    params = render_sidebar()

    st.divider()

    # ==========================================================================
    # 1. INPUT TUNGGAL (SINGLE-SCAN UPLOAD)
    # ==========================================================================
    with st.container(border=True):
        st.markdown("#### Unggah Bukti Transaksi untuk Diperiksa")
        st.caption(
            "Gunakan tangkapan layar (screenshot) langsung dari m-Banking atau e-Wallet; "
            "hindari memotret layar ponsel dengan kamera lain."
        )
        uploaded_file = st.file_uploader(
            "Pilih atau seret file citra bukti transfer (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )

    if uploaded_file is None:
        render_landing_page()
        return

    raw_bytes = uploaded_file.getvalue()

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe_img:
            probe_img.load()
            probe_oriented = ImageOps.exif_transpose(probe_img)
            img_w, img_h = probe_oriented.size
    except (UnidentifiedImageError, OSError):
        st.error(
            "Berkas gambar tidak dapat dibaca atau rusak. Pastikan Anda mengunggah gambar asli "
            "berformat JPG, JPEG, PNG, atau WEBP yang tidak terpotong."
        )
        st.stop()

    if img_w < 50 or img_h < 50:
        st.error(
            "Resolusi gambar terlalu kecil untuk analisis forensik (minimal 50 x 50 piksel). "
            "Unggah tangkapan layar resolusi penuh."
        )
        st.stop()

    try:
        with st.spinner("Memeriksa keaslian bukti transaksi (Metadata, ELA, 2D FFT, dan Residu Difusi AI)..."):
            analysis = _run_cached_forensic_analysis(
                raw_bytes=raw_bytes,
                ela_quality=int(params["ela_quality"]),
                is_auto=bool(params["is_auto"]),
                thresh_val=params["thresh_val"],
                kernel_size=int(params["kernel_size"]),
                min_area=params["min_area"],
            )
    except Exception as exc:
        st.error(
            f"Terjadi kendala saat memproses citra: {exc}. "
            "Coba unggah ulang berkas lain atau refresh halaman."
        )
        st.stop()

    meta_res = analysis["meta_res"]
    ela_res = analysis["ela_res"]
    ai_res = analysis["ai_res"]
    eval_res = analysis["eval_res"]
    unified_annotated = analysis["unified_annotated"]
    heatmap_overlay = analysis["heatmap_overlay"]

    unified_score = eval_res["unified_score"]
    ela_count = eval_res["ela_count"]
    ai_count = eval_res["ai_count"]
    has_meta_flag = eval_res["has_meta_flag"]
    has_global_ai_flag = eval_res["has_global_ai_flag"]

    # ==========================================================================
    # 2. DASHBOARD METRIK EVALUASI TERPADU
    # ==========================================================================
    st.subheader("Ringkasan Hasil Pemeriksaan")
    render_kpi_cards(unified_score, ela_count, ai_count, ai_res, meta_res)
    render_score_bar(unified_score)
    _render_conclusion_banner(eval_res)

    # ==========================================================================
    # 3. PERBANDINGAN VISUAL UTAMA & UNDUH LAPORAN PDF
    # ==========================================================================
    st.divider()
    st.subheader("Perbandingan Citra Input vs Hasil Deteksi")
    st.markdown(
        '<div class="legend-row">'
        '<span class="legend-chip-manual"><span class="dot-manual"></span>Merah (M#) = Editan Manual (ELA)</span>'
        '<span class="legend-chip-ai"><span class="dot-ai"></span>Ungu (AI#) = Rekayasa Sintetis AI</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    col_vis_left, col_vis_right = st.columns(2)
    with col_vis_left:
        st.markdown("**Citra Input (Asli)**")
        st.image(
            ela_res["rgb_img"],
            use_container_width=True,
            caption=f"Berkas: {uploaded_file.name} | Resolusi: {ela_res['dimensions'][0]} x {ela_res['dimensions'][1]} px",
        )

    with col_vis_right:
        st.markdown("**Hasil Deteksi Terpadu (Output)**")
        st.image(
            unified_annotated,
            use_container_width=True,
            caption="Area terindikasi ditandai otomatis sesuai jalur deteksinya",
        )

    report_pdf = None
    pdf_error = None
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    pdf_cache_key = (
        file_hash,
        int(params["ela_quality"]),
        bool(params["is_auto"]),
        params["thresh_val"],
        int(params["kernel_size"]),
        params["min_area"],
        uploaded_file.name,
    )
    try:
        report_pdf = _build_cached_pdf_report(
            cache_key=pdf_cache_key,
            filename=uploaded_file.name,
            _raw_bytes=raw_bytes,
            _analysis=analysis,
            _params=params,
        )
    except Exception as exc:
        pdf_error = str(exc)

    base_name = uploaded_file.name.rsplit(".", 1)[0]
    dl1, dl2 = st.columns(2)
    with dl1:
        if report_pdf is not None:
            st.download_button(
                label="Unduh Laporan Pemeriksaan (.PDF)",
                data=report_pdf,
                file_name=f"laporan_forensik_{base_name}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
        else:
            st.warning(f"Laporan PDF belum dapat dibuat: {pdf_error}")
    with dl2:
        st.download_button(
            label="Unduh Citra Hasil Deteksi (.PNG)",
            data=analysis["annotated_png_bytes"],
            file_name=f"forensik_{base_name}.png",
            mime="image/png",
            use_container_width=True,
        )

    # ==========================================================================
    # 4. RINCIAN TEMUAN DETAIL + CROPPED ZOOM PREVIEW (HUMAN-FIRST)
    # ==========================================================================
    st.divider()
    st.subheader("Rincian Area Temuan")

    for idx, item in enumerate(ela_res["anomalies"], start=1):
        roi_crop = extract_cropped_roi(ela_res["rgb_img"], item["bbox"])
        render_finding_card("manual", idx, item, roi_crop)

    for idx, item in enumerate(ai_res["ai_regions"], start=1):
        roi_crop = extract_cropped_roi(ela_res["rgb_img"], item["bbox"])
        render_finding_card("ai", idx, item, roi_crop)

    if ela_count == 0 and ai_count == 0:
        if has_meta_flag or (has_global_ai_flag and unified_score < SCORE_AUTHENTIC_MIN):
            flag_notes: list[str] = []
            if meta_res["is_edited_by_software"]:
                flag_notes.append(f"Editor: **{meta_res['editor_name']}**")
            if ai_res["has_signature"]:
                flag_notes.append(f"Signature AI: **{', '.join(ai_res['signatures'])}**")
            if not has_meta_flag and has_global_ai_flag:
                flag_notes.append("Anomali Global: " + ", ".join(eval_res["reasons_md"]))
            st.warning(
                "Anomali terdeteksi pada **level global/metadata berkas** ("
                + "; ".join(flag_notes)
                + "), meskipun tidak ditemukan kotak manipulasi piksel lokal yang menonjol."
            )
        else:
            st.info(
                "Seluruh elemen teks, angka nominal, dan latar belakang dinyatakan konsisten. "
                "Tidak ditemukan area mencurigakan maupun jejak editor pada berkas ini."
            )

    # ==========================================================================
    # 5. DETAIL TEKNIS & BUKTI DIGITAL (MODE AUDITOR / PENGUJI)
    # ==========================================================================
    st.divider()
    st.subheader("Detail Teknis & Bukti Digital (Mode Auditor / Penguji)")
    st.caption("Bagian opsional untuk auditor atau dosen penguji guna memeriksa tahapan matriks algoritma serta properti metadata berkas.")

    sub_ela, sub_ai, sub_meta = st.tabs([
        "1. Tahapan ELA & Morfologi (Jalur Manual)",
        "2. Spektrum 2D FFT & Residu Difusi (Jalur AI)",
        "3. Inspeksi Metadata & Signature Kriptografi",
    ])

    with sub_ela:
        st.markdown(
            f"**Parameter Eksekusi:** Kualitas Kompresi Pembanding = `{params['ela_quality']}%` | "
            f"Ambang Batas Adaptif = `{ela_res['applied_threshold']}/255` | "
            f"Filter Luas Minimum = `{ela_res['applied_min_area']} px²`"
        )
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            st.markdown("**1. Peta Selisih (ELA)**")
            st.image(ela_res["ela_enhanced"], use_container_width=True, caption="Selisih absolut piksel JPEG")
        with e2:
            st.markdown("**2. Peta Panas (Heatmap)**")
            st.image(heatmap_overlay, use_container_width=True, caption="Gradasi JET intensitas kompresi")
        with e3:
            st.markdown("**3. Binerisasi & Closing**")
            st.image(ela_res["morph_final"], use_container_width=True, caption="Penggabungan klaster teks")
        with e4:
            st.markdown("**4. Isolasi Kontur Manual**")
            st.image(ela_res["annotated_img"], use_container_width=True, caption="Kotak deteksi jalur ELA (M#)")

    with sub_ai:
        st.markdown(
            f"**Parameter Eksekusi:** Skor Puncak Frekuensi FFT = `{ai_res['fft_spike_score']}` | "
            f"Rasio Area Terdampak = `{ai_res['affected_ratio']}%` | "
            f"Probabilitas AI = `{ai_res['ai_probability']}%`"
        )
        f1, f2, f3 = st.columns(3)
        with f1:
            st.markdown("**1. Spektrum Frekuensi 2D FFT**")
            st.image(ai_res["fft_visual"], use_container_width=True, caption="Transformasi Fourier pendeteksi kisi frekuensi AI")
        with f2:
            st.markdown("**2. Morfologi Residu Difusi**")
            st.image(ai_res["morph_ai"], use_container_width=True, caption="Klaster biner putih area ber-residu AI")
        with f3:
            st.markdown("**3. Isolasi Kontur Jalur AI**")
            st.image(ai_res["annotated_img"], use_container_width=True, caption="Kotak deteksi jalur sintetis AI (AI#)")

    with sub_meta:
        render_metadata_inspection_tab(meta_res, ai_res)


if __name__ == "__main__":
    main()
