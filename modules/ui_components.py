import html
from functools import lru_cache
from pathlib import Path
from typing import Any
import streamlit as st
from PIL import Image
from modules.constants import (
    APP_NAME,
    APP_SUBTITLE,
    APP_TITLE,
    SCORE_AUTHENTIC_MIN,
    SCORE_SUSPICIOUS_MIN,
)

_STYLES_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"


@lru_cache(maxsize=1)
def _load_stylesheet() -> str:
    """Membaca stylesheet eksternal sekali saja agar render UI tetap cepat."""
    return _STYLES_PATH.read_text(encoding="utf-8")


def apply_custom_css() -> None:
    """Mengatur token warna WCAG AA adaptif (Light/Dark), tipografi instrumen forensik, aksesibilitas, dan responsivitas."""
    st.markdown(f"<style>{_load_stylesheet()}</style>", unsafe_allow_html=True)


def render_header() -> None:
    """Menampilkan identitas merek VeriStruk, judul H1 tunggal, dan popover Panduan SOP."""
    col_title, col_sop = st.columns([4.4, 1.3])
    with col_title:
        st.markdown(
            f'<div class="header-brand">'
            f'<span class="brand-mark">{html.escape(APP_NAME)}</span>'
            f'<span class="brand-sep">/</span>'
            f'<span class="brand-scope">Forensik Bukti Transaksi</span>'
            f'</div>'
            f'<h1 class="sys-title">{html.escape(APP_TITLE)}</h1>'
            f'<p class="sys-subtitle">{html.escape(APP_SUBTITLE)}</p>',
            unsafe_allow_html=True,
        )
    with col_sop:
        st.write("")
        with st.popover("Panduan & SOP Uji", use_container_width=True):
            st.markdown(f"### Standar Operasional {APP_NAME}")
            st.markdown(
                "Platform ini menggabungkan dua mesin deteksi paralel dalam sekali unggah (**Single-Scan**) "
                "untuk memverifikasi bukti transfer digital."
            )
            st.divider()
            st.markdown("#### 1. Dua Jalur Pemeriksaan")
            st.markdown(
                "- **Jalur Manual (`M#` Merah):** Mendeteksi angka atau teks yang ditempel dan ditimpa memakai editor grafis seperti Canva/Photoshop (*ELA & Morfologi*).\n"
                "- **Jalur Sintetis AI (`AI#` Ungu):** Mendeteksi pola frekuensi periodik serta residu difusi hasil rekayasa AI (*2D FFT & Diffusion Residue*).\n"
                "- **Jejak Berkas:** Membaca metadata aplikasi penyimpan dan sertifikat watermark AI (EXIF, biner Canva/Photoshop, serta C2PA/JUMBF/IPTC)."
            )
            st.markdown("#### 2. Syarat Gambar Uji yang Baik")
            st.markdown(
                "- **Gunakan:** Tangkapan layar (*screenshot*) asli langsung dari m-Banking/e-Wallet atau file unduhan resmi (`JPG`, `JPEG`, `PNG`, `WEBP`).\n"
                "- **Hindari:** Memotret layar HP menggunakan kamera HP lain karena pantulan cahaya dan pola piksel layar mengganggu akurasi."
            )
            st.markdown("#### 3. Skala Skor Keaslian")
            st.markdown(
                "| Skor | Status | Tindak Lanjut |\n"
                "|---|---|---|\n"
                "| **80% - 100%** | **Terindikasi Asli** | Bukti konsisten dan lolos verifikasi. |\n"
                "| **55% - 79.9%** | **Mencurigakan** | Periksa bagian nominal dan tanggal pada potongan zoom. |\n"
                "| **< 55%** | **Indikasi Manipulasi** | Terdeteksi anomali kompresi kuat, jejak software editor, atau AI. |"
            )


def render_landing_page() -> None:
    """Menampilkan tata letak asimetris sebelum bukti transaksi diunggah."""
    col_scope, col_guide = st.columns([1.45, 1.0], gap="medium")

    with col_scope:
        st.markdown(
            '<div class="audit-list-panel">'
            '<div class="panel-heading">Cakupan Pemeriksaan Otomatis</div>'
            '<div class="audit-row">'
            '<span class="audit-idx">01</span>'
            '<div>'
            '<div class="audit-body-title">Editan Manual &amp; Penimpaan Angka (ELA &amp; Morfologi)</div>'
            '<div class="audit-body-desc">Menemukan nominal uang, nama pengirim, atau tanggal yang ditempel ulang memakai aplikasi desain seperti Canva atau Photoshop lewat perbedaan tingkat kompresi piksel.</div>'
            '</div>'
            '</div>'
            '<div class="audit-row">'
            '<span class="audit-idx">02</span>'
            '<div>'
            '<div class="audit-body-title">Rekayasa Sintetis Berbasis AI (2D FFT &amp; Residu Difusi)</div>'
            '<div class="audit-body-desc">Mendeteksi bagian struk yang dihapus atau dibuat ulang oleh kecerdasan buatan melalui anomali spektrum frekuensi dan residu noise difusi lokal.</div>'
            '</div>'
            '</div>'
            '<div class="audit-row">'
            '<span class="audit-idx">03</span>'
            '<div>'
            '<div class="audit-body-title">Jejak Aplikasi &amp; Watermark Digital (EXIF, Biner &amp; C2PA)</div>'
            '<div class="audit-body-desc">Memeriksa apakah file pernah disimpan ulang oleh perangkat lunak desain atau membawa sertifikat kriptografi generator AI.</div>'
            '</div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    with col_guide:
        st.markdown(
            '<div class="scale-panel">'
            '<div class="panel-heading">Referensi Skor &amp; Alur Singkat</div>'
            '<div class="scale-row">'
            '<span class="scale-range">80% - 100%</span>'
            '<span class="kpi-status-ok">Terindikasi Asli</span>'
            '</div>'
            '<div class="scale-row">'
            '<span class="scale-range">55% - 79.9%</span>'
            '<span class="kpi-status-warn">Mencurigakan (Cek Area)</span>'
            '</div>'
            '<div class="scale-row">'
            '<span class="scale-range">&lt; 55%</span>'
            '<span class="kpi-status-danger">Indikasi Manipulasi</span>'
            '</div>'
            '<div class="scale-note">'
            '<strong>Alur pakai:</strong> Unggah screenshot asli m-Banking atau e-Wallet pada kotak di atas, '
            'tinjau tanda kotak merah (<span class="mono-val">M#</span>) atau ungu (<span class="mono-val">AI#</span>) beserta potongan zoom, lalu unduh laporan PDF.<br><br>'
            '<strong>Tips akurasi:</strong> Hindari memotret layar ponsel dengan kamera lain karena pantulan cahaya dapat memengaruhi struktur blok piksel.'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )


def render_sidebar() -> dict[str, Any]:
    """Sidebar selalu aktif dengan status mesin, legenda kotak, skala nilai, dan opsi auditor."""
    with st.sidebar:
        st.markdown(f"### {APP_NAME}")
        st.caption("Platform Verifikasi Bukti Transaksi Digital")

        st.markdown(
            '<div class="sidebar-box">'
            '<strong>Status Mesin: Siap Menguji</strong><br>'
            'Kalibrasi <strong>Standar Otomatis</strong> aktif untuk menjaga skor tetap objektif.'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown("**Legenda Penanda Kotak**")
        st.markdown(
            '<div class="legend-row" style="flex-direction:column; gap:6px;">'
            '<span class="legend-chip-manual"><span class="dot-manual"></span>Merah (M#): Editan Manual (ELA)</span>'
            '<span class="legend-chip-ai"><span class="dot-ai"></span>Ungu (AI#): Rekayasa AI</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown("**Skala Penilaian**")
        st.markdown(
            "- **80% - 100%:** Terindikasi Asli\n"
            "- **55% - 79.9%:** Mencurigakan\n"
            "- **< 55%:** Indikasi Manipulasi"
        )

        st.divider()
        with st.expander("Pengaturan Auditor / Teknis"):
            st.markdown(
                "**Parameter Otomatis Terkunci:**\n"
                "- Kualitas Referensi ELA: `90%`\n"
                "- Threshold: `Z-Score Adaptif`\n"
                "- Deteksi Spasial AI: `Edge-Masked Diffusion`\n"
                "- Kernel Morfologi: `Closing 13x7 / 15x15`"
            )
            st.divider()
            st.caption("Simulasi manual khusus pengujian batas algoritma oleh auditor atau dosen.")
            use_manual = st.checkbox("Aktifkan Kalibrasi Manual ELA", value=False)
            if use_manual:
                ela_quality = st.slider("Kualitas Kompresi ELA (%)", 50, 99, 90, 1)
                thresh_val = st.slider("Threshold Manual", 20, 150, 68, 5)
                kernel_size = st.selectbox("Ukuran Kernel Closing", [3, 5, 7, 9, 11], index=2)
                min_area = st.slider("Luas Minimum Kontur (px²)", 50, 1000, 200, 20)
                return {
                    "is_auto": False,
                    "ela_quality": ela_quality,
                    "thresh_val": thresh_val,
                    "kernel_size": kernel_size,
                    "min_area": min_area,
                }

        return {
            "is_auto": True,
            "ela_quality": 90,
            "thresh_val": None,
            "kernel_size": 7,
            "min_area": None,
        }


def _short_editor_name(editor_name: str | None) -> str:
    """Meringkas nama editor agar tampil rapi di kartu ringkasan KPI."""
    if not editor_name:
        return "Terdeteksi"
    clean = editor_name.replace("(Metadata Biner File)", "").strip()
    return clean if len(clean) <= 18 else clean[:16] + "..."


def render_kpi_cards(
    unified_score: float,
    ela_count: int,
    ai_count: int,
    ai_res: dict[str, Any],
    meta_res: dict[str, Any],
) -> None:
    """Menampilkan 4 kartu metrik ringkas yang memenuhi WCAG AA di Light maupun Dark mode."""
    if unified_score >= SCORE_AUTHENTIC_MIN:
        s1_cls, s1_txt = "kpi-status-ok", "Lolos Verifikasi"
    elif unified_score >= SCORE_SUSPICIOUS_MIN:
        s1_cls, s1_txt = "kpi-status-warn", "Perlu Verifikasi Manual"
    else:
        s1_cls, s1_txt = "kpi-status-danger", "Anomali Terdeteksi"

    if ela_count == 0:
        s2_cls, s2_txt = "kpi-status-ok", "Tidak Ada Temuan"
    else:
        s2_cls, s2_txt = "kpi-status-danger", "Indikasi Splicing Manual"

    ai_prob = ai_res["ai_probability"]
    ai_val = (
        f"{ai_count} Area"
        if ai_count > 0
        else ("Global (AI)" if (ai_res["has_signature"] or ai_prob >= 40.0) else "0 Area")
    )
    if ai_count == 0 and not ai_res["has_signature"] and ai_prob < 30.0:
        s3_cls = "kpi-status-ok"
    elif ai_prob < 55.0 and not ai_res["has_signature"]:
        s3_cls = "kpi-status-warn"
    else:
        s3_cls = "kpi-status-danger"
    s3_txt = f"Probabilitas AI: {ai_prob}%"

    if meta_res["is_edited_by_software"]:
        m_val = _short_editor_name(meta_res["editor_name"])
        s4_cls = "kpi-status-danger"
        s4_txt = "Jejak Editor Manual"
    elif ai_res["has_signature"]:
        m_val = "Signature AI"
        s4_cls = "kpi-status-danger"
        s4_txt = "Watermark AI Terdeteksi"
    else:
        m_val = "Bersih"
        s4_cls = "kpi-status-ok"
        s4_txt = "Tidak Ada Jejak Editor"

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Skor Keaslian Global", f"{unified_score}%", s1_cls, s1_txt),
        (c2, "Editan Manual (ELA)", f"{ela_count} Area", s2_cls, s2_txt),
        (c3, "Rekayasa Sintetis AI", ai_val, s3_cls, s3_txt),
        (c4, "Jejak Berkas / Metadata", m_val, s4_cls, s4_txt),
    ]
    for col, label, val, status_cls, status_txt in cards:
        with col:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label">{html.escape(label)}</div>'
                f'<div class="kpi-value">{html.escape(val)}</div>'
                f'<span class="{status_cls}">{html.escape(status_txt)}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_score_bar(unified_score: float) -> None:
    """Menampilkan progress bar semantik (role=progressbar) dengan warna sesuai status skor."""
    pct = max(0.0, min(100.0, float(unified_score)))
    if pct >= SCORE_AUTHENTIC_MIN:
        color = "var(--vs-bar-ok)"
    elif pct >= SCORE_SUSPICIOUS_MIN:
        color = "var(--vs-bar-warn)"
    else:
        color = "var(--vs-box-manual)"

    st.markdown(
        f'<div class="score-bar-track" role="progressbar" aria-valuenow="{pct:.1f}" '
        f'aria-valuemin="0" aria-valuemax="100" aria-label="Skor Keaslian Global {pct:.1f} persen">'
        f'<div class="score-bar-fill" style="width:{pct:.1f}%; background-color:{color};"></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_finding_card(
    kind: str,
    idx: int,
    item: dict[str, Any],
    roi_crop: Image.Image,
) -> None:
    """Merender kartu rincian temuan beserta potongan zoom (Cropped ROI) untuk jalur ELA atau AI."""
    x, y, w, h = item["bbox"]
    if kind == "manual":
        tag_id = f"M#{idx}"
        badge_cls = "badge-manual"
        badge_txt = f"JALUR 1: EDITAN MANUAL (ELA) · {tag_id}"
        metric_html = (
            f'<span class="mono-val">ELA {item["mean_error"]}/255 (Puncak {item["max_error"]}/255)</span> · '
            f'<span class="mono-val">Z-Score +{item["z_score"]}σ</span>'
        )
    else:
        tag_id = f"AI#{idx}"
        badge_cls = "badge-ai"
        badge_txt = f"JALUR 2: REKAYASA SINTETIS AI · {tag_id}"
        metric_html = (
            f'<span class="mono-val">Energi Residu {item["noise_score"]}</span> · '
            f'<span class="mono-val">Z-Score +{item["z_score"]}σ</span>'
        )

    with st.container(border=True):
        c_img, c_desc = st.columns([1.1, 3.2])
        with c_img:
            st.image(roi_crop, caption=f"Potongan Area {tag_id}", use_container_width=True)
        with c_desc:
            st.markdown(f'<span class="{badge_cls}">{html.escape(badge_txt)}</span>', unsafe_allow_html=True)
            st.markdown(f"**{item['severity']}**")
            st.write(item["reason"])
            st.markdown(
                f'<div class="tech-meta-bar">'
                f'<strong>Detail Teknis:</strong> '
                f'<span class="mono-val">Koordinat (X:{x}, Y:{y})</span> · '
                f'<span class="mono-val">Dimensi {w}x{h} px</span> · '
                f'<span class="mono-val">Luas {item["area"]} px²</span> · '
                f'{metric_html}'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_metadata_inspection_tab(meta_res: dict[str, Any], ai_res: dict[str, Any]) -> None:
    """Menampilkan inspeksi metadata & signature kriptografi dalam tabel ramah pengguna tanpa JSON mentah."""
    label_map = {
        "Binary_Editor_Trace": "Jejak Aplikasi Penyunting (Biner)",
        "Software": "Perangkat Lunak Penyimpan",
        "Make": "Merek Perangkat",
        "Model": "Model Perangkat",
        "DateTime": "Waktu Pembuatan / Simpan",
        "Artist": "Pembuat / Penulis",
        "HostComputer": "Sistem / Perangkat Host",
        "ImageDescription": "Deskripsi Berkas",
        "Description": "Deskripsi Berkas",
        "Comment": "Catatan Berkas",
        "Author": "Penulis",
        "Creation Time": "Waktu Pembuatan",
        "Source": "Sumber Berkas",
    }

    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True):
            st.markdown("#### A. Properti Berkas & Aplikasi Penyunting")
            st.caption("Memeriksa apakah gambar pernah dibuka atau disimpan ulang lewat aplikasi desain (Canva, Photoshop, GIMP, dll).")

            if meta_res["is_edited_by_software"]:
                st.error(f"Terdeteksi jejak aplikasi penyunting: **{meta_res['editor_name']}**")
                st.caption(
                    "Arti temuan: Bukti transfer asli yang diunduh atau di-screenshot langsung dari aplikasi perbankan "
                    "seharusnya tidak menyimpan jejak aplikasi desain grafis."
                )
            else:
                st.success("Tidak ditemukan jejak aplikasi penyunting manual pada metadata berkas.")

            if meta_res["data"]:
                rows_html = []
                for key, val in meta_res["data"].items():
                    nice_key = label_map.get(key, str(key))
                    rows_html.append(
                        f'<div class="meta-row">'
                        f'<span class="meta-key">{html.escape(nice_key)}</span>'
                        f'<span class="meta-val">{html.escape(str(val))}</span>'
                        f'</div>'
                    )
                st.markdown(f'<div class="meta-table">{"".join(rows_html)}</div>', unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div class="meta-table">'
                    '<div class="meta-row"><span class="meta-key">Tag EXIF Kamera</span>'
                    '<span class="meta-val">Tidak tercatat (normal untuk tangkapan layar)</span></div>'
                    '<div class="meta-row"><span class="meta-key">Jejak Editor Grafis</span>'
                    '<span class="meta-val">Tidak ditemukan</span></div>'
                    '</div>',
                    unsafe_allow_html=True,
                )

    with col_right:
        with st.container(border=True):
            st.markdown("#### B. Jejak Kriptografi & Watermark AI")
            st.caption("Memindai struktur biner berkas untuk mendeteksi tanda tangan digital generator kecerdasan buatan.")

            sigs_text = " ".join(ai_res["signatures"]).lower() if ai_res["signatures"] else ""
            if ai_res["signatures"]:
                st.error(f"Terdeteksi **{len(ai_res['signatures'])}** penanda kriptografi atau watermark AI pada berkas.")
            else:
                st.success("Struktur biner bersih dari sertifikat atau watermark generator AI.")

            checklist = [
                ("C2PA Content Credentials", "c2pa" in sigs_text),
                ("JUMBF Cryptographic Manifest", "jumbf" in sigs_text),
                ("IPTC Trained Algorithmic Media", "iptc" in sigs_text),
                (
                    "Generator AI (Firefly / DALL-E / Midjourney / SynthID)",
                    any(
                        kw in sigs_text
                        for kw in ("firefly", "dall-e", "midjourney", "stable diffusion", "sdxl", "imagen", "synthid", "comfyui")
                    ),
                ),
            ]
            check_rows = []
            for label, found in checklist:
                badge = (
                    '<span class="status-chip-danger">Terdeteksi</span>'
                    if found
                    else '<span class="status-chip-ok">Bersih</span>'
                )
                check_rows.append(
                    f'<div class="meta-row">'
                    f'<span class="meta-key">{html.escape(label)}</span>'
                    f'<span class="meta-val">{badge}</span>'
                    f'</div>'
                )
            st.markdown(f'<div class="meta-table">{"".join(check_rows)}</div>', unsafe_allow_html=True)
            if ai_res["signatures"]:
                st.caption("Detail terdeteksi: " + ", ".join(ai_res["signatures"]))
