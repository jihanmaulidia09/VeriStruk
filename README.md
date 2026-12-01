# VeriStruk — Verifikasi Keaslian Bukti Transaksi Digital

**VeriStruk** adalah aplikasi web forensik citra digital (*Dual-Engine Image Forensics*) berbasis **Streamlit** untuk mendeteksi indikasi manipulasi manual maupun rekayasa sintetis AI pada tangkapan layar (*screenshot*) bukti transaksi perbankan dan e-Wallet dalam sekali unggah (**Single-Scan**).

Sistem menggunakan pendekatan **White-Box / Self-Referencing Image Forensics** (tanpa bergantung pada *training dataset* Deep Learning), sehingga setiap berkas uji dibandingkan langsung terhadap baseline statistik internalnya sendiri dan disertai bukti matematis serta visual yang transparan.

---

## Fitur Utama

1. **Jalur 1 — Deteksi Editan Manual (`M#`):**
   - **Luminance Error Level Analysis (ELA)** dengan rekompresi JPEG kualitas `90%` (`subsampling=0` / 4:4:4) untuk mencegah artefak warna palsu pada tombol/ikon UI.
   - **Operasi Morfologi** (*Closing* horizontal diikuti *Opening*) untuk menyatukan klaster teks/nominal.
   - Validasi kontur terhadap **baseline Median & MAD (*Median Absolute Deviation*)** seluruh elemen teks pada dokumen yang sama.

2. **Jalur 2 — Deteksi Rekayasa Sintetis AI (`AI#`):**
   - Pemindaian biner *header/tail* untuk tanda tangan kriptografi & watermark AI standar (**C2PA, JUMBF, IPTC Trained Algorithmic Media, Adobe Firefly, DALL-E, Midjourney, Stable Diffusion, SDXL, Google Imagen/SynthID, ComfyUI**).
   - Analisis spektrum frekuensi **2D Fast Fourier Transform (FFT)** berjendela Hann untuk mendeteksi pola kisi periodik generator AI.
   - Deteksi **Residu Difusi** menggunakan *Gaussian-smoothed edge masking* dan konvolusi ternormalisasi pada area datar.

3. **Jalur 3 — Inspeksi Metadata & Jejak Editor:**
   - Ekstraksi EXIF (`pil_img.getexif()`), PNG/WEBP *info chunks*, serta pemindaian jejak biner perangkat lunak penyunting manual (**Canva, Adobe Photoshop, GIMP, PicsArt, CorelDRAW, Figma, Affinity Photo, PixelLab**, dll.).

4. **Antarmuka Audit & Laporan PDF A4:**
   - Tata letak adaptif (*Light-default* & dukungan *Dark mode*), 4 kartu KPI, *progress bar* skor terpadu, perbandingan citra **Input vs Output**, potongan *zoom* area temuan (*Cropped ROI*), dan 3 tab teknis **Mode Auditor / Penguji**.
   - Ekspor **Berita Acara Pemeriksaan Forensik (.PDF)** berstandar A4 lengkap dengan ID Audit, *timestamp*, digest **SHA-256**, tabel metrik, 3 panel perbandingan visual, serta potongan *zoom* tiap temuan.

---

## Struktur Direktori

```text
.
├── app.py                     # Orkestrasi utama Streamlit, cache & validasi input
├── requirements.txt           # Daftar dependensi Python
├── DESIGN.md                  # Panduan desain & token warna WCAG AA
├── .streamlit/
│   └── config.toml            # Konfigurasi tema Streamlit
├── assets/
│   └── styles.css             # Stylesheet CSS eksternal (Light/Dark adaptif)
├── modules/
│   ├── constants.py           # Parameter & ambang batas kalibrasi forensik
│   ├── core_forensics.py      # Mesin Jalur 1: ELA, Morfologi & Baseline MAD
│   ├── ai_forensics.py        # Mesin Jalur 2: C2PA/Signature, 2D FFT & Residu Difusi
│   ├── metadata_check.py      # Mesin Jalur 3: EXIF, PNG Chunks & Biner Editor
│   ├── scoring.py             # Penilaian skor terpadu & klasifikasi status
│   ├── report_generator.py    # Anotasi bounding box, ROI crop & generator PDF A4
│   └── ui_components.py       # Komponen UI Streamlit & tab inspeksi metadata
└── tests/
    └── test_forensics.py      # Unit test & UI smoke test otomatis
```

---

## Instalasi & Menjalankan Aplikasi

Pastikan Python **3.11+** telah terpasang, lalu jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Pengujian Otomatis

Untuk menjalankan seluruh unit test dan *smoke test* antarmuka Streamlit:

```bash
python -m unittest discover -s tests -v
```

---

## Batasan Sistem

- Gunakan berkas tangkapan layar (*screenshot*) langsung dari aplikasi m-Banking/e-Wallet (`JPG`, `JPEG`, `PNG`, `WEBP`, minimal `50 x 50 px`).
- Pengiriman gambar berulang melalui aplikasi pesan yang menerapkan kompresi otomatis (seperti WhatsApp/Telegram) atau pemotretan layar ponsel menggunakan kamera fisik lain dapat mengurangi ketajaman blok kompresi asli maupun menghapus jejak metadata biner.
