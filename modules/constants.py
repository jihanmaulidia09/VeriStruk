APP_NAME = "VeriStruk"
APP_TITLE = "Verifikasi Keaslian Bukti Transaksi Digital"
APP_SUBTITLE = "Deteksi cepat indikasi editan manual (Canva/Photoshop) maupun manipulasi AI pada tangkapan layar bukti transfer."

# Ambang Batas Skor Keaslian (%)
SCORE_AUTHENTIC_MIN = 80.0
SCORE_SUSPICIOUS_MIN = 55.0

# Kode Warna RGB Bounding Box (Membedakan Jalur Manual vs Jalur AI)
COLOR_MANUAL_BOX = (220, 38, 38)   # Merah (Manipulasi Manual / ELA)
COLOR_AI_BOX = (147, 51, 234)      # Ungu (Manipulasi Sintetis AI / Diffusion)

# ============================================================
# Parameter Baku & Konstanta Algoritma Forensik Internal
# ============================================================

# --- ELA ---
ELA_DEFAULT_QUALITY        = 90      # Kualitas JPEG referensi standar baku
ELA_SCALE_MAX              = 14.0    # Batas pengali brightness (controlled enhancement)

# --- Threshold Morfologi (Mode Otomatis Dikalibrasi Responsif) ---
AUTO_THRESH_MULTIPLIER     = 1.35    # mu + 1.35*sigma (memisahkan font editan dari elemen asli)
AUTO_THRESH_MIN            = 42      # Batas minimum adaptif
AUTO_THRESH_MAX            = 130     # Batas maksimum adaptif

# --- Kernel Morfologi ---
DEFAULT_KERNEL_SIZE        = 7       # Ukuran kernel Closing standar

# --- Filter Kontur ---
AUTO_MIN_AREA_RATIO        = 0.00015 # 0.015% dari luas total
AUTO_MIN_AREA_FLOOR        = 450     # Minimum absolut piksel kontur

# --- Skor / Penalti ELA ---
PENALTY_AREA_COEFF         = 5.5
PENALTY_AREA_MAX           = 55.0
PENALTY_CLUSTER_COEFF      = 6.5
PENALTY_CLUSTER_MAX        = 40.0
PENALTY_METADATA           = 35.0
SCORE_CLEAN                = 98.5

# --- Skor / Penalti AI ---
AI_PENALTY_SIGNATURE       = 60.0
AI_PENALTY_REGION_COEFF    = 12.0
AI_PENALTY_AREA_COEFF      = 4.5
AI_PENALTY_REGION_MAX      = 60.0
AI_PENALTY_FFT_HIGH        = 25.0
AI_PENALTY_FFT_MID         = 12.0
AI_FFT_THRESHOLD_HIGH      = 2.5
AI_FFT_THRESHOLD_MID       = 1.2
AI_PENALTY_GLOBAL_NOISE    = 45.0
AI_GLOBAL_NOISE_LIMIT      = 0.95
AI_SCORE_MIN_DISPLAY       = 1.5

# --- FFT ---
FFT_RING_INNER_RATIO       = 0.18
FFT_RING_OUTER_RATIO       = 0.45
FFT_CROSS_BAND_RATIO       = 0.03
FFT_SPIKE_SIGMA            = 3.5

# --- Diffusion Noise & Synthetic Halo ---
DIFF_ADAPTIVE_LIMIT_MIN    = 1.35
DIFF_ADAPTIVE_SIGMA        = 2.8
DIFF_MIN_AREA_RATIO        = 0.0004
DIFF_Z_FILTER              = 2.2
DIFF_MAX_FILTER            = 1.8
DIFF_Z_HIGH                = 3.2
DIFF_MAX_HIGH              = 2.8

# --- UI Warna Internal ---
COLOR_RED    = COLOR_MANUAL_BOX
COLOR_ORANGE = (245, 158, 11)
COLOR_YELLOW = (234, 179,  8)
COLOR_PURPLE = (147, 51,  234)
COLOR_PINK   = (217, 70, 239)