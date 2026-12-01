# DESIGN.md — VeriStruk Design Direction

> **Note:** Formatted from the product owner's stated preferences for **VeriStruk**. You may edit any field below directly at any time to adjust the visual direction.

## 1. Identity & Personality
- **Product Name:** `VeriStruk`
- **Purpose:** Digital transaction receipt forensic verification tool (detecting manual edits via ELA + morphology and synthetic AI tampering via 2D FFT, diffusion noise analysis, and file metadata/C2PA inspection).
- **Personality:** Calm, trustworthy, precise forensic verification instrument for financial verification teams, general Indonesian users, and academic auditors.
- **Title Style:** Short, modern primary title (`Verifikasi Keaslian Bukti Transaksi Digital`) paired with plain-Indonesian benefit subtitle; technical algorithm names serve as supporting context, never intimidating jargon upfront.
- **Layout Posture:** Always-expanded left sidebar with immediate orientation (machine status, box color legend, score scale, collapsible auditor settings), single-scan focused upload workspace, and progressive depth from executive verdict down to technical proof.

## 2. Design Read & Dials
`Dial: ENERGY 1 / RHYTHM 2 / MOTION 1`

- **ENERGY 1 (Calm):** Authoritative financial-verification clarity without flashy SaaS hype, glowing cards, or decorative blue-purple gradients.
- **RHYTHM 2 (Balanced with deliberate breaks):** Avoid repeating identical 3-column card grids; break visual cadence deliberately between the hero upload workspace (split 7:5 or narrative + action), non-uniform workflow/capability layout, crisp 4-KPI telemetry strip, 2-column side-by-side image comparison, horizontal ROI inspection cards, and structured 2-column audit tables.
- **MOTION 1 (Hover & transitions only):** Subtle 150ms hover/focus transitions on interactive controls, respecting `@media (prefers-reduced-motion: reduce)` with zero decorative continuous animations.

## 3. Typography & Rationale
- **Primary UI Sans:** `IBM Plex Sans` — selected for crisp legibility on Indonesian prose, neutral authority suitable for financial/forensic inspection, and unambiguous numeral shapes (`0`, `1`, `7`) instead of default `Inter`.
- **Forensic Telemetry Mono:** `IBM Plex Mono` (`font-variant-numeric: tabular-nums`) — used deliberately for authenticity scores (`98.5%`), pixel coordinates (`X: 232, Y: 375`), dimensions (`224x49 px`), Z-score deviations (`+1.78 sigma`), and SHA-256 digests, forming VeriStruk's instrument identity motif.
- **Minimum Readability Floor:** Body prose >= `14px` (`0.875rem`–`1rem`), micro/metadata labels >= `12px` (`0.75rem`) with generous `1.5` line height.

## 4. Color System (Adaptive Light-Default & Dark Mode, WCAG AA >= 4.5:1)
Light mode (`base = "light"`) is the default for lightweight everyday verification; every token supports Streamlit's Light and Dark theme switcher (`R-21`, `R-25`, `R-34`).

- **Core Neutrals:**
  - Light surfaces: `#FFFFFF` (canvas), `#F4F6F9` (elevated surface), `#0F172A` (primary ink), `#334155` (secondary ink >= 7:1).
  - Dark surfaces: `#0E1117` (canvas), `#1A1D24` (elevated surface), `#F1F5F9` (primary ink), `#CBD5E1` (secondary ink >= 8:1).
- **Single Brand Accent:**
  - Light: Deep Cobalt `#1E40AF` (contrast `8.59:1` on `#FFFFFF`).
  - Dark: Sky Cobalt `#93C5FD` (contrast `10.1:1` on `#0E1117`).
- **Semantic Status Pairs (all verified >= 4.5:1 in BOTH modes):**
  - **Authentic / Safe:** `#065F46` on `#D1FAE5` (Light) | `#6EE7B7` on `#064E3B` (Dark)
  - **Suspicious / Warning:** `#92400E` on `#FEF3C7` (Light) | `#FCD34D` on `#451A03` (Dark)
  - **Manual Edit / Danger (`M#`):** `#991B1B` on `#FEE2E2` (Light) | `#FCA5A5` on `#450A0A` (Dark)
  - **AI Anomaly (`AI#`):** `#6B21A8` on `#F3E8FF` (Light) | `#D8B4FE` on `#3B0764` (Dark)

## 5. Radius, Elevation & Identity Motif
- **Radius Hierarchy (No pill-everything):**
  - `4px`: status tags, score bar, inline metric chips
  - `8px`: buttons, file uploader dropzone, inputs, table containers
  - `10px`: primary cards and comparison panels
  - `999px` (pill): reserved strictly for at most one compact brand badge (`VeriStruk`) if needed; avoid stacking multiple eyebrow pills above `H1`.
- **Elevation:** Flat 1px neutral borders (`rgba(100, 116, 139, 0.28)`) with background surface shifts instead of heavy drop shadows.
- **Identity Motif:** Forensic instrument precision — crisp 2px top cobalt accent bar on key telemetry/verdict frames paired with tabular `IBM Plex Mono` forensic readouts (`tabular-nums`).
- **Punctuation Rule:** Never use the em dash (`—`) in any UI copy or labels (`R-02`). Use colon (`:`), comma (`,`), or parentheses `()`.
