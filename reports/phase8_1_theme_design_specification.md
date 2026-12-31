# Phase 8.1 — Dark & Light Mode Design Specification

**Project:** UIDAI Intelligence Platform  
**Target Stack:** React + TypeScript + Tailwind CSS (CSS Custom Properties) + Recharts + Leaflet

---

## 1. Core Theme Requirements (Phase 8.2–8.4 Contract)

1. **Modes:** Full first-class **Light Mode** and **Dark Mode**.
2. **System Detection:** Initial boot reads `localStorage.getItem("uidai_theme_preference")` (`"light" | "dark" | "system"`); when `"system"` (default) or unset, binds to `window.matchMedia("(prefers-color-scheme: dark)")` with live `change` listener.
3. **Manual Override & Persistence:** Header toggle cycles Light / Dark (and optional System reset) updates `document.documentElement.classList.toggle("dark", isDark)` and persists to `localStorage`.
4. **Zero Hardcoded Plot/Map Colors:** All Recharts axes, grids, legends, tooltips, and Leaflet tiles/polygons read live reactive theme tokens (`useThemeTokens()` hook mapped from CSS variables).
5. **Accessibility Contrast:** All foreground/background pairs preserve at least WCAG AA `4.5:1` contrast for body text and `>= 3.0:1` for interactive borders/chart strokes.

---

## 2. Semantic Color & Surface Tokens

Mapped to CSS variables in `:root` (Light) and `.dark` (Dark) for Tailwind `rgb(var(--token) / <alpha-value>)` compatibility:

| Token Name | Role | Light Mode (`:root`) | Dark Mode (`.dark`) | Usage |
|---|---|---|---|---|
| `--bg-canvas` | Page background | `#F8FAFC` | `#0B1120` | Root viewport canvas |
| `--bg-surface` | Primary card / panel | `#FFFFFF` | `#111827` | KPI cards, chart containers, tables |
| `--bg-surface-elevated` | Popover / hover / tooltip | `#F1F5F9` | `#1E293B` | Tooltips, table row hover, filter bars |
| `--bg-sidebar` | Navigation sidebar | `#FFFFFF` | `#0F172A` | Left persistent navigation rail |
| `--border-subtle` | Hairline dividers | `#E2E8F0` | `#1F2937` | Card frames, table cell borders |
| `--border-strong` | Active input / focus ring | `#CBD5E1` | `#334155` | Select controls, focused pills |
| `--text-primary` | Primary headings & values | `#0F172A` | `#F8FAFC` | KPI numerals, page titles |
| `--text-secondary` | Labels & descriptions | `#475569` | `#CBD5E1` | Subtitles, axis labels, table secondary |
| `--text-muted` | Captions & `NOT_SCORABLE` notes | `#64748B` | `#94A3B8` | Timestamps, governance caveats |
| `--accent-primary` | Primary brand interactive | `#1D4ED8` (Hover `#1E40AF`) | `#3B82F6` (Hover `#60A5FA`) | Active nav link, CTA buttons, primary line |
| `--accent-soft` | Subtle active pill fill | `#EFF6FF` | `#1E3A8A` (`30%` alpha) | Selected tab / nav highlight |
| `--status-success` | Healthy / ML win / verified | `#15803D` (Bg `#DCFCE7`) | `#22C55E` (Bg `#14532D`/`40%`) | `NORMAL`, hash verified, ML improvement |
| `--status-warning` | Watch / Conditional / Bias note | `#B45309` (Bg `#FEF3C7`) | `#F59E0B` (Bg `#78350F`/`40%`) | `WATCH`, `CONDITIONAL_CANDIDATE`, `low_volume` |
| `--status-danger` | High / Critical / Abstention | `#B91C1C` (Bg `#FEE2E2`) | `#F87171` (Bg `#7F1D1D`/`40%`) | `HIGH`, `CRITICAL`, missing artifact |
| `--status-neutral` | Missing / Unobserved / `NOT_SCORABLE` | `#64748B` (Bg `#F1F5F9`) | `#94A3B8` (Bg `#1E293B`) | Explicitly distinguishes `null` vs `0` |

---

## 3. Chart Palette & Domain Color Mapping (Recharts)

Charts must stay distinguishable across Light and Dark surfaces without neon glare or lost contrast:

| Series / Domain Concept | Light Mode Hex | Dark Mode Hex | Visual Pattern / Rule |
|---|---|---|---|
| **Biometric (`total_bio`)** | `#2563EB` | `#60A5FA` | Solid line / blue bars |
| **Demographic (`total_demo`)** | `#0D9488` | `#2DD4BF` | Solid line / teal bars |
| **Enrolment (`total_enroll`)** | `#7C3AED` | `#A78BFA` | Dotted/dashed whenever missing days exist |
| **Observed Actual (`y_t`)** | `#0F172A` | `#F8FAFC` | Crisp 2px solid reference line |
| **ML Forecast (`y_hat_ml`)** | `#2563EB` | `#38BDF8` | 2px solid forecast line |
| **Frozen Baseline (`y_hat_base`)** | `#D97706` | `#FBBF24` | 2px dashed (`strokeDasharray="5 4"`) line |
| **Gridlines & Axis Ticks** | `#E2E8F0` / `#475569` | `#1F2937` / `#94A3B8` | Horizontal dashed grid only (`vertical={false}`) |
| **Severity: `NORMAL`** | `#16A34A` | `#4ADE80` | Soft badge / low bar |
| **Severity: `WATCH`** | `#D97706` | `#FBBF24` | Amber pill |
| **Severity: `HIGH`** | `#EA580C` | `#FB923C` | Orange badge |
| **Severity: `CRITICAL`** | `#DC2626` | `#F87171` | High-contrast crimson badge (`corroborated >= 2`) |
| **Severity: `NOT_SCORABLE` / Missing** | `#94A3B8` | `#64748B` | Diagonal hatch / muted slate pill (never green `0`) |

- **Tooltip Container Rule:** Renders using `--bg-surface-elevated`, `--border-strong`, `--text-primary`, tabular numerals (`font-variant-numeric: tabular-nums`), and explicitly formats `null` values as `"Not Observed / NOT_SCORABLE"` rather than `"0"`.

---

## 4. Map Styling Specification (Leaflet)

- **Tile Layer Switching:**
  - **Light Mode:** CartoDB Positron (`https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png`) with muted administrative contrast.
  - **Dark Mode:** CartoDB Dark Matter (`https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png`).
  - **Offline / Missing-Polygon Guard:** As documented in `phase8_1_artifact_inventory.md`, no local India boundary GeoJSON currently exists; until a verified canonical boundary GeoJSON is staged in Phase 8.2/8.3, Leaflet controls gracefully switch or display a synchronized State/District Choropleth Table + Bubble/Ranked Bar panel without broken map tiles or errors.
- **Choropleth Ramp (Volume & Alert Share):** 5-stop sequential Blues/Amber-Crimson ramp (`#EFF6FF → #1D4ED8` for volume; `#FEF3C7 → #DC2626` for alert share), paired with dark (`#0F172A`) or light (`#F8FAFC`) polygon stroke highlights on hover and a distinct cross-hatched muted fill (`#CBD5E1` light / `#334155` dark) for the `48` excluded insufficient-history districts.

---

## 5. Typography & Layout Density

- **Typefaces:** `Inter` / system sans for UI prose; `JetBrains Mono` / tabular sans (`tabular-nums`) for all metric tables, SHA-256 prefixes, dates (`YYYY-MM-DD`), and anomaly scores.
- **Governance Banner Slot:** Persistent compact top/footer notice reminding users that operational metrics represent event records (`production_active = false`, `NOT fraud or population-normalized demand`).
