# DESIGN.md — WC2026 Predictions Composition

## Brand Identity

**Project:** World Cup 2026 public prediction log  
**Author:** @11_ojha — data/AI researcher, football lover  
**Tone:** honest, calm, rigorous. Data leads. Misses are owned as openly as hits.

---

## Palette

| Token        | Hex       | Usage                          |
|--------------|-----------|-------------------------------|
| `--bg`       | `#07090f` | Stage background               |
| `--surface`  | `#0d1220` | Card backgrounds               |
| `--green`    | `#00e676` | Positive accent, @handle, bars |
| `--green-glow`| `rgba(0,230,118,0.10)` | Radial scene glows  |
| `--gold`     | `#ffd740` | Scores, key numbers            |
| `--blue`     | `#42a5f5` | Home probability, model accent |
| `--amber`    | `#ffab40` | Draw probability               |
| `--red`      | `#ff4444` | Away probability, MISS badge   |
| `--dim`      | `#546e7a` | Labels, metadata               |
| `--text`     | `#e8eaf0` | Body copy                      |

---

## Typography

- **Headlines:** System UI / Segoe UI, weight 900, uppercase for labels
- **Body:** System UI, weight 600–700
- **Numbers:** weight 900, `font-variant-numeric: tabular-nums`
- Minimum 60px for headlines at 1920×1080

---

## Composition Structure

| # | Scene | Start | End | Content |
|---|-------|-------|-----|---------|
| 1 | Title | 0s | 3s | Trophy + "World Cup 2026 · Prediction Log" |
| 2 | Model | 3s | 7s | v1 Poisson GLM card + Brier score |
| 3 | France vs CIV | 7s | 11s | Friendly result + prob bars + MISS badge |
| 4 | Spain vs Iraq | 11s | 15s | Friendly result + prob bars + MISS badge |
| 5 | WC Openers | 15s | 19s | Two matchday-1 prediction cards |
| 6 | Stats | 19s | 23s | 76 predictions / 0.498 Brier / 60% accuracy |
| 7 | Outro | 23s | 26s | "All picks before kickoff" · @11_ojha |

---

## Animation Principles

- **Ease variety:** `power4.out` for big titles, `back.out(1.6)` for pops, `expo.out` for sweeps, `sine.inOut` for drifts
- **Stagger offset:** 0.1–0.2s between related elements
- **Bar fills:** `power2.out` — snappy, reads quickly
- **Badge pop:** `back.out(1.8)` — intentional overshooting emphasis
- **Float loops:** `yoyo: true, repeat: 1` — finite, deterministic

---

## Data Notes (for future update passes)

- **Scene 3/4 (Friendlies):** v0 Brier 1.523, v1 Brier 1.536 — both worse than random on 2 noisy matches. Expected; back-test on 3,343 matches shows good calibration.
- **Scene 6 numbers:** Brier 0.498 is the walk-forward back-test result from `05_backtest.py`, not a cherry-picked score.
- When WC results come in, update scene 3/4 result overlays and add result scenes post-scene 5.
