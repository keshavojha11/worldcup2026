# WC2026 Predictions — HyperFrames Composition

A 26-second animated video log of the World Cup 2026 prediction model.

## Files

| File | Purpose |
|------|---------|
| `index.html` | HyperFrames composition (1920×1080, 26s) |
| `preview.html` | Local scrubber — open in browser to preview |
| `DESIGN.md` | Brand, palette, animation decisions |

## Local Preview

Open `preview.html` in a browser — no server needed.

- **Space** to play/pause
- **Scrubber** to seek any frame
- **Scene chips** to jump to a specific scene

## Render to MP4

```bash
npx hyperframes render index.html --output wc2026-predictions.mp4
```

Or upload the ZIP to [hyperframes.dev/create](https://hyperframes.dev/create).

## Composition at a Glance

| Scene | Time | Content |
|-------|------|---------|
| Title | 0–3s | "World Cup 2026 · Prediction Log" |
| Model | 3–7s | v1 Poisson GLM · Brier 0.498 · +21.8% vs baseline |
| France vs Ivory Coast | 7–11s | Friendly result 1-2 · MISS badge |
| Spain vs Iraq | 11–15s | Friendly result 1-1 · MISS badge |
| WC Openers | 15–19s | Mexico vs S. Africa · Korea vs Czechia |
| Stats | 19–23s | 76 predictions · 0.498 Brier · 60% accuracy |
| Outro | 23–26s | @11_ojha · all picks before kickoff |

## Model

- **v1_poisson** — Weighted Poisson GLM + Dixon-Coles τ correction
- Half-life: 2yr recency weighting · Friendlies × 0.5
- Frozen June 8, 2026 — not retuned during tournament
- Back-test: 3,343 OOS predictions (2023-01 → 2026-06), Brier 0.4980
