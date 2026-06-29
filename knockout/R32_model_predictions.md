# Round of 32 — Frozen model predictions vs reality

Generated 2026-06-28 (group stage complete). Engine: frozen `v1_poisson` via `wc_model.FrozenModel.advance_prob` (90' Dixon-Coles grid → extra time at λ/3 → shootout = empirical coin flip). Bracket order = group winner / higher seed first, per the official FIFA schedule. Script: `26_knockout_r32.py` → `knockout/r32_predictions.csv`.

**Status: 0 of 16 played.** The first knockout match (South Africa v Canada) kicks off tonight at 19:00 UTC. These are genuine **pre-kickoff** predictions — the comparison column fills in live as the ties play out (Jun 28 – Jul 3).

---

## Predicted bracket (advance probability)

| # | Date | Tie | 90' W/D/L | Advance | Model pick | Likely score | Actual |
|---|------|-----|-----------|---------|------------|--------------|--------|
| 73 | Jun 28 | South Africa v Canada | 17/26/57 | SA 27% — **Can 73%** | Canada | 0–1 | — |
| 74 | Jun 29 | Germany v Paraguay | 54/27/18 | **Ger 71%** — Par 29% | Germany | 1–0 | — |
| 75 | Jun 29 | Netherlands v Morocco | 33/34/34 | Ned 49% — **Mor 51%** | Morocco | 0–0 | — |
| 76 | Jun 29 | Brazil v Japan | 48/29/23 | **Bra 64%** — Jpn 36% | Brazil | 1–1 | — |
| 77 | Jun 30 | France v Sweden | 65/22/14 | **Fra 78%** — Swe 22% | France | 2–0 | — |
| 78 | Jun 30 | Ivory Coast v Norway | 20/29/51 | IvC 32% — **Nor 68%** | Norway | 0–1 | — |
| 79 | Jun 30 | Mexico v Ecuador | 27/37/36 | Mex 45% — **Ecu 55%** | Ecuador | 0–0 | — |
| 80 | Jul 1 | England v DR Congo | 65/26/9 | **Eng 82%** — COD 18% | England | 1–0 | — |
| 81 | Jul 1 | USA v Bosnia & Herz. | 58/24/18 | **USA 73%** — Bih 27% | USA | 1–1 | — |
| 82 | Jul 1 | Belgium v Senegal | 44/30/26 | **Bel 60%** — Sen 40% | Belgium | 1–1 | — |
| 83 | Jul 2 | Portugal v Croatia | 48/28/23 | **Por 64%** — Cro 36% | Portugal | 1–1 | — |
| 84 | Jul 2 | Spain v Austria | 63/23/13 | **Esp 78%** — Aut 22% | Spain | 1–0 | — |
| 85 | Jul 2 | Switzerland v Algeria | 49/27/25 | **Sui 64%** — Alg 36% | Switzerland | 1–1 | — |
| 86 | Jul 3 | Argentina v Cape Verde | 82/14/3 | **Arg 93%** — Cpv 7% | Argentina | 2–0 | — |
| 87 | Jul 3 | Colombia v Ghana | 74/18/8 | **Col 87%** — Gha 13% | Colombia | 2–0 | — |
| 88 | Jul 3 | Australia v Egypt | 39/35/26 | **Aus 57%** — Egy 43% | Australia | 0–0 | — |

(90' W/D/L = home win / draw / away win over 90 minutes. Advance = full tie including extra time and penalties, so it always sums to 100%.)

---

## What the model is calling

**Three group winners it tips to go out** — the model rates strength, not group finish, so it backs three runners-up/qualifiers over the seeded side:

- **Morocco over Netherlands** (51% — a genuine coin flip; the Dutch were unconvincing and drew 2–2 with Japan).
- **Ecuador over Mexico** (55%, *despite* Mexico getting the host edge in the Azteca) — the model rates Ecuador's defence highly; this is its boldest call.
- **Norway over Ivory Coast** (68%) — Haaland's Norway is simply a stronger side on the model's numbers.

**Safe bets:** Argentina (93%), Colombia (87%), England (82%), France & Spain (78%). The model would be embarrassed if any of these go out.

**Coin-flips to watch:** Netherlands–Morocco, Mexico–Ecuador, Australia–Egypt — all within a few points, so don't read the pick as confidence.

---

## Caveat logged honestly: the Canada call

Match 73 (South Africa v Canada) is at SoFi Stadium in Inglewood, USA — a neutral venue. The frozen model grants any host nation (USA / Canada / Mexico) a home edge in knockouts, so it gives **Canada** the edge here even though Canada isn't actually playing at home. That's a known simplification in the frozen code, and I did **not** change it (the model stays frozen for the tournament).

For transparency, the neutral-venue version: Canada still favoured **65%** (vs 73% with the edge). So the host quirk only amplifies a lean the model already had — the *pick* is robust, just slightly overstated in confidence.

---

## How this gets graded

As each tie finishes I fill the `result` column in `r32_predictions.csv` and track two things:

1. **Pick accuracy** — did the team the model favoured to advance actually advance? (16 ties, binary.)
2. **Calibration** — group the 16 ties by confidence band and check the favourites advance at roughly the stated rate (e.g. the ~78–93% picks should nearly all go through; the 50–60% picks should split close to half). With only 16 ties this is suggestive, not robust — but it's the honest scoreboard.

The bigger per-match scoring (RPS/Brier vs climatology and market) continues on the full 90' results through `18_evaluate.py`, same as the group stage.
