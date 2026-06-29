# Sport.fun track — terminal handoff (from Cowork ses10, 2026-06-12)

Paste the prompt below into Claude Code to continue.

---

Continuing the **Sport.fun player-layer track (Phase 5)** on the WC2026 project.
First run `date`, read `CLAUDE.md` and `devlog/ses10.md` to reload context, build
today's todo and confirm with me (per the standing rules).

Then pick up where the Cowork session left off — the new `sportfun/` folder has
the v0 expected-points engine and `sf_03_statsbomb_build.py` (StatsBomb pull +
Sport.fun Skill-Rating extractor; must run here because the Cowork sandbox can't
reach GitHub):

1. `pip3 install statsbombpy --break-system-packages`
2. `python3 sportfun/sf_03_statsbomb_build.py --smoke` — scores the WC2022 final
   into `sportfun/data/sr_smoke.csv`. Verify: goalscorers (Messi, Mbappé) and the
   90-min defenders on the clean-sheet side should be near the top; no
   negative-minutes or position glitches. Fix the extractor if not.
3. Full run: `python3 sportfun/sf_03_statsbomb_build.py` -> `sportfun/data/sr_player_match.csv`.
4. Build the **player-projection back-test**: project pre-match expected SR points,
   grade vs actual with Spearman rank-correlation + MAE + calibration, against
   dumb baselines (price, last-3-game form, bookmaker goalscorer odds).
   Pre-register it; park any layer that doesn't beat a documented baseline (same
   discipline as the parked v2 draw layer).
5. Then start the v1 player layer, minutes/availability first (predicted XIs) — the
   biggest fantasy lever. Keep the devlog updated as you go.

Honesty constraint already baked in: StatsBomb != Opta, "big chance" is proxied
via shot xG >= 0.30 and flagged `~`. Do NOT retune the frozen v1_poisson match model.

---

## Files in this folder
- `sf_01_player_points.py` — v0 expected-points engine (local data only).
- `sf_02_board_card.py` — renders `sf_board_card.png`.
- `sf_03_statsbomb_build.py` — RUN LOCALLY; StatsBomb -> SR points extractor.
- `sf_player_board.csv`, `sf_team_board.csv` — v0 boards.
- `sf_board_card.png` — shareable board (used in the @11_ojha launch thread).
- `data/` — created on first `sf_03_...` run (`sr_smoke.csv`, `sr_player_match.csv`).

## Tournaments available in StatsBomb open (men's intl)
WC2022 `43/106` (default, +360) · WC2018 `43/3` · Euro2024 `55/282` ·
Euro2020 `55/43` · Copa America 2024 `223/282` · AFCON2023 `1267/107`.
