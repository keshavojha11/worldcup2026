"""
11_simulate.py — Monte Carlo the rest of the World Cup with the frozen model.

What it does (N=10,000 tournaments by default)
----------------------------------------------
1. GROUP STAGE — for every remaining fixture, sample an EXACT scoreline from the
   frozen model's Poisson/Dixon-Coles grid (not the H/D/A probs: goal difference
   and goals scored decide the table, so we must sample goals). Matches already
   played (scores filled in predictions_log.csv) are pinned to their real result.
2. STANDINGS — FIFA 2026 tiebreakers: points, then overall GD, then overall GF,
   then head-to-head (points/GD/GF among the tied teams), then a coin (drawing of
   lots). Top 2 of each of the 12 groups advance, plus the 8 best third-placed
   teams (ranked by points/GD/GF) = 32 qualifiers.
3. KNOCKOUTS — a single-elimination bracket of the 32, each tie resolved by the
   model's P(advance) (wc_model.advance_prob: 90' + ET + pens). Carried to the
   final.

Bracket assumption (stated plainly — the one place this is a model, not the
official slotting): the exact FIFA 2026 bracket fixes which group winner /
runner-up / third meets whom via a published combination table for the 8 thirds.
Rather than invent that table, we SEED the 32 by group-stage finish (the 12
winners ranked first, then the 12 runners-up, then the 8 thirds — each tier
ordered by points/GD/GF) into a standard 1-v-32 bracket tree. This respects
"stronger qualifiers are kept apart longer" without fabricating the official map.
It will slightly understate bracket-luck variance; swap in the official table
when confirmed and the rest of the engine is unchanged.

Output: sim_results.csv — per team P(qualify), P(R32), P(R16), P(QF), P(SF),
P(final), P(title). Prints the top-10 title odds. RNG seed is fixed and printed.

NOTE: the run logic lives in run_tournament() so other tools can REUSE it by
import (not copy-paste). The `__main__` path with default args reproduces the
original script's sim_results.csv byte-for-byte.
"""
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from wc_model import FrozenModel, MAX_GOALS

SEED = 20260611                      # fixed: reproducible (date-based)
W = MAX_GOALS + 1                    # scoreline grid is W x W


def run_tournament(n_sims=10_000, seed=SEED, write_csv=True, verbose=True,
                   collect_champions=False):
    """Run the Monte Carlo and return (results_df, all_teams, champions).

    Refactored from the original top-level script into a function so other
    tools (e.g. 13_fan_charts.py) can REUSE this exact machinery by import
    instead of copy-pasting it. Behaviour is unchanged: with the defaults the
    `__main__` path below produces a byte-identical sim_results.csv. The only
    additions consume NO randomness, so the RNG stream is untouched:
      * `collect_champions` appends each sim's title winner (alive[0]) — that is
        already-decided information, so the accumulated counts still match
        sim_results.csv exactly.
      * `write_csv` / `verbose` gate side effects so a caller can run silently.
    `champions` is None unless collect_champions=True.
    """
    rng = np.random.default_rng(seed)
    t0 = time.time()

    # ------------------------------------------------------------------------
    # 1. Fit the frozen model and load the schedule + any played results
    # ------------------------------------------------------------------------
    model = FrozenModel(verbose=verbose)
    fx = pd.read_csv("fixtures_upcoming.csv")

    # played WC results, if any, keyed by (date, home, away)
    log = pd.read_csv("predictions_log.csv")
    played = {}
    for _, r in log[log.model == "v1_poisson"].iterrows():
        if pd.notna(r.get("home_score")) and str(r.get("home_score")) != "":
            played[(r["date"], r["home_team"], r["away_team"])] = (int(r["home_score"]), int(r["away_score"]))

    # derive the 12 groups from the round-robin fixture graph
    adj = defaultdict(set)
    for _, r in fx.iterrows():
        adj[r.home_team].add(r.away_team)
        adj[r.away_team].add(r.home_team)
    seen, groups = set(), []
    for t in sorted(adj):
        if t in seen:
            continue
        stack, comp = [t], set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.add(x)
            stack += [y for y in adj[x] if y not in seen]
        groups.append(sorted(comp))
    groups.sort()
    assert len(groups) == 12 and all(len(g) == 4 for g in groups), "expected 12 groups of 4"
    all_teams = sorted(t for g in groups for t in g)

    # ------------------------------------------------------------------------
    # 2. Pre-sample every group fixture's scoreline for all N sims (vectorized)
    #    match_results[(home,away)] = (hg[N], ag[N]) integer goal arrays
    # ------------------------------------------------------------------------
    match_results = {}
    n_played = 0
    for _, r in fx.iterrows():
        h, a, neu = r.home_team, r.away_team, bool(r.neutral)
        key = (r["date"], h, a)
        if key in played:
            hg, ag = played[key]
            match_results[(h, a)] = (np.full(n_sims, hg), np.full(n_sims, ag))
            n_played += 1
            continue
        edge = "h" if not neu else None             # mirrors the logged group preds
        lh, la = model.lambdas(h, a, edge)
        flat = model.grid(lh, la).ravel()           # Dixon-Coles 90' grid, normalized
        flat = flat / flat.sum()
        draws = rng.choice(W * W, size=n_sims, p=flat)
        match_results[(h, a)] = (draws // W, draws % W)
    if verbose:
        print(f"sampled {len(match_results)} group fixtures "
              f"({n_played} pinned to real results, {len(match_results)-n_played} simulated)")

    # ------------------------------------------------------------------------
    # 3. Pre-compute knockout advance probabilities for every ordered team pair
    #    (cheap: ~48*47 grids, well under a second; turns the bracket into lookups)
    # ------------------------------------------------------------------------
    adv = {}
    for x in all_teams:
        for y in all_teams:
            if x != y:
                adv[(x, y)] = model.advance_prob(x, y)

    # ------------------------------------------------------------------------
    # 4. Helpers: group ranking with FIFA tiebreakers, and the seeded bracket
    # ------------------------------------------------------------------------
    def goals_for(x, y, s):
        """(x's goals, y's goals) in the x-vs-y fixture for sim s, regardless of
        which side was the scheduled home team."""
        if (x, y) in match_results:
            return match_results[(x, y)][0][s], match_results[(x, y)][1][s]
        ag, hg = match_results[(y, x)][0][s], match_results[(y, x)][1][s]
        return hg, ag

    def standings(group, s):
        """Return the 4 teams of `group` ordered 1st..4th for sim index s, with
        each team's (points, GD, GF). FIFA order: pts, GD, GF, head-to-head, lots."""
        pts = {t: 0 for t in group}
        gf = {t: 0 for t in group}
        ga = {t: 0 for t in group}
        for i in range(4):
            for j in range(i + 1, 4):
                x, y = group[i], group[j]
                xg, yg = goals_for(x, y, s)
                gf[x] += xg; ga[x] += yg; gf[y] += yg; ga[y] += xg
                if xg > yg:
                    pts[x] += 3
                elif xg < yg:
                    pts[y] += 3
                else:
                    pts[x] += 1; pts[y] += 1
        gd = {t: gf[t] - ga[t] for t in group}

        def key(t):
            return (pts[t], gd[t], gf[t])

        ordered = sorted(group, key=key, reverse=True)
        # resolve exact (pts,gd,gf) ties: head-to-head among the tied block, then lots
        i = 0
        while i < len(ordered):
            j = i + 1
            while j < len(ordered) and key(ordered[j]) == key(ordered[i]):
                j += 1
            if j - i > 1:                           # tied block ordered[i:j]
                ordered[i:j] = _break_tie(ordered[i:j], s)
            i = j
        return [(t, pts[t], gd[t], gf[t]) for t in ordered]

    def _break_tie(tied, s):
        """Head-to-head mini-table among tied teams; remaining ties drawn by lot.
        Uses only the results of matches BETWEEN the tied teams."""
        hp = {t: 0 for t in tied}
        hgf = {t: 0 for t in tied}
        hga = {t: 0 for t in tied}
        for ii in range(len(tied)):
            for jj in range(ii + 1, len(tied)):
                x, y = tied[ii], tied[jj]
                xg, yg = goals_for(x, y, s)
                hgf[x] += xg; hga[x] += yg; hgf[y] += yg; hga[y] += xg
                if xg > yg:
                    hp[x] += 3
                elif xg < yg:
                    hp[y] += 3
                else:
                    hp[x] += 1; hp[y] += 1
        hgd = {t: hgf[t] - hga[t] for t in tied}
        return sorted(tied, key=lambda t: (hp[t], hgd[t], hgf[t], rng.random()), reverse=True)

    def bracket_seed_order(n):
        """Slot order of seeds for a single-elim bracket so seed 1 and 2 can only
        meet in the final: [1,32,16,17,8,25,...]."""
        seeds = [1, 2]
        while len(seeds) < n:
            m = len(seeds) * 2
            seeds = [s for pair in ((x, m + 1 - x) for x in seeds) for s in pair]
        return seeds

    seed_order = bracket_seed_order(32)             # 1-indexed seeds in slot order

    # ------------------------------------------------------------------------
    # 5. Run the tournament N times
    # ------------------------------------------------------------------------
    rounds = ["qualify", "r32", "r16", "qf", "sf", "final", "title"]
    reached = {t: {r: 0 for r in rounds} for t in all_teams}
    champions = [] if collect_champions else None

    for s in range(n_sims):
        winners, runners, thirds = [], [], []
        for g in groups:
            table = standings(g, s)
            winners.append(table[0])
            runners.append(table[1])
            thirds.append(table[2])
        # 8 best thirds by (pts, gd, gf), lots to break ties
        thirds_sorted = sorted(thirds, key=lambda x: (x[1], x[2], x[3], rng.random()), reverse=True)
        best_thirds = thirds_sorted[:8]

        # seed: 12 winners, then 12 runners-up, then 8 thirds; each tier by (pts,gd,gf)
        tier_w = sorted(winners, key=lambda x: (x[1], x[2], x[3], rng.random()), reverse=True)
        tier_r = sorted(runners, key=lambda x: (x[1], x[2], x[3], rng.random()), reverse=True)
        tier_t = sorted(best_thirds, key=lambda x: (x[1], x[2], x[3], rng.random()), reverse=True)
        seeded = [rec[0] for rec in (tier_w + tier_r + tier_t)]   # seed 1..32 -> team
        assert len(seeded) == 32

        # everyone here reached the R32 (== qualified)
        for t in seeded:
            reached[t]["qualify"] += 1
            reached[t]["r32"] += 1

        # arrange into bracket slots and play down to the title
        alive = [seeded[sd - 1] for sd in seed_order]   # 32 teams in slot order
        for rnd in ["r16", "qf", "sf", "final", "title"]:
            nxt = []
            for k in range(0, len(alive), 2):
                x, y = alive[k], alive[k + 1]
                x_adv = adv[(x, y)]
                winner = x if rng.random() < x_adv else y
                reached[winner][rnd] += 1
                nxt.append(winner)
            alive = nxt
        assert len(alive) == 1
        if collect_champions:
            champions.append(alive[0])              # read-out only: no RNG consumed

    # ------------------------------------------------------------------------
    # 6. Aggregate, save, report
    # ------------------------------------------------------------------------
    rows = []
    for t in all_teams:
        row = {"team": t}
        for r in rounds:
            row[f"p_{r}"] = reached[t][r] / n_sims
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("p_title", ascending=False).reset_index(drop=True)
    if write_csv:
        out.to_csv("sim_results.csv", index=False)

    if verbose:
        runtime = time.time() - t0
        print(f"\nseed={seed}  sims={n_sims}  runtime={runtime:.1f}s")
        print(f"saved sim_results.csv ({len(out)} teams)\n")
        print("Top 10 title odds:")
        print(f"  {'team':<22}{'title':>7}{'final':>8}{'SF':>7}{'qualify':>9}")
        for _, r in out.head(10).iterrows():
            print(f"  {r['team']:<22}{r['p_title']:>6.1%}{r['p_final']:>8.1%}"
                  f"{r['p_sf']:>7.1%}{r['p_qualify']:>9.1%}")

    return out, all_teams, champions


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    run_tournament(n_sims=n, seed=SEED, write_csv=True, verbose=True)
