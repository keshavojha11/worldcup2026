"""
wc_model.py — the FROZEN v1_poisson engine, factored out for reuse.

This is the SAME fit and the SAME math as 07_predict_wc.py (the official group
predictor) — identical training window, weights, home edge, and Dixon-Coles rho.
It is pulled into an importable module so 10_knockout.py and 11_simulate.py share
ONE code path instead of three copy-pasted ones (which would inevitably drift).

NOTHING here is a new modelling decision. Frozen config, do not edit:
    TRAIN_SINCE=2010-01-01, HALF_LIFE=2.0, FRIENDLY_W=0.5, MIN_MATCHES=30, RHO=-0.08

Verified identical to 07: France-vs-Iraq xG matches the devlog value (~2.78).
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest, poisson
from sklearn.linear_model import PoissonRegressor

# ---- FROZEN model config (must match 07_predict_wc.py exactly) ---------------
TRAIN_SINCE, HALF_LIFE, FRIENDLY_W, MIN_MATCHES, MAX_GOALS, RHO = \
    "2010-01-01", 2.0, 0.5, 30, 10, -0.08

# The three 2026 host nations get the home edge when they play at home.
HOST_NATIONS = {"United States", "Canada", "Mexico"}

_PENS_CACHE = {}


def pens_win_prob(shootouts_csv="shootouts.csv", verbose=False):
    """Empirical P(a given side wins a shootout).

    We test whether the FIRST SHOOTER has a real edge (the structural factor
    people claim). In shootouts.csv with first_shooter recorded, the first
    shooter wins ~53.7% — but a two-sided binomial test gives p~0.28, so we
    CANNOT reject a fair coin, and for a future match we don't even know who'll
    shoot first. So the principled, data-backed value is 0.5 for each side —
    NOT a hand-picked constant, but the empirical base rate once an unproven
    edge is discarded. If the data ever showed a real edge, this would use it.
    """
    if "p" in _PENS_CACHE:
        return _PENS_CACHE["p"]
    s = pd.read_csv(shootouts_csv)
    sub = s[s.first_shooter.notna() & (s.first_shooter != "") & s.winner.notna()]
    n = len(sub)
    wins = int((sub.winner == sub.first_shooter).sum())
    bt = binomtest(wins, n, 0.5, alternative="two-sided")
    p = 0.5 if bt.pvalue >= 0.05 else wins / n
    if verbose:
        sig = "SIGNIFICANT" if bt.pvalue < 0.05 else "NOT significant"
        print(f"  shootout base rate: first shooter won {wins}/{n} "
              f"({wins/n:.1%}), binomial p={bt.pvalue:.3f} -> {sig}; "
              f"using P(pens)={p}")
    _PENS_CACHE["p"] = p
    return p


class FrozenModel:
    """Fit once, then query lambdas / scoreline grids for any matchup."""

    def __init__(self, matches_csv="matches_played.csv", verbose=False):
        df = pd.read_csv(matches_csv, parse_dates=["date"])
        df = df[df["date"] >= TRAIN_SINCE].dropna(subset=["home_score", "away_score"]).copy()
        apps = pd.concat([df["home_team"], df["away_team"]]).value_counts()
        keep = sorted(apps[apps >= MIN_MATCHES].index)
        keepset = set(keep)
        df = df[df["home_team"].isin(keepset) & df["away_team"].isin(keepset)].copy()

        ref = df["date"].max()
        age = (ref - df["date"]).dt.days / 365.25
        w = (0.5 ** (age / HALF_LIFE)) * np.where(df["tournament"].eq("Friendly"), FRIENDLY_W, 1.0)

        home = pd.DataFrame({"goals": df["home_score"].values, "attack": df["home_team"].values,
                             "defense": df["away_team"].values,
                             "is_home": np.where(df["neutral"].values, 0, 1.0), "weight": w})
        away = pd.DataFrame({"goals": df["away_score"].values, "attack": df["away_team"].values,
                             "defense": df["home_team"].values, "is_home": 0.0, "weight": w})
        long = pd.concat([home, away], ignore_index=True)

        idx = {t: i for i, t in enumerate(keep)}
        k, n = len(keep), len(long)
        ai, di = long["attack"].map(idx).values, long["defense"].map(idx).values
        r = np.arange(n)
        atk = sparse.csr_matrix((np.ones(n), (r, ai)), shape=(n, k))
        dfn = sparse.csr_matrix((np.ones(n), (r, di)), shape=(n, k))
        ish = sparse.csr_matrix(long["is_home"].values.reshape(-1, 1))
        X = sparse.hstack([ish, atk, dfn]).tocsr()
        m = PoissonRegressor(alpha=1e-8, fit_intercept=True, solver="newton-cholesky",
                             max_iter=300, tol=1e-8)
        m.fit(X, long["goals"].values, sample_weight=long["weight"].values)

        self.b = float(m.intercept_)
        self.c = m.coef_
        self.idx = idx
        self.k = k
        self.teams = keep
        self.ref = ref
        self.home_edge = float(np.exp(self.c[0]))
        if verbose:
            print(f"fitted v1_poisson: {k} teams, ref {ref.date()}, "
                  f"home edge x{self.home_edge:.2f}, rho={RHO}")

    def has(self, *teams):
        return all(t in self.idx for t in teams)

    def lambdas(self, h, a, edge):
        """Expected goals (lh, la). `edge` in {'h','a',None} says which side, if
        any, gets the learned home advantage. Mirrors 07 exactly: for a group
        fixture pass edge='h' when not neutral, else None."""
        b, c, k, idx = self.b, self.c, self.k, self.idx
        eh = c[0] if edge == "h" else 0.0
        ea = c[0] if edge == "a" else 0.0
        lh = float(np.exp(b + eh + c[1 + idx[h]] + c[1 + k + idx[a]]))
        la = float(np.exp(b + ea + c[1 + idx[a]] + c[1 + k + idx[h]]))
        return lh, la

    def knockout_edge(self, h, a):
        """Knockouts are neutral UNLESS exactly one side is a host nation, who
        then plays 'at home'. Returns the edge side ('h'/'a'/None)."""
        hosts = {h, a} & HOST_NATIONS
        if len(hosts) != 1:
            return None
        return "h" if h in hosts else "a"

    def grid(self, lh, la, rho=RHO, max_goals=MAX_GOALS):
        """Normalized scoreline probability grid P(i home goals, j away goals).
        Pass rho=0.0 to DISABLE the Dixon-Coles low-score correction (used for
        extra time, where rho — tuned on 90' scorelines — does not apply)."""
        hp = poisson.pmf(np.arange(max_goals + 1), lh)
        ap = poisson.pmf(np.arange(max_goals + 1), la)
        g = np.outer(hp, ap)
        if rho != 0.0:
            g[0, 0] *= max(1.0 - lh * la * rho, 1e-10)
            g[0, 1] *= 1.0 + lh * rho
            g[1, 0] *= 1.0 + la * rho
            g[1, 1] *= max(1.0 - rho, 1e-10)
        return g / g.sum()

    @staticmethod
    def hda(grid):
        """(P(home win), P(draw), P(away win)) from a scoreline grid."""
        ph = float(np.tril(grid, -1).sum())
        pdr = float(np.trace(grid))
        pa = float(np.triu(grid, 1).sum())
        return ph, pdr, pa

    def advance_prob(self, h, a, breakdown=False):
        """P(h advances) for a knockout tie that cannot end in a draw:

            90'  -> Dixon-Coles grid (rho)
            ET   -> lambdas/3, NO Dixon-Coles (rho was tuned on 90' scorelines)
            pens -> empirical coin flip (see pens_win_prob)

        P(adv_h) = P(win90_h) + P(draw90)*(P(winET_h) + P(drawET)*P(pens_h)).
        Shared by 10_knockout.py and 11_simulate.py so the math lives in one
        place. Returns adv_h (float), or a dict if breakdown=True.
        """
        edge = self.knockout_edge(h, a)
        lh, la = self.lambdas(h, a, edge)
        pw90_h, pd90, pw90_a = self.hda(self.grid(lh, la, rho=RHO))
        pwET_h, pdET, pwET_a = self.hda(self.grid(lh / 3.0, la / 3.0, rho=0.0))
        pp = pens_win_prob()
        adv_h = pw90_h + pd90 * (pwET_h + pdET * pp)
        adv_a = pw90_a + pd90 * (pwET_a + pdET * (1.0 - pp))
        assert abs(adv_h + adv_a - 1.0) < 1e-9, f"advance sum {adv_h + adv_a}"
        if breakdown:
            return {"edge": edge, "lh": lh, "la": la,
                    "win90": (pw90_h, pd90, pw90_a), "et": (pwET_h, pdET, pwET_a),
                    "pens": pp, "adv": (adv_h, adv_a)}
        return adv_h
