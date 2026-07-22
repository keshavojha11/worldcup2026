"""
Small smoke test for the frozen WC2026 forecasting engine.

This is intentionally narrow: it catches numerical drift in the shared
FrozenModel path without refactoring the project or re-running the full pipeline.
"""
import math
import sys

import numpy as np

from wc_model import FrozenModel


def report(name, ok, detail):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name:<56} {detail}")
    return ok


def main():
    model = FrozenModel("matches_played.csv")
    checks = []

    adv_h = model.advance_prob("Brazil", "France")
    adv_a = model.advance_prob("France", "Brazil")
    adv_sum = adv_h + adv_a
    checks.append(report(
        "advance probabilities sum to 1 (Brazil vs France)",
        math.isclose(adv_sum, 1.0, rel_tol=0.0, abs_tol=1e-9),
        f"sum = {adv_sum:.12f}",
    ))

    lh, la = model.lambdas("France", "Iraq", "h")
    checks.append(report(
        "France-vs-Iraq home lambda matches reference ~2.78",
        math.isclose(lh, 2.78, rel_tol=0.0, abs_tol=0.01),
        f"lh = {lh:.4f} (ref 2.78, tol 0.01)",
    ))

    grid = model.grid(lh, la)
    hda = model.hda(grid)
    hda_sum = sum(hda)
    has_no_nans = not np.isnan(grid).any() and not np.isnan(hda).any()
    checks.append(report(
        "no NaN probabilities",
        has_no_nans and math.isclose(hda_sum, 1.0, rel_tol=0.0, abs_tol=1e-9),
        f"H/D/A = {hda[0]:.3f}/{hda[1]:.3f}/{hda[2]:.3f}, sum {hda_sum:.9f}",
    ))

    if all(checks):
        print("ALL CHECKS PASSED")
        return 0

    print("REPRODUCIBILITY CHECK FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
