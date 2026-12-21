"""Audit the toolkit the way it audits everyone else's numbers.

  1. The metrics against independent implementations, on random ragged panels.
  2. The intervals against the truth: simulate datasets whose true alpha is known and
     count how often a "95%" interval's low end lands above it. It should be 2.5%.
     A gate opens on that low end, so this is the rate of false passes.

    pip install krippendorff statsmodels scikit-learn
    python validation/check.py            about four minutes
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from metrics import _alpha, _disagreement, _draws, _interval, cohens_kappa, fleiss_kappa, krippendorff_alpha


def against_references(panels: int = 300) -> None:
    import krippendorff
    from sklearn.metrics import cohen_kappa_score
    from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss
    rng, worst = np.random.default_rng(1), {"alpha": 0.0, "fleiss": 0.0, "cohen": 0.0}
    for i in range(panels):
        k, items, raters = int(rng.integers(2, 6)), int(rng.integers(8, 60)), int(rng.integers(2, 6))
        lean = rng.integers(0, k, items)
        grid = np.where(rng.random((items, raters)) < 0.6, lean[:, None], rng.integers(0, k, (items, raters)))
        holes = rng.random((items, raters)) < 0.25
        long = pd.DataFrame([(u, r, int(grid[u, r]) + 1) for u in range(items) for r in range(raters)
                             if not holes[u, r]], columns=["item_id", "annotator", "label"])
        data = np.where(holes, np.nan, grid + 1.0).T
        for level in ("nominal", "ordinal", "interval"):
            theirs = krippendorff.alpha(reliability_data=data, level_of_measurement=level,
                                        value_domain=sorted(long["label"].unique()))
            ours = krippendorff_alpha(long, level, sorted(long["label"].unique()))
            worst["alpha"] = max(worst["alpha"], abs(ours - theirs))
        counts = np.array([[np.sum(row == c) for c in range(k)] for row in grid])
        full = pd.DataFrame([(u, r, int(grid[u, r])) for u in range(items) for r in range(raters)],
                            columns=["item_id", "annotator", "label"])
        worst["fleiss"] = max(worst["fleiss"], abs(fleiss_kappa(full) - sm_fleiss(counts)))
        worst["cohen"] = max(worst["cohen"], abs(cohens_kappa(pd.Series(grid[:, 0]), pd.Series(grid[:, 1]))
                                                 - cohen_kappa_score(grid[:, 0], grid[:, 1])))
    print(f"{panels} random panels. Largest difference from krippendorff (three levels) {worst['alpha']:.1e}, "
          f"statsmodels {worst['fleiss']:.1e}, scikit-learn {worst['cohen']:.1e}\n")


def false_passes(datasets: int = 1000, resamples: int = 400) -> None:
    print("| Items | True alpha | Categories | Plain bootstrap | This toolkit |")
    print("|---:|---:|---|---:|---:|")
    for name, mix in (("even thirds", (1 / 3, 1 / 3, 1 / 3)), ("90 / 8 / 2", (0.9, 0.08, 0.02))):
        for truth in (0.7, 0.9):
            for items in (30, 60, 100, 200):
                rng, plain, ours, used = np.random.default_rng(items), 0, 0, 0
                for i in range(datasets):
                    base = rng.choice(3, items, p=mix)
                    labels = np.where(rng.random(items)[:, None] < truth, base[:, None],
                                      rng.choice(3, (items, 2), p=mix))
                    counts = np.stack([(labels == c).sum(axis=1) for c in range(3)], axis=1).astype(float)
                    ci = _interval(counts, [0, 1, 2], "nominal", resamples, 0.95, i)
                    if ci.point != ci.point:
                        continue                    # one category only: no interval is claimed
                    draws = np.concatenate([_alpha(*_disagreement(counts, w, [0, 1, 2], "nominal"))
                                            for w in _draws(items, resamples, i)])
                    used += 1
                    plain += np.nanquantile(draws, 0.025) > truth
                    ours += ci.low > truth
                print(f"| {items} | {truth:.2f} | {name} | {plain / used:.1%} | {ours / used:.1%} |", flush=True)


if __name__ == "__main__":
    against_references()
    false_passes()
