"""Audit the toolkit the way it audits everyone else's numbers.

  1. The metrics against independent implementations, on random ragged panels.
  2. The intervals against the truth: simulate datasets whose true alpha is known and
     count how often a "95%" interval's low end lands above it, and its high end below it.
     Each should be 2.5%. A gate opens on the low end, so the first is the rate of false passes.

    pip install krippendorff statsmodels scikit-learn
    python validation/check.py            about two minutes; exit 1 if anything is off
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from metrics import (_alpha, _disagreement, _draws, _interval, cohen_ci, cohens_kappa, fleiss_kappa,  # noqa: E402
                     krippendorff_alpha)


faults = []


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
    faults.extend(f"{k} differs by {v:.1e}" for k, v in worst.items() if v > 1e-9)


def shared_label(mix: tuple, alpha: float):
    """Two raters who both see the item's category this often, and otherwise each draw one from the mix."""
    def draw(rng, n: int) -> np.ndarray:
        base = rng.choice(len(mix), n, p=mix)[:, None]
        return np.where(rng.random(n)[:, None] < alpha, base, rng.choice(len(mix), (n, 2), p=mix))
    return draw


def shared_by(raters: int, mix: tuple, kappa: float):
    """The same for more raters: each sees the item's category often enough for this kappa in every pair."""
    def draw(rng, n: int) -> np.ndarray:
        base = rng.choice(len(mix), n, p=mix)[:, None]
        return np.where(rng.random((n, raters)) < kappa ** 0.5, base, rng.choice(len(mix), (n, raters), p=mix))
    return draw


def slips(raters: int, near: float = 0.10, far: float = 0.01, size: int = 5):
    """Raters on a scale who are one step off now and then, and rarely at the wrong end of it."""
    def draw(rng, n: int) -> np.ndarray:
        truth, u = rng.integers(0, size, n)[:, None], rng.random((n, raters))
        step = np.clip(truth + rng.choice([-1, 1], (n, raters)), 0, size - 1)
        end = np.where(truth < (size - 1) / 2, size - 1, 0)
        return np.where(u < far, end, np.where(u < far + near, step, truth))
    return draw


THIRDS, RARE = (1 / 3, 1 / 3, 1 / 3), (0.9, 0.08, 0.02)
SETTINGS = [  # level, raters, what the labels look like, how they are drawn, items
    ("nominal", 2, "even thirds", shared_label(THIRDS, 0.7), (60, 200)),
    ("nominal", 2, "even thirds", shared_label(THIRDS, 0.9), (60, 200)),
    ("nominal", 2, "90 / 8 / 2", shared_label(RARE, 0.9), (60, 100, 200)),
    ("ordinal", 2, "a step off 10%, far off 1%", slips(2), (60, 100, 200)),
    ("interval", 2, "a step off 10%, far off 1%", slips(2), (60, 100, 200)),
    ("interval", 3, "a step off 10%, far off 1%", slips(3), (60, 100, 200)),
]


def false_passes(datasets: int = 1000, resamples: int = 400) -> None:
    print("| Level | Raters | Labels | Items | True alpha | Plain bootstrap: low end too high | This toolkit | Its high end too low |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    for level, raters, words, draw, sizes in SETTINGS:
        def table(labels):
            return np.stack([(labels == c).sum(axis=1) for c in names], axis=1).astype(float)
        names = list(range(5 if level != "nominal" else 3))
        big = table(draw(np.random.default_rng(0), 400_000))
        truth = _alpha(*_disagreement(big, np.ones((1, len(big))), names, level))[0]
        for items in sizes:
            rng, plain, ours, over, used = np.random.default_rng(items), 0, 0, 0, 0
            for i in range(datasets):
                counts = table(draw(rng, items))
                ci = _interval(counts, names, level, resamples, 0.95, i)
                if ci.point != ci.point:
                    continue                        # one category only: no interval is claimed
                draws = np.concatenate([_alpha(*_disagreement(counts, w, names, level))
                                        for w in _draws(items, resamples, i)])
                used += 1
                plain += np.nanquantile(draws, 0.025) > truth
                ours += ci.low > truth
                over += ci.high < truth
            print(f"| {level} | {raters} | {words} | {items} | {truth:.2f} | {plain / used:.1%} | {ours / used:.1%} "
                  f"| {over / used:.1%} |", flush=True)
            if max(ours, over) > 0.045 * used:
                faults.append(f"{level}, {raters} raters, {words}, {items} items")


def kappas(datasets: int = 1000, resamples: int = 400) -> None:
    """The same for Cohen's kappa of a pair and Fleiss' kappa of three."""
    print("\n| Statistic | Labels | Items | True kappa | Plain bootstrap: low end too high | This toolkit | Its high end too low |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for mix, words in ((THIRDS, "even thirds"), (RARE, "90 / 8 / 2")):
        for name, raters in (("Cohen's kappa", 2), ("Fleiss' kappa", 3)):
            for truth in (0.7, 0.9):
                for items in (60, 200):
                    draw, rng, used, plain, ours, over = shared_by(raters, mix, truth), np.random.default_rng(items), 0, 0, 0, 0
                    for i in range(datasets):
                        labels = draw(rng, items)
                        if raters == 2:
                            ci = cohen_ci(pd.Series(labels[:, 0]), pd.Series(labels[:, 1]), resamples, 0.95, i)
                        else:
                            counts = np.stack([(labels == c).sum(axis=1) for c in range(len(mix))], axis=1).astype(float)
                            ci = _interval(counts, list(range(len(mix))), "nominal", resamples, 0.95, i, finite=False)
                        if ci.point != ci.point:
                            continue
                        used += 1
                        plain += ci.resampled_low > truth
                        ours += ci.low > truth
                        over += ci.high < truth
                    print(f"| {name} | {words} | {items} | {truth:.2f} | {plain / used:.1%} | {ours / used:.1%} "
                          f"| {over / used:.1%} |", flush=True)
                    if max(ours, over) > 0.045 * used:
                        faults.append(f"{name}, {words}, {items} items, {truth}")


if __name__ == "__main__":
    against_references()
    false_passes()
    kappas()
    sys.exit("\n" + "\n".join(faults) if faults else 0)
