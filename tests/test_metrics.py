"""Sanity tests for the agreement metrics.

Each test checks against a value you can compute by hand, so the test
file doubles as worked examples of the math.
Run:  python -m pytest tests/ -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from metrics import (
    _index_by_item,
    _resample_items,
    bootstrap_ci,
    cohen_ci,
    cohens_kappa,
    fleiss_kappa,
    format_ci,
    interpret_alpha,
    interval_straddles,
    krippendorff_alpha,
    pairwise_ci,
    percent_agreement,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def long_format(label_lists: dict) -> pd.DataFrame:
    """Build a long-format frame from {annotator: [labels...]}."""
    rows = []
    n = len(next(iter(label_lists.values())))
    for ann, labels in label_lists.items():
        assert len(labels) == n
        for i, label in enumerate(labels):
            rows.append({"item_id": f"item_{i:03d}", "annotator": ann, "label": label})
    return pd.DataFrame(rows)


def test_perfect_agreement():
    labels = ["a", "b", "c", "a", "b"] * 4
    df = long_format({"ann_1": labels, "ann_2": labels, "ann_3": labels})
    assert percent_agreement(df) == 1.0
    assert fleiss_kappa(df) == pytest.approx(1.0)
    table = df.pivot_table(index="item_id", columns="annotator",
                           values="label", aggfunc="first")
    assert cohens_kappa(table["ann_1"], table["ann_2"]) == pytest.approx(1.0)


def test_textbook_cohens_kappa():
    """Classic 2x2 example: contingency [[20, 5], [10, 15]].

    p_o = 35/50 = 0.70
    A marginals: yes 0.5 / no 0.5;  B marginals: yes 0.6 / no 0.4
    p_e = 0.5*0.6 + 0.5*0.4 = 0.50
    kappa = (0.70 - 0.50) / (1 - 0.50) = 0.40
    """
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    series_a = pd.Series(a, index=[f"item_{i:03d}" for i in range(50)])
    series_b = pd.Series(b, index=[f"item_{i:03d}" for i in range(50)])
    assert cohens_kappa(series_a, series_b) == pytest.approx(0.40)


def test_systematic_disagreement_is_negative():
    """Two annotators who always pick opposite labels score below chance."""
    a = ["yes", "no"] * 10
    b = ["no", "yes"] * 10
    series_a = pd.Series(a, index=[f"item_{i:03d}" for i in range(20)])
    series_b = pd.Series(b, index=[f"item_{i:03d}" for i in range(20)])
    assert cohens_kappa(series_a, series_b) < 0


def test_fleiss_requires_equal_raters():
    df = long_format({"ann_1": ["a", "b"], "ann_2": ["a", "b"]})
    # drop one annotation to unbalance the panel
    df = df.iloc[:-1]
    with pytest.raises(ValueError):
        fleiss_kappa(df)


# ---------------------------------------------------------------------------
# Krippendorff's alpha
#
# The expected values below were cross-checked against the reference
# `krippendorff` package (300 randomized panels with missing data, across
# all three measurement levels, agreeing to 4.4e-16). The tests hard-code
# the results so the suite stays dependency-free.
# ---------------------------------------------------------------------------


def sparse_long(rows: list) -> pd.DataFrame:
    """Build long format from [(item, annotator, label), ...], skipping None."""
    return pd.DataFrame(
        [{"item_id": i, "annotator": a, "label": l}
         for i, a, l in rows if l is not None]
    )


def test_alpha_hand_computed():
    """Four units, two annotators, one disagreement. Worked by hand:

    Coincidence matrix over labels (a, b), each unit weighted 1/(m-1) = 1:
        u1 (a,a) -> [[2,0],[0,0]]
        u2 (a,a) -> [[2,0],[0,0]]
        u3 (b,b) -> [[0,0],[0,2]]
        u4 (a,b) -> [[0,1],[1,0]]
        o = [[4,1],[1,2]],  n_a = 5, n_b = 3, n = 8

    Nominal delta is 1 off the diagonal, so:
        observed  = o_ab + o_ba = 2
        expected  = n_a*n_b + n_b*n_a = 30
        alpha     = 1 - (n-1) * 2 / 30 = 1 - 14/30 = 0.533333
    """
    df = sparse_long([
        ("u1", "x", "a"), ("u1", "y", "a"),
        ("u2", "x", "a"), ("u2", "y", "a"),
        ("u3", "x", "b"), ("u3", "y", "b"),
        ("u4", "x", "a"), ("u4", "y", "b"),
    ])
    assert krippendorff_alpha(df) == pytest.approx(8 / 15)  # 0.533333...


def test_alpha_published_example():
    """Krippendorff's canonical 3-observer / 15-unit example.

    Published values: 0.691 nominal, 0.811 interval. This is the example
    used to validate implementations of the statistic, and it is heavily
    incomplete -- 21 of 45 cells are missing -- which is the whole point.
    """
    raw = {
        "obs_1": [None, None, None, None, None, "3", "4", "1", "2", "1", "1", "3", "3", None, "3"],
        "obs_2": ["1", None, "2", "1", "3", "3", "4", "3", None, None, None, None, None, None, None],
        "obs_3": [None, None, "2", "1", "3", "4", "4", None, "2", "1", "1", "3", "3", None, "4"],
    }
    rows = [(f"u{i:02d}", ann, lab)
            for ann, labels in raw.items()
            for i, lab in enumerate(labels)]
    df = sparse_long(rows)
    cats = ["1", "2", "3", "4"]

    assert krippendorff_alpha(df, categories=cats) == pytest.approx(0.691358, abs=1e-6)
    assert krippendorff_alpha(df, level="interval", categories=cats) == pytest.approx(0.810845, abs=1e-6)
    assert krippendorff_alpha(df, level="ordinal", categories=cats) == pytest.approx(0.806721, abs=1e-6)


def test_alpha_handles_missing_where_fleiss_cannot():
    """The reason this metric is here at all.

    Same dataset, one annotation removed. Fleiss' kappa refuses to score
    an unbalanced panel; alpha scores it.
    """
    labels = ["a", "b", "c", "a", "b", "c", "a", "b"]
    df = long_format({"ann_1": labels, "ann_2": labels, "ann_3": labels})
    complete = krippendorff_alpha(df)
    assert complete == pytest.approx(1.0)

    holed = df.drop(df.index[3]).reset_index(drop=True)
    with pytest.raises(ValueError):
        fleiss_kappa(holed)
    assert krippendorff_alpha(holed) == pytest.approx(1.0)


def test_alpha_perfect_and_systematic_disagreement():
    labels = ["a", "b", "c"] * 5
    df = long_format({"ann_1": labels, "ann_2": labels})
    assert krippendorff_alpha(df) == pytest.approx(1.0)

    flipped = ["b", "a", "b", "a"] * 3
    straight = ["a", "b", "a", "b"] * 3
    df2 = long_format({"ann_1": straight, "ann_2": flipped})
    assert krippendorff_alpha(df2) < 0


def test_ordinal_penalises_distant_disagreement():
    """Two panels with the same *count* of disagreements.

    Nominal treats them identically. Ordinal does not: confusing
    `low` with `high` is a worse error than confusing `low` with `mid`,
    and the ordinal metric is what expresses that.
    """
    cats = ["low", "mid", "high"]
    adjacent = sparse_long([
        ("u1", "x", "low"), ("u1", "y", "mid"),
        ("u2", "x", "mid"), ("u2", "y", "mid"),
        ("u3", "x", "high"), ("u3", "y", "high"),
        ("u4", "x", "low"), ("u4", "y", "low"),
    ])
    distant = sparse_long([
        ("u1", "x", "low"), ("u1", "y", "high"),
        ("u2", "x", "mid"), ("u2", "y", "mid"),
        ("u3", "x", "high"), ("u3", "y", "high"),
        ("u4", "x", "low"), ("u4", "y", "low"),
    ])
    nominal_adj = krippendorff_alpha(adjacent, categories=cats)
    nominal_dist = krippendorff_alpha(distant, categories=cats)
    ordinal_adj = krippendorff_alpha(adjacent, level="ordinal", categories=cats)
    ordinal_dist = krippendorff_alpha(distant, level="ordinal", categories=cats)

    assert nominal_adj == pytest.approx(nominal_dist)
    assert ordinal_dist < ordinal_adj


def test_alpha_rejects_bad_input():
    df = long_format({"ann_1": ["a", "b"], "ann_2": ["a", "b"]})
    with pytest.raises(ValueError):
        krippendorff_alpha(df, level="cardinal")
    with pytest.raises(ValueError):
        krippendorff_alpha(df, categories=["a"])  # "b" missing from the domain


def test_interpret_alpha_bands():
    assert interpret_alpha(0.85) == "reliable"
    assert interpret_alpha(0.70) == "tentative conclusions only"
    assert interpret_alpha(0.40) == "not usable as ground truth"
    assert interpret_alpha(float("nan")) == "undefined"


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
#
# Small n_resamples throughout: these test the machinery, not the precision
# of any particular interval.
# ---------------------------------------------------------------------------


def drifting_panel(n_items: int, seed: int = 0) -> pd.DataFrame:
    """Three annotators, three categories, one drifting on the middle one."""
    rng = np.random.default_rng(seed)
    cats = ["low", "mid", "high"]
    rows = []
    for i in range(n_items):
        truth = cats[rng.integers(0, 3)]
        for ann in ("ann_1", "ann_2", "ann_3"):
            label = truth
            if ann == "ann_3" and truth == "mid" and rng.random() < 0.6:
                label = "high"          # systematic drift
            elif rng.random() < 0.08:
                label = cats[rng.integers(0, 3)]   # ordinary noise
            rows.append({"item_id": f"item_{i:04d}",
                         "annotator": ann, "label": label})
    return pd.DataFrame(rows)


def test_resample_preserves_shape_and_does_not_collapse_duplicates():
    """The bug this guards: an item drawn twice must stay two items.

    If duplicate draws collapsed on the pivot, every resample would be
    smaller than the original and the interval would come out too narrow.
    """
    df = drifting_panel(30)
    blocks, sizes = _index_by_item(df.reset_index(drop=True))
    rng = np.random.default_rng(0)
    sample = _resample_items(df.reset_index(drop=True), blocks, sizes, rng)

    assert len(sample) == len(df)
    assert sample["item_id"].nunique() == df["item_id"].nunique()
    # a balanced panel stays balanced, so Fleiss' kappa still applies
    assert not np.isnan(fleiss_kappa(sample))


def test_ci_brackets_the_point_estimate():
    df = drifting_panel(60)
    ci = bootstrap_ci(df, fleiss_kappa, n_resamples=200, seed=1)
    assert ci.low <= ci.point <= ci.high
    assert ci.n_failed == 0


def test_ci_is_reproducible_from_the_seed():
    df = drifting_panel(40)
    first = bootstrap_ci(df, fleiss_kappa, n_resamples=150, seed=42)
    second = bootstrap_ci(df, fleiss_kappa, n_resamples=150, seed=42)
    assert first == second

    different = bootstrap_ci(df, fleiss_kappa, n_resamples=150, seed=43)
    assert different.resampled_low != first.resampled_low


def test_more_items_narrow_the_interval():
    """The whole reason the feature exists: n drives the width."""
    small = bootstrap_ci(drifting_panel(25, seed=3), fleiss_kappa,
                         n_resamples=250, seed=1)
    large = bootstrap_ci(drifting_panel(400, seed=3), fleiss_kappa,
                         n_resamples=250, seed=1)
    assert (large.high - large.low) < (small.high - small.low) / 2


def test_perfect_agreement_on_a_few_items_is_not_certainty():
    """No dispute in 12 items doesn't rule disputes out. The low end stays below 1
    and closes in as the sample grows."""
    def low(n):
        rows = [(f"i{i}", a, "yes" if i % 2 else "no") for i in range(n) for a in ("a1", "a2", "a3")]
        ci = bootstrap_ci(pd.DataFrame(rows, columns=["item_id", "annotator", "label"]),
                          krippendorff_alpha, n_resamples=200)
        assert ci.point == pytest.approx(1.0) and ci.high == pytest.approx(1.0)
        return ci.low
    assert low(12) < 0.75 < low(60) < low(600) < 1.0


def test_ci_works_for_alpha_with_arguments():
    df = drifting_panel(50)
    cats = ["low", "mid", "high"]
    ci = bootstrap_ci(
        df, lambda d: krippendorff_alpha(d, level="ordinal", categories=cats),
        n_resamples=150, seed=2,
    )
    assert ci.low <= ci.point <= ci.high


def test_interval_straddles_a_threshold():
    df = drifting_panel(30)
    ci = bootstrap_ci(df, fleiss_kappa, n_resamples=200, seed=5)
    assert interval_straddles(ci, ci.point) is True
    assert interval_straddles(ci, ci.high + 0.05) is False
    assert interval_straddles(ci, ci.low - 0.05) is False


def test_format_ci_shape():
    df = drifting_panel(20)
    text = format_ci(bootstrap_ci(df, fleiss_kappa, n_resamples=100, seed=0))
    assert text.count(".") == 3 and text.startswith("0.")
    assert "[" in text and "," in text and text.endswith("]")


def test_bad_confidence_is_rejected():
    df = drifting_panel(10)
    with pytest.raises(ValueError):
        bootstrap_ci(df, fleiss_kappa, confidence=1.5, n_resamples=10)


# --- the interval on Cohen's kappa ---------------------------------------------------------------

def test_the_interval_on_a_pair_is_around_its_kappa():
    df = pd.read_csv(os.path.join(ROOT, "data", "example_labels.csv"))
    wide = df.pivot(index="item_id", columns="annotator", values="label")
    pairs = pairwise_ci(df)
    assert list(pairs["kappa"]) == sorted(pairs["kappa"]) and len(pairs) == 3
    for pair, r in pairs.iterrows():
        a, b = pair.split(" & ")
        assert r["kappa"] == pytest.approx(cohens_kappa(wide[a], wide[b])) and r["low"] < r["kappa"] < r["high"]
    assert cohen_ci(wide["ann_1"], wide["ann_2"]) == cohen_ci(wide["ann_1"], wide["ann_2"])


def test_twenty_items_without_a_split_are_not_certainty():
    a = pd.Series(["x", "y"] * 10)
    ci = cohen_ci(a, a.copy())
    assert (ci.point, ci.high, ci.resampled_low) == (1.0, 1.0, 1.0) and 0.5 < ci.low < 0.75


def test_a_pair_with_nothing_to_measure_has_no_interval():
    same, blank = pd.Series(["x"] * 20), pd.Series([None] * 20)
    for a, b in ((same, same), (same, blank), (blank, blank)):
        ci = cohen_ci(a, b)
        assert np.isnan(ci.point) and np.isnan(ci.low) and np.isnan(ci.high)


def test_many_kinds_of_label_give_the_same_interval_as_few():
    """Beyond 50 kinds the sums are done another way. Sixty kinds seen once each hardly matter."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 3000)
    b = np.where(rng.random(3000) < 0.7, a, rng.integers(0, 3, 3000))
    few, many = cohen_ci(pd.Series(a), pd.Series(b)), None
    extra = np.arange(100, 160)
    many = cohen_ci(pd.Series(np.concatenate([a, extra])), pd.Series(np.concatenate([b, extra])))
    assert many.low == pytest.approx(few.low, abs=0.02) and many.high == pytest.approx(few.high, abs=0.02)
