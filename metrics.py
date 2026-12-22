"""Chance-corrected agreement metrics for categorical annotation data.

These are the standard statistics used in data-quality engineering for
AI training data. Raw percent agreement overstates reliability because
annotators agree by luck some of the time; kappa statistics correct for
that chance agreement.

Data format (long format), as a pandas DataFrame:
    item_id   : str  -- the unit being labeled
    annotator : str  -- who labeled it
    label     : str  -- the categorical label assigned

One row per (item, annotator). A rater who labeled an item twice is an error
here, never a silent choice of one of the two labels: see `repeatability` for
what repeated labels are good for.

Agreement on data with no variation is undefined, and every function returns
NaN for it. If all the labels are the same, raters who read each item and a
script that always answers "compliant" look identical, so the data says
nothing about reliability.
"""

import math
from collections import namedtuple
from itertools import combinations

import numpy as np
import pandas as pd


def _require_unique(df: pd.DataFrame) -> None:
    n = int(df.duplicated(["item_id", "annotator"]).sum())
    if n:
        first = df[df.duplicated(["item_id", "annotator"], keep=False)].iloc[0]
        raise ValueError(
            f"{n} label(s) repeat an (item, annotator) pair, e.g. "
            f"{first['item_id']} / {first['annotator']}. Keep one label per pair, "
            f"or measure the repeats with repeatability()")


def _pivot(df: pd.DataFrame) -> pd.DataFrame:
    """Reshape long-format labels into an items x annotators table."""
    _require_unique(df)
    return df.pivot(index="item_id", columns="annotator", values="label")


def _count_table(df: pd.DataFrame, categories: list = None) -> tuple:
    """(counts, categories): how many raters gave each item each label, as an
    items x categories array. Items stay in order of first appearance. Items
    with fewer than two labels carry no information about agreement and are
    left out."""
    _require_unique(df)
    df = df.dropna(subset=["label"])
    if categories is None:
        categories = sorted(df["label"].unique())
    code = {c: i for i, c in enumerate(categories)}
    items, _ = pd.factorize(df["item_id"])
    counts = np.zeros((items.max() + 1 if len(items) else 0, len(categories)))
    np.add.at(counts, (items, df["label"].map(code).to_numpy(dtype=int)), 1.0)
    return counts[counts.sum(axis=1) >= 2], list(categories)


def percent_agreement(df: pd.DataFrame) -> float:
    """Mean pairwise raw agreement across items (no chance correction).

    For each item, take every pair of annotators who labeled it and
    compute the fraction of pairs that agree; average over items.
    Useful as a baseline, but always report it alongside kappa.
    """
    counts, _ = _count_table(df)
    if not len(counts):
        return float("nan")
    m = counts.sum(axis=1)
    return float((((counts ** 2).sum(axis=1) - m) / (m * (m - 1))).mean())


def cohens_kappa(labels_a: pd.Series, labels_b: pd.Series) -> float:
    """Cohen's kappa for two annotators labeling the same items.

        kappa = (p_o - p_e) / (1 - p_e)

    p_o is the observed agreement rate. p_e is the agreement expected by
    chance, computed from each annotator's marginal label frequencies:
    if annotator A says "violation" 30% of the time and annotator B 20%,
    they will both say "violation" on the same item about 6% of the time
    by luck alone, and similarly for every other category.
    """
    mask = labels_a.notna() & labels_b.notna()
    a, b = labels_a[mask], labels_b[mask]
    if len(a) == 0:
        return float("nan")

    p_o = float((a.values == b.values).mean())

    categories = sorted(set(a) | set(b), key=str)
    freq_a = a.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    freq_b = b.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    p_e = float((freq_a * freq_b).sum())

    if p_e == 1.0:  # both always use one category: nothing to measure
        return float("nan")
    return (p_o - p_e) / (1 - p_e)


def pairwise_kappa(df: pd.DataFrame) -> pd.DataFrame:
    """Cohen's kappa for every annotator pair, as a square DataFrame.

    A single low row/column identifies *which* annotator is diverging
    from the group -- the first question any QA lead asks.
    """
    table = _pivot(df)
    annotators = list(table.columns)
    out = pd.DataFrame(
        np.eye(len(annotators)), index=annotators, columns=annotators
    )
    for a, b in combinations(annotators, 2):
        k = cohens_kappa(table[a], table[b])
        out.loc[a, b] = k
        out.loc[b, a] = k
    return out


def pairwise_ci(df: pd.DataFrame, n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0,
                weakest: int = 30) -> pd.DataFrame:
    """Cohen's kappa for the weakest pairs of annotators, with its interval, weakest first."""
    table = _pivot(df)
    found = [(cohens_kappa(table[a], table[b]), i, a, b) for i, (a, b) in enumerate(combinations(table.columns, 2))]
    out = []
    for _, _, a, b in sorted(x for x in found if x[0] == x[0])[:weakest]:
        ci = cohen_ci(table[a], table[b], n_resamples, confidence, seed)
        out.append({"pair": f"{a} & {b}", "items": int((table[a].notna() & table[b].notna()).sum()),
                    "kappa": ci.point, "low": ci.low, "high": ci.high})
    return pd.DataFrame(out, columns=["pair", "items", "kappa", "low", "high"]).set_index("pair")


def fleiss_kappa(df: pd.DataFrame) -> float:
    """Fleiss' kappa: chance-corrected agreement for 2+ annotators.

    Requires every item to be labeled by the same number of annotators.
    The function raises rather than silently dropping data, so an
    unbalanced dataset can't bias the statistic without you noticing.

    With N items, n raters per item, and n_ij = number of raters who
    assigned category j to item i:

        P_i   = (sum_j n_ij^2 - n) / (n * (n - 1))   per-item agreement
        P_bar = mean over items of P_i               observed agreement
        p_j   = sum_i n_ij / (N * n)                 category frequencies
        P_e   = sum_j p_j^2                          chance agreement
        kappa = (P_bar - P_e) / (1 - P_e)
    """
    _require_unique(df)
    counts = df.groupby(["item_id", "label"]).size().unstack(fill_value=0)
    raters_per_item = counts.sum(axis=1)

    if raters_per_item.nunique() != 1:
        raise ValueError(
            "Fleiss' kappa requires the same number of raters per item; "
            f"found {sorted(int(x) for x in raters_per_item.unique())}"
        )
    n = int(raters_per_item.iloc[0])
    if n < 2:
        raise ValueError("Need at least 2 raters per item")

    N = len(counts)
    p_i = (counts.pow(2).sum(axis=1) - n) / (n * (n - 1))
    p_bar = float(p_i.mean())
    p_j = counts.sum(axis=0) / (N * n)
    p_e = float((p_j**2).sum())

    if p_e == 1.0:
        return float("nan")
    return (p_bar - p_e) / (1 - p_e)


def interpret_kappa(kappa: float) -> str:
    """Common heuristic bands (Landis & Koch, 1977).

    These are conventions, not laws -- the kappa a task needs depends on
    what the labels are used for. Safety-critical labels warrant a
    higher bar than topical tags.
    """
    if np.isnan(kappa):
        return "undefined"
    if kappa < 0:
        return "worse than chance"
    if kappa < 0.21:
        return "slight"
    if kappa < 0.41:
        return "fair"
    if kappa < 0.61:
        return "moderate"
    if kappa < 0.81:
        return "substantial"
    return "almost perfect"


# ---------------------------------------------------------------------------
# Krippendorff's alpha
# ---------------------------------------------------------------------------
#
# Cohen's and Fleiss' kappa both assume a rectangular panel: every item
# labeled by the same annotators, or at least by the same *number* of
# them. Real annotation data is rarely rectangular -- annotators skip
# items, leave the project, or get added to a batch midway. Dropping
# incomplete items to force a rectangle throws away data and biases the
# result toward the items that were easy to staff.
#
# Krippendorff's alpha handles that directly: it works from coincidences
# rather than from a fixed panel, so items with any number of ratings
# (>= 2) contribute, and it generalizes across measurement levels via a
# distance function. For ordinal categories -- compliant < borderline <
# violation -- it also counts a compliant/violation split as a worse
# error than compliant/borderline, which nominal kappa cannot express.

_LEVELS = ("nominal", "ordinal", "interval")


def _scores(categories: list, n_c: np.ndarray, level: str):
    """Where each category sits on the measurement scale. The squared distance
    between two categories is what a disagreement between them costs.

    interval : the numbers themselves
    ordinal  : mid-ranks, so the distance is how much of the data lies between
    nominal  : None; every disagreement costs the same
    """
    if level == "interval":
        try:
            return np.array([float(c) for c in categories])
        except (TypeError, ValueError):
            raise ValueError("level 'interval' needs numeric labels, got "
                             f"{[c for c in categories if not _is_number(c)][:3]}") from None
    if level == "ordinal":
        return np.cumsum(n_c, axis=-1) - n_c / 2.0
    return None


def _is_number(x) -> bool:
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def _disagreement(counts: np.ndarray, weights: np.ndarray, categories: list,
                  level: str) -> tuple:
    """(observed, expected, n) for each row of `weights`, which says how often each
    item is counted. alpha = 1 - (n - 1) * observed / expected.

    Every item contributes its own rating pairs, weighted by 1 / (m - 1) so that
    items with many ratings don't dominate. That is Krippendorff's coincidence
    matrix, summed without building it, so a resample is one matrix product.
    """
    m = counts.sum(axis=1)
    n_c = weights @ counts                                   # resamples x categories
    n = n_c.sum(axis=1)
    x = _scores(categories, n_c, level)
    if x is None:
        observed = weights @ ((m ** 2 - (counts ** 2).sum(axis=1)) / (m - 1))
        return observed, n ** 2 - (n_c ** 2).sum(axis=1), n
    x = np.broadcast_to(x, n_c.shape)
    along = counts @ x.T                                     # items x resamples
    pairs = (along ** 2 - counts @ (x ** 2).T) / (m - 1)[:, None]
    square = (n_c * x ** 2).sum(axis=1)
    observed = 2 * (square - (weights.T * pairs).sum(axis=0))
    expected = 2 * (n * square - (n_c * x).sum(axis=1) ** 2)
    return observed, expected, n


def _alpha(observed, expected, n) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(expected > 1e-12, 1 - (n - 1) * observed / expected, np.nan)


def krippendorff_alpha(
    df: pd.DataFrame,
    level: str = "nominal",
    categories: list = None,
) -> float:
    """Krippendorff's alpha: agreement that tolerates missing annotations.

    Unlike Fleiss' kappa, this does not require a balanced panel -- items
    labeled by two annotators and items labeled by five both contribute,
    weighted appropriately. Use it whenever the annotation matrix has
    holes in it, which in practice is most of the time.

    Args:
        df: long-format labels (item_id, annotator, label).
        level: "nominal", "ordinal", or "interval". Ordinal requires
            `categories` in rank order. Interval requires numeric labels.
        categories: category order for the ordinal metric. Ignored for
            nominal; for interval the labels themselves must be numeric.

    Returns:
        alpha in (-inf, 1]. 1.0 is perfect agreement, 0.0 is the level
        expected by chance, negative means systematic disagreement --
        annotators disagreeing more than random labeling would produce.

    Interpretation convention (Krippendorff): >= 0.800 is reliable
    enough to draw conclusions from, 0.667-0.800 supports tentative
    conclusions only, below 0.667 the data is not usable as ground truth.
    Those cutoffs are for content analysis; a safety-critical labeling
    task deserves a higher bar than a topical tagging task.
    """
    counts, categories = _alpha_table(df, level, categories)
    if not len(counts):
        return float("nan")
    return float(_alpha(*_disagreement(counts, np.ones((1, len(counts))), categories, level))[0])


def _alpha_table(df: pd.DataFrame, level: str, categories: list) -> tuple:
    if level not in _LEVELS:
        raise ValueError(f"level must be one of {_LEVELS}, got {level!r}")
    if categories is not None:
        missing = set(df["label"].dropna().unique()) - set(categories)
        if missing:
            raise ValueError(
                f"labels present in the data but absent from `categories`: "
                f"{sorted(missing, key=str)}")
    return _count_table(df, categories)


def interpret_alpha(alpha: float) -> str:
    """Krippendorff's reliability bands for alpha."""
    if np.isnan(alpha):
        return "undefined"
    if alpha >= 0.80:
        return "reliable"
    if alpha >= 0.667:
        return "tentative conclusions only"
    return "not usable as ground truth"


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------
#
# A kappa of 0.71 computed on 60 items is not the same number as a kappa of
# 0.71 computed on 6,000. Reported alone, a point estimate invites a decision
# it cannot support -- "we're above 0.7, ship it" -- when the interval may
# well straddle the threshold the team just agreed on.
#
# The resampling unit here is the ITEM, not the individual annotation.
# Annotations within an item are correlated by construction: they are three
# people looking at the same thing. Resampling annotations independently
# would break that structure and produce intervals that are too narrow --
# the classic mistake when bootstrapping clustered data.
#
# The bootstrap has a blind spot, and it sits where gates are set. When few
# items are in dispute (a small sample, rare categories, high agreement) many
# resamples contain no dispute at all, and the low end comes out too high. With
# 60 items, two raters, a true alpha of 0.90 and one dominant category, the low
# end of a "95%" percentile interval was above the truth in 34% of simulated
# datasets, not 2.5%. So for alpha and Fleiss' kappa each end is the further of two
# bounds: the bootstrap's, and the one implied by exact binomial limits on how common the
# costly disputes can be, the kind that never came up included. On an ordinal or interval
# scale that second one matters most: one rater in a hundred who picks the far end costs
# more than ten who slip by a step, and most small samples hold none of those.
# validation/check.py measures both.

# `resampled_low` is the bootstrap's own low end, before the exact limits had their say.
BootstrapCI = namedtuple(
    "BootstrapCI", "point low high confidence n_resamples n_failed resampled_low",
    defaults=(None,)
)


def _index_by_item(df: pd.DataFrame):
    """Row positions for each item, so resampling is an index operation."""
    positions = {}
    for item, group in df.groupby("item_id", sort=False):
        positions[item] = df.index.get_indexer(group.index)
    row_blocks = list(positions.values())
    sizes = np.array([len(b) for b in row_blocks])
    return row_blocks, sizes


def _resample_items(df: pd.DataFrame, row_blocks: list, sizes: np.ndarray,
                    rng) -> pd.DataFrame:
    """Draw len(items) items with replacement and rebuild a long frame.

    Each drawn item gets a fresh integer id. Without that, an item drawn
    twice would collapse back into a single row block on the next pivot,
    silently shrinking the resample and biasing the interval toward zero
    variance.

    Implemented as one fancy-index rather than a per-item concat: the naive
    version spends 13 seconds on 2,000 resamples of a 60-item frame, which is
    long enough that people stop running it.
    """
    picks = rng.integers(0, len(row_blocks), size=len(row_blocks))
    rows = np.concatenate([row_blocks[p] for p in picks])
    sample = df.take(rows)
    sample = sample.assign(
        item_id=np.repeat(np.arange(len(picks)), sizes[picks])
    )
    return sample


def bootstrap_ci(
    df: pd.DataFrame,
    statistic,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapCI:
    """Percentile bootstrap interval for any metric in this module.

    Args:
        df: long-format labels (item_id, annotator, label).
        statistic: a callable taking the frame and returning a float, e.g.
            `fleiss_kappa`, or `lambda d: krippendorff_alpha(d, level="ordinal",
            categories=CATS)` for a metric that needs arguments.
        n_resamples: 2000 is enough for a 95% interval; raise it for tighter
            tail quantiles, lower it while iterating.
        confidence: interval coverage, e.g. 0.95.
        seed: fixed so a reported interval is reproducible. Always report the
            seed alongside the interval.

    Returns:
        BootstrapCI(point, low, high, confidence, n_resamples, n_failed).
        `n_failed` counts resamples where the statistic could not be computed
        -- typically a draw that happened to contain a single category. A
        large n_failed means the interval rests on fewer draws than requested,
        so it is reported rather than hidden.

    `krippendorff_alpha` and `fleiss_kappa` go to a faster routine whose low end
    also holds when few items are in dispute (see the note above), and `cohen_ci`
    is the same for a pair. Any other statistic gets the plain percentile method,
    which does not.
    """
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if statistic is krippendorff_alpha:
        return alpha_ci(df, n_resamples=n_resamples, confidence=confidence, seed=seed)
    if statistic is fleiss_kappa:
        return _kappa_ci(df, n_resamples, confidence, seed)

    df = df.reset_index(drop=True)
    row_blocks, sizes = _index_by_item(df)
    rng = np.random.default_rng(seed)

    point = float(statistic(df))

    values, failed = [], 0
    for _ in range(n_resamples):
        sample = _resample_items(df, row_blocks, sizes, rng)
        try:
            value = statistic(sample)
        except (ValueError, ZeroDivisionError, KeyError):
            failed += 1
            continue
        if value is None or np.isnan(value):
            failed += 1
            continue
        values.append(float(value))

    if not values:
        return BootstrapCI(point, float("nan"), float("nan"),
                           confidence, n_resamples, failed)

    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(values, [tail, 1.0 - tail])
    return BootstrapCI(point, float(low), float(high),
                       confidence, n_resamples, failed)


# --- alpha and kappa: the same bootstrap as weights on the count table ------

def _draws(n_items: int, n_resamples: int, seed: int, limit: int = 4_000_000):
    """How often each item is drawn in each resample, in blocks that fit in memory."""
    rng = np.random.default_rng(seed)
    block = max(1, min(n_resamples, limit // max(n_items, 1)))
    for start in range(0, n_resamples, block):
        size = min(block, n_resamples - start)
        picks = rng.integers(0, n_items, size=(size, n_items))
        weights = np.zeros((size, n_items))
        np.add.at(weights, (np.repeat(np.arange(size), n_items), picks.ravel()), 1.0)
        yield weights


def _binomial_upper(x: int, n: int, tail: float) -> float:
    """Exact (Clopper-Pearson) upper limit for a proportion: the p at which seeing
    x or fewer out of n has probability `tail`."""
    if x >= n:
        return 1.0
    i = np.arange(x + 1)
    log_choose = np.concatenate([[0.0], np.cumsum(np.log((n - i[:-1]) / (i[:-1] + 1.0)))])

    def at_most_x(p: float) -> float:
        logs = log_choose + i * math.log(p) + (n - i) * math.log1p(-p)
        top = logs.max()
        return math.exp(top) * float(np.exp(logs - top).sum())

    low, high = x / n, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if 0 < mid < 1 and at_most_x(mid) > tail else (low, mid)
    return high


def _item_costs(counts, categories, level) -> np.ndarray:
    """What each item adds to the observed disagreement."""
    n_c, m = counts.sum(axis=0), counts.sum(axis=1)
    x = _scores(categories, n_c, level)
    if x is None:
        return (m ** 2 - (counts ** 2).sum(axis=1)) / (m - 1)
    return 2 * (m * (counts @ x ** 2) - (counts @ x) ** 2) / (m - 1)


def _rare_item_limits(counts, categories, level, tail, scale=None, finite=True) -> tuple:
    """(low, high) for alpha, from exact limits on how common the costly items are.

    A bootstrap can only repeat what the sample holds. One bad item in a hundred may be five
    in a hundred, and a kind of dispute that was never seen may still be there. So for every
    level of cost, take the exact upper limit on the share of items at least that costly,
    and for the kind not seen, the limit on a count of zero, priced as one rater at the far end
    of the scale. The worst of these is the low end. The high end is the same the other way
    round: the costly items may be rarer than here.
    """
    cost, n_items = np.maximum(_item_costs(counts, categories, level), 0.0), len(counts)
    _, expected, n = (float(v[0]) for v in _disagreement(counts, np.ones((1, n_items)), categories, level))
    if expected <= 1e-12:
        return float("nan"), float("nan")
    ends = _scores(categories, counts.sum(axis=0), level) if scale is None or level != "interval" else scale
    widest = 1.0 if ends is None else float(max(ends) - min(ends)) ** 2
    share = _binomial_upper(0, n_items, tail)
    most, least = share * 2 * widest + (1 - share) * cost.mean(), cost.mean()
    levels = np.unique(np.round(cost[cost > 1e-12], 9))
    if len(levels) > 40:
        levels = np.unique(np.quantile(levels, np.linspace(0, 1, 40)))
    for at in levels:
        high = cost >= at - 1e-9
        k, rest = int(high.sum()), cost[~high].mean() if (~high).any() else 0.0
        upper, lower = _binomial_upper(k, n_items, tail), 1 - _binomial_upper(n_items - k, n_items, tail)
        most = max(most, upper * cost[high].mean() + (1 - upper) * rest)
        least = min(least, lower * cost[high].mean() + (1 - lower) * rest)
    per_item = (n - 1 if finite else n) * n_items / expected
    return 1.0 - per_item * most, 1.0 - per_item * least


def _interval(counts, categories, level, n_resamples, confidence, seed, finite=True, scale=None) -> BootstrapCI:
    def value(weights):
        observed, expected, n = _disagreement(counts, weights, categories, level)
        return _alpha(observed, expected, n + (0 if finite else 1))

    nan = float("nan")
    if not len(counts):
        return BootstrapCI(nan, nan, nan, confidence, n_resamples, n_resamples)
    point = float(value(np.ones((1, len(counts))))[0])
    if point != point:                                  # no variation: nothing to resample
        return BootstrapCI(nan, nan, nan, confidence, n_resamples, n_resamples)
    values = np.concatenate([value(w) for w in _draws(len(counts), n_resamples, seed)])
    kept = values[~np.isnan(values)]
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(kept, [tail, 1.0 - tail]) if len(kept) else (nan, nan)
    exact_low, exact_high = _rare_item_limits(counts, categories, level, tail, scale, finite)
    return BootstrapCI(point, float(np.nanmin([low, exact_low])), float(np.nanmax([high, exact_high])), confidence,
                       n_resamples, int(len(values) - len(kept)), float(low))


def alpha_ci(df: pd.DataFrame, level: str = "nominal", categories: list = None,
             n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0, scale: tuple = None) -> BootstrapCI:
    """Interval for Krippendorff's alpha, resampled by item. `n_failed` counts the
    resamples in which every label was the same, so alpha was undefined.

    scale: where an interval scale ends, for example (1, 5). The low end allows for one rater
    at the wrong end of it, which a small sample rarely shows. Without it the scale is taken
    to end where the labels (or `categories`) do. If everyone has used 4 and 5 so far, that is
    a guess, and the low end is only as good as it."""
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    counts, categories = _alpha_table(df, level, categories)
    _check_scale(scale, level, categories)
    return _interval(counts, categories, level, n_resamples, confidence, seed, scale=scale)


def _check_scale(scale, level: str, categories: list) -> None:
    if scale is None:
        return
    if level != "interval":
        raise ValueError("a scale is for level 'interval'; for 'ordinal', `categories` says where it ends")
    low, high = scale
    if not low < high:
        raise ValueError(f"the scale needs its low end first, got {low:g} to {high:g}")
    outside = [c for c in categories if not low <= float(c) <= high]
    if outside:
        raise ValueError(f"labels outside the scale {low:g} to {high:g}: {outside[:5]}")


def cohen_ci(labels_a: pd.Series, labels_b: pd.Series, n_resamples: int = 2000, confidence: float = 0.95,
             seed: int = 0) -> BootstrapCI:
    """Interval for Cohen's kappa of two annotators, from the same two bounds as alpha's: the
    bootstrap over items, and exact limits on how often the two part ways. With twenty items and
    not one split, the bootstrap alone would say 1.000 to 1.000."""
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    both = labels_a.notna().to_numpy() & labels_b.notna().to_numpy()
    nan, n = float("nan"), int(both.sum())
    at, kinds = pd.factorize(np.concatenate([labels.to_numpy(dtype=object)[both] for labels in (labels_a, labels_b)]))
    nothing = BootstrapCI(nan, nan, nan, confidence, n_resamples, n_resamples)
    if len(kinds) < 2:                                  # no item in common, or one label only
        return nothing
    pairs, times = np.unique(np.stack([at[:n], at[n:]]), axis=1, return_counts=True)
    said_a, said_b = (np.eye(len(kinds))[side] if len(kinds) <= 50 else None for side in pairs)

    def totals(weights, side, shown):                   # how often each label was used, in each resample
        if shown is not None:
            return weights @ shown
        out = np.zeros((len(weights), len(kinds)))
        np.add.at(out.T, side, weights.T)
        return out

    def value(weights):
        by_chance = (totals(weights, pairs[0], said_a) * totals(weights, pairs[1], said_b)).sum(axis=1) / n ** 2
        same = weights[:, pairs[0] == pairs[1]].sum(axis=1) / n
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(by_chance < 1 - 1e-12, (same - by_chance) / (1 - by_chance), nan), 1 - by_chance

    point, room = (float(x[0]) for x in value(times[None].astype(float)))
    if point != point:
        return nothing
    rng, block = np.random.default_rng(seed), max(1, 4_000_000 // len(times))
    values = np.concatenate([value(rng.multinomial(n, times / n, size=min(block, n_resamples - start)).astype(float))[0]
                             for start in range(0, n_resamples, block)])
    kept, tail = values[~np.isnan(values)], (1.0 - confidence) / 2.0
    low, high = np.quantile(kept, [tail, 1.0 - tail]) if len(kept) else (nan, nan)
    split = int(times[pairs[0] != pairs[1]].sum())
    exact_low = 1 - _binomial_upper(split, n, tail) / room
    exact_high = 1 - (1 - _binomial_upper(n - split, n, tail)) / room
    return BootstrapCI(point, max(-1.0, float(np.nanmin([low, exact_low]))), min(1.0, float(np.nanmax([high, exact_high]))),
                       confidence, n_resamples, int(len(values) - len(kept)), float(low))


def _kappa_ci(df, n_resamples, confidence, seed) -> BootstrapCI:
    fleiss_kappa(df)                                    # raises on an unbalanced panel
    counts, categories = _count_table(df)
    return _interval(counts, categories, "nominal", n_resamples, confidence, seed, finite=False)


# ---------------------------------------------------------------------------
# What the interval means for a decision
# ---------------------------------------------------------------------------

def verdict(ci: BootstrapCI, floor: float) -> str:
    """verified     the whole interval clears the floor
       blocked      the estimate itself is below it
       not settled  the estimate clears it and the interval does not
       undefined    there is nothing to measure"""
    if np.isnan(ci.point) or np.isnan(ci.low):
        return "undefined"
    if ci.low >= floor:
        return "verified"
    return "blocked" if ci.point < floor else "not settled"


def items_to_settle(df: pd.DataFrame, floor: float, level: str = "nominal", categories: list = None,
                    scale: tuple = None, ci: BootstrapCI = None, power: float = 0.8):
    """Roughly how many items it takes for the interval to clear `floor`, if more of them look
    like these: 0 when it already does, None when no number will, because the estimate is not
    above the floor.

    Chance shrinks with the square root of the sample, and `power` is how likely a sample of
    that size is to do the job. Room for a dispute that hasn't been seen shrinks faster, so that
    part is worked out again at each size. A very large answer is a finding: agreement that sits
    on the floor is fixed by a better rule, not by more labels. `ci` saves computing it again.
    """
    ci = ci or alpha_ci(df, level, categories, scale=scale)
    state = verdict(ci, floor)
    if state == "verified":
        return 0
    if state != "not settled" or ci.point <= floor:
        return None
    counts, categories = _alpha_table(df, level, categories)
    counts, n = counts[np.argsort(_item_costs(counts, categories, level), kind="stable")], len(counts)
    tail = (1 - ci.confidence) / 2
    reach = (_normal_quantile(1 - tail) + _normal_quantile(power)) / _normal_quantile(1 - tail)

    def clears(k: int) -> bool:                         # k items with the same mix of disputes
        like_these = counts[((np.arange(k) + 0.5) * n / k).astype(int)]
        return _rare_item_limits(like_these, categories, level, tail, scale)[0] >= floor
    by_chance = ci.low if ci.resampled_low is None or ci.resampled_low != ci.resampled_low else ci.resampled_low
    need = max(int(math.ceil(n * (reach * (ci.point - by_chance) / (ci.point - floor)) ** 2)), n + 1)
    if need > 200_000 or clears(need):
        return need
    low, high = need, 2 * need
    while high <= 200_000 and not clears(high):
        low, high = high, 2 * high
    while high - low > max(1, low // 100):
        mid = (low + high) // 2
        low, high = (low, mid) if clears(mid) else (mid, high)
    return high


def _normal_quantile(p: float) -> float:
    low, high = -10.0, 10.0
    for _ in range(80):
        mid = (low + high) / 2
        low, high = (mid, high) if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p else (low, mid)
    return high


# ---------------------------------------------------------------------------
# Where the disagreement comes from: a person or a rule
# ---------------------------------------------------------------------------

def rater_effect(df: pd.DataFrame, level: str = "nominal", categories: list = None,
                 n_resamples: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Alpha with each rater left out, and how much that gains.

    One rater out of step gives a large gain when that rater leaves. An ambiguous
    rule gives none, because the others still split. The interval on the gain is a
    paired bootstrap (the same items drawn for both alphas), widened for having
    looked at every rater. Needs three raters: with two, nobody can say which one
    is out of step.
    """
    raters = sorted(df["annotator"].unique(), key=str)
    if len(raters) < 3:
        raise ValueError("rater_effect needs at least three raters")
    _, categories = _alpha_table(df, level, categories)
    _require_unique(df)
    labels = df.dropna(subset=["label"])
    items, names = pd.factorize(labels["item_id"])
    code = labels["label"].map({c: i for i, c in enumerate(categories)}).to_numpy(dtype=int)

    def table(rows):
        counts = np.zeros((len(names), len(categories)))
        np.add.at(counts, (items[rows], code[rows]), 1.0)
        return np.where(counts.sum(axis=1, keepdims=True) >= 2, counts, 0.0)

    def alpha_of(counts, weights):
        use = counts.sum(axis=1) >= 2
        return _alpha(*_disagreement(counts[use], weights[:, use], categories, level))

    who = labels["annotator"].to_numpy()
    full = table(np.ones(len(labels), bool))
    without = {r: table(who != r) for r in raters}
    one = np.ones((1, len(names)))
    base = float(alpha_of(full, one)[0])
    gains = {r: [] for r in raters}
    for weights in _draws(len(names), n_resamples, seed):
        whole = alpha_of(full, weights)
        for r in raters:
            gains[r].append(alpha_of(without[r], weights) - whole)
    tail = 0.025 / len(raters)
    rows = []
    for r in raters:
        draws = np.concatenate(gains[r])
        draws = draws[~np.isnan(draws)]
        low, high = np.quantile(draws, [tail, 1 - tail]) if len(draws) else (np.nan, np.nan)
        alone = float(alpha_of(without[r], one)[0])
        rows.append({"rater": r, "n_labels": int((who == r).sum()), "alpha_without": alone,
                     "gain": alone - base, "gain_low": float(low), "gain_high": float(high)})
    return pd.DataFrame(rows).set_index("rater").sort_values("gain", ascending=False)


def category_alpha(df: pd.DataFrame, n_resamples: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Alpha for each category against all the others, weakest first: how reliably
    raters recognise that one category, corrected for how common it is."""
    rows = []
    for c in sorted(df["label"].dropna().unique(), key=str):
        ci = alpha_ci(df.assign(label=np.where(df["label"] == c, "this", "other")),
                      n_resamples=n_resamples, seed=seed)
        rows.append({"category": c, "n_labels": int((df["label"] == c).sum()),
                     "alpha": ci.point, "low": ci.low, "high": ci.high})
    return pd.DataFrame(rows).set_index("category").sort_values("alpha")


def repeatability(df: pd.DataFrame) -> pd.DataFrame:
    """Does each rater agree with themselves? For raters who labeled the same item
    more than once: the share of repeats that match, with alpha over the repeats.
    Two raters can't agree with each other more than each agrees with themselves."""
    d = df.assign(turn=df.groupby(["item_id", "annotator"]).cumcount())
    rows = []
    for rater, g in d.groupby("annotator"):
        turns = g.rename(columns={"annotator": "_", "turn": "annotator"})
        again = turns[turns.groupby("item_id")["annotator"].transform("size") > 1]
        if len(again):
            rows.append({"rater": rater, "n_items": int(again["item_id"].nunique()),
                         "same_label": percent_agreement(again), "alpha": krippendorff_alpha(again)})
    return pd.DataFrame(rows, columns=["rater", "n_items", "same_label", "alpha"]).set_index("rater")


def format_ci(ci: BootstrapCI, decimals: int = 3) -> str:
    """Render an interval for a report: `0.706 [0.612, 0.784]`."""
    if np.isnan(ci.low):
        return f"{ci.point:.{decimals}f} [interval unavailable]"
    return (f"{ci.point:.{decimals}f} "
            f"[{ci.low:.{decimals}f}, {ci.high:.{decimals}f}]")


def interval_straddles(ci: BootstrapCI, threshold: float) -> bool:
    """Does the interval cross a decision threshold?

    The question behind the number. If a team's bar is 0.70 and the interval
    runs 0.61 to 0.78, the data does not yet answer whether the bar was met,
    and the honest report says so instead of rounding up to a yes.
    """
    if np.isnan(ci.low):
        return True
    return ci.low <= threshold <= ci.high
