"""Chance-corrected agreement metrics for categorical annotation data.

These are the standard statistics used in data-quality engineering for
AI training data. Raw percent agreement overstates reliability because
annotators agree by luck some of the time; kappa statistics correct for
that chance agreement.

Data format (long format), as a pandas DataFrame:
    item_id   : str  -- the unit being labeled
    annotator : str  -- who labeled it
    label     : str  -- the categorical label assigned
"""

from itertools import combinations

import numpy as np
import pandas as pd


def _pivot(df: pd.DataFrame) -> pd.DataFrame:
    """Reshape long-format labels into an items x annotators table."""
    return df.pivot_table(
        index="item_id", columns="annotator", values="label", aggfunc="first"
    )


def percent_agreement(df: pd.DataFrame) -> float:
    """Mean pairwise raw agreement across items (no chance correction).

    For each item, take every pair of annotators who labeled it and
    compute the fraction of pairs that agree; average over items.
    Useful as a baseline, but always report it alongside kappa.
    """
    table = _pivot(df)
    per_item = []
    for _, row in table.iterrows():
        labels = row.dropna()
        if len(labels) < 2:
            continue
        pairs = list(combinations(labels, 2))
        per_item.append(sum(a == b for a, b in pairs) / len(pairs))
    return float(np.mean(per_item))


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

    categories = sorted(set(a) | set(b))
    freq_a = a.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    freq_b = b.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    p_e = float((freq_a * freq_b).sum())

    if p_e == 1.0:  # degenerate case: both always use one category
        return 1.0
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
        return 1.0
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


def _coincidence_matrix(table: pd.DataFrame, categories: list) -> np.ndarray:
    """Coincidence matrix o_ck over an items x annotators table.

    Each unit contributes every ordered pair of its own ratings,
    weighted by 1/(m_u - 1) so that units with many ratings do not
    dominate units with few. Units with a single rating carry no
    information about agreement and are skipped.

        o_ck = sum_u (n_uc * n_uk - [c == k] * n_uc) / (m_u - 1)
    """
    index = {c: i for i, c in enumerate(categories)}
    size = len(categories)
    o = np.zeros((size, size), dtype=float)

    for _, row in table.iterrows():
        values = row.dropna().tolist()
        m = len(values)
        if m < 2:
            continue
        counts = np.zeros(size, dtype=float)
        for v in values:
            counts[index[v]] += 1.0
        o += (np.outer(counts, counts) - np.diag(counts)) / (m - 1)

    return o


def _delta_squared(categories: list, n_c: np.ndarray, level: str) -> np.ndarray:
    """Squared-difference matrix for the chosen measurement level.

    nominal  : every disagreement costs the same
    ordinal  : cost grows with the rank distance, weighted by how much
               probability mass sits between the two categories
    interval : squared numeric difference
    """
    size = len(categories)
    d = np.zeros((size, size), dtype=float)

    if level == "nominal":
        d = 1.0 - np.eye(size)

    elif level == "interval":
        values = np.array([float(c) for c in categories], dtype=float)
        d = (values[:, None] - values[None, :]) ** 2

    elif level == "ordinal":
        # delta(c,k) = ( sum_{g=c..k} n_g - (n_c + n_k)/2 ) ** 2
        for i in range(size):
            for j in range(size):
                lo, hi = min(i, j), max(i, j)
                between = n_c[lo:hi + 1].sum()
                d[i, j] = (between - (n_c[i] + n_c[j]) / 2.0) ** 2

    return d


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
    if level not in _LEVELS:
        raise ValueError(f"level must be one of {_LEVELS}, got {level!r}")

    table = _pivot(df)

    if categories is None:
        categories = sorted(df["label"].dropna().unique())
    else:
        observed = set(df["label"].dropna().unique())
        missing = observed - set(categories)
        if missing:
            raise ValueError(
                f"labels present in the data but absent from `categories`: "
                f"{sorted(missing)}"
            )

    o = _coincidence_matrix(table, list(categories))
    n_c = o.sum(axis=1)
    n = n_c.sum()

    if n < 2:
        return float("nan")

    d = _delta_squared(list(categories), n_c, level)

    observed_disagreement = float((o * d).sum())
    expected_disagreement = float((np.outer(n_c, n_c) * d).sum())

    if expected_disagreement == 0.0:
        # Every annotation is in one category: no variance to explain.
        return 1.0

    return 1.0 - (n - 1) * observed_disagreement / expected_disagreement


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

from collections import namedtuple

BootstrapCI = namedtuple(
    "BootstrapCI", "point low high confidence n_resamples n_failed"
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

    Honest limitation: this is the percentile method. For a bounded, skewed
    statistic like kappa near 1.0 it can be mildly biased, and BCa would be
    the better choice. For the decision this actually supports -- "is my
    interval wide enough that I shouldn't trust the third decimal" -- the
    difference does not matter. When it does matter, say so rather than
    reporting a tighter number than the data earns.
    """
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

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
