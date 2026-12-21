"""Disagreement diagnostics: where the disagreement is, not just how much.

The aggregate kappa tells you whether you have a problem. These tools
tell you what kind of problem -- which items, which categories, which
annotator pairs. In production annotation work that distinction decides
whether the fix is retraining an annotator or rewriting a guideline.
"""

from itertools import combinations

import pandas as pd

from metrics import alpha_ci, pairwise_kappa, rater_effect

TIE = "(tie)"


def item_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-item majority label and consensus strength, weakest first.

    A split with no single leader has no majority: it is reported as "(tie)", not
    as whichever label sorts first. Items with one label have no consensus to
    measure and are left out."""
    rows = []
    for item, grp in df.groupby("item_id"):
        counts = grp["label"].value_counts()
        counts = counts.sort_index(key=lambda i: i.map(str)).sort_values(ascending=False, kind="stable")
        if counts.sum() < 2:
            continue
        tied = len(counts) > 1 and counts.iloc[0] == counts.iloc[1]
        rows.append(
            {
                "item_id": item,
                "n_annotations": int(counts.sum()),
                "majority_label": TIE if tied else counts.index[0],
                "majority_fraction": counts.iloc[0] / counts.sum(),
                "labels": ", ".join(f"{l} x{c}" for l, c in counts.items()),
            }
        )
    out = pd.DataFrame(rows, columns=["item_id", "n_annotations", "majority_label",
                                      "majority_fraction", "labels"])
    return out.sort_values("majority_fraction", kind="stable")


def disagreement_sources(df: pd.DataFrame) -> tuple:
    """(by category pair, by rater): every pair of raters who labeled the same item
    differently, counted by which two labels they gave and by who was involved."""
    table = df.pivot(index="item_id", columns="annotator", values="label")
    pairs, seen, split = {}, {}, {}
    for a, b in combinations(table.columns, 2):
        both = table[[a, b]].dropna()
        for r in (a, b):
            seen[r] = seen.get(r, 0) + len(both)
        for x, y in both[both[a] != both[b]].to_numpy():
            key = tuple(sorted((x, y), key=str))
            pairs[key] = pairs.get(key, 0) + 1
            for r in (a, b):
                split[r] = split.get(r, 0) + 1
    total = sum(pairs.values())
    by_pair = pd.DataFrame([{"labels": f"{x} / {y}", "n": n, "share": n / total}
                            for (x, y), n in sorted(pairs.items(), key=lambda kv: -kv[1])],
                           columns=["labels", "n", "share"]).set_index("labels")
    by_rater = pd.DataFrame([{"rater": r, "compared": n, "disagreed": split.get(r, 0),
                              "rate": split.get(r, 0) / n if n else float("nan")}
                             for r, n in seen.items()],
                            columns=["rater", "compared", "disagreed", "rate"]).set_index("rater")
    return by_pair, by_rater.sort_values("rate", ascending=False)


def _habit(df: pd.DataFrame, rater) -> str:
    """The commonest way one rater departs from the label the others agree on."""
    others = df[df["annotator"] != rater].groupby("item_id")["label"]
    agreed = others.agg(lambda v: v.iloc[0] if v.nunique() == 1 and len(v) > 1 else None).dropna()
    mine = df[df["annotator"] == rater].set_index("item_id")["label"]
    both = pd.concat([mine.rename("mine"), agreed.rename("theirs")], axis=1, join="inner")
    off = both[both["mine"] != both["theirs"]]
    if off.empty:
        return ""
    (mine_label, theirs), n = off.value_counts().index[0], int(off.value_counts().iloc[0])
    return f"{n} of their {len(off)} departures say '{mine_label}' where the others agree on '{theirs}'"


def diagnose(df: pd.DataFrame, level: str = "nominal", categories: list = None,
             n_resamples: int = 2000, seed: int = 0) -> dict:
    """Is it a person or a rule? {"cause": ..., "text": ...}

    one rater     leaving one rater out raises alpha, and the interval on that gain
                  is above zero
    likely rater  leaving one out raises alpha, but this sample can't settle it
    rule          nobody stands out: the raters split among themselves
    unknown       two raters: a split can't say which of them is out of step
    none          no disagreement, or nothing to measure
    """
    by_pair, _ = disagreement_sources(df)
    if by_pair.empty:
        return {"cause": "none", "text": "No two raters disagreed on any item."}
    where = f"{by_pair['share'].iloc[0]:.0%} of the disagreements are {by_pair.index[0]}"
    if df["annotator"].nunique() < 3:
        return {"cause": "unknown", "text": f"{where}. With two raters, nobody can say who is out of "
                                            "step: settle those items by hand or add a third rater."}
    ci = alpha_ci(df, level, categories, n_resamples=n_resamples, seed=seed)
    effect = rater_effect(df, level, categories, n_resamples=n_resamples, seed=seed)
    top = effect.iloc[0]
    if top["gain"] < 0.05 and not top["gain_low"] > 0:
        return {"cause": "rule", "text": f"No single rater explains it. {where}: rewrite that rule "
                                         "with worked examples, then measure again."}
    name, habit = effect.index[0], _habit(df, effect.index[0])
    text = f"Without {name}, alpha goes from {ci.point:.3f} to {top['alpha_without']:.3f}."
    text += f" {habit[0].upper()}{habit[1:]}." if habit else ""
    if top["gain_low"] > 0:
        return {"cause": "one rater", "rater": str(name),
                "text": f"{text} Go through those items with {name} before changing the rule."}
    return {"cause": "likely rater", "rater": str(name),
            "text": f"{text} This sample can't settle whether that is {name} or chance."}


def review_queue(df: pd.DataFrame, threshold: float = 0.67) -> pd.DataFrame:
    """Items whose consensus falls below `threshold`.

    In a production pipeline these are the items routed to senior
    review instead of being shipped on a coin-flip majority.
    """
    rep = item_report(df)
    return rep[rep["majority_fraction"] < threshold].reset_index(drop=True)


def _plt():
    """matplotlib, loaded only when a figure is asked for."""
    import matplotlib
    matplotlib.use("Agg")                               # render to file; no display needed
    import matplotlib.pyplot as plt
    return plt


def confusion(df: pd.DataFrame, annotator_a: str, annotator_b: str) -> pd.DataFrame:
    """Label-by-label crosstab between two annotators.

    Off-diagonal mass shows *which* categories they trade -- a
    systematic borderline->violation pattern looks very different from
    random noise, and calls for a different fix.
    """
    table = df.pivot_table(
        index="item_id", columns="annotator", values="label", aggfunc="first"
    )
    return pd.crosstab(
        table[annotator_a],
        table[annotator_b],
        rownames=[annotator_a],
        colnames=[annotator_b],
    )


def category_disagreement(df: pd.DataFrame) -> pd.DataFrame:
    """Mean consensus strength grouped by majority label.

    A category that is systematically low here is usually a guidelines
    gap: the definition is ambiguous, so reasonable annotators split.
    That is a process signal, not an annotator-performance signal.
    """
    rep = item_report(df)
    return (
        rep.groupby("majority_label")["majority_fraction"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "mean_consensus", "count": "n_items"})
        .sort_values("mean_consensus")
    )


def plot_pairwise_kappa(df: pd.DataFrame, path: str) -> None:
    """Heatmap of Cohen's kappa for every annotator pair."""
    plt, k = _plt(), pairwise_kappa(df)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(k.values, vmin=0, vmax=1, cmap="RdYlGn")
    ax.set_xticks(range(len(k)))
    ax.set_xticklabels(k.columns)
    ax.set_yticks(range(len(k)))
    ax.set_yticklabels(k.index)
    for i in range(len(k)):
        for j in range(len(k)):
            ax.text(j, i, f"{k.values[i, j]:.2f}", ha="center", va="center")
    ax.set_title("Pairwise Cohen's \u03ba")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_category_consensus(df: pd.DataFrame, path: str) -> None:
    """Bar chart of mean consensus by category."""
    plt, cd = _plt(), category_disagreement(df)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(cd.index, cd["mean_consensus"], color="#4878a8")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mean consensus (majority fraction)")
    ax.set_title("Consensus strength by category")
    for i, v in enumerate(cd["mean_consensus"]):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
