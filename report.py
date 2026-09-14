"""Disagreement diagnostics: where the disagreement is, not just how much.

The aggregate kappa tells you whether you have a problem. These tools
tell you what kind of problem -- which items, which categories, which
annotator pairs. In production annotation work that distinction decides
whether the fix is retraining an annotator or rewriting a guideline.
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # render to file; no display needed
import matplotlib.pyplot as plt

from metrics import pairwise_kappa


def item_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-item majority label and consensus strength, weakest first."""
    rows = []
    for item, grp in df.groupby("item_id"):
        counts = grp["label"].value_counts()
        rows.append(
            {
                "item_id": item,
                "n_annotations": int(counts.sum()),
                "majority_label": counts.index[0],
                "majority_fraction": counts.iloc[0] / counts.sum(),
                "labels": ", ".join(f"{l} x{c}" for l, c in counts.items()),
            }
        )
    return pd.DataFrame(rows).sort_values("majority_fraction")


def review_queue(df: pd.DataFrame, threshold: float = 0.67) -> pd.DataFrame:
    """Items whose consensus falls below `threshold`.

    In a production pipeline these are the items routed to senior
    review instead of being shipped on a coin-flip majority.
    """
    rep = item_report(df)
    return rep[rep["majority_fraction"] < threshold].reset_index(drop=True)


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
    k = pairwise_kappa(df)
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
    cd = category_disagreement(df)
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
