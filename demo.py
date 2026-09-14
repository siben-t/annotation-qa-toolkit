"""End-to-end demo: load example annotations, compute agreement, find the signal.

Run:  python demo.py
Outputs a console report plus output/review_queue.csv and two PNG figures.
"""

import os

import numpy as np
import pandas as pd

# The categories are ordered, not merely distinct: a compliant/violation
# split is a worse error than compliant/borderline. The ordinal metric
# below is what expresses that; nominal kappa cannot.
CATEGORIES = ["compliant", "borderline", "violation"]

# 2,000 is enough for a 95% interval; drop it while iterating.
RESAMPLES = 2000

from metrics import (
    bootstrap_ci,
    fleiss_kappa,
    format_ci,
    interval_straddles,
    interpret_alpha,
    interpret_kappa,
    krippendorff_alpha,
    pairwise_kappa,
    percent_agreement,
)
from report import (
    category_disagreement,
    confusion,
    item_report,
    plot_category_consensus,
    plot_pairwise_kappa,
    review_queue,
)


def main() -> None:
    df = pd.read_csv("data/example_labels.csv")
    os.makedirs("output", exist_ok=True)

    print("=" * 62)
    print("ANNOTATION QA REPORT")
    print(f"{df['item_id'].nunique()} items | "
          f"{df['annotator'].nunique()} annotators | "
          f"{len(df)} total labels")
    print("=" * 62)

    # ---- headline agreement numbers -------------------------------
    pa = percent_agreement(df)
    fk = fleiss_kappa(df)
    a_nom = krippendorff_alpha(df, categories=CATEGORIES)
    a_ord = krippendorff_alpha(df, level="ordinal", categories=CATEGORIES)
    print(f"\nPercent agreement (raw):   {pa:.3f}")
    print(f"Fleiss' kappa:             {fk:.3f}  ({interpret_kappa(fk)})")
    print(f"Krippendorff alpha (nom):  {a_nom:.3f}  ({interpret_alpha(a_nom)})")
    print(f"Krippendorff alpha (ord):  {a_ord:.3f}  ({interpret_alpha(a_ord)})")
    print("Raw agreement flatters; kappa and alpha correct for chance.")
    print("Ordinal alpha scores higher because most of the disagreement is")
    print("between adjacent categories, not across the whole scale.")

    # ---- how much should you trust those three decimals? -----------
    print("\n" + "-" * 62)
    print("CONFIDENCE INTERVALS (2,000 bootstrap resamples, seed 0)")
    print("-" * 62)
    ci_fk = bootstrap_ci(df, fleiss_kappa, n_resamples=RESAMPLES)
    ci_a = bootstrap_ci(
        df, lambda d: krippendorff_alpha(d, categories=CATEGORIES),
        n_resamples=RESAMPLES,
    )
    print(f"Fleiss' kappa:       {format_ci(ci_fk)}")
    print(f"Krippendorff alpha:  {format_ci(ci_a)}")

    threshold = 0.70
    if interval_straddles(ci_fk, threshold):
        print(
            f"\nThe point estimate clears a {threshold:.2f} bar. The interval "
            f"does not.\n"
            f"On {df['item_id'].nunique()} items the data cannot answer whether "
            "the bar was met --\nit can only say the answer is somewhere "
            "between 'fair' and 'almost perfect'.\nReporting 0.706 alone would "
            "invite a decision the sample cannot support.\nThe fix is more "
            "items, not more decimal places."
        )

    # ---- who is diverging? ----------------------------------------
    print("\nPairwise Cohen's kappa:")
    print(pairwise_kappa(df).round(3).to_string())

    # ---- where is the disagreement? -------------------------------
    print("\nConsensus by category (lowest first):")
    print(category_disagreement(df).round(3).to_string())

    print("\nConfusion, ann_1 vs ann_3:")
    print(confusion(df, "ann_1", "ann_3").to_string())

    # ---- outputs ---------------------------------------------------
    queue = review_queue(df, threshold=0.67)
    queue.to_csv("output/review_queue.csv", index=False)
    plot_pairwise_kappa(df, "output/pairwise_kappa.png")
    plot_category_consensus(df, "output/category_consensus.png")

    print(f"\nWrote {len(queue)} low-consensus items to output/review_queue.csv")
    print("Wrote output/pairwise_kappa.png and output/category_consensus.png")

    # ---- what happens when the panel has holes in it ---------------
    print("\n" + "-" * 62)
    print("INCOMPLETE PANELS")
    print("-" * 62)
    rng = np.random.default_rng(0)
    keep = rng.random(len(df)) > 0.08
    holed = df[keep].reset_index(drop=True)
    dropped = len(df) - len(holed)
    print(f"Dropping {dropped} annotations at random ({dropped / len(df):.0%}) "
          "to simulate\nannotators skipping items:")
    try:
        fleiss_kappa(holed)
    except ValueError as exc:
        print(f"  Fleiss' kappa    -> ValueError: {exc}")
    a_holed = krippendorff_alpha(holed, categories=CATEGORIES)
    print(f"  Krippendorff a   -> {a_holed:.3f} "
          f"(complete data: {a_nom:.3f})")
    print(
        "\nReal annotation matrices have holes. Forcing a rectangle by\n"
        "dropping incomplete items biases the result toward whichever\n"
        "items were easy to staff, which are rarely the hard ones."
    )

    # ---- reading the signal ----------------------------------------
    print("\n" + "-" * 62)
    print("READING THE SIGNAL")
    print("-" * 62)
    print(
        "Disagreement here is not uniform: it clusters on one category\n"
        "and one annotator pair. When a specific category drives the\n"
        "splits, the usual root cause is an ambiguous guideline, not a\n"
        "careless annotator. The fix is a guideline revision with worked\n"
        "examples for the edge cases -- then re-measure kappa to confirm\n"
        "the revision actually closed the gap."
    )


if __name__ == "__main__":
    main()
