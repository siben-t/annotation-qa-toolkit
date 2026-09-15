"""Command-line interface: run the toolkit against any labels CSV.

The point of this file is that a client can audit their own annotations without
opening a Python file. Column names are mapped on the command line, results go
to stdout for a human and to JSON for a pipeline, and `--fail-under` gives a
non-zero exit code so the check can gate a build.

    python cli.py labels.csv
    python cli.py labels.csv --level ordinal --categories compliant,borderline,violation
    python cli.py labels.csv --item-col unit --annotator-col rater --label-col verdict
    python cli.py labels.csv --json audit.json --queue review.csv --figures out/
    python cli.py labels.csv --fail-under 0.70        # exit 1 if the interval misses

Exit codes:
    0  ran, and any --fail-under threshold was met
    1  ran, but the agreement floor was not met (for CI gating)
    2  bad input -- missing file, missing columns, unusable data
"""

import argparse
import json
import os
import sys

import pandas as pd

from metrics import (
    bootstrap_ci,
    cohens_kappa,
    fleiss_kappa,
    format_ci,
    interpret_alpha,
    interpret_kappa,
    krippendorff_alpha,
    pairwise_kappa,
    percent_agreement,
)
from report import (
    category_disagreement,
    item_report,
    plot_category_consensus,
    plot_pairwise_kappa,
    review_queue,
)

EXIT_OK, EXIT_BELOW_THRESHOLD, EXIT_BAD_INPUT = 0, 1, 2


def bad_input(message: str):
    """Exit 2 with the message on stderr.

    `raise SystemExit("...")` prints to stderr but exits 1, which would
    collide with the --fail-under signal. A build that can't find its input
    should not look like a build that found low agreement.
    """
    print(message, file=sys.stderr)
    return SystemExit(EXIT_BAD_INPUT)


def load_labels(path: str, item_col: str, annotator_col: str,
                label_col: str) -> pd.DataFrame:
    """Read a CSV and normalise it to the toolkit's three columns.

    Fails loudly with the actual column names on offer, because "KeyError:
    'item_id'" is a worse message than saying which columns the file has.
    """
    if not os.path.exists(path):
        raise bad_input(f"error: no such file: {path}")

    df = pd.read_csv(path)
    wanted = {item_col: "item_id", annotator_col: "annotator", label_col: "label"}
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise bad_input(
            f"error: column(s) not found: {', '.join(missing)}\n"
            f"       file has: {', '.join(df.columns)}\n"
            f"       map them with --item-col / --annotator-col / --label-col"
        )

    df = df[list(wanted)].rename(columns=wanted)
    df = df.dropna(subset=["item_id", "annotator", "label"])
    if df.empty:
        raise bad_input("error: no usable rows after dropping blanks")

    per_item = df.groupby("item_id")["annotator"].nunique()
    if (per_item >= 2).sum() == 0:
        raise bad_input(
            "error: no item has two or more annotators, so there is no "
            "agreement to measure"
        )
    return df


def build_metrics(df, level, categories, want_ci, resamples, seed):
    """Compute every headline number once, as plain Python types."""
    out = {}

    def alpha(d):
        return krippendorff_alpha(d, level=level, categories=categories)

    out["n_items"] = int(df["item_id"].nunique())
    out["n_annotators"] = int(df["annotator"].nunique())
    out["n_labels"] = int(len(df))
    out["percent_agreement"] = float(percent_agreement(df))
    out["krippendorff_alpha"] = float(alpha(df))
    out["alpha_level"] = level
    out["alpha_interpretation"] = interpret_alpha(out["krippendorff_alpha"])

    try:
        out["fleiss_kappa"] = float(fleiss_kappa(df))
        out["fleiss_interpretation"] = interpret_kappa(out["fleiss_kappa"])
    except ValueError as exc:
        # Unbalanced panel. Not an error -- it is the reason alpha exists.
        out["fleiss_kappa"] = None
        out["fleiss_note"] = str(exc)

    if want_ci:
        ci_a = bootstrap_ci(df, alpha, n_resamples=resamples, seed=seed)
        out["alpha_ci"] = {
            "low": ci_a.low, "high": ci_a.high,
            "confidence": ci_a.confidence,
            "n_resamples": ci_a.n_resamples, "n_failed": ci_a.n_failed,
            "seed": seed,
        }
        if out["fleiss_kappa"] is not None:
            ci_k = bootstrap_ci(df, fleiss_kappa, n_resamples=resamples, seed=seed)
            out["fleiss_ci"] = {
                "low": ci_k.low, "high": ci_k.high,
                "confidence": ci_k.confidence,
                "n_resamples": ci_k.n_resamples, "n_failed": ci_k.n_failed,
                "seed": seed,
            }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="annotation-qa",
        description="Chance-corrected agreement and disagreement diagnostics "
                    "for categorical annotation data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("labels", help="CSV of labels, one row per (item, annotator)")
    p.add_argument("--item-col", default="item_id")
    p.add_argument("--annotator-col", default="annotator")
    p.add_argument("--label-col", default="label")
    p.add_argument("--level", default="nominal",
                   choices=["nominal", "ordinal", "interval"],
                   help="measurement level for Krippendorff's alpha")
    p.add_argument("--categories",
                   help="comma-separated category order, required for --level ordinal")
    p.add_argument("--no-ci", action="store_true",
                   help="skip bootstrap intervals (faster)")
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fail-under", type=float, metavar="ALPHA",
                   help="exit 1 unless the alpha interval clears this floor")
    p.add_argument("--json", metavar="PATH", help="write results as JSON")
    p.add_argument("--queue", metavar="PATH", help="write the review queue as CSV")
    p.add_argument("--queue-threshold", type=float, default=0.67)
    p.add_argument("--figures", metavar="DIR", help="write the two diagnostic plots")
    p.add_argument("--quiet", action="store_true", help="suppress the console report")
    args = p.parse_args(argv)

    categories = args.categories.split(",") if args.categories else None
    if args.level == "ordinal" and not categories:
        raise bad_input(
            "error: --level ordinal needs --categories in rank order, e.g.\n"
            "       --categories low,medium,high\n"
            "       an alphabetical guess would silently change the answer"
        )

    df = load_labels(args.labels, args.item_col, args.annotator_col, args.label_col)
    m = build_metrics(df, args.level, categories,
                      not args.no_ci, args.resamples, args.seed)

    if not args.quiet:
        print("=" * 62)
        print(f"ANNOTATION QA  |  {m['n_items']} items | "
              f"{m['n_annotators']} annotators | {m['n_labels']} labels")
        print("=" * 62)
        print(f"Percent agreement (raw):   {m['percent_agreement']:.3f}")
        if m["fleiss_kappa"] is None:
            print(f"Fleiss' kappa:             n/a -- {m['fleiss_note']}")
        else:
            print(f"Fleiss' kappa:             {m['fleiss_kappa']:.3f}  "
                  f"({m['fleiss_interpretation']})")
        print(f"Krippendorff alpha ({args.level[:3]}):  "
              f"{m['krippendorff_alpha']:.3f}  ({m['alpha_interpretation']})")

        if "alpha_ci" in m:
            ci = m["alpha_ci"]
            print(f"\n95% interval on alpha:     "
                  f"[{ci['low']:.3f}, {ci['high']:.3f}]  "
                  f"({ci['n_resamples']} resamples, seed {ci['seed']})")

        print("\nPairwise Cohen's kappa:")
        print(pairwise_kappa(df).round(3).to_string())
        print("\nConsensus by category (lowest first):")
        print(category_disagreement(df).round(3).to_string())

    queue = review_queue(df, threshold=args.queue_threshold)
    m["review_queue_size"] = int(len(queue))

    if args.queue:
        queue.to_csv(args.queue, index=False)
        if not args.quiet:
            print(f"\nWrote {len(queue)} low-consensus items to {args.queue}")

    if args.figures:
        os.makedirs(args.figures, exist_ok=True)
        plot_pairwise_kappa(df, os.path.join(args.figures, "pairwise_kappa.png"))
        plot_category_consensus(df, os.path.join(args.figures, "category_consensus.png"))
        if not args.quiet:
            print(f"Wrote 2 figures to {args.figures}")

    status = EXIT_OK
    if args.fail_under is not None:
        floor = args.fail_under
        ci = m.get("alpha_ci")
        if ci and ci["low"] == ci["low"]:          # not NaN
            # Gate on the interval, not the point estimate. A point estimate
            # above the floor with an interval crossing it has not cleared
            # anything; it has only failed to rule the failure out.
            passed = ci["low"] >= floor
            basis = f"interval low {ci['low']:.3f}"
            undecided = ci["low"] <= floor <= ci["high"]
        else:
            passed = m["krippendorff_alpha"] >= floor
            basis = f"point estimate {m['krippendorff_alpha']:.3f}"
            undecided = False
        m["fail_under"] = {"threshold": floor, "passed": bool(passed),
                           "basis": basis, "undecided": bool(undecided)}
        status = EXIT_OK if passed else EXIT_BELOW_THRESHOLD
        if not args.quiet:
            verdict = "PASS" if passed else "FAIL"
            print(f"\n[{verdict}] floor {floor:.2f} vs {basis}")
            if undecided:
                print("      the interval straddles the floor: this sample cannot")
                print("      settle the question either way. Collect more items.")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(m, f, indent=2)
        if not args.quiet:
            print(f"Wrote {args.json}")

    return status


if __name__ == "__main__":
    sys.exit(main())
