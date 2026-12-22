"""Generate the synthetic example dataset used by demo.py.

Three annotators label 40 content items as one of:
    compliant / borderline / violation

Annotator 3 is simulated with a mild systematic bias: they label many
true 'borderline' items as 'violation'. This mirrors a common real-world
pattern in annotation work — disagreement that clusters on an edge
category is usually a signal that the *guidelines* for that category are
ambiguous, not that an annotator is careless.
"""

import csv
import random

random.seed(42)

CATEGORIES = ["compliant", "borderline", "violation"]


def draw_true_label() -> str:
    """Ground-truth mix: 50% compliant, 30% borderline, 20% violation."""
    r = random.random()
    if r < 0.50:
        return "compliant"
    if r < 0.80:
        return "borderline"
    return "violation"


def annotate(truth: str, annotator: str) -> str:
    """Simulate one annotator's label given the (hidden) true label."""
    r = random.random()
    if annotator in ("ann_1", "ann_2"):
        # Reliable annotators: ~94% accurate, errors spread randomly.
        if r < 0.94:
            return truth
        return random.choice([c for c in CATEGORIES if c != truth])
    # ann_3: accurate on clear cases, drifts on 'borderline'.
    if truth == "borderline":
        if r < 0.40:
            return "borderline"
        if r < 0.92:
            return "violation"  # the systematic drift
        return "compliant"
    if r < 0.93:
        return truth
    return random.choice([c for c in CATEGORIES if c != truth])


def main(path: str = "data/example_labels.csv", n_items: int = 60) -> None:
    rows = []
    for i in range(1, n_items + 1):
        truth = draw_true_label()
        for ann in ("ann_1", "ann_2", "ann_3"):
            rows.append((f"item_{i:03d}", ann, annotate(truth, ann)))

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["item_id", "annotator", "label"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
