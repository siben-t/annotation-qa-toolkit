# annotation-qa-toolkit

Inter-annotator agreement metrics and disagreement diagnostics for
categorical annotation data — the measurement layer of AI training-data
quality work.

When multiple annotators label the same items, raw agreement numbers
flatter the data because annotators agree by luck some of the time. This
toolkit computes the chance-corrected statistics used in production
annotation pipelines (Cohen's κ, Fleiss' κ) and, more importantly,
diagnoses *where* disagreement lives: which items, which categories,
which annotator pairs. That distinction decides whether the fix is
retraining an annotator or rewriting a guideline.

## Quickstart

```bash
pip install -r requirements.txt
python make_example_data.py   # writes data/example_labels.csv
python demo.py                # console report + output/ artifacts
python -m pytest tests/ -v    # sanity checks against hand-computed values
```

Or point it straight at your own data, no code changes:

```bash
python cli.py your_labels.csv --item-col unit --annotator-col rater --label-col verdict
```

## What the demo shows

The bundled synthetic dataset simulates three annotators labeling 60
content items as `compliant / borderline / violation`, with one
annotator drifting systematically on the `borderline` category. The
report surfaces the pattern the data was built to contain:

- Fleiss' κ lands well below raw percent agreement (chance correction matters)
- Krippendorff's α agrees with κ on the complete panel, and keeps working
  when ~9% of the annotations are removed at random — the point at which Fleiss' κ
  refuses to score at all
- the pairwise κ heatmap isolates which annotator is diverging
- consensus-by-category shows the disagreement clustering on `borderline`
- the ann_1 × ann_3 confusion table shows a directional
  `borderline → violation` trade, not random noise
- the bootstrap interval on κ runs 0.567–0.822 on 60 items, so a point
  estimate of 0.706 does **not** establish that a 0.70 bar was cleared

That signature — disagreement concentrated on one edge category, one
direction — is the classic fingerprint of an ambiguous guideline rather
than a careless annotator. The demo ends with the operational read: fix
the guideline with worked examples, then re-measure.

## Files

| File | Purpose |
|---|---|
| `metrics.py` | percent agreement, Cohen's κ, pairwise κ matrix, Fleiss' κ, Krippendorff's α, bootstrap CIs |
| `report.py` | item-level consensus report, review queue, confusion tables, plots |
| `cli.py` | command-line entry point — runs on any labels CSV, JSON out, CI gating |
| `demo.py` | end-to-end run on the example data |
| `make_example_data.py` | deterministic synthetic dataset generator |
| `tests/test_metrics.py` | tests against hand-computable textbook values |
| `tests/test_cli.py` | column mapping, exit codes, ragged panels, CI gating |

## Data format

Long format, one row per (item, annotator) pair:

```csv
item_id,annotator,label
item_001,ann_1,compliant
item_001,ann_2,compliant
item_001,ann_3,borderline
```

Any categorical labeling task fits this shape — safety triage, content
policy tiers, image artifact severity, preference buckets.

## Choosing a metric

| Situation | Use |
|---|---|
| Two annotators, complete data | Cohen's κ |
| Which annotator is diverging | pairwise κ matrix |
| 3+ annotators, every item labeled the same number of times | Fleiss' κ |
| Annotators skipped items, joined late, or left | **Krippendorff's α** |
| Categories have an order (`compliant < borderline < violation`) | **α, ordinal** |
| Labels are numeric scores | **α, interval** |

Fleiss' κ raises rather than silently dropping unbalanced data, so the
failure is loud. α is the metric to reach for when the panel is ragged,
which in production it usually is:

```python
from metrics import krippendorff_alpha

krippendorff_alpha(df)                                   # nominal
krippendorff_alpha(df, level="ordinal",
                   categories=["compliant", "borderline", "violation"])
```

Interpretation follows Krippendorff's convention: α ≥ 0.800 is reliable
enough to draw conclusions from, 0.667–0.800 supports tentative
conclusions, below that the data isn't usable as ground truth. Those
cutoffs come from content analysis — a safety-critical labeling task
deserves a higher bar.

The α implementation was validated against the reference `krippendorff`
package across 300 randomized incomplete panels at all three measurement
levels, agreeing to 4.4e-16, and against Krippendorff's published
worked example (0.691 nominal / 0.811 interval). Those expected values
are hard-coded in the test suite, so the tests need no extra dependency.

## How much to trust the number

A κ of 0.706 on 60 items and a κ of 0.706 on 6,000 are not the same result,
and reporting the point estimate alone invites a decision the sample cannot
support.

```python
from metrics import bootstrap_ci, format_ci, interval_straddles, fleiss_kappa

ci = bootstrap_ci(df, fleiss_kappa)              # 2,000 resamples, seed 0
print(format_ci(ci))                             # 0.706 [0.567, 0.822]
interval_straddles(ci, 0.70)                     # True -> the bar is not settled
```

On the bundled 60-item dataset the 95% interval runs 0.567 to 0.822. The point
estimate clears a 0.70 threshold; the interval spans "fair" to "almost
perfect". The honest report says the data cannot yet answer the question, and
the fix is more items rather than more decimal places.

Two design details worth knowing:

- **Items are the resampling unit, not annotations.** Three annotators looking
  at the same item produce correlated labels. Resampling annotations
  independently breaks that structure and yields intervals that are too narrow
  — the standard mistake when bootstrapping clustered data.
- **Duplicate draws get fresh ids.** An item drawn twice must stay two items;
  otherwise it collapses on the next pivot and every resample is quietly
  smaller than the original.

This is the percentile method. For a bounded statistic near 1.0 it can be
mildly biased and BCa would be better; for deciding whether an interval is too
wide to trust, the difference doesn't matter. Report the seed with the
interval so the number is reproducible.

## Running it in CI

The interesting flag is `--fail-under`, which gates on the **interval**, not the point
estimate:

```bash
python cli.py labels.csv --level ordinal --categories low,medium,high --fail-under 0.70
```

```
[FAIL] floor 0.70 vs interval low 0.628
      the interval straddles the floor: this sample cannot
      settle the question either way. Collect more items.
```

On the bundled data the point estimate is 0.706 — above a 0.70 floor. The interval runs to
0.628, so the run fails. A point estimate above a threshold with an interval crossing it has
not cleared anything; it has only failed to rule the failure out. Gating on the point estimate
is how a dataset ships on a number it never earned.

Exit codes: `0` passed, `1` agreement floor not met, `2` bad input. Bad input is deliberately
not `1` — a build that cannot find its file should not look like a build that found low
agreement.

`--json` writes every number, including the interval and its seed, so the run is reproducible
and a pipeline can read it.

## Extending

Things this toolkit deliberately leaves open:

- per-annotator drift over time (rolling κ against the panel)
- BCa intervals, where the percentile method's bias near 1.0 actually matters
- streaming/large-panel performance — the bootstrap is O(resamples × items) and is fine
  for thousands of items, not millions

## License

MIT
