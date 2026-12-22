# annotation-qa-toolkit

[![tests](https://github.com/siben-t/annotation-qa-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/siben-t/annotation-qa-toolkit/actions/workflows/tests.yml)

Inter-annotator agreement metrics and disagreement diagnostics for
categorical annotation data — the measurement layer of AI training-data
quality work.

When multiple annotators label the same items, raw agreement numbers
flatter the data because annotators agree by luck some of the time. This
toolkit computes the chance-corrected statistics used in production
annotation pipelines (Cohen's κ, Fleiss' κ, Krippendorff's α) and then
answers the three questions that decide what happens next:

- **Can this number carry the decision?** Every estimate has an interval, and
  the gate opens only when the whole interval clears the floor.
- **Would more labels help?** It says how many items would settle the question,
  or that no number will.
- **Is it a person or a rule?** It says whether one rater is out of step or the
  guideline is.

## Quickstart

```bash
pip install -r requirements.txt
python make_example_data.py   # writes data/example_labels.csv
python demo.py                # console report + output/ artifacts
python -m pytest tests/ -q    # 85 tests
```

Or point it straight at your own data, no code changes:

```bash
python cli.py your_labels.csv --item-col unit --annotator-col rater --label-col verdict
```

It reads `.csv`, `.tsv`, `.jsonl` and `.json`, in UTF-8 or as Excel and PowerShell write
them. Labels are read as text, so a category called "None" or "N/A" is a category and not a
blank. Whatever is left out or set aside is counted and printed. A row whose cells have moved, or
a quote that never closes, is an error.

## What the demo shows

The bundled synthetic dataset simulates three annotators labeling 60
content items as `compliant / borderline / violation`, with one
annotator drifting systematically on the `borderline` category. The
report surfaces the pattern the data was built to contain:

- Fleiss' κ lands well below raw percent agreement (chance correction matters)
- Krippendorff's α agrees with κ on the complete panel, and keeps working
  when ~9% of the annotations are removed at random — the point at which Fleiss' κ
  refuses to score at all
- pairwise κ, with an interval for each pair, isolates which annotator is diverging
- consensus-by-category shows the disagreement clustering on `borderline`
- the ann_1 × ann_3 confusion table shows a directional
  `borderline → violation` trade, not random noise
- the interval on α runs 0.565–0.824 on 60 items, so a point estimate of
  0.707 does **not** establish that a 0.70 bar was cleared

`python cli.py data/example_labels.csv --fail-under 0.70` puts the same file to a gate, and
ends with the read a QA lead needs:

```
A person or a rule?  Without ann_3, alpha goes from 0.707 to 0.815. 7 of their 9 departures
say 'violation' where the others agree on 'borderline'. This sample can't settle whether
that is ann_3 or chance.

[FAIL] floor 0.70: NOT SETTLED (interval low 0.565)
      The estimate sits on the floor. Settling it would take 43,759 items or so, which
      says fix the rule, not collect more labels.
```

## Files

| File | Purpose |
|---|---|
| `metrics.py` | percent agreement, Cohen's κ, pairwise κ matrix, Fleiss' κ, Krippendorff's α; intervals (`alpha_ci`, `cohen_ci`, `pairwise_ci`), `verdict`, `items_to_settle`, `rater_effect`, `category_alpha`, `repeatability` |
| `report.py` | `diagnose` (a person or a rule), `disagreement_sources`, item-level consensus, review queue, confusion tables, plots |
| `cli.py` | command-line entry point — runs on any labels CSV, JSON out, CI gating |
| `demo.py` | end-to-end run on the example data |
| `make_example_data.py` | deterministic synthetic dataset generator |
| `tests/test_metrics.py` | tests against hand-computable textbook values |
| `tests/test_cli.py` | column mapping, exit codes, ragged panels, CI gating |
| `tests/test_gate_safety.py` | the gate can't open on an empty, constant or shifted file, or on an estimate alone; α against a second implementation |
| `validation/check.py` | the metrics against three other packages, and the intervals against simulated truth |
| `action.yml` | the gate as a GitHub Action |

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
| Two annotators, complete data | Cohen's κ, with `cohen_ci` |
| Which annotator is diverging | pairwise κ matrix |
| 3+ annotators, every item labeled the same number of times | Fleiss' κ |
| Annotators skipped items, joined late, or left | **Krippendorff's α** |
| Categories have an order (`compliant < borderline < violation`) | **α, ordinal** |
| Labels are numeric scores | **α, interval** |

Fleiss' κ raises rather than silently dropping unbalanced data, so the
failure is loud. α is the metric to reach for when the panel is ragged,
which in production it usually is:

```python
from metrics import alpha_ci, krippendorff_alpha

krippendorff_alpha(df)                                   # nominal
krippendorff_alpha(df, level="ordinal",
                   categories=["compliant", "borderline", "violation"])
alpha_ci(df, level="interval", scale=(1, 5))             # the interval needs the scale's ends
```

Interpretation follows Krippendorff's convention: α ≥ 0.800 is reliable
enough to draw conclusions from, 0.667–0.800 supports tentative
conclusions, below that the data isn't usable as ground truth. Those
cutoffs come from content analysis — a safety-critical labeling task
deserves a higher bar.

The implementations agree with the `krippendorff` package on 300 random ragged
panels at all three measurement levels (largest difference 1.8e-15), and with
statsmodels and scikit-learn on κ. `validation/check.py` reruns that comparison.
Krippendorff's published worked example (0.691 nominal / 0.811 interval) is
hard-coded in the tests, so they need no extra dependency.

If every label is the same, agreement is undefined and the functions return NaN.
Raters who read each item and a script that always answers "compliant" would
produce the same file, so it is not evidence of agreement, and no gate opens on it.

## How much to trust the number

An α of 0.707 on 60 items and an α of 0.707 on 6,000 are not the same result,
and reporting the point estimate alone invites a decision the sample cannot
support.

```python
from metrics import alpha_ci, format_ci, items_to_settle, verdict

ci = alpha_ci(df)                        # 2,000 resamples, seed 0
format_ci(ci)                            # 0.707 [0.565, 0.824]
verdict(ci, 0.70)                        # 'not settled'
items_to_settle(df, 0.70)                # 43759: agreement sits on the floor
items_to_settle(df, 0.60)                # 204: worth collecting
```

**The interval is tested too.** A gate opens on the low end of the interval, so what
matters is how often that low end lands above the true value. For a 95% interval it
should be 2.5% of the time. The usual bootstrap misses that badly when few items are in
dispute, which is exactly where high-agreement and rare-category data sits: it can only
repeat what the sample holds. So the low end here is the lower of two bounds: the
bootstrap's, and the one implied by exact binomial limits on how common each kind of
dispute can be, including the kind that never came up. The high end is built the same way.
1,000 simulated datasets a row, `validation/check.py`:

| Level | Raters | Labels | Items | True α | Plain bootstrap: false passes | This toolkit |
|---|---:|---|---:|---:|---:|---:|
| nominal | 2 | even thirds | 60 | 0.70 | 2.8% | 0.8% |
| nominal | 2 | even thirds | 60 | 0.90 | 8.9% | 1.5% |
| nominal | 2 | even thirds | 200 | 0.90 | 4.3% | 2.0% |
| nominal | 2 | 90 / 8 / 2 | 60 | 0.90 | **33.1%** | 0.0% |
| nominal | 2 | 90 / 8 / 2 | 200 | 0.90 | 6.9% | 0.5% |
| ordinal | 2 | a step off 10%, far off 1% | 60 | 0.91 | **22.3%** | 0.0% |
| ordinal | 2 | a step off 10%, far off 1% | 200 | 0.91 | 9.1% | 0.0% |
| interval | 2 | a step off 10%, far off 1% | 60 | 0.91 | **27.6%** | 0.0% |
| interval | 3 | a step off 10%, far off 1% | 200 | 0.91 | 6.9% | 0.5% |

The κ intervals are built and tested the same way. For Cohen's κ of a pair with one dominant
category and 60 items, the plain bootstrap is above the true 0.90 in 35.9% of datasets and this one
in none. Over 16 settings for Cohen's and Fleiss' κ, the worst end is wrong 3.0% of the time.

The price is an interval that is cautious on small, lopsided samples and on scales, where
one rater at the wrong end costs more than ten who are a step off. For a gate that is the
right side to be wrong on.

That is also why a gate at `--level interval` asks where the scale ends (`--scale 1 5`). When
raters have only used 4 and 5 so far, the file doesn't show that a 1 was possible, and an
interval that takes 4 to 5 for the whole scale is far too sure of itself.

- **Items are the resampling unit, not annotations.** Three annotators looking
  at the same item produce correlated labels. Resampling annotations
  independently breaks that structure and yields intervals that are too narrow.
- **It is fast.** Each resample is one matrix product: 2,000 resamples of 20,000 items
  take about two seconds.

## A person or a rule

`diagnose(df)` leaves each rater out in turn. If α jumps when one of them goes, that
person reads the rule differently: go through those items with them first. If nobody
stands out, the raters are splitting among themselves, and the rule is what needs
rewriting. The interval on each gain is a paired bootstrap, widened for having looked at
every rater. With two raters it says so and stops: a split between two people can't show
which of them is out of step.

Raters who labeled an item twice are an error until you choose `--duplicates first` or
`last`. The repeats aren't wasted: they measure each rater against themselves, and two
people can't agree with each other more than each agrees with themselves.

## Running it in CI

```bash
python cli.py labels.csv --level ordinal --categories low,medium,high --fail-under 0.70
```

| Exit | Meaning |
|---|---|
| `0` | the whole interval clears the floor |
| `1` | it doesn't: the estimate is below the floor, the sample can't settle it, or there is nothing to measure |
| `2` | the check could not run: missing file or columns, unusable data, or a crash |

A build that cannot find its file should not look like a build that found low
agreement, and neither should ever look like a pass. The floor is read against the interval
even with `--no-ci`, which only leaves out the slower diagnostics. As a GitHub Action:

```yaml
- uses: siben-t/annotation-qa-toolkit@v2
  with:
    labels: data/labels.csv
    fail-under: "0.70"
```

`--json` writes every number, including the interval and its seed, as strict JSON, so the
run is reproducible and a pipeline can read it. `readings` in that file is the format
[llm-eval-harness](https://github.com/siben-t/llm-eval-harness) turns into a one-page
scorecard.

## What it leaves open

- per-annotator drift over time (rolling α against the panel)
- weighting raters by skill: α treats every rater as interchangeable
- `items_to_settle` is a plan, not a promise: it assumes that more items would look like these

## License

MIT
