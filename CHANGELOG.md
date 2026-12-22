# Changelog

## 2.1 (2026-12-21)

- **Cohen's κ has an interval:** `cohen_ci` for two raters and `pairwise_ci` for the 30 weakest
  pairs, in the report and in the JSON. It is built like the one on α, so twenty items
  without a split no longer look like certainty. With two raters κ is also in `readings`, next to α.
- An option given twice is an error. Of two floors the last one counted.
- `validation/check.py` tests the intervals on Cohen's and Fleiss' κ too. Over 16 settings the low
  end is above the truth at most 2.8% of the time and the high end below it at most 3.0%.

## 2.0 (2026-12-21)

A review of the toolkit's own gate found ways for it to open when it shouldn't. Those come
first, because a version 1 gate may have passed data it should have stopped.

**Fixed: the gate**
- A file where every label is the same scored 1.000 and passed any floor. Agreement on data
  with no variation is undefined: the functions now return NaN and the gate stays shut.
- The interval's low end was too high when few items were in dispute. With 60 items, two
  raters and one dominant category, it sat above the true value in 33% of simulated datasets,
  where a 95% interval promises 2.5%. On a scale, where a rare far-off error costs most, 28%.
  It is now at or under 2.5% in every row of `validation/check.py`, and at most 3.2% in a
  wider search (five raters, up to 1,000 items). The high end had the same fault.
- `--fail-under` with `--level interval` needs `--scale LOW HIGH`. A sample in which nobody has
  used the far end yet doesn't show how far off a rater could be.
- A perfect score on a handful of items had a zero-width interval. It doesn't any more.
- With `--no-ci` the floor was read against the estimate alone.
- An uncaught error ended with exit code 1, the same as a failed gate. Every crash is now 2.

**Fixed: the data**
- Labels called "None", "N/A", "NA" or "null" were read as blanks and dropped.
- A rater who labeled an item twice had the second label dropped by α and counted as another
  rater by Fleiss' κ. Repeats are now refused until you choose which to keep.
- Numeric labels crashed `--level ordinal`. Files saved by Excel or on Windows now load.
- Ties were given whichever label sorts first as their "majority".
- The JSON report could contain NaN, which strict parsers reject.
- A CSV with a cell too many in each row was read one column off, without a word: a file with a
  kappa of 0.33 scored 1.000. That is an error now, and so are two columns of one name and a
  quote that never closes.

**New**
- `items_to_settle`: how many items would settle the question, or that no number will.
- `diagnose` and `rater_effect`: one rater out of step, or a rule everyone reads differently.
- `category_alpha`, `disagreement_sources`, `repeatability`.
- `verdict` with four states: verified, blocked, not settled, undefined.
- A GitHub Action, and `validation/check.py`, which also covers scales and three raters.
- `.tsv`, `.jsonl` and `.json` as well as `.csv`.
- The report carries the SHA-256 of the file it was computed from, and a `readings` list that
  llm-eval-harness turns into a one-page scorecard.
- 2,000 resamples of 1,000 items take 0.1 seconds. They took two minutes.

**Changed**
- `krippendorff_alpha`, `fleiss_kappa` and `cohens_kappa` return NaN, not 1.0, when every
  label is the same. On the bundled data the interval on α moves from 0.569-0.823 to
  0.565-0.824.

## 1.0 (2026-09-15)

First release.
