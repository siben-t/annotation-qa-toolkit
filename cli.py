"""Command-line interface: run the toolkit against any labels CSV.

The point of this file is that a client can audit their own annotations without
opening a Python file. Column names are mapped on the command line, results go
to stdout for a human and to JSON for a pipeline, and `--fail-under` gives a
non-zero exit code so the check can gate a build.

    python cli.py labels.csv
    python cli.py labels.csv --level ordinal --categories compliant,borderline,violation
    python cli.py labels.csv --level interval --scale 1 5
    python cli.py labels.csv --item-col unit --annotator-col rater --label-col verdict
    python cli.py labels.csv --json audit.json --queue review.csv --figures out/
    python cli.py labels.csv --fail-under 0.70        # exit 1 unless the interval clears it

Reads .csv, .tsv, .jsonl and .json. Labels are read as text, so a category called
"None" or "N/A" is a category, not a blank.

Exit codes:
    0  ran, and any --fail-under floor was cleared
    1  ran, but the floor was not cleared: missed, not settled, or nothing to measure
    2  the check could not run: missing file or columns, unusable data, any crash
A check that could not run never looks like one that passed.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys

import pandas as pd

from metrics import (
    BootstrapCI,
    alpha_ci,
    bootstrap_ci,
    category_alpha,
    fleiss_kappa,
    interpret_alpha,
    interpret_kappa,
    items_to_settle,
    krippendorff_alpha,
    pairwise_ci,
    pairwise_kappa,
    percent_agreement,
    repeatability,
    verdict,
)
from report import (
    diagnose,
    plot_category_consensus,
    plot_pairwise_kappa,
    review_queue,
)

VERSION = "2.1.0"
EXIT_OK, EXIT_BELOW_THRESHOLD, EXIT_BAD_INPUT = 0, 1, 2


class _Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        given = namespace.__dict__.setdefault("_given", set())
        if option_string and self.dest in given:
            parser.error(f"{option_string} is given twice, and only one would be used")
        given.add(self.dest)
        setattr(namespace, self.dest, values)


class Parser(argparse.ArgumentParser):
    """An option given twice is an error. argparse goes by the last one without a word, and a
    gate with two floors would be read at the lower one as often as not."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for name in (None, "store"):
            self.register("action", name, _Once)


def bad_input(message: str):
    """Exit 2 with the message on stderr.

    `raise SystemExit("...")` prints to stderr but exits 1, which would
    collide with the --fail-under signal. A build that can't find its input
    should not look like a build that found low agreement.
    """
    print(message, file=sys.stderr)
    return SystemExit(EXIT_BAD_INPUT)


def read_table(path: str) -> pd.DataFrame:
    """The file as text, in UTF-8 or what Windows still writes: UTF-16 from PowerShell, cp1252
    from Excel."""
    if not os.path.exists(path):
        raise bad_input(f"error: no such file: {path}")
    kind = os.path.splitext(path)[1].lower()
    with open(path, "rb") as f:
        marked = f.read(2) in (b"\xff\xfe", b"\xfe\xff")
    for encoding in ("utf-16",) if marked else ("utf-8-sig", "cp1252"):
        try:
            if kind in (".jsonl", ".json"):
                with open(path, encoding=encoding) as f:
                    text = f.read()
                # split on newlines alone: text a model wrote can hold other line breaks
                rows = json.loads(text) if kind == ".json" else \
                    [json.loads(line) for line in text.split("\n") if line.strip()]
                return pd.DataFrame([{k: as_text(v) for k, v in r.items()} for r in rows], dtype=object)
            return read_cells(path, "\t" if kind == ".tsv" else ",", encoding)
        except UnicodeDecodeError:
            continue
        except (ValueError, AttributeError, csv.Error) as exc:
            raise bad_input(f"error: cannot read {path}: {exc}") from None
    raise bad_input(f"error: cannot read {path}: not UTF-8, UTF-16 or Windows-1252 text")


def as_text(value):
    """A cell as text, or None if blank. 3, "3" and the 3.0 that pandas makes of it when another
    row has a blank there are one label."""
    if value is None or value != value:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return re.sub(r"^(-?\d+)\.0+$", r"\1", str(value).strip()) or None


def cells(text: str, sep: str) -> list:
    """The rows of a table, by the usual quoting rules and strictly: a quote that never closes
    would swallow every row after it. One that closes some lines further on does the same more
    quietly, and shows, because the lines it swallowed look like rows of this table. Tab-separated
    files are often written without quoting, so there a quote may be just a quote."""
    lines = re.split(r"\r\n|\r|\n", text)
    plain = [x.split(sep) for x in lines if x.strip()]
    unquoted = sep == "\t" and len({len(r) for r in plain}) == 1           # how Google Sheets writes a .tsv
    reader, rows, spans, last = csv.reader(io.StringIO(text, newline=""), delimiter=sep, strict=True), [], [], 0
    try:
        for row in reader:
            if any(row):
                rows.append(row)
                if reader.line_num > last + 1:
                    spans.append((last + 1, reader.line_num))
            last = reader.line_num
    except csv.Error as exc:
        if unquoted:
            return plain
        raise ValueError(f"line {last + 1}: {exc}") from None
    a_row, sure = _row_test(rows, sep) if spans else (None, None)
    for start, end in spans:
        if (any if sure else all)(a_row(line) for line in lines[start:end]):
            if unquoted:
                return plain
            raise ValueError(f"line {start}: a quote opens there and closes on line {end}, with whole rows in between. If "
                             "that is one cell, save the table as .jsonl")
    return rows


def _row_test(rows: list, sep: str) -> tuple:
    """(does this line look like a row of the table?, is the answer worth much?). Prose has a space
    after a comma, doesn't begin with something like an id, and doesn't have a verdict where the
    verdicts are. That last one is what makes the answer worth something."""
    def shape(cell, digits=False):                  # q17 and q4 look alike, and Then looks like neither
        text = re.sub(r"[^\W\d_]+(?: [^\W\d_]+)*", "a", cell.strip())
        return re.sub(r"\d", "9", text) if digits else re.sub(r"\d+", "9", text)
    width, body = len(rows[0]), [r for r in rows[1:] if len(r) == len(rows[0])]
    columns = list(zip(*body))
    few = [c for c in range(1, width) if body and len(set(columns[c])) <= min(12, len(body) / 2)]
    ids = {shape(v) for v in columns[0]} if body else set()
    seen = {c: {shape(v, True) for v in columns[c]} for c in few}

    def a_row(line: str) -> bool:
        got = line.replace('"', "").split(sep)
        return (len(got) == width > 1 and shape(got[0]) in ids and not any(c[:1] == " " for c in got[1:])
                and all(shape(got[c], True) in seen[c] for c in few))
    return a_row, bool(few)


def read_cells(path: str, sep: str, encoding: str) -> pd.DataFrame:
    """Every cell as text. pandas would take a cell too many for an index, and a comma that lost its
    quotes moves the rest of its row one column on: both are errors here."""
    with open(path, encoding=encoding, newline="") as f:
        table = cells(f.read(), sep)
    names, rows = table[0] if table else [], []
    twice = sorted({c for c in names if c and names.count(c) > 1})
    if twice:
        raise ValueError(f"two columns are called {twice[0]!r}")
    for n, row in enumerate(table[1:], 1):
        if any(row[len(names):]):
            raise ValueError(f"row {n} has {len(row)} cells under {len(names)} column names")
        rows.append(row[:len(names)] + [""] * (len(names) - len(row)))
    return pd.DataFrame(rows, columns=names, dtype=object)


def load_labels(path: str, item_col: str, annotator_col: str,
                label_col: str, duplicates: str = "error") -> pd.DataFrame:
    """Read a file and normalise it to the toolkit's three columns.

    Fails loudly with the actual column names on offer, because "KeyError:
    'item_id'" is a worse message than saying which columns the file has.
    Everything dropped or merged on the way is counted in `df.attrs`.
    """
    df = read_table(path)
    wanted = {item_col: "item_id", annotator_col: "annotator", label_col: "label"}
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise bad_input(
            f"error: column(s) not found: {', '.join(missing)}\n"
            f"       file has: {', '.join(map(str, df.columns))}\n"
            f"       map them with --item-col / --annotator-col / --label-col"
        )

    df = df[list(wanted)].rename(columns=wanted)
    for c in df.columns:
        df[c] = pd.Series([as_text(v) for v in df[c]], index=df.index, dtype=object)
    rows = len(df)
    df = df.dropna(subset=["item_id", "annotator", "label"]).reset_index(drop=True)
    if df.empty:
        raise bad_input("error: no usable rows after dropping blanks")
    notes = {"rows_with_blanks": rows - len(df)}

    repeats = None
    again = df.duplicated(["item_id", "annotator"], keep=False)
    if again.any():
        n = int(df.duplicated(["item_id", "annotator"]).sum())
        if duplicates == "error":
            one = df[again].iloc[0]
            raise bad_input(
                f"error: {n} label(s) repeat an (item, annotator) pair, e.g. "
                f"{one['item_id']} / {one['annotator']}\n"
                f"       say which to keep: --duplicates first, or --duplicates last\n"
                f"       (either way the repeats are used to measure each rater against themselves)")
        repeats = repeatability(df)
        df = df.drop_duplicates(["item_id", "annotator"], keep=duplicates).reset_index(drop=True)
        notes["repeated_labels"] = n

    per_item = df.groupby("item_id")["annotator"].nunique()
    if (per_item >= 2).sum() == 0:
        raise bad_input(
            "error: no item has two or more annotators, so there is no "
            "agreement to measure"
        )
    notes["items_with_one_label"] = int((per_item < 2).sum())
    folded = {}
    for c in df["label"].unique():
        folded.setdefault(c.lower(), []).append(c)
    notes["same_but_for_case"] = [v for v in folded.values() if len(v) > 1]
    df.attrs = {"notes": notes, "repeats": repeats}
    return df


def json_safe(x):
    """NaN is not JSON. Write null, so a strict parser can read the report."""
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        x = x.item()
    return None if isinstance(x, float) and x != x else x


def number(x) -> str:
    return "n/a" if x is None or x != x else f"{x:.3f}"


def describe(notes: dict) -> list:
    """What the loader did to the file, in words."""
    out = []
    if notes["rows_with_blanks"]:
        out.append(f"{notes['rows_with_blanks']} row(s) with a blank item, rater or label were left out")
    if notes.get("repeated_labels"):
        out.append(f"{notes['repeated_labels']} repeated label(s) set aside, one kept per rater and item")
    if notes["items_with_one_label"]:
        out.append(f"{notes['items_with_one_label']} item(s) have a single label, so they say nothing about agreement")
    for group in notes["same_but_for_case"]:
        out.append(f"{' and '.join(map(repr, group))} differ only by case and count as different labels")
    return out


def explain(state: str, need, n_items: int, floor: float) -> list:
    if state == "undefined":
        return ["Every label is the same, so agreement can't be measured. A script that",
                "always gives one answer would produce this file. That is not a pass."]
    if state == "blocked":
        return ["The estimate itself is below the floor. More items won't change that:",
                "fix the rule or the raters, then measure again."]
    if state != "not settled":
        return []
    if need is None or need > 20 * n_items:
        return [f"The estimate sits on the floor. Settling it would take {need:,} items or so, which"
                if need else "The estimate sits on the floor, which",
                "says fix the rule, not collect more labels."]
    return [f"The interval crosses the floor, so {n_items} items can't settle it either way.",
            f"About {need:,} items would, if agreement stays where it is."]


def build_metrics(df, level, categories, scale, want_ci, resamples, seed):
    """Compute every headline number once, as plain Python types."""
    out = {}

    out["n_items"] = int(df["item_id"].nunique())
    out["n_annotators"] = int(df["annotator"].nunique())
    out["n_labels"] = int(len(df))
    out["percent_agreement"] = float(percent_agreement(df))
    out["krippendorff_alpha"] = float(krippendorff_alpha(df, level=level, categories=categories))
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
        ci_a = alpha_ci(df, level, categories, n_resamples=resamples, seed=seed, scale=scale)
        out["alpha_ci"] = {
            "low": ci_a.low, "high": ci_a.high,
            "confidence": ci_a.confidence,
            "n_resamples": ci_a.n_resamples, "n_failed": ci_a.n_failed,
            "seed": seed, "resampled_low": ci_a.resampled_low,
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
    """Run, and turn any crash into exit 2: Python's own exit code for an uncaught
    error is 1, which a build would read as "the gate failed"."""
    try:
        return _main(argv)
    except (ValueError, OSError) as exc:
        raise bad_input(f"error: {exc}") from None
    except Exception as exc:                            # noqa: BLE001
        raise bad_input(f"error: unexpected {type(exc).__name__}: {exc}") from exc


def _main(argv=None) -> int:
    p = Parser(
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
    p.add_argument("--scale", nargs=2, type=float, metavar=("LOW", "HIGH"),
                   help="where an interval scale ends, for example 1 5; --fail-under needs it at that level")
    p.add_argument("--no-ci", action="store_true",
                   help="skip the intervals (faster). With --fail-under the one on alpha is kept: it is what the "
                        "floor is read against")
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fail-under", type=float, metavar="ALPHA",
                   help="exit 1 unless the whole alpha interval clears this floor")
    p.add_argument("--duplicates", choices=["error", "first", "last"], default="error",
                   help="a rater who labeled an item more than once: refuse the file "
                        "(default), or keep the first or last label")
    p.add_argument("--json", metavar="PATH", help="write results as JSON")
    p.add_argument("--queue", metavar="PATH", help="write the review queue as CSV")
    p.add_argument("--queue-threshold", type=float, default=0.67)
    p.add_argument("--figures", metavar="DIR", help="write the two diagnostic plots")
    p.add_argument("--quiet", action="store_true", help="suppress the console report")
    args = p.parse_args(argv)

    if args.fail_under is not None and not -1 <= args.fail_under <= 1:
        raise bad_input(f"error: --fail-under {args.fail_under:g}: alpha runs from -1 to 1, so seventy percent is 0.70")
    if args.resamples < 100:
        raise bad_input("error: --resamples below 100 can't give a 95% interval")
    categories = [as_text(c) for c in args.categories.split(",")] if args.categories else None
    if args.level == "ordinal" and not categories:
        raise bad_input(
            "error: --level ordinal needs --categories in rank order, e.g.\n"
            "       --categories low,medium,high\n"
            "       an alphabetical guess would silently change the answer"
        )

    if args.level == "interval" and args.fail_under is not None and not args.scale and not categories:
        raise bad_input(
            "error: --fail-under at --level interval needs --scale LOW HIGH, for example\n"
            "       --scale 1 5\n"
            "       a rater at the wrong end of the scale costs the most, and a sample that holds none\n"
            "       doesn't show how far away that end is"
        )

    df = load_labels(args.labels, args.item_col, args.annotator_col, args.label_col,
                     args.duplicates)
    notes, repeats = df.attrs["notes"], df.attrs["repeats"]
    scale = tuple(args.scale) if args.scale else None
    m = build_metrics(df, args.level, categories, scale, not args.no_ci or args.fail_under is not None,
                      args.resamples, args.seed)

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
                  f"[{number(ci['low'])}, {number(ci['high'])}]  "
                  f"({ci['n_resamples']} resamples, seed {ci['seed']})")
            if args.level == "interval" and not scale and not categories:
                print("note: the scale is taken to end at the lowest and highest label here; --scale says where it does")
        for text in describe(notes):
            print(f"note: {text}")

    m["input"] = notes
    if repeats is not None and len(repeats):
        m["repeatability"] = repeats.to_dict("index")
        if not args.quiet:
            print("\nEach rater against themselves (items labeled more than once):")
            print(repeats.round(3).to_string())
    if m["krippendorff_alpha"] == m["krippendorff_alpha"]:
        m["pairwise_kappa"] = pairwise_kappa(df).to_dict()
        if not args.no_ci:
            pairs = pairwise_ci(df, args.resamples, seed=args.seed)
            m["pairwise_ci"] = pairs.to_dict("index")
            per_category = category_alpha(df, n_resamples=args.resamples, seed=args.seed)
            m["category_alpha"] = per_category.to_dict("index")
            m["diagnosis"] = diagnose(df, args.level, categories, args.resamples, args.seed)
        if not args.quiet:
            print("\nPairwise Cohen's kappa:")
            print(pairwise_kappa(df).round(3).to_string())
            if not args.no_ci:
                print("\nWith its 95% interval, weakest pair first:")
                print(pairs.head(10).round(3).to_string())
                print("\nAlpha for each category against the rest (weakest first):")
                print(per_category.round(3).to_string())
                print(f"\nA person or a rule?  {m['diagnosis']['text']}")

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

    point, ci = m["krippendorff_alpha"], m.get("alpha_ci")
    low, high = (ci["low"], ci["high"]) if ci else (point, point)
    interval = BootstrapCI(point, low, high, 0.95, args.resamples, 0, ci["resampled_low"] if ci else None)
    reading = {"check": "Krippendorff's alpha", "subject": f"{m['n_annotators']} raters, {m['n_items']} items",
               "value": point, "low": low if ci else None, "high": high if ci else None,
               "limit": args.fail_under, "kind": "floor", "n": m["n_items"], "unit": "items", "signed": False,
               "note": "every label is the same" if point != point else "", "state": "reported"}

    status = EXIT_OK
    if args.fail_under is not None:
        floor = args.fail_under
        # Gate on the interval, not the point estimate. A point estimate above
        # the floor with an interval crossing it has not cleared anything; it has
        # only failed to rule the failure out.
        state = verdict(interval, floor)
        need = items_to_settle(df, floor, args.level, categories, scale, interval)
        reading.update(state=state, to_settle=need, fails=state != "verified")
        m["fail_under"] = {"threshold": floor, "passed": state == "verified", "state": state,
                           "basis": f"interval low {number(low)}",
                           "undecided": state == "not settled", "items_to_settle": need}
        status = EXIT_OK if state == "verified" else EXIT_BELOW_THRESHOLD
        if not args.quiet:
            print(f"\n[{'PASS' if status == EXIT_OK else 'FAIL'}] floor {floor:.2f}: {state.upper()} "
                  f"({m['fail_under']['basis']})")
            for line in explain(state, need, m["n_items"], floor):
                print(f"      {line}")
    m["readings"] = [reading]
    if m["n_annotators"] == 2 and m.get("pairwise_ci"):     # the number a customer with two raters asks for
        (pair, k), = m["pairwise_ci"].items()
        m["readings"].append({**reading, "check": "Cohen's kappa", "subject": f"{pair}, {k['items']} items", "value": k["kappa"],
                              "low": k["low"], "high": k["high"], "limit": None, "n": k["items"], "note": "", "state": "reported"})
        for key in ("to_settle", "fails"):
            m["readings"][-1].pop(key, None)
    with open(args.labels, "rb") as f:                  # so anyone can check they hold the same data
        m["made_by"] = {"tool": "annotation-qa-toolkit", "version": VERSION,
                        "inputs": {os.path.basename(args.labels): hashlib.sha256(f.read()).hexdigest()}}

    if args.json:
        with open(args.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(json_safe(m), f, indent=2, ensure_ascii=False)
        if not args.quiet:
            print(f"Wrote {args.json}")

    return status


if __name__ == "__main__":
    sys.exit(main())
