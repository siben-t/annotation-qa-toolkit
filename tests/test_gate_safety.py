"""A gate must not open because a check couldn't run, or because there was nothing to
measure. Each test here failed on version 1."""

import csv
import hashlib
import io
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cli
from metrics import (_alpha, _binomial_upper, _disagreement, _interval, alpha_ci, bootstrap_ci, category_alpha, cohens_kappa,
                     fleiss_kappa, items_to_settle, krippendorff_alpha, percent_agreement,
                     rater_effect, repeatability, verdict)
from report import diagnose, disagreement_sources, item_report

COLUMNS = ["item_id", "annotator", "label"]


def frame(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def write(path, rows, encoding="utf-8", sep=","):
    text = "\n".join(sep.join(map(str, r)) for r in [COLUMNS, *rows]) + "\n"
    path.write_text(text, encoding=encoding)
    return str(path)


def run(*args):
    """The exit code, however the command line reports it."""
    try:
        return cli.main([*map(str, args), "--quiet"])
    except SystemExit as exc:
        return exc.code


def strict(path):
    """Parse as strict JSON: NaN is an error."""
    def refuse(token):
        raise ValueError(token)
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


# --- the empty pan: no variation, no pass ---------------------------------------------------

def test_a_file_where_every_label_is_the_same_does_not_pass(tmp_path):
    rows = [(i, a, "compliant") for i in range(50) for a in "AB"]
    path, out = write(tmp_path / "l.csv", rows), tmp_path / "o.json"
    assert run(path, "--fail-under", 0.7, "--json", out) == 1
    report = strict(out)
    assert report["fail_under"]["state"] == "undefined" and report["krippendorff_alpha"] is None
    assert run(path) == 0                                   # no gate asked for: just a report


def test_no_variation_is_undefined_everywhere():
    df = frame([(i, a, "x") for i in range(9) for a in "ABC"])
    assert np.isnan(krippendorff_alpha(df)) and np.isnan(fleiss_kappa(df))
    assert np.isnan(cohens_kappa(pd.Series(["x"] * 9), pd.Series(["x"] * 9)))


def test_a_perfect_score_on_six_items_does_not_clear_a_high_floor(tmp_path):
    rows = [(i, a, "yes" if i % 2 else "no") for i in range(6) for a in "AB"]
    assert run(write(tmp_path / "l.csv", rows), "--fail-under", 0.95) == 1


# --- a check that could not run is exit 2, never 0 or 1 -------------------------------------

@pytest.mark.parametrize("args", [
    ["--level", "interval"],                                # the labels are words
    ["--level", "ordinal", "--categories", "lo,mid"],       # "hi" is missing from the order
    ["--json", "no/such/folder/o.json"],
    ["--item-col", "unit"],
    ["--fail-under", "-70"],                                # any alpha clears that
    ["--resamples", "1"],                                   # an interval with no width
])
def test_bad_input_and_crashes_exit_two(tmp_path, args):
    rows = [(i, a, "hi" if (i + ord(a)) % 3 else "lo") for i in range(12) for a in "AB"]
    assert run(write(tmp_path / "l.csv", rows), "--fail-under", 0.1, *args) == 2


@pytest.mark.parametrize("content", [b"", b"\x00\x01\x02", b'item_id,annotator,label\n1,A,"x\n'])
def test_unreadable_files_exit_two(tmp_path, content):
    (tmp_path / "l.csv").write_bytes(content)
    assert run(tmp_path / "l.csv", "--fail-under", 0.1) == 2


def test_skipping_the_intervals_does_not_move_the_gate(tmp_path):
    """Found in review: with --no-ci the floor was read against the estimate alone."""
    path, out = os.path.join(os.path.dirname(__file__), "..", "data", "example_labels.csv"), tmp_path / "o.json"
    assert run(path, "--fail-under", 0.70) == run(path, "--fail-under", 0.70, "--no-ci", "--json", out) == 1
    assert strict(out)["fail_under"]["state"] == "not settled" and "category_alpha" not in strict(out)


# --- nothing is dropped or merged in silence ------------------------------------------------

@pytest.mark.parametrize("text", ["item_id,annotator,label\n1,A,x\n1,B,y,z\n", "item_id,annotator,label\n1,A,x,\"q\"\n1,B,x,q\n",
                                  "item_id,annotator,label,label\n1,A,x,y\n1,B,x,x\n"])
def test_a_table_whose_cells_moved_is_an_error(tmp_path, text):
    (tmp_path / "l.csv").write_text(text)
    assert run(tmp_path / "l.csv") == 2


def test_a_quote_that_never_closes_does_not_swallow_the_rest(tmp_path):
    """Read the lenient way, this is a clean file of ten items: the forty after the quote are gone."""
    lines = [f"{i},{a},{'xy'[i % 2] if i < 10 or a == 'A' else 'xy'[(i // 2) % 2]}" for i in range(50) for a in "AB"]
    lines[20] = lines[20].replace(",A,", ',"A,')
    (tmp_path / "l.csv").write_text("item_id,annotator,label\n" + "\n".join(lines) + "\n")
    assert run(tmp_path / "l.csv", "--fail-under", 0.1) == 2


def test_nor_does_one_that_closes_further_on(tmp_path):
    lines = [f"{i},{a},{'xy'[i % 2]}" for i in range(50) for a in "AB"]
    lines[20], lines[60] = lines[20].replace(",A,", ',"A,'), lines[60].replace(",A,", ',A",')
    (tmp_path / "l.csv").write_text("item_id,annotator,label\n" + "\n".join(lines) + "\n")
    assert run(tmp_path / "l.csv") == 2                                     # by the letter of the rules: forty rows in one cell


def test_stray_quotes_on_a_few_hundred_tables():
    """Rows hidden by a stray pair of quotes are caught, and ugly text in a proper cell is not refused."""
    rng, refused = random.Random(0), 0
    ugly = ["pass", "Then,", "2,500", '"hi"', "a\nb", "x = f(a, b)", "", "1,2,3", "name,score", "\n", '{"a": 1, "b": [2,3]}', "- one\n- two, three"]
    for _ in range(400):
        rows = [["item_id", "label", "output"]] + [[f"q{i}", rng.choice(["pass", "fail"]), " ".join(rng.choices(ugly, k=rng.randint(0, 6)))]
                                                     for i in range(rng.randint(1, 30))]
        out = io.StringIO()
        csv.writer(out, lineterminator=rng.choice(["\n", "\r\n"])).writerows(rows)
        try:
            assert cli.cells(out.getvalue(), ",") == rows
        except ValueError:
            refused += 1
        lines = [f"q{i},{rng.choice(['pass', 'fail'])},{rng.choice(['ok', 'not good', 'long text here'])}" for i in range(rng.randint(12, 40))]
        first = rng.randrange(len(lines) - 6)
        last = first + rng.randint(1, 5)
        lines[first], lines[last] = ',"'.join(lines[first].rsplit(",", 1)), lines[last] + '"'
        with pytest.raises(ValueError, match="whole rows in between"):
            cli.cells("\n".join(["item_id,label,output", *lines]) + "\n", ",")
    assert refused <= 1


def test_quotes_that_belong(tmp_path):
    rows = 'item_id,annotator,label,note\n1,A,x,"two\nlines, and a ""word"""\n1,B,x,plain\n2,A,y,5 "or so"\n2,B,x,\n'
    (tmp_path / "l.csv").write_text(rows)
    (tmp_path / "l.tsv").write_text('item_id\tannotator\tlabel\tnote\n1\tA\tx\t"Yes" is the answer\n1\tB\tx\t"\n2\tA\ty\t\n2\tB\tx\tok"\n')
    for name in ("l.csv", "l.tsv"):                                         # Google Sheets doesn't quote a .tsv
        assert len(cli.load_labels(str(tmp_path / name), *COLUMNS)) == 4


def test_trailing_commas_and_pandas_numbers_are_harmless(tmp_path):
    for name, text in (("a.csv", "item_id,annotator,label\n1,A,1,\n1,B,1.0,\n2.0,A,2,\n2,B,2,\n"),
                       ("b.csv", ",item_id,annotator,label\n0,1,A,1\n1,1,B,1\n2,2,A,2\n3,2,B,2\n")):
        (tmp_path / name).write_text(text)
        df = cli.load_labels(str(tmp_path / name), *COLUMNS)
        assert sorted(df["item_id"]) == ["1", "1", "2", "2"] and sorted(df["label"].unique()) == ["1", "2"]


def test_an_interval_scale_needs_its_ends(tmp_path):
    """Found in review: raters who have only used 4 and 5 so far look close to agreement, and the
    low end was above the truth in up to 27% of such samples. One 1 would change that."""
    rows = [(i, a, 5 if i % 3 or (a == "B" and i == 0) else 4) for i in range(60) for a in "AB"]
    path = write(tmp_path / "l.csv", rows)
    gate = [path, "--level", "interval", "--fail-under", 0.6]
    assert run(*gate) == 2 and run(path, "--level", "interval") == 0
    assert run(*gate, "--scale", 4, 5) == 0 and run(*gate, "--scale", 1, 5) == 1
    assert run(*gate, "--categories", "1,2,3,4,5") == 1
    assert run(*gate, "--scale", 1, 4) == 2 and run(*gate, "--scale", 5, 1) == 2          # a 5 is outside; upside down
    assert run(path, "--fail-under", 0.6, "--scale", 1, 5) == 2                            # a scale without its level


def test_numbers_in_json_keep_their_name(tmp_path):
    rows = [dict(item_id=i, annotator=a, label=None if (i, a) == (3, "A") else 1 + i % 2) for i in range(9) for a in "AB"]
    (tmp_path / "l.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert sorted(cli.load_labels(str(tmp_path / "l.jsonl"), *COLUMNS)["label"].unique()) == ["1", "2"]



def test_a_category_called_none_is_a_category(tmp_path):
    rows = [(i, a, ["None", "N/A", "null", "harm"][i % 4]) for i in range(40) for a in "AB"]
    out = tmp_path / "o.json"
    assert run(write(tmp_path / "l.csv", rows), "--json", out) == 0
    report = strict(out)
    assert report["n_labels"] == 80 and len(report["category_alpha"]) == 4


def test_repeated_labels_are_refused_until_someone_chooses(tmp_path):
    rows = [(i, a, lab) for i in range(20) for a in "AB" for lab in (("x", "y") if a == "A" else ("y",))]
    path, out = write(tmp_path / "l.csv", rows), tmp_path / "o.json"
    assert run(path) == 2
    assert run(path, "--duplicates", "last", "--json", out) == 0
    report = strict(out)
    assert report["percent_agreement"] == 1.0 and report["input"]["repeated_labels"] == 20
    assert report["repeatability"]["A"]["same_label"] == 0.0
    for metric in (krippendorff_alpha, fleiss_kappa, percent_agreement):
        with pytest.raises(ValueError, match="repeat"):
            metric(frame(rows))


def test_blank_rows_single_labels_and_case_are_reported(tmp_path):
    rows = [(i, a, "Safe" if i % 2 else "safe") for i in range(10) for a in "AB"]
    rows += [("alone", "A", "safe"), ("blank", "A", "")]
    out = tmp_path / "o.json"
    assert run(write(tmp_path / "l.csv", rows), "--json", out) == 0
    notes = strict(out)["input"]
    assert (notes["rows_with_blanks"], notes["items_with_one_label"]) == (1, 1)
    assert sorted(notes["same_but_for_case"][0]) == ["Safe", "safe"]


def test_files_as_excel_and_pipelines_write_them(tmp_path):
    rows = [(i, a, "café " if i % 2 else " non") for i in range(12) for a in "AB"]
    paths = [write(tmp_path / "bom.csv", rows, "utf-8-sig"), write(tmp_path / "win.csv", rows, "cp1252"),
             write(tmp_path / "shell.csv", rows, "utf-16"),
             write(tmp_path / "tab.tsv", rows, sep="\t")]
    lines = "\n".join(json.dumps(dict(zip(COLUMNS, r))) for r in rows)
    (tmp_path / "l.jsonl").write_text(lines, encoding="utf-8")
    for path in [*paths, tmp_path / "l.jsonl"]:
        df = cli.load_labels(str(path), *COLUMNS)
        assert sorted(df["label"].unique()) == ["café", "non"] and len(df) == 24


def test_a_line_break_inside_a_label_does_not_split_the_row(tmp_path):
    odd = "yes\u2028really"                                 # legal inside a JSON string, and models write it
    path = tmp_path / "l.jsonl"
    path.write_text("".join(json.dumps(dict(zip(COLUMNS, (i, a, odd if i % 2 else "no"))), ensure_ascii=False)
                            + "\n" for i in range(20) for a in "AB"), encoding="utf-8")
    out = tmp_path / "o.json"
    assert run(path, "--json", out) == 0
    assert strict(out)["n_labels"] == 40


def test_the_report_names_the_data_it_was_computed_from(tmp_path):
    path, out = write(tmp_path / "l.csv", [(i, a, i % 3) for i in range(30) for a in "AB"]), tmp_path / "o.json"
    run(path, "--fail-under", 0.7, "--json", out)
    first = out.read_bytes()
    report = strict(out)
    assert report["made_by"]["inputs"]["l.csv"] == hashlib.sha256(open(path, "rb").read()).hexdigest()
    reading = report["readings"][0]
    assert {"check", "subject", "value", "low", "high", "limit", "kind", "n", "unit", "state"} <= set(reading)
    run(path, "--fail-under", 0.7, "--json", out)
    assert out.read_bytes() == first                        # the same input, the same report


def test_numeric_labels_work_at_every_level(tmp_path):
    rows = [(i, a, 1 + (i + (a == "B" and i % 5 == 0)) % 3) for i in range(30) for a in "AB"]
    path = write(tmp_path / "l.csv", rows)
    for extra in ([], ["--level", "ordinal", "--categories", "1, 2, 3"], ["--level", "interval"]):
        assert run(path, *extra) == 0


# --- the statistics, against an independent implementation ----------------------------------

def slow_alpha(df, level, categories):
    """Version 1's algorithm: build the coincidence matrix pair by pair."""
    size, index = len(categories), {c: i for i, c in enumerate(categories)}
    o = np.zeros((size, size))
    for _, g in df.groupby("item_id"):
        values = [index[v] for v in g["label"]]
        for i, a in enumerate(values):
            for j, b in enumerate(values):
                if i != j:
                    o[a, b] += 1 / (len(values) - 1)
    n_c, d = o.sum(axis=1), np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            if level == "nominal":
                d[i, j] = i != j
            elif level == "interval":
                d[i, j] = (float(categories[i]) - float(categories[j])) ** 2
            else:
                lo, hi = min(i, j), max(i, j)
                d[i, j] = (n_c[lo:hi + 1].sum() - (n_c[i] + n_c[j]) / 2) ** 2
    return 1 - (n_c.sum() - 1) * (o * d).sum() / (np.outer(n_c, n_c) * d).sum()


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
def test_alpha_matches_the_coincidence_matrix_on_ragged_panels(level):
    rng, categories = np.random.default_rng(5), ["1", "2", "5", "9"]
    for _ in range(25):
        rows = [(i, a, categories[min(3, max(0, int(rng.integers(4) * 0.5 + (i % 4) * 0.7)))])
                for i in range(20) for a in "ABCD" if rng.random() > 0.3]
        keep = pd.Series([r[0] for r in rows]).value_counts()
        rows = [r for r in rows if keep[r[0]] >= 2]
        assert krippendorff_alpha(frame(rows), level, categories) == \
            pytest.approx(slow_alpha(frame(rows), level, categories), abs=1e-12)


def test_the_fast_bootstrap_draws_what_the_slow_one_drew():
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "example_labels.csv"))
    fast = alpha_ci(df, n_resamples=300)
    slow = bootstrap_ci(df, lambda d: krippendorff_alpha(d), n_resamples=300)
    assert fast.high == pytest.approx(slow.high, abs=1e-12) and fast.low <= slow.low


def test_exact_binomial_limit():
    assert _binomial_upper(0, 10, 0.025) == pytest.approx(0.30850, abs=1e-5)
    assert _binomial_upper(3, 50, 0.025) == pytest.approx(0.16548, abs=1e-5)
    assert _binomial_upper(5, 5, 0.025) == 1.0


def test_the_low_end_holds_where_the_plain_bootstrap_does_not():
    """Rare categories, 60 items, two raters, true alpha 0.90. The low end should be
    above the truth in 2.5% of datasets. Version 1 managed 34%."""
    rng, missed = np.random.default_rng(11), 0
    for _ in range(300):
        base = rng.choice(3, 60, p=[0.9, 0.08, 0.02])
        labels = np.where(rng.random(60)[:, None] < 0.9, base[:, None],
                          rng.choice(3, (60, 2), p=[0.9, 0.08, 0.02]))
        ci = alpha_ci(frame([(i, a, int(labels[i, a])) for i in range(60) for a in (0, 1)]),
                      n_resamples=300)
        missed += ci.low > 0.9                              # NaN counts as not claiming anything
    assert missed / 300 <= 0.04


# --- what to do about it --------------------------------------------------------------------

@pytest.mark.parametrize("level, raters", [("ordinal", 2), ("interval", 2), ("interval", 3)])
def test_the_low_end_allows_for_a_far_off_error_that_was_not_seen(level, raters):
    """Raters who slip by one step one time in ten, and by the whole scale one time in a hundred.
    Found in review: the low end was above the truth in up to 13% of such datasets."""
    rng = np.random.default_rng(3)

    def labels(n):
        truth, u = rng.integers(0, 5, n)[:, None], rng.random((n, raters))
        step = np.clip(truth + rng.choice([-1, 1], (n, raters)), 0, 4)
        return np.where(u < 0.01, np.where(truth < 2.5, 4, 0), np.where(u < 0.11, step, truth))

    def table(x):
        return np.stack([(x == c).sum(axis=1) for c in range(5)], axis=1).astype(float)
    big = table(labels(200_000))
    truth = _alpha(*_disagreement(big, np.ones((1, len(big))), list(range(5)), level))[0]
    missed = sum(_interval(table(labels(60)), list(range(5)), level, 200, 0.95, i).low > truth for i in range(300))
    assert missed / 300 <= 0.04


def test_items_to_settle_says_when_more_labels_are_the_wrong_answer():
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "example_labels.csv"))
    ci = alpha_ci(df)
    assert (verdict(ci, 0.5), items_to_settle(df, 0.5)) == ("verified", 0)
    assert (verdict(ci, 0.8), items_to_settle(df, 0.8)) == ("blocked", None)
    assert verdict(ci, 0.6) == "not settled" and 60 < items_to_settle(df, 0.6) < 600
    assert items_to_settle(df, 0.70) > 10_000               # 0.707 against a floor of 0.70


def test_items_to_settle_when_nobody_has_disagreed_yet():
    """Found in review: 702 at ten items and 318 at thirty, where a hundred settle it."""
    def agreed(n):
        return frame([(i, a, "xy"[i % 2]) for i in range(n) for a in "AB"])
    for n in (10, 30):
        need = items_to_settle(agreed(n), 0.9)
        assert n < need < 100
        assert verdict(alpha_ci(agreed(need)), 0.9) == "verified" != verdict(alpha_ci(agreed(int(need * 0.9))), 0.9)


def panel(n, label_of, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for i in range(n):
        truth = ["safe", "edge", "harm"][i % 3]
        rows += [(i, r, label_of(rng, r, truth)) for r in ("r1", "r2", "r3")]
    return frame(rows)


def test_one_rater_out_of_step_is_told_from_a_bad_rule():
    def one_rater(rng, r, truth):
        return "harm" if r == "r3" and truth == "edge" and rng.random() < 0.9 else truth
    found = diagnose(panel(120, one_rater), n_resamples=400)
    assert (found["cause"], found["rater"]) == ("one rater", "r3")
    assert "'harm' where the others agree on 'edge'" in found["text"]

    def bad_rule(rng, r, truth):
        return rng.choice(["edge", "harm"]) if truth == "edge" else truth
    found = diagnose(panel(120, bad_rule), n_resamples=400)
    assert found["cause"] == "rule" and "edge / harm" in found["text"]


def test_two_raters_cannot_tell_a_person_from_a_rule():
    df = panel(60, lambda rng, r, t: "harm" if r == "r3" and t == "edge" else t)
    pair = df[df["annotator"] != "r1"]
    assert diagnose(pair, n_resamples=100)["cause"] == "unknown"
    with pytest.raises(ValueError, match="three raters"):
        rater_effect(pair)
    assert diagnose(df[df["annotator"] != "r3"], n_resamples=100)["cause"] == "none"


def test_category_alpha_and_sources_point_at_the_weak_category():
    df = panel(90, lambda rng, r, t: rng.choice(["edge", "harm"]) if t == "edge" else t)
    assert category_alpha(df, n_resamples=100).index[-1] == "safe"
    by_pair, by_rater = disagreement_sources(df)
    assert list(by_pair.index) == ["edge / harm"] and by_pair["share"].iloc[0] == 1.0
    assert (by_rater["compared"] == 180).all()


def test_a_tie_has_no_majority_and_one_label_has_no_consensus():
    rep = item_report(frame([(1, "A", "x"), (1, "B", "y"), (2, "A", "x"), (2, "B", "x"), (3, "A", "y")]))
    assert list(rep["majority_label"]) == ["(tie)", "x"] and 3 not in set(rep["item_id"])


def test_repeatability():
    rows = [(i, "A", "x" if i % 2 else "y") for i in range(20)] * 2 + [(0, "B", "x")]
    table = repeatability(frame(rows))
    assert list(table.index) == ["A"] and table.loc["A", "same_label"] == 1.0
