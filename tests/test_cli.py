"""Tests for the command-line interface.

These cover the things a client hits first: their columns aren't named ours,
their file is missing, their panel is ragged. Exit codes are tested explicitly
because they are the contract for using this in CI.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

import cli

LABELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "data", "example_labels.csv")
CATS = "compliant,borderline,violation"


def run(args):
    """Invoke the CLI, returning its exit status."""
    return cli.main(args)


def test_runs_on_the_bundled_data():
    assert run([LABELS, "--no-ci", "--quiet"]) == cli.EXIT_OK


def test_json_output_has_the_headline_numbers(tmp_path):
    out = tmp_path / "audit.json"
    run([LABELS, "--no-ci", "--quiet", "--json", str(out)])
    data = json.loads(out.read_text())

    for key in ("n_items", "n_annotators", "n_labels", "percent_agreement",
                "krippendorff_alpha", "fleiss_kappa", "review_queue_size"):
        assert key in data
    assert data["n_items"] == 60
    assert data["n_annotators"] == 3
    assert 0.0 < data["krippendorff_alpha"] < 1.0


def test_intervals_are_reported_with_their_seed(tmp_path):
    out = tmp_path / "audit.json"
    run([LABELS, "--quiet", "--resamples", "100", "--seed", "7", "--json", str(out)])
    ci = json.loads(out.read_text())["alpha_ci"]
    assert ci["low"] <= ci["high"]
    assert ci["seed"] == 7
    assert ci["n_resamples"] == 100


def test_columns_can_be_mapped(tmp_path):
    """A client's CSV will not use our column names."""
    src = tmp_path / "theirs.csv"
    src.write_text(
        "unit,rater,verdict\n"
        "u1,a,yes\nu1,b,yes\n"
        "u2,a,no\nu2,b,no\n"
        "u3,a,yes\nu3,b,no\n"
    )
    out = tmp_path / "o.json"
    status = run([str(src), "--item-col", "unit", "--annotator-col", "rater",
                  "--label-col", "verdict", "--no-ci", "--quiet",
                  "--json", str(out)])
    assert status == cli.EXIT_OK
    assert json.loads(out.read_text())["n_items"] == 3


def test_unmapped_columns_name_what_the_file_actually_has(tmp_path, capsys):
    src = tmp_path / "theirs.csv"
    src.write_text("unit,rater,verdict\nu1,a,yes\nu1,b,yes\n")
    with pytest.raises(SystemExit) as exc:
        run([str(src), "--no-ci", "--quiet"])
    assert exc.value.code == cli.EXIT_BAD_INPUT
    err = capsys.readouterr().err
    assert "unit" in err and "rater" in err      # tells them the real names


def test_missing_file_exits_two(tmp_path):
    with pytest.raises(SystemExit) as exc:
        run([str(tmp_path / "nope.csv"), "--quiet"])
    assert exc.value.code == cli.EXIT_BAD_INPUT


def test_ordinal_requires_an_explicit_category_order():
    """Alphabetical order would silently change the answer, so refuse to guess."""
    with pytest.raises(SystemExit) as exc:
        run([LABELS, "--level", "ordinal", "--no-ci", "--quiet"])
    assert exc.value.code == cli.EXIT_BAD_INPUT


def test_ordinal_runs_when_the_order_is_given(tmp_path):
    out = tmp_path / "o.json"
    status = run([LABELS, "--level", "ordinal", "--categories", CATS,
                  "--no-ci", "--quiet", "--json", str(out)])
    assert status == cli.EXIT_OK
    data = json.loads(out.read_text())
    assert data["alpha_level"] == "ordinal"
    # ordinal scores higher here: most disagreement is between adjacent categories
    assert data["krippendorff_alpha"] > 0.75


def test_fail_under_gates_on_the_interval_not_the_point(tmp_path):
    """The behaviour that makes this usable in CI.

    Point estimate 0.706 clears a 0.70 floor. The interval does not, so the
    run fails and says the sample cannot settle the question.
    """
    out = tmp_path / "o.json"
    status = run([LABELS, "--quiet", "--resamples", "300",
                  "--fail-under", "0.70", "--json", str(out)])
    gate = json.loads(out.read_text())["fail_under"]
    assert status == cli.EXIT_BELOW_THRESHOLD
    assert gate["passed"] is False
    assert gate["undecided"] is True
    assert "interval low" in gate["basis"]


def test_fail_under_passes_on_a_floor_the_data_clears(tmp_path):
    out = tmp_path / "o.json"
    status = run([LABELS, "--quiet", "--resamples", "300",
                  "--fail-under", "0.40", "--json", str(out)])
    assert status == cli.EXIT_OK
    assert json.loads(out.read_text())["fail_under"]["passed"] is True


def test_ragged_panel_reports_alpha_and_explains_the_missing_kappa(tmp_path):
    """Fleiss' kappa can't score this; alpha can. The JSON says why."""
    src = tmp_path / "ragged.csv"
    rows = ["item_id,annotator,label"]
    for i in range(12):
        rows += [f"i{i},a,yes", f"i{i},b,yes"]
        if i % 2 == 0:
            rows.append(f"i{i},c,no")
    src.write_text("\n".join(rows) + "\n")

    out = tmp_path / "o.json"
    status = run([str(src), "--no-ci", "--quiet", "--json", str(out)])
    data = json.loads(out.read_text())
    assert status == cli.EXIT_OK
    assert data["fleiss_kappa"] is None
    assert "raters per item" in data["fleiss_note"]
    assert data["krippendorff_alpha"] == data["krippendorff_alpha"]   # not NaN


def test_review_queue_and_figures_are_written(tmp_path):
    queue = tmp_path / "queue.csv"
    figs = tmp_path / "figs"
    run([LABELS, "--no-ci", "--quiet", "--queue", str(queue),
         "--figures", str(figs)])
    assert queue.exists() and queue.read_text().startswith("item_id")
    assert (figs / "pairwise_kappa.png").exists()
    assert (figs / "category_consensus.png").exists()


def test_two_raters_get_a_kappa_with_its_interval(tmp_path):
    src, out = tmp_path / "two.csv", tmp_path / "o.json"
    rows = [f"i{i},{who},{'yes' if (i + (who == 'b' and i % 10 == 0)) % 2 else 'no'}" for i in range(60) for who in "ab"]
    src.write_text("\n".join(["item_id,annotator,label"] + rows) + "\n")
    assert run([str(src), "--quiet", "--fail-under", "0.50", "--json", str(out)]) == cli.EXIT_OK
    data = json.loads(out.read_text())
    alpha, kappa = data["readings"]
    assert (alpha["check"], kappa["check"]) == ("Krippendorff's alpha", "Cohen's kappa") and "fails" not in kappa
    assert kappa["value"] == pytest.approx(0.8) and kappa["low"] < 0.75 and kappa["state"] == "reported"
    assert data["pairwise_ci"]["a & b"]["kappa"] == kappa["value"]


def test_three_raters_get_an_interval_for_every_pair(tmp_path):
    out = tmp_path / "o.json"
    run([LABELS, "--quiet", "--json", str(out)])
    data = json.loads(out.read_text())
    assert list(data["pairwise_ci"]) == ["ann_2 & ann_3", "ann_1 & ann_3", "ann_1 & ann_2"] and len(data["readings"]) == 1


def test_a_floor_given_twice_is_an_error(capsys):
    with pytest.raises(SystemExit) as e:
        run([LABELS, "--fail-under", "0.70", "--quiet", "--fail-under", "0.10"])
    assert e.value.code == cli.EXIT_BAD_INPUT and "twice" in capsys.readouterr().err
