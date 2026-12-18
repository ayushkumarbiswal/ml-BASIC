"""Tools added after comparing with standard books: thresholds, ranking, ranges, curves, columns, powers, groups, ratings, charts."""

import pytest

import mlbasic as ml

sklearn = pytest.importorskip("sklearn")

from sklearn.cluster import AgglomerativeClustering  # noqa: E402
from sklearn.metrics import precision_score, recall_score, roc_auc_score  # noqa: E402
from sklearn.preprocessing import PolynomialFeatures  # noqa: E402

LOANS = ml.data.example("loans")
GOAL = ml.goal(predict="approved", using=["income", "debt", "years_employed"])
PRACTICE, EXAM = ml.split(LOANS)


@pytest.mark.parametrize(
    "model",
    [
        ml.tree(PRACTICE, GOAL, depth=4),
        ml.nearest(PRACTICE, GOAL, k=7),
        ml.models.forest(PRACTICE, GOAL, trees=20),
        ml.models.chances(PRACTICE, GOAL),
        ml.models.odds(PRACTICE, GOAL),
        ml.models.boost(PRACTICE, GOAL, rounds=20),
    ],
    ids=lambda model: model.name,
)
def test_chances_thresholds_and_ranking_match_sklearn(model):
    shares = [model.chances(row) for row in EXAM]
    assert all(abs(sum(s.values()) - 1) < 1e-9 for s in shares)
    yes = [s.get("yes", 0.0) for s in shares]
    real = [1 if row["approved"] == "yes" else 0 for row in EXAM]
    assert abs(ml.checks.ranking(model, EXAM, "yes").score - roc_auc_score(real, yes)) < 1e-12
    table = ml.checks.thresholds(model, EXAM, "yes", cutoffs=(0.3, 0.5, 0.7)).table
    for cutoff, said, right_share, found_share in table:
        guesses = [1 if p >= cutoff else 0 for p in yes]
        if said:
            assert abs(right_share - precision_score(real, guesses)) < 1e-12
        assert abs(found_share - recall_score(real, guesses)) < 1e-12


def test_likely_range_holds_the_score():
    report = ml.check(ml.tree(PRACTICE, GOAL), EXAM)
    assert report.low <= report.score <= report.high
    numbers = ml.check(
        ml.line(*ml.split(ml.data.example("houses"))[:1], ml.goal(predict="price_lakh", using=["area_sqft"])),
        ml.split(ml.data.example("houses"))[1],
    )
    assert numbers.low <= numbers.average_miss <= numbers.high


def test_better_is_fair():
    tree = ml.tree(PRACTICE, GOAL)
    assert ml.checks.better(tree, tree, EXAM).share == 0.5
    assert ml.checks.better(ml.nearest(PRACTICE, GOAL, k=7), ml.baseline(PRACTICE, GOAL), EXAM).share > 0.95


def test_setting_curve_shows_memorising():
    curve = ml.checks.setting_curve(ml.Tree, "depth", [1, 3, 12], PRACTICE, GOAL)
    practice_scores = [p for _, p, _ in curve.points]
    assert practice_scores == sorted(practice_scores) and practice_scores[-1] > 0.99
    assert curve.best == 3


def test_pick_columns_and_mistakes_by():
    picked = ml.checks.pick_columns(
        ml.Tree(depth=3), PRACTICE, ml.goal(predict="approved", using=["city", "income", "debt"])
    )
    assert picked.columns[0] == "income" and "city" not in picked.columns
    by_city = ml.checks.mistakes_by(ml.tree(PRACTICE, GOAL), EXAM, "city")
    assert sum(by_city.totals.values()) == len(EXAM)


def test_powers_match_polynomial_features():
    rows = [{"a": 2.0, "b": 3.0}, {"a": -1.0, "b": 0.5}]
    ours = ml.data.powers(rows, ["a", "b"], degree=2, pairs=True)
    theirs = PolynomialFeatures(2, include_bias=False).fit_transform([[r["a"], r["b"]] for r in rows])
    for row, expected in zip(ours, theirs):
        assert [row["a"], row["b"], row["a^2"], row["a*b"], row["b^2"]] == list(expected)


@pytest.mark.parametrize("link,theirs", [("average", "average"), ("closest", "single"), ("farthest", "complete")])
def test_nested_groups_match_sklearn(link, theirs):
    rows = ml.data.example("customers")
    ours = ml.models.nested_groups(rows, using=["lat", "lon"], count=4, link=link, scaled=False)
    labels = AgglomerativeClustering(4, linkage=theirs).fit_predict([[r["lat"], r["lon"]] for r in rows])
    assert len(set(zip(ours.places, labels))) == 4


def test_ratings():
    table = ml.ratings.table(ml.data.example("ratings"), item="movie")
    assert abs(ml.ratings.likeness(table, 1, 2) - ml.ratings.likeness(table, 2, 1)) < 1e-12
    for title, guess in ml.ratings.suggest(table, 1, count=5):
        assert title not in table[1] and 1 <= guess <= 5


def test_charts_and_summaries():
    assert len(str(ml.charts.histogram(LOANS, "income", bins=6)).splitlines()) == 6
    assert len(str(ml.charts.scatter(LOANS, "income", "debt", height=10)).splitlines()) == 13
    together = ml.data.together(LOANS, ["income", "debt"])
    assert abs(together.table[("income", "income")] - 1) < 1e-12
    assert ml.data.counts(LOANS, "approved").pairs[0] == ("yes", 299)


def test_learning_path_points_to_real_programs():
    import pathlib

    folder = pathlib.Path(__file__).parent.parent / "programs"
    for lesson in ml.teach.LESSONS:
        if lesson[5]:
            assert (folder / lesson[5]).exists(), lesson[5]
