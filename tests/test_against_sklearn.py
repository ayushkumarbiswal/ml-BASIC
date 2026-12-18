"""Results compared with scikit-learn, the standard library these ideas come from.

scikit-learn is used only by the tests; ml-BASIC itself never imports it.
"""

import pytest

import mlbasic as ml

sklearn = pytest.importorskip("sklearn")

from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge  # noqa: E402
from sklearn.naive_bayes import GaussianNB, MultinomialNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402


def table(rows, columns):
    return [[row[c] for c in columns] for row in rows]


def accuracy(predictions, rows, target):
    return sum(1 for p, r in zip(predictions, rows) if p == r[target]) / len(rows)


IRIS = ml.data.example("iris")
IRIS_IN = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
LOANS = ml.data.example("loans")
LOAN_IN = ["income", "debt", "years_employed"]
HOUSES = ml.data.example("houses")
HOUSE_IN = ["area_sqft", "rooms", "age_years"]


@pytest.mark.parametrize("rows,inputs,target", [(IRIS, IRIS_IN, "kind"), (LOANS, LOAN_IN, "approved")])
@pytest.mark.parametrize("depth", [2, 3, 4])
def test_tree_accuracy_matches(rows, inputs, target, depth):
    practice, exam = ml.split(rows, seed=1)
    goal = ml.goal(predict=target, using=inputs)
    ours = accuracy(ml.tree(practice, goal, depth=depth).decide_all(exam), exam, target)
    theirs_model = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(
        table(practice, inputs), [r[target] for r in practice]
    )
    theirs = accuracy(theirs_model.predict(table(exam, inputs)), exam, target)
    assert abs(ours - theirs) <= 0.03


def test_regression_tree_matches():
    practice, exam = ml.split(HOUSES, seed=2)
    goal = ml.goal(predict="price_lakh", using=HOUSE_IN)
    ours = ml.tree(practice, goal, depth=4).decide_all(exam)
    theirs = (
        DecisionTreeRegressor(max_depth=4, random_state=0)
        .fit(table(practice, HOUSE_IN), [r["price_lakh"] for r in practice])
        .predict(table(exam, HOUSE_IN))
    )
    agree = sum(1 for a, b in zip(ours, theirs) if abs(a - b) < 1e-9) / len(exam)
    assert agree > 0.95


def test_nearest_matches_on_scaled_data():
    practice, exam = ml.split(IRIS, seed=3)
    goal = ml.goal(predict="kind", using=IRIS_IN)
    step = ml.scale(practice, columns=IRIS_IN)
    sp, se = step(practice), step(exam)
    ours = ml.nearest(sp, goal, k=5, scaled=False).decide_all(se)
    theirs = KNeighborsClassifier(5).fit(table(sp, IRIS_IN), [r["kind"] for r in sp]).predict(table(se, IRIS_IN))
    assert sum(1 for a, b in zip(ours, theirs) if a == b) / len(exam) >= 0.96


def test_nearest_numbers_match():
    practice, exam = ml.split(HOUSES, seed=3)
    goal = ml.goal(predict="price_lakh", using=HOUSE_IN)
    ours = ml.nearest(practice, goal, k=5, scaled=False).decide_all(exam)
    theirs = (
        KNeighborsRegressor(5)
        .fit(table(practice, HOUSE_IN), [r["price_lakh"] for r in practice])
        .predict(table(exam, HOUSE_IN))
    )
    assert sum(1 for a, b in zip(ours, theirs) if abs(a - b) < 1e-9) / len(exam) >= 0.95


def test_line_matches_least_squares():
    goal = ml.goal(predict="price_lakh", using=HOUSE_IN)
    ours = ml.line(HOUSES, goal)
    theirs = LinearRegression().fit(table(HOUSES, HOUSE_IN), [r["price_lakh"] for r in HOUSES])
    assert abs(ours.weights["start"] - theirs.intercept_) < 1e-6
    for name, value in zip(HOUSE_IN, theirs.coef_):
        assert abs(ours.weights[name] - value) < 1e-8


def test_shrink_matches_ridge():
    goal = ml.goal(predict="price_lakh", using=HOUSE_IN)
    ours = ml.line(HOUSES, goal, shrink=50.0)
    theirs = Ridge(alpha=50.0).fit(table(HOUSES, HOUSE_IN), [r["price_lakh"] for r in HOUSES])
    for name, value in zip(HOUSE_IN, theirs.coef_):
        assert abs(ours.weights[name] - value) < 1e-6


def test_chances_match_gaussian_naive_bayes():
    practice, exam = ml.split(IRIS, seed=4)
    goal = ml.goal(predict="kind", using=IRIS_IN)
    ours = ml.models.chances(practice, goal).decide_all(exam)
    theirs = GaussianNB().fit(table(practice, IRIS_IN), [r["kind"] for r in practice]).predict(table(exam, IRIS_IN))
    assert list(ours) == list(theirs)


def test_odds_match_logistic_regression():
    goal = ml.goal(predict="approved", using=LOAN_IN)
    scale = ml.scale(LOANS, columns=LOAN_IN, how="spread")
    rows = scale(LOANS)
    ours = ml.models.odds(rows, goal, shrink=1.0, scaled=False)
    theirs = LogisticRegression(C=1.0, tol=1e-10, max_iter=10000).fit(
        table(rows, LOAN_IN), [r["approved"] for r in rows]
    )
    weights = ours.weights["yes"]
    assert abs(weights[0] - theirs.intercept_[0]) < 1e-4
    for ours_w, theirs_w in zip(weights[1:], theirs.coef_[0]):
        assert abs(ours_w - theirs_w) < 1e-4


def test_groups_as_tight_as_kmeans():
    rows = ml.data.example("customers")
    ours = ml.groups(rows, using=["lat", "lon"], count=3, scaled=False)
    theirs = KMeans(3, n_init=10, random_state=0).fit(table(rows, ["lat", "lon"]))
    assert ours.spread <= theirs.inertia_ * 1.01


def test_main_directions_match_pca():
    ours = ml.models.main_directions(IRIS, using=IRIS_IN, count=2)
    theirs = PCA(2).fit(table(IRIS, IRIS_IN))
    for mine, other in zip(ours.directions, theirs.components_):
        sign = 1 if mine[0] * other[0] >= 0 else -1
        assert all(abs(a - sign * b) < 1e-6 for a, b in zip(mine, other))
    assert all(abs(a - b) < 1e-6 for a, b in zip(ours.shares, theirs.explained_variance_ratio_))


def test_forest_close_to_random_forest():
    practice, exam = ml.split(LOANS, seed=6)
    goal = ml.goal(predict="approved", using=LOAN_IN)
    ours = accuracy(ml.models.forest(practice, goal, trees=50).decide_all(exam), exam, "approved")
    theirs_model = RandomForestClassifier(50, random_state=0).fit(
        table(practice, LOAN_IN), [r["approved"] for r in practice]
    )
    theirs = accuracy(theirs_model.predict(table(exam, LOAN_IN)), exam, "approved")
    assert abs(ours - theirs) <= 0.05


def test_boost_close_to_adaboost():
    practice, exam = ml.split(LOANS, seed=6)
    goal = ml.goal(predict="approved", using=LOAN_IN)
    ours = accuracy(ml.models.boost(practice, goal, rounds=50).decide_all(exam), exam, "approved")
    theirs_model = AdaBoostClassifier(n_estimators=50, random_state=0).fit(
        table(practice, LOAN_IN), [r["approved"] for r in practice]
    )
    theirs = accuracy(theirs_model.predict(table(exam, LOAN_IN)), exam, "approved")
    assert abs(ours - theirs) <= 0.05


def test_word_counts_match_multinomial_naive_bayes():
    messages = ml.data.example("messages")
    practice, exam = ml.split(messages, seed=8)
    goal = ml.goal(predict="label", using=["text"])
    ours = ml.text.word_counts(practice, goal).decide_all(exam)
    vectoriser = CountVectorizer(tokenizer=ml.text.words, lowercase=False, token_pattern=None)
    counts = vectoriser.fit_transform([r["text"] for r in practice])
    theirs = (
        MultinomialNB(alpha=1.0)
        .fit(counts, [r["label"] for r in practice])
        .predict(vectoriser.transform([r["text"] for r in exam]))
    )
    assert list(ours) == list(theirs)
