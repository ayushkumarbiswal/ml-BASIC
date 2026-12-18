"""The written-out loop versions must give the same answers as the library."""

import pytest

import mlbasic as ml
from mlbasic.written import baseline as w_baseline
from mlbasic.written import chance as w_chance
from mlbasic.written import check as w_check
from mlbasic.written import groups as w_groups
from mlbasic.written import line as w_line
from mlbasic.written import nearest as w_nearest
from mlbasic.written import nudge as w_nudge
from mlbasic.written import rule as w_rule
from mlbasic.written import scale as w_scale
from mlbasic.written import split as w_split
from mlbasic.written import tree as w_tree
from mlbasic.written import weights as w_weights

LOANS = ml.data.example("loans")
LOAN_GOAL = ml.goal(predict="approved", using=["income", "debt", "years_employed"], kind="answers")
IRIS = ml.data.example("iris")
IRIS_GOAL = ml.goal(
    predict="kind", using=["sepal_length", "sepal_width", "petal_length", "petal_width"], kind="answers"
)
FRUIT = ml.data.example("fruit")
FRUIT_GOAL = ml.goal(predict="kind", using=["red", "green", "blue"], kind="answers")
CASES = [(LOANS, LOAN_GOAL), (IRIS, IRIS_GOAL), (FRUIT, FRUIT_GOAL)]


def same_everywhere(a, b, rows):
    report = ml.teach.same(a, b, rows)
    assert report.agree, str(report)


def test_chance_matches_library():
    mine, theirs = w_chance.Chance(7), ml.parts.Chance(7)
    assert [mine.number() for _ in range(50)] == [theirs.number() for _ in range(50)]
    assert w_chance.shuffle(range(30), w_chance.Chance(3)) == ml.parts.shuffle(range(30), ml.parts.Chance(3))


def test_split_matches_library():
    practice, exam = ml.split(LOANS, keep_aside=0.2, seed=5)
    mine_practice, mine_exam = w_split.split(LOANS, keep_aside=0.2, seed=5)
    assert [dict(r) for r in practice] == [dict(r) for r in mine_practice]
    assert [dict(r) for r in exam] == [dict(r) for r in mine_exam]


@pytest.mark.parametrize("rows,goal", CASES)
def test_baseline(rows, goal):
    practice, exam = ml.split(rows)
    same_everywhere(ml.baseline(practice, goal), w_baseline.baseline(practice, goal), exam)


@pytest.mark.parametrize("rows,goal", CASES)
def test_rule(rows, goal):
    practice, exam = ml.split(rows)
    library = ml.models.rule(practice, goal)
    mine = w_rule.rule(practice, goal)
    assert (library.column, library.limit, library.mistakes) == (mine.column, mine.limit, mine.mistakes)
    same_everywhere(library, mine, exam)


@pytest.mark.parametrize("rows,goal", CASES)
@pytest.mark.parametrize("depth", [1, 2, 3, 5])
def test_tree(rows, goal, depth):
    practice, exam = ml.split(rows)
    same_everywhere(
        ml.tree(practice, goal, depth=depth), w_tree.tree(practice, goal, depth=depth), list(practice) + list(exam)
    )


@pytest.mark.parametrize("rows,goal", CASES)
@pytest.mark.parametrize("k", [1, 3, 5])
def test_nearest(rows, goal, k):
    practice, exam = ml.split(rows)
    same_everywhere(ml.nearest(practice, goal, k=k), w_nearest.nearest(practice, goal, k=k), exam)


@pytest.mark.parametrize("rows,goal", [(LOANS, LOAN_GOAL), (FRUIT, FRUIT_GOAL)])
def test_weights(rows, goal):
    practice, exam = ml.split(rows)
    same_everywhere(ml.weights(practice, goal, rounds=50), w_weights.weights(practice, goal, rounds=50), exam)


def test_line_and_nudging():
    houses = ml.data.example("houses")
    goal = ml.goal(predict="price_lakh", using=["area_sqft", "rooms", "age_years"])
    practice, exam = ml.split(houses)
    library = ml.line(practice, goal)
    mine = w_line.line(practice, goal)
    for row in exam:
        assert abs(library.decide(row) - mine.decide(row)) < 1e-9

    scale = ml.scale(practice, columns=goal.using)
    small_practice, small_exam = scale(practice), scale(exam)
    solved = ml.line(small_practice, goal)
    nudged = w_nudge.nudge(ml.Line.blank(goal), small_practice, goal, steps=3000)
    assert ml.teach.same(nudged, solved, small_exam, tolerance=0.01).agree


def test_groups():
    rows = ml.data.example("customers")
    library = ml.groups(rows, using=["lat", "lon"], count=3, tries=1, seed=9)
    mine = w_groups.groups(rows, ["lat", "lon"], count=3, seed=9)
    same_everywhere(library, mine, rows)


def test_scale_and_check():
    practice, exam = ml.split(LOANS)
    ranges = w_scale.learn_ranges(practice, LOAN_GOAL.using)
    step = ml.scale(practice, columns=LOAN_GOAL.using)
    for name in LOAN_GOAL.using:
        assert ranges[name] == (step.centre[name], step.size[name])
    model = ml.tree(practice, LOAN_GOAL)
    assert w_check.check(model, exam, LOAN_GOAL) == ml.check(model, exam).score


def test_show_prints_every_written_form(capsys):
    for name in [
        "rule",
        "tree",
        "nearest",
        "weights",
        "line",
        "nudge",
        "groups",
        "check",
        "split",
        "scale",
        "chance",
        "baseline",
    ]:
        ml.show(name)
        assert "def " in capsys.readouterr().out or name == "chance"
    ml.show(ml.tree)
    assert "def grow" in capsys.readouterr().out
