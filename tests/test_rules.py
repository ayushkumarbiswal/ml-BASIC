"""The library's own promises: import rules, exam protection, saving, both styles, examples."""

import subprocess
import sys

import pytest

import mlbasic as ml

STAGE_1 = """
import mlbasic as ml
loans = ml.data.example("loans")
practice, exam = ml.split(loans)
goal = ml.goal(predict="approved", using=["income", "debt"])
for model in (ml.baseline(practice, goal), ml.models.rule(practice, goal), ml.tree(practice, goal)):
    str(ml.check(model, exam))
    model.reasons(exam[0])
ml.save(ml.tree(practice, goal), PATH)
ml.open_model(PATH)
ml.links.suggest(ml.data.example("friends"), "Asha")
ml.text.scripts("hello")
tree = ml.tree(practice, goal)
str(ml.data.describe(loans)); str(ml.data.counts(loans, "city"))
str(ml.charts.histogram(loans, "income")); str(ml.charts.scatter(loans, "income", "debt", mark_by="approved"))
str(ml.charts.bars(loans, "city")); str(ml.charts.line([1, 3, 2, 5]))
str(ml.checks.setting_curve(ml.Tree, "depth", [1, 2], practice, goal, count=3))
str(ml.checks.thresholds(tree, exam, "yes")); str(ml.checks.ranking(tree, exam, "yes"))
str(ml.checks.mistakes_by(tree, exam, "city")); str(ml.checks.better(tree, ml.baseline(practice, goal), exam))
str(ml.checks.pick_columns(ml.Tree(depth=2), practice, goal, count=1))
ml.data.powers(loans[:5], ["income"])
ml.teach.path(3)
cards = ml.data.example("animals")
cgoal = ml.goal(predict="kind", using=["legs", "flies", "lives_in_water"])
str(ml.checks.unfamiliar(cards[:20], cards[20:], cgoal))
str(ml.use.card(ml.tree(cards, cgoal), cards, by="lives_in_water", path=PATH + ".card"))
ml.data.labelled({"yes": ["good", "great"], "no": ["bad"]})
ml.teach.cycle()
ml.text.normalise("The players were playing", shorten_words=True); str(ml.text.word_table(["a cat", "a dog"]))
"""

STAGE_2 = """
import mlbasic as ml
loans = ml.data.example("loans")
practice, exam = ml.split(loans)
goal = ml.goal(predict="approved", using=["income", "debt"])
str(ml.check(ml.nearest(practice, goal), exam))
ml.groups(loans, using=["income", "debt"], count=3)
ml.models.outliers(loans, using=["income", "debt"])
step = ml.scale(practice, columns=["income"]); step(exam)
str(ml.checks.cross_check(ml.Tree(depth=2), practice, goal))
ml.places.distance_km((20.29, 85.82), (20.46, 85.88))
ml.sounds.features(ml.data.example("sounds")[0]["sound"])
ml.models.nested_groups(loans[:60], using=["income", "debt"])
table = ml.ratings.table(ml.data.example("ratings"), item="movie"); ml.ratings.suggest(table, 1)
str(ml.data.together(loans, ["income", "debt"]))
ml.images.apply_kernel(ml.images.from_values(list(range(16)), 4), "blur")
ml.images.pool(ml.images.shift(ml.images.from_values(list(range(16)), 4), 1, 0), 2)
str(ml.checks.next_step(ml.Tree(depth=2), practice, goal))
"""

FIVE = {"math", "random", "csv", "json", "datetime"}


def run(code, tmp_path):
    script = (
        "import sys\n"
        "before = set(sys.modules)\n"
        f"PATH = {str(tmp_path / 'model.txt')!r}\n"
        + code
        + "\nprint('LOADED:' + ','.join(sorted(m for m in set(sys.modules) - before if not m.startswith('mlbasic'))))\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    marked = [line for line in result.stdout.splitlines() if line.startswith("LOADED:")]
    return set(filter(None, marked[-1][len("LOADED:") :].split(",")))


def allowed(modules):
    script = f"import sys\nbefore = set(sys.modules)\nimport {', '.join(modules)}\nprint(','.join(sorted(set(sys.modules) - before)))"
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout.strip()
    return set(filter(None, out.split(",")))


def test_stage_1_imports_nothing(tmp_path):
    assert run(STAGE_1, tmp_path) == set()


def test_stage_2_uses_at_most_math_and_random(tmp_path):
    assert run(STAGE_2, tmp_path) <= allowed(["math", "random"])


def test_library_never_imports_beyond_the_five(tmp_path):
    code = (
        STAGE_2
        + """
ml.models.chances(practice, goal); ml.models.forest(practice, goal, trees=5); ml.models.boost(practice, goal, rounds=5)
ml.models.odds(practice, goal); ml.text.word_counts(ml.data.example("messages"), ml.goal(predict="label", using=["text"]))
ml.series.date_parts(ml.data.example("sales")[:3])
str(ml.text.word_table(["a cat sat", "a dog sat"], weights=True))
str(ml.checks.surprise(ml.models.chances(practice, goal), exam))
"""
    )
    assert run(code, tmp_path) <= allowed(sorted(FIVE))


def test_models_refuse_exam_records():
    practice, exam = ml.split(ml.data.example("loans"))
    goal = ml.goal(predict="approved", using=["income", "debt"])
    with pytest.raises(ValueError, match="set aside for the exam"):
        ml.tree(exam, goal)
    final = ml.data.combine(practice, exam)
    assert ml.tree(final, goal).learned


def test_both_styles_give_the_same_model():
    practice, exam = ml.split(ml.data.example("iris"))
    goal = ml.goal(predict="kind")
    pairs = [
        (ml.tree(practice, goal, depth=3), ml.Tree(depth=3).learn(practice, goal)),
        (ml.nearest(practice, goal, k=3), ml.Nearest(k=3).learn(practice, goal)),
        (ml.weights(practice, goal), ml.Weights().learn(practice, goal)),
        (ml.models.forest(practice, goal, trees=5), ml.models.Forest(trees=5).learn(practice, goal)),
    ]
    for a, b in pairs:
        assert ml.teach.same(a, b, exam).agree


def every_model():
    loans = ml.data.example("loans")
    practice, exam = ml.split(loans)
    goal = ml.goal(predict="approved", using=["income", "debt", "years_employed", "city"])
    numbers = ml.goal(predict="approved", using=["income", "debt", "years_employed"])
    houses = ml.data.example("houses")
    hp, he = ml.split(houses)
    price = ml.goal(predict="price_lakh", using=["area_sqft", "rooms", "age_years", "city"])
    price_numbers = ml.goal(predict="price_lakh", using=["area_sqft", "rooms", "age_years"])
    messages = ml.data.example("messages")
    mp, me = ml.split(messages)
    return [
        (ml.baseline(practice, goal), exam),
        (ml.models.rule(practice, goal), exam),
        (ml.tree(practice, goal), exam),
        (ml.tree(hp, price, depth=4), he),
        (ml.models.forest(practice, goal, trees=5), exam),
        (ml.models.boost(practice, goal, rounds=10), exam),
        (ml.nearest(practice, numbers), exam),
        (ml.models.chances(practice, goal), exam),
        (ml.weights(practice, numbers), exam),
        (ml.line(hp, price_numbers), he),
        (ml.models.odds(practice, numbers), exam),
        (ml.groups(loans, using=["income", "debt"]), exam),
        (ml.models.nested_groups(loans[:80], using=["income", "debt"]), exam),
        (ml.models.chain(hp, price_numbers, steps=[ml.data.Powers(["area_sqft"])], model=ml.Line()), he),
        (ml.models.outliers(loans, using=["income", "debt"]), exam),
        (ml.models.main_directions(loans, using=["income", "debt", "years_employed"]), exam),
        (ml.models.chain(practice, goal, steps=[ml.data.ToNumbers()], model=ml.Nearest(k=3)), exam),
        (ml.text.word_counts(mp, ml.goal(predict="label", using=["text"])), me),
    ]


@pytest.mark.parametrize("model,rows", every_model(), ids=lambda value: getattr(value, "name", ""))
def test_save_and_open_every_model(model, rows, tmp_path):
    path = tmp_path / "model.txt"
    ml.save(model, str(path))
    again = ml.open_model(str(path))
    assert type(again) is type(model)
    assert [again.decide(r) for r in rows] == [model.decide(r) for r in rows]
    assert isinstance(model.reasons(rows[0]), str)


def test_every_example_loads():
    from mlbasic.examples import EXAMPLES

    for name in EXAMPLES:
        assert len(ml.data.example(name)) > 0
    assert "loans" in str(ml.data.example("list"))


def test_friendly_errors():
    loans = ml.data.example("loans")
    with pytest.raises(TypeError, match="to_numbers"):
        ml.nearest(loans, ml.goal(predict="approved", using=["city"]))
    with pytest.raises(ValueError, match="predicts numbers"):
        ml.line(loans, ml.goal(predict="approved", using=["income"]))
    with pytest.raises(AttributeError, match="columns are"):
        _ = loans[0].salary
    with pytest.raises(KeyError, match="not in the records"):
        ml.tree(loans, ml.goal(predict="approved", using=["salary"]))


def test_data_steps_learn_from_practice_only():
    practice, exam = ml.split(ml.data.example("houses"))
    step = ml.scale(practice, columns=["area_sqft"])
    assert min(r["area_sqft"] for r in step(practice)) == 0.0
    assert isinstance(step(exam)[0], type(exam[0]))
    numbers = ml.data.to_numbers(practice, columns=["city"])
    assert "city=Puri" in numbers(exam)[0]


def test_dataset_and_plain_list_both_work():
    rows = ml.Dataset.load(ml.data.example("iris"))
    practice, exam = ml.split(rows)
    assert isinstance(practice, ml.Dataset) and isinstance(exam, ml.Dataset)
    assert practice.values("kind") == ["setosa", "versicolor", "virginica"]
    assert len(rows.where(lambda r: r.kind == "setosa")) == 50
    plain_practice, _ = ml.split(list(rows))
    assert type(plain_practice) is list


def test_tree_as_code_runs():
    practice, exam = ml.split(ml.data.example("iris"))
    model = ml.tree(practice, ml.goal(predict="kind"), depth=3)
    space = {}
    exec(str(model.as_code()), space)
    assert all(space["decide"](row) == model.decide(row) for row in exam)


def test_text_file_round_trip():
    from mlbasic import textfile

    value = {"a": [1, 2.5, "x\ny", None, True], "b": {"c": 'ନମସ୍କାର "quoted"'}, "d": float("inf")}
    assert textfile.read(textfile.write(value)) == value
