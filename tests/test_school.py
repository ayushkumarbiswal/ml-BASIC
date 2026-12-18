"""Tools added after comparing with school AI courses: balance (F1), unfamiliar records,
model cards, labelled examples, kernels, text cleaning and the bag of words, animal cards."""

import math

import pytest

import mlbasic as ml

sklearn = pytest.importorskip("sklearn")

from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score  # noqa: E402

CARDS = ml.data.example("animals")
CARD_GOAL = ml.goal(
    predict="kind",
    using=["hair", "feathers", "scales", "lays_eggs", "gives_milk", "lives_in_water", "flies", "legs", "fins"],
)


def test_animal_cards():
    assert len(CARDS) == 50
    assert ml.data.counts(CARDS, "kind").pairs == [("mammal", 18), ("bird", 14), ("fish", 10), ("reptile", 8)]
    assert {card.name for card in CARDS if card.kind == "mammal" and card.lays_eggs == "yes"} == {"platypus"}


@pytest.mark.parametrize("which", ["loans", "animals"])
def test_balance_is_f1_and_matches_sklearn(which):
    if which == "loans":
        rows = ml.data.example("loans")
        goal = ml.goal(predict="approved", using=["income", "debt", "years_employed"])
        practice, exam = ml.split(rows)
        model = ml.tree(practice, goal, depth=2)
    else:
        practice, exam = ml.split(CARDS, keep_aside=0.4, seed=3)
        goal = CARD_GOAL
        model = ml.tree(practice, ml.goal(predict="kind", using=["legs", "flies", "lives_in_water"]))
    report = ml.check(model, exam)
    real = [row[goal.predict] for row in exam]
    said = [model.decide(row) for row in exam]
    for answer, numbers in report.per_answer.items():
        assert numbers["balance"] == pytest.approx(
            f1_score(real, said, labels=[answer], average=None, zero_division=0)[0]
        )
        assert numbers["right_when_said"] == pytest.approx(
            precision_score(real, said, labels=[answer], average=None, zero_division=0)[0]
        )
        assert numbers["found"] == pytest.approx(
            recall_score(real, said, labels=[answer], average=None, zero_division=0)[0]
        )
    assert "balance" in str(report)


def test_unfamiliar_finds_new_values_and_answers():
    usual = [card for card in CARDS if card.kind in ("mammal", "bird") and card.legs > 0]
    others = [card for card in CARDS if card not in usual]
    found = ml.checks.unfamiliar(usual, others, CARD_GOAL)
    assert found.new_answers == ["fish", "reptile"]
    zero_legs = {i for i, card in enumerate(others) if card.legs == 0}
    assert zero_legs <= set(found.records)
    first = min(zero_legs)
    assert any("legs 0 is outside 2 to 4" in reason for reason in found.reasons[first])
    lizard = [i for i, card in enumerate(others) if card.name == "lizard"][0]
    assert found.reasons[lizard] == ["scales 'yes' never appears in practice"]
    same = ml.checks.unfamiliar(CARDS, CARDS, CARD_GOAL)
    assert same.records == [] and str(same).startswith("All 50 records")


def test_model_card(tmp_path):
    goal = ml.goal(predict="kind", using=["legs", "lives_in_water", "flies"])
    usual = [card for card in CARDS if card.kind != "reptile"]
    model = ml.tree(usual, goal)
    path = tmp_path / "card.txt"
    card = ml.use.card(model, CARDS, title="Animals", use_for="a game", not_for="biology exams", by="kind", path=path)
    text = str(card)
    for part in [
        "MODEL CARD: Animals",
        "predicts kind from legs, lives_in_water, flies",
        "Learned from:   42",
        "Mistakes by kind:",
        "Use it for:     a game",
        "Not for:        biology exams",
        "It misses most real 'reptile' records",
        "Mistakes are uneven: kind 'reptile'",
    ]:
        assert part in text, part
    assert path.read_text(encoding="utf-8").startswith("MODEL CARD")

    def by_hand(row):
        return "bird" if row.flies == "yes" else "mammal"

    assert "a rule written by hand" in str(ml.use.card(by_hand, CARDS, goal))
    houses = ml.data.example("houses")
    hp, he = ml.split(houses)
    price = ml.goal(predict="price_lakh", using=["area_sqft", "rooms"])
    assert "average miss" in str(ml.use.card(ml.tree(hp, price), he))


def test_labelled():
    rows = ml.data.labelled({"ripe": [{"red": 200}, {"red": 210}], "unripe": {"red": 90}})
    assert rows == [{"red": 200, "answer": "ripe"}, {"red": 210, "answer": "ripe"}, {"red": 90, "answer": "unripe"}]
    text = ml.data.labelled({"spam": ["win now", "free prize"], "normal": "see you"}, answer="label")
    assert text[2] == {"text": "see you", "label": "normal"}
    model = ml.text.word_counts(text, ml.goal(predict="label", using=["text"]))
    assert model.decide({"text": "free prize now"}) == "spam"


def test_kernels_match_scipy():
    ndimage = pytest.importorskip("scipy.ndimage")
    import numpy as np

    digit = ml.data.example("digits")[5]
    picture = ml.images.from_values([digit[f"p{i}"] for i in range(64)], width=8, top=16)
    array = np.array(picture.rows, dtype=float)
    for name, kernel in ml.images.KERNELS.items():
        mine = ml.images.apply_kernel(picture, name, keep_in_range=False).rows
        theirs = ndimage.correlate(array, np.array(kernel, dtype=float), mode="nearest")
        assert np.allclose(mine, theirs), name
    same = ml.images.apply_kernel(picture, [[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    assert same.rows == picture.rows
    kept = ml.images.apply_kernel(picture, "outline")
    assert all(0 <= value <= 16 for row in kept.rows for value in row)
    with pytest.raises(ValueError):
        ml.images.apply_kernel(picture, [[1, 1], [1, 1]])


def test_text_cleaning():
    assert ml.text.normalise("The cat is on the mat!") == ["cat", "mat"]
    assert ml.text.normalise("The cat", drop=()) == ["the", "cat"]
    shortened = [
        ml.text.shorten(w) for w in ["running", "stopped", "plays", "played", "studies", "happily", "falling", "bus"]
    ]
    assert shortened == ["run", "stop", "play", "play", "study", "happy", "fall", "bus"]


def test_word_table_matches_count_vectorizer_and_textbook_tfidf():
    texts = ["Aman and Anil are stressed", "Aman went to a therapist", "Anil went to download a health chatbot"]
    table = ml.text.word_table(texts)
    counter = CountVectorizer(vocabulary=table.vocabulary, token_pattern=r"(?u)\b\w+\b")
    theirs = counter.fit_transform(texts).toarray()
    for row, their_row in zip(table.rows, theirs):
        assert [row[word] for word in table.vocabulary] == list(their_row)
    weighted = ml.text.word_table(texts, weights=True)
    assert weighted.rows[0]["aman"] == pytest.approx(math.log10(3 / 2))
    assert weighted.rows[1]["therapist"] == pytest.approx(math.log10(3))
    assert table.in_texts["went"] == 2


def test_cycle_and_new_lessons(capsys):
    ml.teach.cycle()
    out = capsys.readouterr().out
    for stage in ["Problem scoping", "Data acquisition", "Data exploration", "Modelling", "Evaluation", "Deployment"]:
        assert stage in out
    numbers = [lesson[0] for lesson in ml.teach.LESSONS]
    assert numbers == list(range(1, len(numbers) + 1))
    programs = [lesson[5] for lesson in ml.teach.LESSONS if lesson[5]]
    assert [int(name[:2]) for name in programs] == [lesson[0] for lesson in ml.teach.LESSONS if lesson[5]]


def test_every_program_ends_with_try():
    import pathlib

    for program in (pathlib.Path(__file__).parent.parent / "programs").glob("*.py"):
        assert "\n# TRY\n# 1. " in program.read_text(encoding="utf-8"), program.name
