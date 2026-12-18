"""Tools added after comparing with Goodfellow, Bengio and Courville, Deep Learning:
surprise (cross-entropy), next_step (practical methodology), pooling and shifting."""

import pytest

import mlbasic as ml

sklearn = pytest.importorskip("sklearn")

from sklearn.metrics import log_loss  # noqa: E402

LOANS = ml.data.example("loans")
GOAL = ml.goal(predict="approved", using=["income", "debt", "years_employed"])
PRACTICE, EXAM = ml.split(LOANS)


@pytest.mark.parametrize(
    "model",
    [
        ml.models.chances(PRACTICE, GOAL),
        ml.models.odds(PRACTICE, GOAL),
        ml.nearest(PRACTICE, GOAL, k=7),
        ml.models.forest(PRACTICE, GOAL, trees=10),
        ml.tree(PRACTICE, GOAL, depth=8),
    ],
    ids=lambda m: m.name,
)
def test_surprise_matches_log_loss(model):
    found = ml.checks.surprise(model, EXAM)
    real = [row.approved for row in EXAM]
    chances = [[model.chances(row).get("no", 0.0), model.chances(row).get("yes", 0.0)] for row in EXAM]
    assert found.nats == pytest.approx(log_loss(real, chances, labels=["no", "yes"]), rel=1e-6)


def test_surprise_baseline_and_certain_mistakes():
    deep = ml.tree(PRACTICE, GOAL, depth=12)
    found = ml.checks.surprise(deep, EXAM)
    assert found.sure_and_wrong > 0 and "certain and wrong" in str(found)
    shares = [sum(1 for row in EXAM if row.approved == a) / len(EXAM) for a in ("no", "yes")]
    import math

    assert found.baseline_bits == pytest.approx(-sum(s * math.log2(s) for s in shares))
    with pytest.raises(ValueError):
        houses = ml.data.example("houses")
        ml.checks.surprise(ml.tree(houses, ml.goal(predict="price_lakh", using=["rooms"])), houses)


def test_next_step_tells_the_three_cases_apart():
    simple = ml.checks.next_step(ml.Tree(depth=1), PRACTICE, GOAL, aim=0.9)
    assert simple.advice[0].startswith("Too simple")
    memorising = ml.checks.next_step(ml.Nearest(k=1), PRACTICE, GOAL)
    assert memorising.advice[0].startswith("Memorising") and memorising.gap > 0.05
    fine = ml.checks.next_step(ml.Tree(depth=3), PRACTICE, GOAL, aim=0.85)
    assert fine.advice[0].startswith("It reaches your aim")
    assert "exam is untouched" in str(fine)
    noise = [dict(row, noise=i % 2) for i, row in enumerate(LOANS)]
    hopeless = ml.checks.next_step(ml.Tree(depth=1), ml.load(noise), ml.goal(predict="approved", using=["noise"]))
    assert any("no better than the baseline" in item for item in hopeless.advice)


def test_pool_and_shift():
    np = pytest.importorskip("numpy")
    digit = ml.data.example("digits")[7]
    picture = ml.images.from_values([digit[f"p{i}"] for i in range(64)], width=8, top=16)
    array = np.array(picture.rows, dtype=float)
    blocks = array.reshape(4, 2, 4, 2)
    assert ml.images.pool(picture, 2).rows == blocks.max(axis=(1, 3)).tolist()
    assert ml.images.pool(picture, 2, how="average").rows == blocks.mean(axis=(1, 3)).tolist()
    assert ml.images.pool(picture, 2, how="average").rows == ml.images.shrink(picture, 2).rows
    moved = ml.images.shift(picture, 1, 2)
    assert moved.rows[2][1:] == picture.rows[0][:-1]
    assert moved.rows[0] == [0] * 8 and all(row[0] == 0 for row in moved.rows)
    assert ml.images.shift(ml.images.shift(picture, 1, 0), -1, 0).rows[3][:-1] == picture.rows[3][:-1]
    with pytest.raises(ValueError):
        ml.images.pool(picture, 2, how="middle")


def test_goodfellow_xor_network():
    def two_layers(a, b):
        first, second = max(0, a + b), max(0, a + b - 1)
        return first - 2 * second

    assert [two_layers(a, b) for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))] == [0, 1, 1, 0]
