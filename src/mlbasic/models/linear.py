"""Weighted totals: weights (the perceptron) and line (least squares).

weights  chooses between answers with a score: a starting value plus a
         weight times each input. Training is Hinton's first learning
         algorithm: go through the records; whenever the answer is wrong,
         move the weights towards the right answer; repeat.

line     predicts a number as a weighted total. The weights are the ones at
         which the errors balance, found by solving equations by elimination
         (least squares). shrink= pulls the weights towards 0 (ridge).

Stage 4 maths (weighted sums, equations). No imports.
"""

from ..data import Scale, nice
from ..parts import solve
from ..records import sorted_values
from .base import Model, check_numbers, register


@register
class Weights(Model):
    """A weighted score with a cut-off, learned by fixing mistakes (the perceptron).

    rounds  the most passes over the practice records; stops early when a
            whole pass makes no mistakes
    scaled  put inputs on a 0-to-1 range first (recommended)

    With more than two answers it learns one score per answer and picks the
    highest. It cannot learn a rule such as "one or the other but not both"
    (exclusive or); a tree can.
    """

    name = "weights"
    headline = ("rounds",)
    stage = 4
    kinds = ("answers",)

    def __init__(self, rounds=100, scaled=True):
        if not isinstance(rounds, int) or rounds < 1:
            raise ValueError("rounds must be a whole number of at least 1")
        super().__init__(rounds=rounds, scaled=scaled)

    def _learn(self, rows, goal):
        check_numbers(rows, goal.using, "weights")
        self.scale = Scale(goal.using).learn(rows) if self.settings["scaled"] else None
        points = [self._point(row) for row in rows]
        self.order = sorted_values({row[goal.predict] for row in rows})
        answers = [row[goal.predict] for row in rows]
        targets = [self.order[1]] if len(self.order) == 2 else list(self.order)
        self.scores = {}
        self.rounds_used = {}
        for target in targets:
            signs = [1 if answer == target else -1 for answer in answers]
            weights, start, used = _perceptron(points, signs, self.settings["rounds"])
            self.scores[target] = {"weights": weights, "start": start}
            self.rounds_used[target] = used

    def _point(self, row):
        if self.scale is not None:
            row = self.scale.change(row)
        return [row[name] for name in self.goal.using]

    def score(self, record, answer=None):
        """The weighted score for one answer (the second answer, when there are two)."""
        self._ready()
        answer = answer if answer is not None else next(iter(self.scores))
        part = self.scores[answer]
        total = part["start"]
        for weight, value in zip(part["weights"], self._point(record)):
            total += weight * value
        return total

    def _decide(self, record):
        if len(self.order) == 2:
            return self.order[1] if self.score(record) > 0 else self.order[0]
        best, best_score = None, None
        for answer in self.order:
            value = self.score(record, answer)
            if best is None or value > best_score:
                best, best_score = answer, value
        return best

    def _reasons(self, record):
        answer = self._decide(record)
        target = self.order[1] if len(self.order) == 2 else answer
        part = self.scores[target]
        point = self._point(record)
        pieces = [f"{nice(part['start'])}"]
        for name, weight, value in zip(self.goal.using, part["weights"], point):
            pieces.append(f"{nice(weight)} x {name} ({nice(value)})")
        total = self.score(record, target)
        if len(self.order) == 2:
            side = "above" if total > 0 else "not above"
            return f"score = {' + '.join(pieces)} = {nice(total)}, {side} 0, so {answer!r}"
        return f"{answer!r} has the highest score: {' + '.join(pieces)} = {nice(total)}"

    def _state(self):
        return {
            "order": self.order,
            "scores": [[key, value] for key, value in self.scores.items()],
            "scale": self.scale.state() if self.scale else None,
        }

    def _restore(self, learned):
        self.order = learned["order"]
        self.scores = {key: value for key, value in learned["scores"]}
        self.scale = Scale.from_state(learned["scale"]) if learned["scale"] else None


def _perceptron(points, signs, rounds):
    """Hinton's perceptron rule: on each mistake, add (or subtract) the inputs to the weights."""
    weights = [0.0] * len(points[0])
    start = 0.0
    used = 0
    for _ in range(rounds):
        used += 1
        mistakes = 0
        for point, sign in zip(points, signs):
            total = start
            for weight, value in zip(weights, point):
                total += weight * value
            guess = 1 if total > 0 else -1
            if guess != sign:
                for i in range(len(weights)):
                    weights[i] += sign * point[i]
                start += sign
                mistakes += 1
        if mistakes == 0:
            break
    return weights, start, used


@register
class Line(Model):
    """Predicts a number as a starting value plus a weight times each input (least squares).

    shrink  pulls the weights towards 0, which steadies the model when inputs
            are similar to each other (ridge regression); 0 means no pull
    """

    name = "line"
    headline = ("shrink",)
    stage = 4
    kinds = ("numbers",)

    def __init__(self, shrink=0.0):
        if shrink < 0:
            raise ValueError("shrink cannot be below 0")
        super().__init__(shrink=shrink)

    @classmethod
    def blank(cls, goal):
        """An untrained line with every weight at 0, for writing your own training loop."""
        if goal.using is None:
            raise ValueError("a blank line needs the input columns: ml.goal(predict=..., using=[...])")
        model = cls()
        model.goal = goal
        model.weights = {"start": 0.0}
        for name in goal.using:
            model.weights[name] = 0.0
        model.summary = {"records": 0}
        model.learned = True
        return model

    def _learn(self, rows, goal):
        check_numbers(rows, goal.using, "line")
        names = ["start"] + list(goal.using)
        size = len(names)
        left = [[0.0] * size for _ in range(size)]
        right = [0.0] * size
        for row in rows:
            values = [1.0] + [row[name] for name in goal.using]
            target = row[goal.predict]
            for i in range(size):
                right[i] += values[i] * target
                for j in range(size):
                    left[i][j] += values[i] * values[j]
        for i in range(1, size):
            left[i][i] += self.settings["shrink"]
        answer = solve(left, right)
        self.weights = dict(zip(names, answer))

    def _decide(self, record):
        total = self.weights["start"]
        for name in self.goal.using:
            total += self.weights[name] * record[name]
        return total

    def _reasons(self, record):
        pieces = [nice(self.weights["start"])]
        for name in self.goal.using:
            pieces.append(f"{nice(self.weights[name])} x {name} ({nice(record[name])})")
        return f"{' + '.join(pieces)} = {nice(self._decide(record))}"

    def as_formula(self):
        """The learned line written out as a formula."""
        parts = [nice(self.weights["start"])]
        for name in self.goal.using:
            parts.append(f"{nice(self.weights[name])} x {name}")
        return f"{self.goal.predict} = " + " + ".join(parts)

    def _state(self):
        return {"weights": [[key, value] for key, value in self.weights.items()]}

    def _restore(self, learned):
        self.weights = {key: value for key, value in learned["weights"]}


def weights(rows, goal, rounds=100, scaled=True):
    """A weighted score with a cut-off, learned by fixing mistakes. ml.weights(practice, goal)"""
    return Weights(rounds=rounds, scaled=scaled).learn(rows, goal)


def line(rows, goal, shrink=0.0):
    """Predict a number as a weighted total (least squares). ml.line(practice, goal)"""
    return Line(shrink=shrink).learn(rows, goal)
