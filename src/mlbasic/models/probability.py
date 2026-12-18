"""Models built on chances: chances (naive Bayes) and odds (logistic regression).

chances  For each answer, count how often it happens, and how the inputs
         look when it does: averages and spreads for number columns, counts
         for text columns. A new record gets the answer whose pattern fits
         it best. Stage 3 (probability and logarithms).

odds     A weighted total turned into a chance between 0 and 1 by the
         logistic curve. The weights are found by repeatedly solving
         weighted least-squares equations (stage 4 algebra); stage 5 shows
         the same answer reached by gradient descent.

Uses math (log, exp, pi), allowed from stage 3.
"""

from ..data import Scale, is_number, nice
from ..parts import solve
from ..records import sorted_values
from .base import Model, check_numbers, register


@register
class Chances(Model):
    """Picks the answer whose typical pattern fits the record best (naive Bayes).

    Number columns are described by their average and spread for each
    answer; text columns by counts. smoothing adds that many imaginary
    records of every text value, so an unseen value is not impossible.
    """

    name = "chances"
    stage = 3
    kinds = ("answers",)

    def __init__(self, smoothing=1.0):
        super().__init__(smoothing=smoothing)

    def _learn(self, rows, goal):
        self.order = sorted_values({row[goal.predict] for row in rows})
        self.numeric = {name: all(is_number(row[name]) for row in rows) for name in goal.using}
        groups = {answer: [] for answer in self.order}
        for row in rows:
            groups[row[goal.predict]].append(row)
        self.prior = {answer: len(groups[answer]) / len(rows) for answer in self.order}
        largest_spread = 0.0
        for name in goal.using:
            if self.numeric[name]:
                values = [row[name] for row in rows]
                average = sum(values) / len(values)
                largest_spread = max(largest_spread, sum((v - average) ** 2 for v in values) / len(values))
        floor = 1e-9 * largest_spread if largest_spread else 1e-9
        self.patterns = {}
        for answer in self.order:
            members = groups[answer]
            pattern = {}
            for name in goal.using:
                if self.numeric[name]:
                    values = [row[name] for row in members]
                    average = sum(values) / len(values)
                    spread = sum((v - average) ** 2 for v in values) / len(values) + floor
                    pattern[name] = {"average": average, "spread": spread}
                else:
                    counts = {}
                    for row in members:
                        counts[row[name]] = counts.get(row[name], 0) + 1
                    pattern[name] = {"counts": [[key, value] for key, value in counts.items()], "total": len(members)}
            self.patterns[answer] = pattern
        self.kinds_seen = {name: len({row[name] for row in rows}) for name in goal.using if not self.numeric[name]}

    def _log_fit(self, record, answer):
        import math

        total = math.log(self.prior[answer])
        smoothing = self.settings["smoothing"]
        for name in self.goal.using:
            pattern = self.patterns[answer][name]
            value = record[name]
            if self.numeric[name]:
                spread = pattern["spread"]
                total += -0.5 * math.log(2 * math.pi * spread) - (value - pattern["average"]) ** 2 / (2 * spread)
            else:
                counts = self._lookup(answer, name)
                top = counts.get(value, 0) + smoothing
                bottom = pattern["total"] + smoothing * (self.kinds_seen[name] + 1)
                total += math.log(top / bottom)
        return total

    def _lookup(self, answer, name):
        cache = self.__dict__.setdefault("_counts", {})
        key = (answer, name)
        if key not in cache:
            cache[key] = {value: count for value, count in self.patterns[answer][name]["counts"]}
        return cache[key]

    def chances(self, record):
        """The chance of each answer for this record, adding up to 1."""
        import math

        self._ready()
        fits = {answer: self._log_fit(record, answer) for answer in self.order}
        top = max(fits.values())
        raw = {answer: math.exp(fit - top) for answer, fit in fits.items()}
        whole = sum(raw.values())
        return {answer: value / whole for answer, value in raw.items()}

    def _decide(self, record):
        best, best_fit = None, None
        for answer in self.order:
            fit = self._log_fit(record, answer)
            if best is None or fit > best_fit:
                best, best_fit = answer, fit
        return best

    def _reasons(self, record):
        shares = self.chances(record)
        shown = ", ".join(
            f"{answer!r} {round(share * 100)}%" for answer, share in sorted(shares.items(), key=lambda pair: -pair[1])
        )
        return f"chance of each answer: {shown}"

    def _state(self):
        return {
            "order": self.order,
            "numeric": self.numeric,
            "prior": [[key, value] for key, value in self.prior.items()],
            "patterns": [[key, value] for key, value in self.patterns.items()],
            "kinds_seen": self.kinds_seen,
        }

    def _restore(self, learned):
        self.order, self.numeric, self.kinds_seen = learned["order"], learned["numeric"], learned["kinds_seen"]
        self.prior = {key: value for key, value in learned["prior"]}
        self.patterns = {key: value for key, value in learned["patterns"]}


@register
class Odds(Model):
    """A weighted total turned into a chance by the logistic curve (logistic regression).

    shrink  pulls the weights towards 0 so they stay finite; 1.0 matches
            scikit-learn's default (C=1)
    scaled  put inputs on a 0-to-1 range first
    rounds  the most solving rounds; usually under 10 are needed
    """

    name = "odds"
    headline = ("shrink",)
    stage = 4
    kinds = ("answers",)

    def __init__(self, shrink=1.0, scaled=True, rounds=50):
        super().__init__(shrink=shrink, scaled=scaled, rounds=rounds)

    def _learn(self, rows, goal):
        check_numbers(rows, goal.using, "odds")
        self.scale = Scale(goal.using).learn(rows) if self.settings["scaled"] else None
        points = [[1.0] + self._point(row) for row in rows]
        self.order = sorted_values({row[goal.predict] for row in rows})
        answers = [row[goal.predict] for row in rows]
        targets = [self.order[1]] if len(self.order) == 2 else list(self.order)
        self.weights = {}
        for target in targets:
            ys = [1.0 if answer == target else 0.0 for answer in answers]
            self.weights[target] = _logistic(points, ys, self.settings["shrink"], self.settings["rounds"])

    def _point(self, row):
        if self.scale is not None:
            row = self.scale.change(row)
        return [row[name] for name in self.goal.using]

    def _total(self, record, target):
        point = [1.0] + self._point(record)
        return sum(w * x for w, x in zip(self.weights[target], point))

    def _chances(self, record):
        if len(self.order) == 2:
            p = _curve(self._total(record, self.order[1]))
            return {self.order[0]: 1 - p, self.order[1]: p}
        raw = {answer: _curve(self._total(record, answer)) for answer in self.order}
        total = sum(raw.values()) or 1.0
        return {answer: value / total for answer, value in raw.items()}

    def chance(self, record, answer=None):
        """The chance of an answer (the second answer, when there are two)."""
        self._ready()
        target = answer if answer is not None else next(iter(self.weights))
        return _curve(self._total(record, target))

    def _decide(self, record):
        if len(self.order) == 2:
            return self.order[1] if self._total(record, self.order[1]) > 0 else self.order[0]
        best, best_total = None, None
        for answer in self.order:
            total = self._total(record, answer)
            if best is None or total > best_total:
                best, best_total = answer, total
        return best

    def _reasons(self, record):
        answer = self._decide(record)
        target = self.order[1] if len(self.order) == 2 else answer
        weights = self.weights[target]
        point = self._point(record)
        pieces = [nice(weights[0])] + [
            f"{nice(w)} x {name} ({nice(x)})" for w, name, x in zip(weights[1:], self.goal.using, point)
        ]
        total = self._total(record, target)
        return f"total = {' + '.join(pieces)} = {nice(total)}; chance of {target!r} = {round(_curve(total) * 100)}%, so {answer!r}"

    def _state(self):
        return {
            "order": self.order,
            "weights": [[key, value] for key, value in self.weights.items()],
            "scale": self.scale.state() if self.scale else None,
        }

    def _restore(self, learned):
        self.order = learned["order"]
        self.weights = {key: value for key, value in learned["weights"]}
        self.scale = Scale.from_state(learned["scale"]) if learned["scale"] else None


def _curve(total):
    """The logistic curve: any number becomes a chance between 0 and 1."""
    import math

    if total >= 0:
        return 1 / (1 + math.exp(-total))
    small = math.exp(total)
    return small / (1 + small)


def _logistic(points, ys, shrink, rounds):
    """Weights for the logistic curve, by repeated weighted least squares."""
    size = len(points[0])
    weights = [0.0] * size
    for _ in range(rounds):
        left = [[0.0] * size for _ in range(size)]
        right = [0.0] * size
        for point, y in zip(points, ys):
            p = _curve(sum(w * x for w, x in zip(weights, point)))
            weight = max(p * (1 - p), 1e-10)
            for i in range(size):
                right[i] += point[i] * (y - p)
                for j in range(size):
                    left[i][j] += weight * point[i] * point[j]
        for i in range(1, size):
            left[i][i] += shrink
            right[i] -= shrink * weights[i]
        step = solve(left, right)
        weights = [w + s for w, s in zip(weights, step)]
        if max(abs(s) for s in step) < 1e-8:
            break
    return weights


def chances(rows, goal, smoothing=1.0):
    """Pick the answer whose typical pattern fits best (naive Bayes). ml.models.chances(practice, goal)"""
    return Chances(smoothing=smoothing).learn(rows, goal)


def odds(rows, goal, shrink=1.0, scaled=True):
    """A chance between 0 and 1 from a weighted total (logistic regression)."""
    return Odds(shrink=shrink, scaled=scaled).learn(rows, goal)
