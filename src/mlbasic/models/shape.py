"""Models that describe the shape of data without answers: outliers and main_directions.

outliers         learns the average and spread of each column and calls a
                 record unusual when any value is more than `limit` spreads
                 from the average. Stage 2; no imports.

main_directions  finds the few directions along which the records vary the
                 most (principal component analysis), by multiplying a
                 starting direction by the table of how columns vary
                 together, over and over. Stage 4; no imports.
"""

from ..chance import Chance
from ..data import nice
from ..records import Record
from .base import Model, check_numbers, register


@register
class Outliers(Model):
    """Marks records whose values are far from the usual (anomaly detection).

    limit  how many spreads (standard deviations) from the average counts as unusual
    """

    name = "outliers"
    headline = ("limit",)
    stage = 2
    needs_answer = False

    def __init__(self, limit=3.0):
        super().__init__(limit=limit)

    def _learn(self, rows, goal):
        check_numbers(rows, goal.using, "outliers")
        self.average, self.spread = {}, {}
        for name in goal.using:
            values = [row[name] for row in rows]
            average = sum(values) / len(values)
            self.average[name] = average
            self.spread[name] = (sum((v - average) ** 2 for v in values) / len(values)) ** 0.5

    def distances(self, record):
        """How many spreads each value is from its average."""
        self._ready()
        result = {}
        for name in self.goal.using:
            spread = self.spread[name]
            result[name] = abs(record[name] - self.average[name]) / spread if spread else 0.0
        return result

    def _decide(self, record):
        return any(gap > self.settings["limit"] for gap in self.distances(record).values())

    def _reasons(self, record):
        far = [(name, gap) for name, gap in self.distances(record).items() if gap > self.settings["limit"]]
        if not far:
            return f"every value is within {self.settings['limit']} spreads of its average, so usual"
        shown = ", ".join(
            f"{name} {nice(record[name])} is {nice(gap)} spreads from the average {nice(self.average[name])}"
            for name, gap in far
        )
        return f"unusual: {shown}"

    def _state(self):
        return {"average": self.average, "spread": self.spread}

    def _restore(self, learned):
        self.average, self.spread = learned["average"], learned["spread"]


@register
class MainDirections(Model):
    """The directions along which records vary most (principal component analysis).

    count  how many directions to keep
    model.apply(rows) gives records with columns d1, d2, ... instead.
    model.shares tells how much of the variation each direction carries.
    """

    name = "main_directions"
    headline = ("count",)
    stage = 4
    needs_answer = False

    def __init__(self, count=2, seed=42, rounds=500):
        super().__init__(count=count, seed=seed, rounds=rounds)

    def _learn(self, rows, goal):
        check_numbers(rows, goal.using, "main_directions")
        names = goal.using
        size = len(names)
        if self.settings["count"] > size:
            raise ValueError(f"cannot find {self.settings['count']} directions in {size} columns")
        self.average = [sum(row[name] for row in rows) / len(rows) for name in names]
        table = [[0.0] * size for _ in range(size)]
        for row in rows:
            centred = [row[name] - avg for name, avg in zip(names, self.average)]
            for i in range(size):
                for j in range(size):
                    table[i][j] += centred[i] * centred[j]
        for i in range(size):
            for j in range(size):
                table[i][j] /= len(rows) - 1 if len(rows) > 1 else 1
        whole = sum(table[i][i] for i in range(size)) or 1.0
        chance = Chance(self.settings["seed"])
        self.directions, self.shares = [], []
        for _ in range(self.settings["count"]):
            direction = [chance.fraction() - 0.5 for _ in range(size)]
            for _ in range(self.settings["rounds"]):
                moved = [sum(table[i][j] * direction[j] for j in range(size)) for i in range(size)]
                length = sum(v * v for v in moved) ** 0.5
                if length == 0:
                    break
                moved = [v / length for v in moved]
                change = sum((a - b) ** 2 for a, b in zip(moved, direction))
                direction = moved
                if change < 1e-24:
                    break
            # make the largest part positive, so results do not flip sign between runs
            biggest = max(range(size), key=lambda i: abs(direction[i]))
            if direction[biggest] < 0:
                direction = [-v for v in direction]
            amount = sum(direction[i] * sum(table[i][j] * direction[j] for j in range(size)) for i in range(size))
            self.directions.append(direction)
            self.shares.append(amount / whole)
            for i in range(size):
                for j in range(size):
                    table[i][j] -= amount * direction[i] * direction[j]

    def _decide(self, record):
        centred = [record[name] - avg for name, avg in zip(self.goal.using, self.average)]
        return {
            f"d{k + 1}": sum(a * b for a, b in zip(direction, centred)) for k, direction in enumerate(self.directions)
        }

    def apply(self, rows):
        """Records with the direction columns d1, d2, ... added."""
        self._ready()
        result = []
        for row in rows:
            new = row.copy() if isinstance(row, Record) else Record(row)
            new.update(self._decide(row))
            result.append(new)
        return result

    def _reasons(self, record):
        values = self._decide(record)
        return ", ".join(f"{key} = {nice(value)}" for key, value in values.items())

    def _state(self):
        return {"average": self.average, "directions": self.directions, "shares": self.shares}

    def _restore(self, learned):
        self.average, self.directions, self.shares = learned["average"], learned["directions"], learned["shares"]


def outliers(rows, using=None, limit=3.0):
    """Mark records far from the usual. ml.models.outliers(logins, using=[...])"""
    from ..goal import Goal

    goal = using if isinstance(using, Goal) else Goal(None, using)
    return Outliers(limit=limit).learn(rows, goal)


def main_directions(rows, using=None, count=2):
    """The directions along which records vary most (PCA)."""
    from ..goal import Goal

    goal = using if isinstance(using, Goal) else Goal(None, using)
    return MainDirections(count=count).learn(rows, goal)
