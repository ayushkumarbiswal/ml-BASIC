"""Building blocks for writing your own learning loops.

Rule, Matrix, solve, rounds, error, distance, vote, plus Chance and shuffle.

Stage 1 to 4: no imports.
"""

from .chance import Chance, sample, shuffle
from .records import sorted_values


class Rule:
    """A one-question rule: above if row[column] > limit, otherwise below."""

    def __init__(self, column, limit, above, below, mistakes=None):
        self.column, self.limit, self.above, self.below, self.mistakes = column, limit, above, below, mistakes

    def decide(self, row):
        return self.above if row[self.column] > self.limit else self.below

    def __call__(self, row):
        return self.decide(row)

    def __repr__(self):
        return f"<rule: if {self.column} > {self.limit}: {self.above!r}, otherwise {self.below!r}>"


class Matrix:
    """A table of numbers with the few operations learning needs.

    Matrix([[1, 2], [3, 4]]).times(other), .flipped(), .solve(right_side)
    """

    def __init__(self, rows):
        self.rows = [list(row) for row in rows]

    @property
    def size(self):
        return len(self.rows), len(self.rows[0]) if self.rows else 0

    def flipped(self):
        """Rows become columns (the transpose)."""
        down, across = self.size
        return Matrix([[self.rows[r][c] for r in range(down)] for c in range(across)])

    def times(self, other):
        """Matrix multiplication: each result cell is a row of this times a column of other."""
        other_rows = other.rows if isinstance(other, Matrix) else other
        if len(self.rows[0]) != len(other_rows):
            raise ValueError("to multiply, the first matrix needs as many columns as the second has rows")
        result = []
        for row in self.rows:
            new_row = []
            for c in range(len(other_rows[0])):
                total = 0
                for k in range(len(row)):
                    total += row[k] * other_rows[k][c]
                new_row.append(total)
            result.append(new_row)
        return Matrix(result)

    def solve(self, right_side):
        """The numbers x for which this matrix times x gives right_side."""
        return solve(self.rows, right_side)

    def __repr__(self):
        return "Matrix(" + repr(self.rows) + ")"


def solve(rows, right_side):
    """Solve equations by elimination: rows times x = right_side.

    Uses the largest number in each column as the pivot, which keeps the
    arithmetic accurate.
    """
    size = len(rows)
    table = [list(map(float, rows[i])) + [float(right_side[i])] for i in range(size)]
    for column in range(size):
        pivot = column
        for r in range(column + 1, size):
            if abs(table[r][column]) > abs(table[pivot][column]):
                pivot = r
        if abs(table[pivot][column]) < 1e-12:
            raise ValueError(
                "these equations have no single answer: two or more input columns carry the same "
                "information. Remove one, or use shrink= to steady the model."
            )
        table[column], table[pivot] = table[pivot], table[column]
        for r in range(column + 1, size):
            factor = table[r][column] / table[column][column]
            if factor:
                for c in range(column, size + 1):
                    table[r][c] -= factor * table[column][c]
    answer = [0.0] * size
    for r in range(size - 1, -1, -1):
        total = table[r][size]
        for c in range(r + 1, size):
            total -= table[r][c] * answer[c]
        answer[r] = total / table[r][r]
    return answer


def rounds(count):
    """The numbers 1 to count, for writing training loops: for turn in rounds(100): ..."""
    if not isinstance(count, int) or count < 1:
        raise ValueError("rounds needs a whole number of at least 1")
    return range(1, count + 1)


def error(model, rows, goal):
    """The average of the squared differences between the model's answers and the real ones."""
    total = 0.0
    count = 0
    for row in rows:
        guess = model.decide(row) if hasattr(model, "decide") else model(row)
        total += (guess - row[goal.predict]) ** 2
        count += 1
    return total / count


def distance(a, b, using):
    """How far apart two records are (Pythagoras over the using columns)."""
    total = 0
    for name in using:
        total += (a[name] - b[name]) ** 2
    return total**0.5


def vote(answers):
    """The most common answer in a list; a tie goes to the answer that comes first in the list."""
    counts = {}
    for answer in answers:
        counts[answer] = counts.get(answer, 0) + 1
    top = max(counts.values())
    for answer in answers:
        if counts[answer] == top:
            return answer


__all__ = [
    "Chance",
    "Matrix",
    "Rule",
    "distance",
    "error",
    "rounds",
    "sample",
    "shuffle",
    "solve",
    "sorted_values",
    "vote",
]
