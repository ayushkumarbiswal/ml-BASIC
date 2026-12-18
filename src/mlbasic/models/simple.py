"""The two simplest models: baseline and rule.

baseline  always gives the most common answer, or the average number
rule      one question, such as "is income above 56,200?", learned by
          trying every possible question and keeping the one with the
          fewest mistakes

Stage 1: no imports.
"""

from ..data import nice
from ..records import sorted_values
from .base import Model, is_number, most_common, register


@register
class Baseline(Model):
    """Always gives the most common practice answer, or the average practice number.

    Every other model should beat it; check() shows it beside every result.
    """

    name = "baseline"
    stage = 1

    def _learn(self, rows, goal):
        answers = [row[goal.predict] for row in rows]
        if goal.kind == "answers":
            self.answer = most_common(answers)
            self.share = answers.count(self.answer) / len(answers)
        else:
            self.answer = sum(answers) / len(answers)
            self.share = None

    def _decide(self, record):
        return self.answer

    def _reasons(self, record):
        if self.goal.kind == "answers":
            return (
                f"always answers {self.answer!r}, the most common answer in practice "
                f"({round(self.share * 100)}% of {self.summary['records']} records)"
            )
        return f"always answers {nice(self.answer)}, the average {self.goal.predict} in practice"

    def _state(self):
        return {"answer": self.answer, "share": self.share}

    def _restore(self, learned):
        self.answer, self.share = learned["answer"], learned["share"]


@register
class Rule(Model):
    """One question, learned by trying every question and keeping the one with the fewest mistakes.

    For a number column the question is "is the value above a limit?"; the
    limit is halfway between two neighbouring practice values. For a text
    column it is "is the value equal to ...?".
    """

    name = "rule"
    stage = 1
    kinds = ("answers",)

    def _learn(self, rows, goal):
        target = goal.predict
        order = sorted_values({row[target] for row in rows})
        place = {answer: i for i, answer in enumerate(order)}
        total = [0] * len(order)
        for row in rows:
            total[place[row[target]]] += 1
        size = len(rows)
        best = None  # (mistakes, column, kind, limit_or_value, yes_answer, no_answer)

        for column in goal.using:
            values = [row[column] for row in rows]
            if all(is_number(value) for value in values):
                pairs = sorted((row[column], place[row[target]]) for row in rows)
                left = [0] * len(order)
                for i in range(size - 1):
                    left[pairs[i][1]] += 1
                    if pairs[i][0] == pairs[i + 1][0]:
                        continue
                    right = [whole - part for whole, part in zip(total, left)]
                    below, below_count = _first_largest(left)
                    above, above_count = _first_largest(right)
                    mistakes = (i + 1 - below_count) + (size - i - 1 - above_count)
                    if best is None or mistakes < best[0]:
                        limit = (pairs[i][0] + pairs[i + 1][0]) / 2
                        best = (mistakes, column, "above", limit, order[above], order[below])
            else:
                for value in sorted_values(set(values)):
                    match = [0] * len(order)
                    for row in rows:
                        if row[column] == value:
                            match[place[row[target]]] += 1
                    rest = [t - m for t, m in zip(total, match)]
                    if sum(match) == 0 or sum(rest) == 0:
                        continue
                    yes, yes_count = _first_largest(match)
                    no, no_count = _first_largest(rest)
                    mistakes = (sum(match) - yes_count) + (sum(rest) - no_count)
                    if best is None or mistakes < best[0]:
                        best = (mistakes, column, "equals", value, order[yes], order[no])

        if best is None:
            answer = most_common([row[target] for row in rows])
            best = (size - total[place[answer]], None, "always", None, answer, answer)
        self.mistakes, self.column, self.test, self.limit, self.yes, self.no = best

    def _decide(self, record):
        if self.test == "always":
            return self.yes
        value = record[self.column]
        if self.test == "above":
            return self.yes if value > self.limit else self.no
        return self.yes if value == self.limit else self.no

    def _reasons(self, record):
        if self.test == "always":
            return f"no question helps, so always {self.yes!r}"
        value = record[self.column]
        if self.test == "above":
            side = "above" if value > self.limit else "not above"
            question = f"{self.column} is {nice(value)}, {side} {nice(self.limit)}"
        else:
            side = "equal to" if value == self.limit else "not equal to"
            question = f"{self.column} is {value!r}, {side} {self.limit!r}"
        return f"{question}, so {self._decide(record)!r}"

    def describe(self):
        if self.test == "always":
            return f"always {self.yes!r}"
        if self.test == "above":
            return f"if {self.column} > {nice(self.limit)}: {self.yes!r}, otherwise {self.no!r}"
        return f"if {self.column} == {self.limit!r}: {self.yes!r}, otherwise {self.no!r}"

    def _state(self):
        return {
            "mistakes": self.mistakes,
            "column": self.column,
            "test": self.test,
            "limit": self.limit,
            "yes": self.yes,
            "no": self.no,
        }

    def _restore(self, learned):
        for key, value in learned.items():
            setattr(self, key, value)


def _first_largest(counts):
    """The place of the largest count (the first one on a tie) and the count itself."""
    best = 0
    for i in range(1, len(counts)):
        if counts[i] > counts[best]:
            best = i
    return best, counts[best]


def baseline(rows, goal):
    """A model that always gives the most common answer, or the average number."""
    return Baseline().learn(rows, goal)


def rule(rows, goal):
    """The single question with the fewest mistakes on the practice records."""
    return Rule().learn(rows, goal)
