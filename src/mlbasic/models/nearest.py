"""nearest: answer like the most similar practice records.

To decide, measure how far the new record is from every practice record,
take the k closest, and let them vote (or average their numbers).

Distance is Pythagoras: square each difference, add them up, take the
square root. Columns are first put on a 0-to-1 range learned from practice
records, so a column measured in thousands does not outweigh one measured
in ones. Turn this off with scaled=False.

Stage 2: no imports (the square root is x ** 0.5).
"""

from ..data import Scale, nice
from ..records import sorted_values
from .base import Model, check_numbers, register


@register
class Nearest(Model):
    """Answers like the k most similar practice records.

    k       how many neighbours vote
    scaled  put columns on a 0-to-1 range first (recommended)
    """

    name = "nearest"
    headline = ("k",)
    stage = 2

    def __init__(self, k=5, scaled=True):
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a whole number of at least 1")
        super().__init__(k=k, scaled=scaled)

    def _learn(self, rows, goal):
        check_numbers(rows, goal.using, "nearest")
        if self.settings["k"] > len(rows):
            raise ValueError(f"k is {self.settings['k']} but there are only {len(rows)} practice records")
        self.scale = Scale(goal.using).learn(rows) if self.settings["scaled"] else None
        self.points = [self._point(row) for row in rows]
        self.answers = [row[goal.predict] for row in rows]
        self.order = sorted_values(set(self.answers)) if goal.kind == "answers" else None
        self.originals = [[row[name] for name in goal.using] for row in rows]

    def _point(self, row):
        if self.scale is not None:
            row = self.scale.change(row)
        return [row[name] for name in self.goal.using]

    def neighbours(self, record):
        """The places of the k closest practice records, closest first, with their distances."""
        self._ready()
        point = self._point(record)
        distances = []
        for i, other in enumerate(self.points):
            total = 0
            for a, b in zip(point, other):
                total += (a - b) ** 2
            distances.append((total, i))
        distances.sort()
        return [(i, total**0.5) for total, i in distances[: self.settings["k"]]]

    def _decide(self, record):
        near = self.neighbours(record)
        answers = [self.answers[i] for i, _ in near]
        if self.goal.kind == "numbers":
            return sum(answers) / len(answers)
        counts = {}
        for answer in answers:
            counts[answer] = counts.get(answer, 0) + 1
        top = max(counts.values())
        for answer in answers:  # closest first, so a tie goes to the closest neighbour's answer
            if counts[answer] == top:
                return answer

    def _chances(self, record):
        if self.goal.kind == "numbers":
            raise TypeError("this nearest model predicts numbers, so it gives no chances")
        answers = [self.answers[i] for i, _ in self.neighbours(record)]
        return {answer: answers.count(answer) / len(answers) for answer in self.order}

    def _reasons(self, record):
        near = self.neighbours(record)
        answers = [self.answers[i] for i, _ in near]
        closest = self.originals[near[0][0]]
        if len(self.goal.using) <= 6:
            shown = ", ".join(f"{name} {nice(value)}" for name, value in zip(self.goal.using, closest))
        else:
            shown = f"practice record {near[0][0] + 1}"
        if self.goal.kind == "numbers":
            values = ", ".join(nice(answer) for answer in answers)
            return f"the {len(answers)} most similar practice records had {values}; their average is {nice(sum(answers) / len(answers))} (closest: {shown})"
        answer = self._decide(record)
        agree = answers.count(answer)
        return f"{agree} of the {len(answers)} most similar practice records were {answer!r} (closest: {shown}, which was {answers[0]!r})"

    def _state(self):
        return {
            "order": self.order,
            "points": self.points,
            "answers": self.answers,
            "originals": self.originals,
            "scale": self.scale.state() if self.scale else None,
        }

    def _restore(self, learned):
        self.points, self.answers, self.originals = learned["points"], learned["answers"], learned["originals"]
        self.order = learned.get("order")
        self.scale = Scale.from_state(learned["scale"]) if learned["scale"] else None


def nearest(rows, goal, k=5, scaled=True):
    """Answer like the k most similar practice records. ml.nearest(practice, goal, k=5)"""
    return Nearest(k=k, scaled=scaled).learn(rows, goal)


__all__ = ["Nearest", "nearest"]
