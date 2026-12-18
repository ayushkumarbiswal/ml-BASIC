"""Models made of many smaller models: forest and boost.

forest  many trees, each learned from a different chance sample of the
        practice records and trying a few chance columns at each question;
        they vote. Stage 3 (random sampling); no imports.

boost   one-question rules learned one after another, each paying more
        attention to the records the earlier ones got wrong (AdaBoost);
        they vote with a say based on how accurate each was. Stage 3
        (uses math.log and math.exp).
"""

from ..chance import Chance, sample_with_repeats
from ..records import sorted_values
from .base import Model, is_number, most_common, register
from .tree import Tree


@register
class Forest(Model):
    """Many trees learned from chance samples, voting together (random forest).

    trees              how many trees
    depth              the most questions in a row per tree (None: no limit)
    columns_per_split  columns tried at each question; None uses the square
                       root of the number of columns, as scikit-learn does
    """

    name = "forest"
    headline = ("trees", "depth")
    stage = 3

    def __init__(self, trees=50, depth=None, min_rows=1, columns_per_split=None, seed=42):
        if not isinstance(trees, int) or trees < 1:
            raise ValueError("trees must be a whole number of at least 1")
        super().__init__(trees=trees, depth=depth, min_rows=min_rows, columns_per_split=columns_per_split, seed=seed)

    def _learn(self, rows, goal):
        chance = Chance(self.settings["seed"])
        per_split = self.settings["columns_per_split"]
        if per_split is None:
            per_split = max(1, int(len(goal.using) ** 0.5)) if goal.kind == "answers" else len(goal.using)
        self.order = sorted_values({row[goal.predict] for row in rows}) if goal.kind == "answers" else None
        self.members = []
        for _ in range(self.settings["trees"]):
            chosen = sample_with_repeats(rows, len(rows), chance)
            member = Tree(
                depth=self.settings["depth"],
                min_rows=self.settings["min_rows"],
                columns_per_split=per_split,
                seed=chance.number(),
            )
            self.members.append(member.learn(chosen, goal))

    def _decide(self, record):
        answers = [member._decide(record) for member in self.members]
        if self.goal.kind == "numbers":
            return sum(answers) / len(answers)
        return most_common(answers, self.order)

    def _chances(self, record):
        if self.goal.kind == "numbers":
            raise TypeError("this forest predicts numbers, so it gives no chances")
        totals = {answer: 0.0 for answer in self.order}
        for member in self.members:
            for answer, share in member._chances(record).items():
                totals[answer] += share
        return {answer: total / len(self.members) for answer, total in totals.items()}

    def _reasons(self, record):
        answers = [member._decide(record) for member in self.members]
        if self.goal.kind == "numbers":
            return f"the average of {len(answers)} trees' answers is {round(sum(answers) / len(answers), 4)}"
        answer = most_common(answers, self.order)
        return f"{answers.count(answer)} of {len(answers)} trees answered {answer!r}"

    def _state(self):
        return {"order": self.order, "members": [member.state() for member in self.members]}

    def _restore(self, learned):
        self.order = learned["order"]
        self.members = [Tree.from_state(state) for state in learned["members"]]


@register
class Boost(Model):
    """One-question rules learned in turn, each focusing on earlier mistakes (AdaBoost).

    rounds  how many rules, at most
    """

    name = "boost"
    headline = ("rounds",)
    stage = 3
    kinds = ("answers",)

    def __init__(self, rounds=50):
        super().__init__(rounds=rounds)

    def _learn(self, rows, goal):
        import math

        self.order = sorted_values({row[goal.predict] for row in rows})
        kinds = len(self.order)
        place = {answer: i for i, answer in enumerate(self.order)}
        targets = [place[row[goal.predict]] for row in rows]
        size = len(rows)
        weights = [1 / size] * size
        self.rules = []
        for _ in range(self.settings["rounds"]):
            found = _weighted_rule(rows, targets, weights, goal.using, kinds)
            if found is None:
                break
            error, rule = found
            error = error / sum(weights)
            if error >= 1 - 1 / kinds:
                break
            if error <= 1e-12:
                rule["say"] = 10.0
                self.rules.append(rule)
                break
            say = math.log((1 - error) / error) + math.log(kinds - 1)
            rule["say"] = say
            self.rules.append(rule)
            for i, row in enumerate(rows):
                if _rule_answer(rule, row) != targets[i]:
                    weights[i] *= math.exp(say)
            total = sum(weights)
            weights = [w / total for w in weights]
        if not self.rules:
            self.rules = [
                {
                    "column": None,
                    "test": "always",
                    "limit": None,
                    "yes": place[most_common([row[goal.predict] for row in rows])],
                    "no": None,
                    "say": 1.0,
                }
            ]

    def _decide(self, record):
        votes = [0.0] * len(self.order)
        for rule in self.rules:
            votes[_rule_answer(rule, record)] += rule["say"]
        best = 0
        for i in range(1, len(votes)):
            if votes[i] > votes[best]:
                best = i
        return self.order[best]

    def _chances(self, record):
        votes = [0.0] * len(self.order)
        for rule in self.rules:
            votes[_rule_answer(rule, record)] += rule["say"]
        total = sum(votes) or 1.0
        return {answer: vote / total for answer, vote in zip(self.order, votes)}

    def _reasons(self, record):
        votes = {}
        for rule in self.rules:
            answer = self.order[_rule_answer(rule, record)]
            votes[answer] = votes.get(answer, 0) + rule["say"]
        shown = ", ".join(
            f"{answer!r} {round(vote, 2)}" for answer, vote in sorted(votes.items(), key=lambda pair: -pair[1])
        )
        return f"{len(self.rules)} rules voted, weighted by how accurate each was: {shown}"

    def _state(self):
        return {"order": self.order, "rules": self.rules}

    def _restore(self, learned):
        self.order, self.rules = learned["order"], learned["rules"]


def _rule_answer(rule, row):
    if rule["test"] == "always":
        return rule["yes"]
    value = row[rule["column"]]
    passed = value <= rule["limit"] if rule["test"] == "<=" else value == rule["limit"]
    return rule["yes"] if passed else rule["no"]


def _weighted_rule(rows, targets, weights, using, kinds):
    """The one-question rule with the smallest weighted error."""
    total = [0.0] * kinds
    for t, w in zip(targets, weights):
        total[t] += w
    whole = sum(total)
    best = None
    for column in using:
        values = [row[column] for row in rows]
        if all(is_number(value) for value in values):
            order = sorted(range(len(rows)), key=lambda i: values[i])
            left = [0.0] * kinds
            for k in range(len(order) - 1):
                i = order[k]
                left[targets[i]] += weights[i]
                if values[i] == values[order[k + 1]]:
                    continue
                right = [a - b for a, b in zip(total, left)]
                yes = max(range(kinds), key=lambda c: (left[c], -c))
                no = max(range(kinds), key=lambda c: (right[c], -c))
                error = whole - left[yes] - right[no]
                if best is None or error < best[0] - 1e-15:
                    limit = (values[i] + values[order[k + 1]]) / 2
                    best = (error, {"column": column, "test": "<=", "limit": limit, "yes": yes, "no": no})
        else:
            for value in sorted_values(set(values)):
                match = [0.0] * kinds
                for v, t, w in zip(values, targets, weights):
                    if v == value:
                        match[t] += w
                rest = [a - b for a, b in zip(total, match)]
                yes = max(range(kinds), key=lambda c: (match[c], -c))
                no = max(range(kinds), key=lambda c: (rest[c], -c))
                error = whole - match[yes] - rest[no]
                if best is None or error < best[0] - 1e-15:
                    best = (error, {"column": column, "test": "==", "limit": value, "yes": yes, "no": no})
    return best


def forest(rows, goal, trees=50, depth=None, seed=42):
    """Many chance-sampled trees voting together. ml.models.forest(practice, goal)"""
    return Forest(trees=trees, depth=depth, seed=seed).learn(rows, goal)


def boost(rows, goal, rounds=50):
    """One-question rules learned in turn, each focusing on earlier mistakes. ml.models.boost(practice, goal)"""
    return Boost(rounds=rounds).learn(rows, goal)
