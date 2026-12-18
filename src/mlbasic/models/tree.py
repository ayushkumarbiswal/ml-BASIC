"""tree: a stack of if-questions learned from the data.

At each step the tree tries every question on every input column and keeps
the one that best separates the answers, then asks the next question on
each side. A finished tree reads like ordinary code; model.as_code() prints it.

A question is asked whenever one is possible, even if it does not help on
its own: two questions together can separate answers that one cannot (the
exclusive-or case). End branches that give the same answer are joined.

How "best" is measured:
  choosing between answers  for each side, add up (count of each answer)
                            squared, divided by the side's size; bigger is
                            better. This is the Gini measure used by
                            scikit-learn, written with counts.
  predicting numbers        (sum of the side's answers) squared, divided by
                            its size; bigger is better. This is the same as
                            making the squared error smallest.

Stage 1: no imports.
"""

from ..chance import Chance, sample
from ..data import Shown, nice
from ..records import sorted_values
from .base import Model, is_number, register


@register
class Tree(Model):
    """A stack of if-questions learned from the data. Works with numbers and text.

    depth              how many questions in a row, at most (None: no limit)
    min_rows           the fewest practice records allowed at the end of a branch
    columns_per_split  try only this many columns, chosen by chance, at each
                       question (used by ml.forest)
    seed               the seed for those chances
    """

    name = "tree"
    headline = ("depth",)
    stage = 1

    def __init__(self, depth=3, min_rows=1, columns_per_split=None, seed=42):
        if depth is not None and (not isinstance(depth, int) or depth < 0):
            raise ValueError("depth must be a whole number such as 3, or None for no limit")
        if not isinstance(min_rows, int) or min_rows < 1:
            raise ValueError("min_rows must be a whole number of at least 1")
        super().__init__(depth=depth, min_rows=min_rows, columns_per_split=columns_per_split, seed=seed)

    def _learn(self, rows, goal):
        self.numeric = {}
        for column in goal.using:
            values = [row[column] for row in rows]
            if any(value is None or value == "" for value in values):
                raise ValueError(f"column {column!r} has missing values; fill them first with ml.data.fill_gaps")
            self.numeric[column] = all(is_number(value) for value in values)
        if goal.kind == "answers":
            self.order = sorted_values({row[goal.predict] for row in rows})
            place = {answer: i for i, answer in enumerate(self.order)}
            targets = [place[row[goal.predict]] for row in rows]
        else:
            self.order = None
            targets = [row[goal.predict] for row in rows]
        self.chance = Chance(self.settings["seed"])
        self.root = _merge(self._grow(rows, targets, self.settings["depth"]), self.order is not None)
        del self.chance

    # ------------------------------------------------------------ growing

    def _grow(self, rows, targets, depth):
        size = len(targets)
        if self.order is not None:
            counts = [0] * len(self.order)
            for t in targets:
                counts[t] += 1
            node = {"answer": self.order[_first_largest(counts)], "records": size, "counts": counts}
            pure = max(counts) == size
        else:
            total = sum(targets)
            node = {"answer": total / size, "records": size}
            pure = all(t == targets[0] for t in targets)
        min_rows = self.settings["min_rows"]
        if (depth is not None and depth <= 0) or pure or size < 2 * min_rows:
            return node

        columns = self.goal.using
        if self.settings["columns_per_split"]:
            count = min(self.settings["columns_per_split"], len(columns))
            chosen = set(sample(columns, count, self.chance))
            columns = [column for column in columns if column in chosen]

        best = None  # (score, column, test, limit)
        for column in columns:
            found = (
                self._best_number_split(rows, targets, column, min_rows)
                if self.numeric[column]
                else self._best_text_split(rows, targets, column, min_rows)
            )
            if found is not None and (best is None or found[0] > best[0]):
                best = (found[0], column, found[1], found[2])

        if best is None:  # no question can be asked: every input has a single value here
            return node
        _, column, test, limit = best
        yes_rows, yes_targets, no_rows, no_targets = [], [], [], []
        for row, t in zip(rows, targets):
            value = row[column]
            if (value <= limit) if test == "<=" else (value == limit):
                yes_rows.append(row)
                yes_targets.append(t)
            else:
                no_rows.append(row)
                no_targets.append(t)
        later = None if depth is None else depth - 1
        node.update(
            column=column,
            test=test,
            limit=limit,
            then=self._grow(yes_rows, yes_targets, later),
            otherwise=self._grow(no_rows, no_targets, later),
        )
        return node

    def _best_number_split(self, rows, targets, column, min_rows):
        pairs = sorted(zip((row[column] for row in rows), range(len(rows))))
        size = len(pairs)
        best = None
        if self.order is not None:
            right = [0] * len(self.order)
            for t in targets:
                right[t] += 1
            left = [0] * len(self.order)
            left_sq, right_sq = 0, sum(c * c for c in right)
            for i in range(size - 1):
                t = targets[pairs[i][1]]
                left_sq += 2 * left[t] + 1
                right_sq -= 2 * right[t] - 1
                left[t] += 1
                right[t] -= 1
                if pairs[i][0] == pairs[i + 1][0]:
                    continue
                n_left, n_right = i + 1, size - i - 1
                if n_left < min_rows or n_right < min_rows:
                    continue
                score = left_sq / n_left + right_sq / n_right
                if best is None or score > best[0]:
                    best = (score, "<=", (pairs[i][0] + pairs[i + 1][0]) / 2)
        else:
            total = sum(targets)
            left_sum = 0
            for i in range(size - 1):
                left_sum += targets[pairs[i][1]]
                if pairs[i][0] == pairs[i + 1][0]:
                    continue
                n_left, n_right = i + 1, size - i - 1
                if n_left < min_rows or n_right < min_rows:
                    continue
                right_sum = total - left_sum
                score = left_sum * left_sum / n_left + right_sum * right_sum / n_right
                if best is None or score > best[0]:
                    best = (score, "<=", (pairs[i][0] + pairs[i + 1][0]) / 2)
        return best

    def _best_text_split(self, rows, targets, column, min_rows):
        best = None
        size = len(rows)
        for value in sorted_values({row[column] for row in rows}):
            if self.order is not None:
                yes = [0] * len(self.order)
                no = [0] * len(self.order)
                for row, t in zip(rows, targets):
                    if row[column] == value:
                        yes[t] += 1
                    else:
                        no[t] += 1
                n_yes = sum(yes)
                n_no = size - n_yes
                if n_yes < min_rows or n_no < min_rows:
                    continue
                score = sum(c * c for c in yes) / n_yes + sum(c * c for c in no) / n_no
            else:
                yes_sum = no_sum = 0
                n_yes = 0
                for row, t in zip(rows, targets):
                    if row[column] == value:
                        yes_sum += t
                        n_yes += 1
                    else:
                        no_sum += t
                n_no = size - n_yes
                if n_yes < min_rows or n_no < min_rows:
                    continue
                score = yes_sum * yes_sum / n_yes + no_sum * no_sum / n_no
            if best is None or score > best[0]:
                best = (score, "==", value)
        return best

    # ------------------------------------------------------------ using

    def _leaf(self, record):
        node = self.root
        path = []
        while "column" in node:
            value = record[node["column"]]
            passed = (value <= node["limit"]) if node["test"] == "<=" else (value == node["limit"])
            path.append((node, value, passed))
            node = node["then"] if passed else node["otherwise"]
        return node, path

    def _decide(self, record):
        return self._leaf(record)[0]["answer"]

    def _chances(self, record):
        if self.order is None:
            raise TypeError("this tree predicts numbers, so it gives no chances")
        leaf = self._leaf(record)[0]
        return {answer: count / leaf["records"] for answer, count in zip(self.order, leaf["counts"])}

    def _reasons(self, record):
        leaf, path = self._leaf(record)
        steps = []
        for node, value, passed in path:
            column, limit = node["column"], node["limit"]
            if node["test"] == "<=":
                steps.append(f"{column} is {nice(value)}, {'not above' if passed else 'above'} {nice(limit)}")
            else:
                steps.append(f"{column} is {value!r}, {'equal to' if passed else 'not equal to'} {limit!r}")
        if self.order is not None:
            agree = leaf["counts"][self.order.index(leaf["answer"])]
            ending = f"so {leaf['answer']!r} ({agree} of {leaf['records']} practice records like this were {leaf['answer']!r})"
        else:
            ending = f"so {nice(leaf['answer'])}, the average of {leaf['records']} practice records like this"
        return "; ".join(steps + [ending]) if steps else ending

    def as_code(self):
        """The learned tree written as Python if-statements."""
        lines = ["def decide(row):"]

        def write(node, indent):
            pad = "    " * indent
            if "column" not in node:
                answer = node["answer"]
                shown = repr(answer) if self.order is not None else repr(round(answer, 4))
                lines.append(f"{pad}return {shown}")
                return
            if node["test"] == "<=":
                lines.append(f"{pad}if row[{node['column']!r}] <= {node['limit']!r}:")
            else:
                lines.append(f"{pad}if row[{node['column']!r}] == {node['limit']!r}:")
            write(node["then"], indent + 1)
            lines.append(f"{pad}else:")
            write(node["otherwise"], indent + 1)

        write(self.root, 1)
        return Shown("\n".join(lines))

    def questions(self):
        """How many questions the learned tree asks in total."""

        def count(node):
            return 0 if "column" not in node else 1 + count(node["then"]) + count(node["otherwise"])

        return count(self.root)

    def _state(self):
        return {"root": self.root, "order": self.order, "numeric": self.numeric}

    def _restore(self, learned):
        self.root, self.order, self.numeric = learned["root"], learned["order"], learned["numeric"]


def _merge(node, answers):
    """Join two end branches that give the same answer, so the tree reads simply.

    Only for choosing between answers; the decisions do not change.
    """
    if "column" not in node:
        return node
    node["then"] = _merge(node["then"], answers)
    node["otherwise"] = _merge(node["otherwise"], answers)
    a, b = node["then"], node["otherwise"]
    if answers and "column" not in a and "column" not in b and a["answer"] == b["answer"]:
        return {
            "answer": a["answer"],
            "records": a["records"] + b["records"],
            "counts": [x + y for x, y in zip(a["counts"], b["counts"])],
        }
    return node


def _first_largest(counts):
    best = 0
    for i in range(1, len(counts)):
        if counts[i] > counts[best]:
            best = i
    return best


def tree(rows, goal, depth=3, min_rows=1):
    """Learn a stack of if-questions. ml.tree(practice, goal, depth=3)"""
    return Tree(depth=depth, min_rows=min_rows).learn(rows, goal)
