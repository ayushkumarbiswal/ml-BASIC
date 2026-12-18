# The tree, written out (stage 1): a stack of one-question rules.
# This version chooses between answers using number columns.
# ml.tree(practice, goal, depth=3) learns the same tree, faster, and also handles text and numbers to predict.
#
# How a question is scored: on each side, add up (count of each answer) squared and divide by the
# side's size; add the two sides. Bigger is better: it means each side is mostly one answer.


class Tree:
    def __init__(self, root):
        self.root = root

    def decide(self, row):
        node = self.root
        while "column" in node:
            if row[node["column"]] <= node["limit"]:
                node = node["then"]
            else:
                node = node["otherwise"]
        return node["answer"]


def tree(practice, goal, depth=3):
    answers = sorted({row[goal.predict] for row in practice})
    return Tree(grow(practice, goal, answers, depth))


def grow(rows, goal, answers, depth):
    counts = {answer: 0 for answer in answers}
    for row in rows:
        counts[row[goal.predict]] += 1
    most = answers[0]
    for answer in answers:
        if counts[answer] > counts[most]:
            most = answer
    node = {"answer": most}
    if depth == 0 or counts[most] == len(rows):  # out of questions, or every row agrees
        return node

    before = 0
    for answer in answers:
        before += counts[answer] * counts[answer]
    before = before / len(rows)

    best = None
    for column in goal.using:
        values = sorted({row[column] for row in rows})
        for a, b in zip(values, values[1:]):
            limit = (a + b) / 2
            left = {answer: 0 for answer in answers}
            right = {answer: 0 for answer in answers}
            for row in rows:
                if row[column] <= limit:
                    left[row[goal.predict]] += 1
                else:
                    right[row[goal.predict]] += 1
            n_left = sum(left.values())
            n_right = sum(right.values())
            score = sum(c * c for c in left.values()) / n_left + sum(c * c for c in right.values()) / n_right
            if best is None or score > best[0]:
                best = (score, column, limit)

    if best is None or best[0] <= before * (1 + 1e-12):  # no question helps
        return node
    score, column, limit = best
    low = [row for row in rows if row[column] <= limit]
    high = [row for row in rows if row[column] > limit]
    node["column"] = column
    node["limit"] = limit
    node["then"] = grow(low, goal, answers, depth - 1)
    node["otherwise"] = grow(high, goal, answers, depth - 1)
    return node
