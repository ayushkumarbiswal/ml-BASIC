# Weights (the perceptron), written out (stage 4), for two answers.
# On every mistake, move the weights towards the right answer. Repeat until a pass has no mistakes.
# ml.weights(practice, goal) gives the same answers.
from mlbasic.written.scale import learn_ranges, scaled


class Weights:
    def __init__(self, goal, ranges, answers, weights, start):
        self.goal, self.ranges, self.answers = goal, ranges, answers
        self.weights, self.start = weights, start

    def decide(self, row):
        point = scaled(row, self.ranges)
        total = self.start
        for weight, column in zip(self.weights, self.goal.using):
            total += weight * point[column]
        return self.answers[1] if total > 0 else self.answers[0]


def weights(practice, goal, rounds=100):
    answers = sorted({row[goal.predict] for row in practice})  # exactly two answers
    ranges = learn_ranges(practice, goal.using)
    points = [scaled(row, ranges) for row in practice]
    w = [0.0] * len(goal.using)
    start = 0.0
    for turn in range(rounds):
        mistakes = 0
        for row, point in zip(practice, points):
            sign = 1 if row[goal.predict] == answers[1] else -1
            total = start
            for weight, column in zip(w, goal.using):
                total += weight * point[column]
            guess = 1 if total > 0 else -1
            if guess != sign:  # wrong: move towards the right answer
                for i, column in enumerate(goal.using):
                    w[i] += sign * point[column]
                start += sign
                mistakes += 1
        if mistakes == 0:
            break
    return Weights(goal, ranges, answers, w, start)
