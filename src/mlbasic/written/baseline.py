# The baseline, written out (stage 1).
# ml.baseline(practice, goal) gives the same answers.


class Baseline:
    def __init__(self, answer):
        self.answer = answer

    def decide(self, row):
        return self.answer


def baseline(practice, goal):
    answers = [row[goal.predict] for row in practice]
    if all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in answers):
        return Baseline(sum(answers) / len(answers))  # numbers: the average

    counts = {}
    for answer in answers:  # answers: count each one
        counts[answer] = counts.get(answer, 0) + 1
    best = None
    for answer in sorted(counts):  # a tie goes to the one that sorts first
        if best is None or counts[answer] > counts[best]:
            best = answer
    return Baseline(best)
