# The one-question rule, written out (stage 1): try every rule, keep the one with fewest mistakes.
# ml.models.rule(practice, goal) finds the same rule, faster, by sorting each column once.
from mlbasic.parts import Rule


def rule(practice, goal):
    answers = sorted({row[goal.predict] for row in practice})
    best = None
    for column in goal.using:
        values = sorted({row[column] for row in practice})
        for a, b in zip(values, values[1:]):
            limit = (a + b) / 2  # halfway between two neighbouring values
            for above in answers:
                for below in answers:
                    mistakes = 0
                    for row in practice:
                        guess = above if row[column] > limit else below
                        if guess != row[goal.predict]:
                            mistakes += 1
                    if best is None or mistakes < best.mistakes:
                        best = Rule(column, limit, above, below, mistakes)
    return best
