# Checking, written out (stage 1): count how often the model is right on exam records.
# ml.check(model, exam) counts the same, and adds the baseline and the mistakes table.


def check(model, exam, goal):
    right = 0
    for row in exam:
        if model.decide(row) == row[goal.predict]:
            right += 1
    return right / len(exam)
