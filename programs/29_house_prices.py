# Lesson 29 (stage 4): a line through the data. Write the training loop by hand, then check it against the library.
import mlbasic as ml
from mlbasic.parts import error, rounds

houses = ml.data.example("houses")
practice, exam = ml.split(houses, keep_aside=0.2, by_time="sold_on")  # test on the latest sales
goal = ml.goal(predict="price_lakh", using=["area_sqft", "rooms", "age_years"])

scale = ml.scale(practice, columns=goal.using)  # ranges from practice only; weights below are per 0-to-1 range
practice, exam = scale(practice), scale(exam)

mine = ml.Line.blank(goal)  # untrained: one weight per input plus a starting value, all 0
step = 1.0
best_error = error(mine, practice, goal)
for turn in rounds(3000):
    improved = False
    for name in mine.weights:
        for change in (step, -step):
            mine.weights[name] += change
            new_error = error(mine, practice, goal)
            if new_error < best_error:
                best_error, improved = new_error, True
            else:
                mine.weights[name] -= change
    if not improved:
        step = step / 2

library = ml.line(practice, goal)  # least squares, solved by elimination
print(ml.teach.same(mine, library, on=exam, tolerance=0.01))
print(library.as_formula())
print()
print(ml.check(mine, exam))

# TRY
# 1. Change the number of nudging rounds. When does the hand-written line match the library?
# 2. Predict first: which input gets the biggest weight?
