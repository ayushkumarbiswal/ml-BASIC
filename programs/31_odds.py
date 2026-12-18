# Lesson 31 (stage 4): odds, a weighted total turned into a chance (logistic regression).
import mlbasic as ml

loans = ml.data.example("loans")
practice, exam = ml.split(loans)
goal = ml.goal(predict="approved", using=["income", "debt", "years_employed"])

model = ml.models.odds(practice, goal)
applicant = exam[0]
print(model.reasons(applicant))
print("Chance of 'yes':", round(model.chance(applicant), 3))
print()
print(ml.check(model, exam))
print(ml.checks.ranking(model, exam, "yes"))
print(ml.checks.better(model, ml.tree(practice, goal, depth=3), exam))

# TRY
# 1. Predict first: how does the chance of approval change as debt rises?
# 2. Compare odds and the tree with ml.checks.better on a different split.
