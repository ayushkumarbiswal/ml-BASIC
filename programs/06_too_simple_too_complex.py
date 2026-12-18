# Lesson 6 (stage 1): too simple or too complex?
# A deeper tree always does better on its practice records. Does it do better on new ones?
import mlbasic as ml

loans = ml.data.example("loans")
practice, exam = ml.split(loans)
goal = ml.goal(predict="approved", using=["income", "debt", "years_employed"])

print(ml.checks.setting_curve(ml.Tree, "depth", [1, 2, 3, 4, 6, 8, 12], practice, goal))
print()
# More records help a complex model memorise less:
print(ml.checks.learning_curve(ml.Tree(depth=8), practice, exam, goal, steps=4))

# TRY
# 1. Predict first: at which depth will the exam score be best?
# 2. Repeat with keep_aside=0.5. Does the best depth change?
