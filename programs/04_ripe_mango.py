# Stage 1: colours as numbers. Is a mango ripe, judged from the average colour of its photo?
import mlbasic as ml

fruit = ml.data.example("fruit")
practice, exam = ml.split(fruit)
goal = ml.goal(predict="kind", using=["red", "green", "blue"])

model = ml.tree(practice, goal, depth=2)
print(ml.check(model, exam))
print()
ml.show(model)
photo = {"red": 210, "green": 170, "blue": 40}
print()
print(model.decide(photo), "because", model.reasons(photo))

# TRY
# 1. Predict first: which colour will the tree ask about first? Run it.
# 2. Try depth=1. Is one question about colour almost enough?
