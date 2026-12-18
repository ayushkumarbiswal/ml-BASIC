# Lesson 26 (stage 3): teams of models. Many trees voting (forest) and rules that fix earlier mistakes (boost).
import mlbasic as ml

loans = ml.data.example("loans")
practice, exam = ml.split(loans, keep_aside=0.2)
goal = ml.goal(predict="approved", using=["income", "debt", "years_employed"])

models = {
    "tree": ml.tree(practice, goal, depth=3),
    "forest": ml.models.forest(practice, goal, trees=40),
    "boost": ml.models.boost(practice, goal, rounds=40),
    "nearest": ml.nearest(practice, goal, k=7),
}
print(ml.checks.compare(models, exam))
print()
print(models["forest"].reasons(exam[0]))
print()
print(ml.explain.importance(models["forest"], exam))  # which inputs the forest relies on

# TRY
# 1. Predict first: will the forest still beat the tree with trees=5 instead of 40?
# 2. Give boost only 5 rounds. Which team suffers more?
