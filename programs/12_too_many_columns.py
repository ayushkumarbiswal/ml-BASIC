# Lesson 12 (stage 2): too many columns.
# Nearest neighbours treats every column as equally important. Add columns that hold nothing
# useful and the distances fill with noise: the curse of dimensionality.
# A tree asks only about the columns that help, so it suffers much less.
import mlbasic as ml

iris = ml.data.example("iris")
useful = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
chance = ml.parts.Chance(1)

print("noise columns   nearest   tree")
for extra in (0, 4, 16, 64):
    rows = []
    for flower in iris:
        row = dict(flower)
        for i in range(extra):
            row[f"noise{i}"] = chance.below(100)  # a random number: no information about the kind
        rows.append(row)
    practice, exam = ml.split(ml.load(rows), seed=2)
    goal = ml.goal(predict="kind", using=useful + [f"noise{i}" for i in range(extra)])
    near = ml.check(ml.nearest(practice, goal, k=5), exam).score
    tree = ml.check(ml.tree(practice, goal, depth=3), exam).score
    print(f"{extra:>13}   {round(near * 100):>6}%  {round(tree * 100):>4}%")

# Why: with many columns, every flower is far from every other, and the noise decides who is "nearest".
print()
print("The fix is to choose columns (lesson 27) or squeeze them into a few (lesson 32).")

# TRY
# 1. Predict first: with 64 noise columns, will k=15 do better or worse than k=5?
# 2. Make the noise smaller (chance.below(10)). Does nearest neighbours recover? Why?
