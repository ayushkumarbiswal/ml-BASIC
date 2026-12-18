# Lesson 16 (stage 2): fair comparisons.
# One exam score can be lucky. Cross-check, look at the likely range, and test whether a difference is real.
import mlbasic as ml

loans = ml.data.example("loans")
practice, exam = ml.split(loans)
goal = ml.goal(predict="approved", using=["income", "debt", "years_employed"])

print(ml.checks.cross_check(ml.Tree(depth=3), practice, goal))  # five scores, not one
print(ml.checks.cross_check(ml.Nearest(k=7), practice, goal))
print()
print(ml.checks.try_settings(ml.Nearest, {"k": [1, 3, 5, 7, 11, 15]}, practice, goal))
print()
tree = ml.tree(practice, goal, depth=3)
near = ml.nearest(practice, goal, k=7)
print(ml.check(near, exam))
print()
print(ml.checks.better(near, tree, exam))  # is nearest really better, or lucky on these records?

# TRY
# 1. Predict first: is the tree really better than nearest neighbours here?
# 2. Change the seed of the split. Does the winner change?
