# Lesson 17 (stage 2): what to try next.
# When a model is not good enough, there are three usual moves: a more complex model,
# a simpler one, or more records. Measuring tells you which, before you spend time on it.
# The exam records stay untouched: decisions are made on a check set taken from practice.
import mlbasic as ml

loans = ml.data.example("loans")
practice, exam = ml.split(loans)
goal = ml.goal(predict="approved", using=["income", "debt", "years_employed"])

# Decide what score is needed before looking at any model
aim = 0.86

for model in (ml.Tree(depth=1), ml.Tree(depth=20), ml.Tree(depth=3)):
    print(model)
    print(ml.checks.next_step(model, practice, goal, aim=aim))
    print()

# Only now, once, on the exam
chosen = ml.tree(practice, goal, depth=3)
print("The chosen model on the exam records:")
print(ml.check(chosen, exam))

# TRY
# 1. Predict first: what will next_step say about ml.Nearest(k=1)? Run it.
# 2. Set aim=0.95. What does it advise now, and would more records help?
