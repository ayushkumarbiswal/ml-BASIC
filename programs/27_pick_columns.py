# Lesson 27 (stage 3): which inputs are worth using?
import mlbasic as ml

loans = ml.data.example("loans")
practice, exam = ml.split(loans)
goal = ml.goal(predict="approved", using=["income", "debt", "years_employed", "city", "applicant"])

print(ml.checks.leak_check(practice, goal))  # 'applicant' is an ID: it can only memorise
print()
picked = ml.checks.pick_columns(
    ml.Nearest(k=7), practice, ml.goal(predict="approved", using=["income", "debt", "years_employed"])
)
print(picked)
print()
model = ml.nearest(practice, ml.goal(predict="approved", using=picked.columns), k=7)
print(ml.check(model, exam))

# TRY
# 1. Predict first: which column will be picked first?
# 2. Use ml.Tree(depth=3) in pick_columns instead. Does it pick the same columns?
