# Lesson 3 (stage 1): checking honestly.
# Practice and exam records, the baseline, the mistakes table, and where the mistakes happen.
import mlbasic as ml

loans = ml.data.example("loans")
practice, exam = ml.split(loans, keep_aside=0.2, even_by="approved")  # same share of each answer on both sides
goal = ml.goal(predict="approved", using=["income", "debt", "years_employed"])

model = ml.tree(practice, goal, depth=3)
print("On the practice records it learned from:")
print(ml.check(model, practice))
print()
print("On exam records it has never seen (the honest number):")
print(ml.check(model, exam))
print()
print(ml.checks.mistakes_by(model, exam, "city"))  # error analysis: is it worse for some groups?
print()
wrong = ml.checks.mistakes(model, exam)
print(f"First mistake: {dict(wrong[0])}")
print("Because:", model.reasons(wrong[0]))

# TRY
# 1. Predict first: which mistake will be more common, a wrong yes or a wrong no?
# 2. Work out precision, recall and balance for 'no' by hand from the mistakes table, then compare.
