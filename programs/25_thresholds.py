# Lesson 25 (stage 3): chances, cut-offs and ranking.
# A model that gives chances lets you choose how careful to be.
import mlbasic as ml

loans = ml.data.example("loans")
practice, exam = ml.split(loans)
goal = ml.goal(predict="approved", using=["income", "debt", "years_employed"])

model = ml.models.chances(practice, goal)
print("Chances for one applicant:", model.chances(exam[0]))
print()
# A bank afraid of bad loans might approve only when the chance of 'yes' is high:
print(ml.checks.thresholds(model, exam, "yes"))
print()
print(ml.checks.ranking(model, exam, "yes"))  # one number for how well it orders applicants
print()
# Are its chances honest? Surprise (cross-entropy) punishes confident wrong answers.
tree = ml.tree(practice, goal, depth=8)
print("Chances (naive Bayes)")
print(ml.checks.surprise(model, exam))
print("A tree 8 questions deep")
print(ml.checks.surprise(tree, exam))

# TRY
# 1. Choose a cut-off for a bank that must not miss good applicants. Explain your choice.
# 2. Predict first: what happens to precision when the cut-off rises?
# 3. The deep tree is right only a few points less often than naive Bayes, yet far more surprised. Why?
