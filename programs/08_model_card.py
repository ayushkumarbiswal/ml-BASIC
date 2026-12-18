# Lesson 8 (stage 1): a model card.
# Before a model is used, write down what it does, how well, where it fails, and what it is not for.
import mlbasic as ml

# THE AI PROJECT CYCLE, in ml-BASIC
ml.teach.cycle()
print()

# 1 PROBLEM SCOPING. Who: a small bank's loan officers. What: too many applications to read.
#   Where: branches in four cities. Why: answer applicants faster. This becomes the GOAL.
goal = ml.goal(predict="approved", using=["income", "debt", "years_employed"])

# 2 DATA, 3 EXPLORATION
loans = ml.data.example("loans")
print(ml.data.counts(loans, "approved"))
practice, exam = ml.split(loans, keep_aside=0.25, even_by="approved")

# 4 MODELLING
model = ml.tree(practice, goal, depth=3)

# 5 EVALUATION and 6 DEPLOYMENT: the card travels with the model
card = ml.use.card(
    model,
    exam,
    title="Loan application first sort",
    use_for="sorting applications so that a loan officer reads the likely refusals first",
    not_for="refusing a loan without a person reading the application",
    by="city",
    path="loan_model_card.txt",
)
print()
print(card)
ml.save(model, "loan_model.txt")

# TRY
# 1. Change depth=3 to depth=1. What changes on the card? Would you still use it?
# 2. Write a card for my_rule from lesson 1: ml.use.card(my_rule, exam, goal).
