# Stage 1: a first machine learning program. No imports except the library.
# Should a loan be approved? Start with your own rule, then let the library learn better ones.
import mlbasic as ml

# DATA
loans = ml.data.example("loans")  # bundled data: no files in stage 1
practice, exam = ml.split(loans, keep_aside=0.2)

# GOAL
goal = ml.goal(predict="approved", using=["income", "debt", "years_employed"])


# LEARN
def my_rule(row):  # the learner's own rule
    if row.income > 40000 and row.debt < 30000:
        return "yes"
    return "no"


simple = ml.baseline(practice, goal)
one_question = ml.models.rule(practice, goal)
questions = ml.tree(practice, goal, depth=3)

# CHECK
for name, model in [("baseline", simple), ("my rule", my_rule), ("one question", one_question), ("tree", questions)]:
    report = ml.check(model, exam, goal)
    print(f"{name:<14} right {report.right} of {report.total}")

print()
print(ml.check(questions, exam))
print()
print("The tree as code:")
ml.show(questions)

# USE
applicant = {"income": 48000, "debt": 9000, "years_employed": 6}
print()
print("Decision:", questions.decide(applicant))
print("Because:", questions.reasons(applicant))
ml.save(questions, "loan_model.txt")

# TRY
# 1. Predict first: will your rule beat the baseline? Run it and see.
# 2. Change my_rule until it beats the one-question rule. Can it beat the tree?
