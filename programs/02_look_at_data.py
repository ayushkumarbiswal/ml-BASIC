# Lesson 2 (stage 1): look at the data before modelling it.
# Count, summarise and draw. No imports except the library.
import mlbasic as ml

loans = ml.data.example("loans")

print(ml.data.describe(loans))  # every column: range, average, middle, common values
print()
print(ml.data.counts(loans, "approved"))  # how many of each answer: is one answer rare?
print()
print(ml.charts.bars(loans, "city"))  # text columns: a bar per value
print()
print(ml.charts.histogram(loans, "income", bins=8))  # number columns: how the values spread
print()
# Two columns at once, each answer with its own mark. Do the answers separate?
print(ml.charts.scatter(loans, "income", "debt", mark_by="approved", width=56, height=16))
print()
print(ml.data.together(loans, ["income", "debt", "years_employed"]))  # stage 2: do columns move together?

# TRY
# 1. Before running, guess whether more loans are approved or refused. Then check the counts.
# 2. Draw a scatter of two other columns. Do the answers separate?
