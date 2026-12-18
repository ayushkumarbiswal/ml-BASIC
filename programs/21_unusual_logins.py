# Stage 2: logs and events. Flag logins far from the usual, without being told which are bad.
import mlbasic as ml

logins = ml.data.example("logins")
watch = ml.models.outliers(logins, using=["hour", "failed_attempts", "km_from_usual"], limit=3)

flagged = [row for row in logins if watch.decide(row)]
caught = sum(1 for row in flagged if row.label == "unusual")
real = sum(1 for row in logins if row.label == "unusual")
print(f"Flagged {len(flagged)} logins; {caught} of the {real} really unusual ones are among them.")
print(watch.reasons(flagged[0]))

# TRY
# 1. Predict first: which logins will be flagged? Then compare with the list.
# 2. Change limit=3 to limit=2. How many more normal logins get flagged?
