# Stage 2 and 4: a time series. Predict tomorrow's sales from the last seven days.
import mlbasic as ml

sales = [row.sales for row in ml.data.example("sales")]
rows = ml.series.last_readings(sales, count=7)  # inputs: the last 7 days; answer: the next day
practice, exam = rows[:300], rows[300:]  # learn from the past, test on the last weeks

model = ml.line(practice, ml.goal(predict="next"))
print(ml.check(model, exam))
print()
week = ml.series.moving_average(sales, size=7)
print("Last 7-day average:", round(week[-1], 1))

# TRY
# 1. Use the last 3 days instead of 7. Is the miss bigger or smaller?
# 2. Predict first: will the line beat the baseline by much? Run it and compare.
