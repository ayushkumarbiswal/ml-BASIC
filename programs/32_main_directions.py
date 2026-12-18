# Lesson 32 (stage 4): 64 pixels squeezed into 2 numbers (principal component analysis).
import mlbasic as ml

digits = ml.data.example("digits")[:600]
pixels = [f"p{i}" for i in range(64)]
directions = ml.models.main_directions(digits, using=pixels, count=2)
print("Share of the variation kept by each direction:", [round(share, 3) for share in directions.shares])

flat = directions.apply(digits)  # adds columns d1 and d2
some = [row for row in flat if row.digit in (0, 1, 6)]
print(ml.charts.scatter(some, "d1", "d2", mark_by="digit", width=56, height=16))

# TRY
# 1. Predict first: which digits will overlap in two directions?
# 2. Add digit 7 to the plot. Which digit does it overlap with?
