# Stage 2: pictures are numbers. Read handwritten digits by finding the most similar pictures.
import mlbasic as ml

digits = ml.data.example("digits")  # 8x8 pixels, 0 (blank) to 16 (full ink)
practice, exam = ml.split(digits, keep_aside=0.2)
goal = ml.goal(predict="digit", kind="answers")

first = exam[0]
ml.images.print_image([first[f"p{i}"] for i in range(64)], width=8, top=16)
print("This is a", first.digit)
print()

# A model you can write yourself: the average picture of each digit (stage 2: averages)
pixels = [f"p{i}" for i in range(64)]
averages = {}
for d in range(10):
    group = [row for row in practice if row.digit == d]
    averages[d] = [sum(row[p] for row in group) / len(group) for p in pixels]


def closest_average(row):
    best, best_gap = None, None
    for d, picture in averages.items():
        gap = sum((row[p] - value) ** 2 for p, value in zip(pixels, picture))
        if best is None or gap < best_gap:
            best, best_gap = d, gap
    return best


print("Closest average picture:", ml.check(closest_average, exam, goal).score)
model = ml.nearest(practice, goal, k=3, scaled=False)
print("Three most similar pictures:", ml.check(model, exam).score)
print(model.reasons(first))

# TRY
# 1. Predict first: which digits will be confused with each other most?
# 2. Try k=1 and k=9. Which is better on the exam pictures?
