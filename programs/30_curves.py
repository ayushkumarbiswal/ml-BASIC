# Lesson 30 (stage 4): beyond straight lines, and keeping weights small.
# Stopping distance grows with the square of speed. A straight line cannot follow that; add speed^2.
import mlbasic as ml

chance = ml.parts.Chance(3)
rows = []
for _ in range(120):
    speed = 10 + chance.below(91)  # km/h
    distance = 0.2 * speed + 0.006 * speed**2 + (chance.fraction() - 0.5) * 6
    rows.append({"speed": speed, "distance": round(distance, 1)})
practice, exam = ml.split(ml.load(rows))

straight = ml.line(practice, ml.goal(predict="distance", using=["speed"]))
step = ml.data.Powers(["speed"], degree=2)  # adds a speed^2 column
curved = ml.line(step(practice), ml.goal(predict="distance", using=["speed", "speed^2"]))

print("Straight:", straight.as_formula())
print(ml.check(straight, exam))
print()
print("Curved:  ", curved.as_formula())
print(ml.check(curved, step(exam)))
print()
# With few records, many powers memorise the noise. shrink= keeps the weights small (ridge regression).
few = practice[:15]
wiggly = ml.data.Powers(["speed"], degree=8)
goal = ml.goal(predict="distance", using=["speed"] + [f"speed^{p}" for p in range(2, 9)])
scale = ml.scale(wiggly(few), columns=goal.using)
for shrink in (0.0, 0.001, 0.01, 0.1):
    model = ml.line(scale(wiggly(few)), goal, shrink=shrink)
    on_practice = ml.check(model, scale(wiggly(few))).score
    on_exam = ml.check(model, scale(wiggly(exam))).score
    print(
        f"15 records, powers up to 8, shrink {shrink}: explains {round(on_practice * 100, 1)}% of practice, "
        f"{round(on_exam * 100, 1)}% of the exam"
    )

# TRY
# 1. Try degree 3 instead of 2. Does the exam score improve?
# 2. Add 1.0 to the list of shrink values. Predict first: what happens on practice, and on the exam?
