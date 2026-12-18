# Lesson 14 (stage 2): more practice from the same pictures.
# A digit moved one pixel to the right is still the same digit. Shifted copies of the
# practice pictures are extra practice records that cost nothing (dataset augmentation).
import mlbasic as ml

digits = ml.data.example("digits")
pixels = [f"p{i}" for i in range(64)]
practice, exam = ml.split(digits, keep_aside=0.3, seed=4)
few = practice[:200]  # pretend we only have 200 labelled pictures
goal = ml.goal(predict="digit", kind="answers")


def picture(row):
    return ml.images.from_values([row[p] for p in pixels], width=8, top=16)


def moved(row, across, down):
    return ml.images.to_record(ml.images.shift(picture(row), across, down), answer=row.digit, answer_column="digit")


print("A 3, and the same 3 moved one pixel right:")
ml.images.print_image(picture(few[0]))
print()
ml.images.print_image(ml.images.shift(picture(few[0]), 1, 0))

# Exam pictures drawn a little to the right, as real handwriting often is
moved_exam = [moved(row, 1, 0) for row in exam]

more = list(few)
for row in few:
    for across, down in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        more.append(moved(row, across, down))

print()
print("practice records     usual exam   exam moved right")
for name, rows in (("200 pictures", few), ("200 + 4 shifts each", more)):
    model = ml.nearest(ml.load(rows), goal, k=1, scaled=False)
    usual = ml.check(model, exam).score
    shifted = ml.check(model, moved_exam).score
    print(f"{name:<20} {round(usual * 100, 1):>9}%  {round(shifted * 100, 1):>15}%")

# Pooling (lesson 13) is the other way to care less about small shifts: compare a picture
# with its shifted copy, pixel by pixel, before and after max-pooling 2 by 2.
first = picture(few[0])
nudged = ml.images.shift(first, 1, 0)


def share_changed(one, two):
    pairs = [(x, y) for row_one, row_two in zip(one.rows, two.rows) for x, y in zip(row_one, row_two)]
    return sum(1 for x, y in pairs if abs(x - y) > 4) / len(pairs)


print()
print(f"Pixels that change a lot when the 3 moves right: {round(share_changed(first, nudged) * 100)}%")
pooled = share_changed(ml.images.pool(first, 2), ml.images.pool(nudged, 2))
print(f"After max-pooling 2 by 2:                         {round(pooled * 100)}%")

# TRY
# 1. Predict first: do shifted copies help on the usual exam pictures as much as on moved ones? Why?
# 2. Add copies shifted by two pixels. Does it keep helping, or start to hurt?
