# Lesson 18 (stage 2): finding groups without answers.
import mlbasic as ml

customers = ml.data.example("customers")
areas = ml.groups(customers, using=["lat", "lon"], count=3)  # k-means
for number, centre in enumerate(areas.centres(), start=1):
    print(
        f"Area {number}: centre {round(centre['lat'], 4)}, {round(centre['lon'], 4)}, {areas.sizes[number - 1]} customers"
    )
print()

# Nested groups join the closest records, then the closest groups, until three are left.
iris = ml.data.example("iris")
flowers = ml.models.nested_groups(iris, using=["petal_length", "petal_width"], count=3)
print("Group sizes:", flowers.sizes)
# The groups were found without the answers. How well do they match the real kinds?
for number in (1, 2, 3):
    kinds = [row.kind for row, place in zip(iris, flowers.places) if place == number]
    print(f"Group {number}:", {kind: kinds.count(kind) for kind in set(kinds)})

# TRY
# 1. Try count=2 and count=5. Which number of groups makes most sense to you?
# 2. Predict first: will the groups match the real flower kinds?
