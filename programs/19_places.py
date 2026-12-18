# Stage 2: locations. The nearest clinic, and delivery areas found by grouping customers.
import mlbasic as ml

clinics = ml.data.example("clinics")
here = (20.2961, 85.8245)
for clinic in ml.places.nearest_place(here, clinics, count=3):
    print(f"{clinic.name}: {clinic.distance_km} km")
print()

customers = ml.data.example("customers")
areas = ml.groups(customers, using=["lat", "lon"], count=3)
for number, centre in enumerate(areas.centres(), start=1):
    print(
        f"Area {number}: centre {round(centre['lat'], 4)}, {round(centre['lon'], 4)}, {areas.sizes[number - 1]} customers"
    )

# TRY
# 1. Add a clinic of your own and find who it is nearest to.
# 2. Change the number of delivery areas. Where do the centres move?
