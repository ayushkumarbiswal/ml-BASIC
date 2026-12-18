"""Locations: latitude and longitude.

distance_km, nearest_place, areas.

Stage 2: distance on the globe uses sin, cos and the square root from math.
"""

from .records import Record


def _point(place, lat, lon):
    if isinstance(place, dict):
        return place[lat], place[lon]
    return place[0], place[1]


def distance_km(a, b, lat="lat", lon="lon"):
    """The distance in kilometres between two places on Earth (the haversine formula).

    Places can be (lat, lon) pairs or records with lat and lon columns.
    """
    import math

    lat1, lon1 = _point(a, lat, lon)
    lat2, lon2 = _point(b, lat, lon)
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, h**0.5))


def nearest_place(here, places, count=1, lat="lat", lon="lon"):
    """The count places closest to here, each with a distance_km column, closest first."""
    scored = []
    for i, place in enumerate(places):
        scored.append((distance_km(here, place, lat, lon), i))
    scored.sort()
    result = []
    for km, i in scored[:count]:
        found = Record(places[i])
        found["distance_km"] = round(km, 3)
        result.append(found)
    return result


def areas(rows, size_km=1.0, lat="lat", lon="lon", into="area"):
    """Give each record an area label: the grid square of about size_km on each side it falls in."""
    import math

    result = []
    for row in rows:
        y, x = _point(row, lat, lon)
        rows_down = math.floor(y * 111.32 / size_km)
        across = math.floor(x * 111.32 * math.cos(math.radians(y)) / size_km)
        new = Record(row)
        new[into] = f"{rows_down}:{across}"
        result.append(new)
    return result
