"""groups: find groups of similar records without any answers (k-means).

1. Choose starting centres by chance, each new one likely to be far from
   the ones already chosen (k-means++).
2. Put each record in the group of its closest centre.
3. Move each centre to the average of its group.
4. Repeat 2 and 3 until no record changes group.

It tries several starts and keeps the grouping whose records sit closest
to their centres.

Stage 2: no imports (chance numbers come from ml's own Chance).
"""

from ..chance import Chance
from ..data import Scale, nice
from .base import Model, check_numbers, register


@register
class Groups(Model):
    """Finds count groups of similar records, without answers (k-means).

    count   how many groups
    tries   how many different starts to try; the best is kept
    seed    seed for the chance starts
    scaled  put columns on a 0-to-1 range first (recommended)
    """

    name = "groups"
    headline = ("count",)
    stage = 2
    needs_answer = False

    def __init__(self, count=3, tries=5, seed=42, scaled=True, rounds=100):
        if not isinstance(count, int) or count < 1:
            raise ValueError("count must be a whole number of at least 1")
        super().__init__(count=count, tries=tries, seed=seed, scaled=scaled, rounds=rounds)

    def _learn(self, rows, goal):
        check_numbers(rows, goal.using, "groups")
        count = self.settings["count"]
        if count > len(rows):
            raise ValueError(f"cannot make {count} groups from {len(rows)} records")
        self.scale = Scale(goal.using).learn(rows) if self.settings["scaled"] else None
        points = [self._point(row) for row in rows]
        chance = Chance(self.settings["seed"])
        best = None
        for _ in range(self.settings["tries"]):
            centres, places, spread = _kmeans(points, count, chance, self.settings["rounds"])
            if best is None or spread < best[2]:
                best = (centres, places, spread)
        self.centres_scaled, places, self.spread = best
        self.sizes = [places.count(i) for i in range(count)]

    def _point(self, row):
        if self.scale is not None:
            row = self.scale.change(row)
        return [row[name] for name in self.goal.using]

    def _decide(self, record):
        return _closest(self._point(record), self.centres_scaled) + 1

    def centres(self):
        """Each group's centre, in the original units."""
        self._ready()
        result = []
        for centre in self.centres_scaled:
            values = {}
            for name, value in zip(self.goal.using, centre):
                values[name] = self.scale.undo(name, value) if self.scale else value
            result.append(values)
        return result

    def _reasons(self, record):
        group = self._decide(record)
        centre = self.centres()[group - 1]
        shown = ", ".join(f"{name} {nice(value)}" for name, value in centre.items())
        return f"closest to the centre of group {group} ({shown}), which holds {self.sizes[group - 1]} practice records"

    def _state(self):
        return {
            "centres": self.centres_scaled,
            "sizes": self.sizes,
            "spread": self.spread,
            "scale": self.scale.state() if self.scale else None,
        }

    def _restore(self, learned):
        self.centres_scaled, self.sizes, self.spread = learned["centres"], learned["sizes"], learned["spread"]
        self.scale = Scale.from_state(learned["scale"]) if learned["scale"] else None


def _square_distance(a, b):
    total = 0
    for x, y in zip(a, b):
        total += (x - y) ** 2
    return total


def _closest(point, centres):
    best, best_distance = 0, None
    for i, centre in enumerate(centres):
        d = _square_distance(point, centre)
        if best_distance is None or d < best_distance:
            best, best_distance = i, d
    return best


def _starting_centres(points, count, chance):
    """k-means++: the first centre by chance, then each next one more likely far from the others."""
    centres = [list(points[chance.below(len(points))])]
    while len(centres) < count:
        gaps = [min(_square_distance(point, centre) for centre in centres) for point in points]
        total = sum(gaps)
        if total == 0:
            centres.append(list(points[chance.below(len(points))]))
            continue
        target = chance.fraction() * total
        running = 0
        chosen = len(points) - 1
        for i, gap in enumerate(gaps):
            running += gap
            if running > target:
                chosen = i
                break
        centres.append(list(points[chosen]))
    return centres


def _kmeans(points, count, chance, rounds):
    centres = _starting_centres(points, count, chance)
    places = None
    for _ in range(rounds):
        new_places = [_closest(point, centres) for point in points]
        if new_places == places:
            break
        places = new_places
        for g in range(count):
            members = [point for point, place in zip(points, places) if place == g]
            if members:
                centres[g] = [sum(values) / len(members) for values in zip(*members)]
    spread = sum(_square_distance(point, centres[place]) for point, place in zip(points, places))
    return centres, places, spread


def groups(rows, using=None, count=3, tries=5, seed=42, scaled=True):
    """Find groups of similar records. ml.groups(customers, using=["age", "spend"], count=3)"""
    from ..goal import Goal

    goal = using if isinstance(using, Goal) else Goal(None, using)
    return Groups(count=count, tries=tries, seed=seed, scaled=scaled).learn(rows, goal)


@register
class NestedGroups(Model):
    """Groups built by joining the two closest groups, over and over (hierarchical clustering).

    Every record starts as its own group. The two closest groups are joined,
    then the next two, until count groups are left. model.joins lists every
    join in order, so you can see the groups nest inside each other.

    count   how many groups to stop at
    link    how far apart two groups are: "average" (average distance between
            their records), "closest" (their closest records) or "farthest"
    scaled  put columns on a 0-to-1 range first

    It compares every pair of records, so it suits up to about 500 records.
    """

    name = "nested_groups"
    stage = 2
    headline = ("count", "link")
    needs_answer = False

    def __init__(self, count=3, link="average", scaled=True):
        if link not in ("average", "closest", "farthest"):
            raise ValueError('link must be "average", "closest" or "farthest"')
        super().__init__(count=count, link=link, scaled=scaled)

    def _learn(self, rows, goal):
        check_numbers(rows, goal.using, "nested_groups")
        size = len(rows)
        if size > 500:
            raise ValueError(
                f"nested groups compares every pair of records; {size} records is too many. "
                "Use at most 500, or ml.groups for large data."
            )
        count = self.settings["count"]
        if count > size:
            raise ValueError(f"cannot make {count} groups from {size} records")
        self.scale = Scale(goal.using).learn(rows) if self.settings["scaled"] else None
        points = [self._point(row) for row in rows]
        gap = {}
        for i in range(size):
            for j in range(i + 1, size):
                gap[(i, j)] = _square_distance(points[i], points[j]) ** 0.5
        members = {i: [i] for i in range(size)}
        self.joins = []
        link = self.settings["link"]
        while len(members) > count:
            best = None
            for pair, distance in gap.items():
                if best is None or distance < best[1] or (distance == best[1] and pair < best[0]):
                    best = (pair, distance)
            (a, b), distance = best
            size_a, size_b = len(members[a]), len(members[b])
            for k in list(members):
                if k in (a, b):
                    continue
                da = gap.pop((min(a, k), max(a, k)))
                db = gap.pop((min(b, k), max(b, k)))
                if link == "average":
                    joined = (size_a * da + size_b * db) / (size_a + size_b)
                elif link == "closest":
                    joined = min(da, db)
                else:
                    joined = max(da, db)
                gap[(min(a, k), max(a, k))] = joined
            del gap[(a, b)]
            members[a] = members[a] + members[b]
            del members[b]
            self.joins.append({"groups": [a, b], "distance": distance, "size": size_a + size_b})
        groups = sorted(members.values(), key=min)
        self.places = [0] * size
        for number, group in enumerate(groups, start=1):
            for i in group:
                self.places[i] = number
        self.sizes = [len(group) for group in groups]
        width = len(goal.using)
        self.centres_scaled = [
            [sum(points[i][k] for i in group) / len(group) for k in range(width)] for group in groups
        ]

    def _point(self, row):
        if self.scale is not None:
            row = self.scale.change(row)
        return [row[name] for name in self.goal.using]

    def _decide(self, record):
        return _closest(self._point(record), self.centres_scaled) + 1

    def _reasons(self, record):
        group = self._decide(record)
        return f"closest to the centre of group {group}, which holds {self.sizes[group - 1]} practice records"

    def _state(self):
        return {
            "centres": self.centres_scaled,
            "sizes": self.sizes,
            "places": self.places,
            "joins": self.joins,
            "scale": self.scale.state() if self.scale else None,
        }

    def _restore(self, learned):
        self.centres_scaled, self.sizes = learned["centres"], learned["sizes"]
        self.places, self.joins = learned["places"], learned["joins"]
        self.scale = Scale.from_state(learned["scale"]) if learned["scale"] else None


def nested_groups(rows, using=None, count=3, link="average", scaled=True):
    """Groups built by joining the closest groups, over and over. ml.models.nested_groups(rows, using=[...])"""
    from ..goal import Goal

    goal = using if isinstance(using, Goal) else Goal(None, using)
    return NestedGroups(count=count, link=link, scaled=scaled).learn(rows, goal)
