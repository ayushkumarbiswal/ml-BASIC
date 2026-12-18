# Groups (k-means), written out (stage 2), with one start.
# ml.groups(rows, using=[...], count=3, tries=1) gives the same groups.
from mlbasic.parts import Chance
from mlbasic.written.scale import learn_ranges, scaled


def square_distance(a, b):
    total = 0
    for x, y in zip(a, b):
        total += (x - y) ** 2
    return total


def closest(point, centres):
    best, best_distance = 0, None
    for i, centre in enumerate(centres):
        d = square_distance(point, centre)
        if best_distance is None or d < best_distance:
            best, best_distance = i, d
    return best


class Groups:
    def __init__(self, columns, ranges, centres):
        self.columns, self.ranges, self.centres = columns, ranges, centres

    def decide(self, row):
        point = scaled(row, self.ranges)
        return closest([point[c] for c in self.columns], self.centres) + 1


def groups(rows, columns, count=3, seed=42, rounds=100):
    ranges = learn_ranges(rows, columns)
    points = []
    for row in rows:
        point = scaled(row, ranges)
        points.append([point[c] for c in columns])
    chance = Chance(seed)

    # starting centres: the first by chance, each next one more likely far from the others
    centres = [list(points[chance.below(len(points))])]
    while len(centres) < count:
        gaps = [min(square_distance(p, c) for c in centres) for p in points]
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

    places = None
    for turn in range(rounds):
        new_places = [closest(p, centres) for p in points]
        if new_places == places:  # nobody moved: finished
            break
        places = new_places
        for g in range(count):  # move each centre to its group's average
            members = [p for p, place in zip(points, places) if place == g]
            if members:
                centres[g] = [sum(values) / len(members) for values in zip(*members)]
    return Groups(columns, ranges, centres)
