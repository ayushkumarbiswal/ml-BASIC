# Nearest neighbours, written out (stage 2): answer like the k most similar practice records.
# ml.nearest(practice, goal, k=5) gives the same answers.
from mlbasic.written.scale import learn_ranges, scaled


class Nearest:
    def __init__(self, practice, goal, k):
        self.goal = goal
        self.k = k
        self.ranges = learn_ranges(practice, goal.using)
        self.points = []
        self.answers = []
        for row in practice:
            point = scaled(row, self.ranges)
            self.points.append([point[column] for column in goal.using])
            self.answers.append(row[goal.predict])

    def decide(self, row):
        point = scaled(row, self.ranges)
        point = [point[column] for column in self.goal.using]
        distances = []
        for i, other in enumerate(self.points):
            total = 0
            for a, b in zip(point, other):
                total += (a - b) ** 2  # Pythagoras, without the square root:
            distances.append((total, i))  # the order of distances stays the same
        distances.sort()
        votes = [self.answers[i] for total, i in distances[: self.k]]
        counts = {}
        for answer in votes:
            counts[answer] = counts.get(answer, 0) + 1
        top = max(counts.values())
        for answer in votes:  # closest first: a tie goes to the closest
            if counts[answer] == top:
                return answer


def nearest(practice, goal, k=5):
    return Nearest(practice, goal, k)
