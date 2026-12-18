# The line (least squares), written out (stage 4).
# The best weights are the ones at which the errors balance. That gives one equation per weight;
# solve them by elimination, as in school algebra.
# ml.line(practice, goal) gives the same weights.


class Line:
    def __init__(self, goal, weights):
        self.goal, self.weights = goal, weights

    def decide(self, row):
        total = self.weights[0]
        for weight, column in zip(self.weights[1:], self.goal.using):
            total += weight * row[column]
        return total


def line(practice, goal):
    size = len(goal.using) + 1
    left = [[0.0] * size for _ in range(size)]  # the equations: left times weights = right
    right = [0.0] * size
    for row in practice:
        values = [1.0] + [row[column] for column in goal.using]
        for i in range(size):
            right[i] += values[i] * row[goal.predict]
            for j in range(size):
                left[i][j] += values[i] * values[j]
    return Line(goal, solve(left, right))


def solve(left, right):
    size = len(right)
    table = [list(map(float, left[i])) + [float(right[i])] for i in range(size)]
    for column in range(size):
        pivot = column  # use the largest number as the pivot
        for r in range(column + 1, size):
            if abs(table[r][column]) > abs(table[pivot][column]):
                pivot = r
        table[column], table[pivot] = table[pivot], table[column]
        for r in range(column + 1, size):  # remove this column from the rows below
            factor = table[r][column] / table[column][column]
            if factor:
                for c in range(column, size + 1):
                    table[r][c] -= factor * table[column][c]
    answer = [0.0] * size
    for r in range(size - 1, -1, -1):  # then solve from the bottom up
        total = table[r][size]
        for c in range(r + 1, size):
            total -= table[r][c] * answer[c]
        answer[r] = total / table[r][r]
    return answer
