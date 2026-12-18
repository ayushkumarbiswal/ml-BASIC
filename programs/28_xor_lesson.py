# Stage 4: what weights cannot learn. Hinton's lecture 2e: a perceptron cannot learn "one or the other but not both".
import mlbasic as ml

rows = ml.load(("a", "b", "answer"), [(0, 0, "no"), (0, 1, "yes"), (1, 0, "yes"), (1, 1, "no")] * 10)
goal = ml.goal(predict="answer", using=["a", "b"])

weights = ml.weights(rows, goal, rounds=1000)
tree = ml.tree(rows, goal, depth=2)
print("weights right:", ml.check(weights, rows).score)  # stuck at 50% or 75%: no straight line separates them
print("tree right:   ", ml.check(tree, rows).score)  # 100%: two questions in a row
ml.show(tree)

# A second layer of weights solves it. Goodfellow, Bengio and Courville (Deep Learning, section 6.1)
# give these weights. Each hidden unit is a weighted sum kept only if positive; the answer is
# a weighted sum of the hidden units. The weights here are chosen, not learned: learning them
# needs the slopes of stage 5.


def hidden_layer(a, b):
    first = max(0, 1 * a + 1 * b + 0)
    second = max(0, 1 * a + 1 * b - 1)
    return first, second


def two_layers(row):
    first, second = hidden_layer(row.a, row.b)
    total = 1 * first - 2 * second + 0
    return "yes" if total > 0.5 else "no"


print()
print(" a  b   hidden units   answer")
for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
    first, second = hidden_layer(a, b)
    print(f" {a}  {b}   {first}, {second}          {two_layers(ml.Record(a=a, b=b))}")
print("two layers right:", ml.check(two_layers, rows, goal).score)

# TRY
# 1. Predict first: can the tree learn exclusive or? Why can it when weights cannot?
# 2. Add a column a*b and try the perceptron again.
# 3. In the hidden layer, (0, 1) and (1, 0) land on the same point. Why does that make the last step easy?
