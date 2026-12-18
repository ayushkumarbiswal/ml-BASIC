# Lesson 7 (stage 1): bias in, bias out.
# A model only knows the records it practised on. Leave some kinds of record out,
# and the model is wrong about them, however good its score looked.
import mlbasic as ml

cards = ml.data.example("animals")
goal = ml.goal(predict="kind", using=["legs", "lives_in_water", "flies", "lays_eggs"])

# Practice cards chosen by someone who only thought of the usual animals
usual = [
    "cow",
    "dog",
    "cat",
    "elephant",
    "tiger",
    "horse",
    "goat",
    "deer",
    "sparrow",
    "crow",
    "eagle",
    "parrot",
    "pigeon",
    "owl",
    "rohu",
    "shark",
    "goldfish",
    "tuna",
    "hilsa",
    "pomfret",
]
practice = [card for card in cards if card.name in usual]
everything_else = [card for card in cards if card.name not in usual]

model = ml.tree(practice, goal)
print("Learned from", len(practice), "usual cards:")
ml.show(model)

print()
print("Checked on the usual cards it learned from:")
print("  right", ml.check(model, practice).right, "of", len(practice))
print("Checked on every other card:")
report = ml.check(model, everything_else)
print("  right", report.right, "of", report.total)
print()
print(ml.checks.mistakes_by(model, everything_else, "kind"))

# What was missing from practice? Every value (legs, water, flying) appeared in practice;
# what was new were the combinations, and a whole kind of animal.
print()
print(ml.checks.unfamiliar(practice, everything_else, goal))
print()
print("Wrong answers:")
for card in everything_else:
    if model.decide(card) != card.kind:
        print(f"  {card.name:<12} is a {card.kind}; the model says {model.decide(card)}")

# Fix the data, not the model: practise on a fair mix of cards
mixed_practice, exam = ml.split(cards, keep_aside=0.3, even_by="kind")
fairer = ml.tree(mixed_practice, goal)
print()
print("Learned from a mix of every kind:")
print(ml.check(fairer, exam))

# TRY
# 1. Predict first: add "penguin" and "bat" to the usual list. Which wrong answers go away? Run it.
# 2. Add "feathers" and "gives_milk" to the goal. Does better input fix the missing-data problem?
