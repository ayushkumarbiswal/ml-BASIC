# Lesson 5 (stage 1): sorting animal cards.
# Sort the cards with your own questions first, then let a tree find questions.
# Different practice cards give different trees: the model comes from the data.
import mlbasic as ml

cards = ml.data.example("animals")
goal = ml.goal(
    predict="kind",
    using=["hair", "feathers", "scales", "lays_eggs", "gives_milk", "lives_in_water", "flies", "legs", "fins"],
)


# MY QUESTIONS, written before looking at any model
def my_questions(card):
    if card.feathers == "yes":
        return "bird"
    if card.lives_in_water == "yes":
        return "fish"
    if card.scales == "yes":
        return "reptile"
    return "mammal"


print(ml.check(my_questions, cards, goal))
print()
print("Cards my questions get wrong:")
for card in cards:
    if my_questions(card) != card.kind:
        print(f"  {card.name:<12} is a {card.kind}, my questions say {my_questions(card)}")

# A TREE LEARNS ITS OWN QUESTIONS, from two different piles of practice cards
for seed in (1, 3):
    practice, exam = ml.split(cards, keep_aside=0.3, seed=seed)
    tree = ml.tree(practice, goal)
    print()
    print(f"Tree learned from pile {seed} ({len(practice)} cards):")
    ml.show(tree)
    report = ml.check(tree, exam)
    print(f"Right on the other {report.total} cards: {report.right}")
    for card in exam:
        if tree.decide(card) != card.kind:
            print(f"  wrong: {card.name} ({card.kind}), because {tree.reasons(card)}")

# TRY
# 1. Predict first: which cards will a tree get wrong if "gives_milk" is left out of the goal? Then run it.
# 2. Change my_questions until it gets every card right. How many questions did you need?
