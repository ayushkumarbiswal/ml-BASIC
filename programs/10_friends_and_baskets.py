# Stage 1: networks. Suggest friends and products by counting shared connections.
import mlbasic as ml

friends = ml.data.example("friends")
print("Aarav's friends:", ml.links.neighbours(friends, "Aarav"))
print("People Aarav may know:", ml.links.suggest(friends, "Aarav", count=3))
print()

baskets = ml.data.example("baskets")
print("Often bought with tea:", ml.links.bought_together(baskets, "tea", count=3))

# TRY
# 1. Predict first: who will be suggested to Aarav, and why?
# 2. Add a friendship of your own and see how the suggestions change.
