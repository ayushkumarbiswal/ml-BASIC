# Lesson 20 (stage 2): suggestions from people with similar taste (collaborative filtering).
import mlbasic as ml

ratings = ml.ratings.table(ml.data.example("ratings"), user="user", item="movie", rating="rating")

print("User 1 rated:", ratings[1])
print("Most similar users:", ml.ratings.similar_users(ratings, 1, count=3))
print("Suggested next, with the rating user 1 would probably give:", ml.ratings.suggest(ratings, 1, count=3))
print("Films rated like 'Space Run':", ml.ratings.similar_items(ratings, "Space Run", count=3))


# The same idea written out: how alike are two users? (correlation on films both rated)
def alike(a, b):
    shared = [m for m in ratings[a] if m in ratings[b]]
    if len(shared) < 2:
        return 0.0
    xs = [ratings[a][m] for m in shared]
    ys = [ratings[b][m] for m in shared]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    top = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    bottom = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return top / bottom if bottom else 0.0


print("Users 1 and 2, written out:", round(alike(1, 2), 3), "library:", round(ml.ratings.likeness(ratings, 1, 2), 3))

# TRY
# 1. Add your own ratings as a new user and ask for suggestions.
# 2. Predict first: which two users have the most similar taste?
