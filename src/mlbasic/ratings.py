"""Ratings: suggesting things people may like, from what similar people liked.

table, likeness, similar_users, suggest, similar_items.

This is collaborative filtering, the method of Segaran's "Making
Recommendations" chapter: people who rated things alike in the past will
probably agree again. Likeness between two people is the correlation of
their ratings on the items both rated.

Stage 2: no imports.
"""


def table(rows, user="user", item="item", rating="rating"):
    """Turn records into {user: {item: rating}}."""
    result = {}
    for row in rows:
        result.setdefault(row[user], {})[row[item]] = row[rating]
    return result


def _flip(ratings):
    flipped = {}
    for who, items in ratings.items():
        for thing, value in items.items():
            flipped.setdefault(thing, {})[who] = value
    return flipped


def likeness(ratings, a, b):
    """How alike two people's ratings are, from -1 (opposite) to 1 (the same).

    The correlation of their ratings on the items both rated; 0 when they
    share fewer than two items.
    """
    shared = [thing for thing in ratings.get(a, {}) if thing in ratings.get(b, {})]
    if len(shared) < 2:
        return 0.0
    xs = [ratings[a][thing] for thing in shared]
    ys = [ratings[b][thing] for thing in shared]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    top = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    bottom = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return top / bottom if bottom else 0.0


def similar_users(ratings, user, count=5):
    """The people whose ratings are most like user's, with their likeness."""
    scored = [(likeness(ratings, user, other), other) for other in ratings if other != user]
    scored.sort(key=lambda pair: (-pair[0], str(pair[1])))
    return [(other, round(score, 3)) for score, other in scored[:count]]


def suggest(ratings, user, count=3):
    """Items user has not rated, with the rating they would probably give.

    Each guess is the average of other people's ratings of the item,
    weighted by how alike they are to user; people with opposite taste are left out.
    """
    mine = ratings.get(user, {})
    totals, weights = {}, {}
    for other in ratings:
        if other == user:
            continue
        alike = likeness(ratings, user, other)
        if alike <= 0:
            continue
        for thing, value in ratings[other].items():
            if thing not in mine:
                totals[thing] = totals.get(thing, 0.0) + alike * value
                weights[thing] = weights.get(thing, 0.0) + alike
    guesses = [(thing, totals[thing] / weights[thing]) for thing in totals if weights[thing] > 0]
    guesses.sort(key=lambda pair: (-pair[1], str(pair[0])))
    return [(thing, round(guess, 2)) for thing, guess in guesses[:count]]


def similar_items(ratings, item, count=5):
    """The items rated most like item by the same people (item-based)."""
    flipped = _flip(ratings)
    scored = [(likeness(flipped, item, other), other) for other in flipped if other != item]
    scored.sort(key=lambda pair: (-pair[0], str(pair[1])))
    return [(other, round(score, 3)) for score, other in scored[:count]]
