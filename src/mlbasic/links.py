"""Networks: people or things connected to each other.

link_table, neighbours, shared, suggest, bought_together.

A network becomes numbers by counting shared connections: two people with
many friends in common are likely to know each other; two products in many
of the same baskets are likely to be bought together.

Stage 1: no imports.
"""


def link_table(pairs):
    """Turn a list of pairs such as [("Asha", "Ravi"), ...] into {person: set of links}.

    Links go both ways. A dict of lists is accepted too.
    """
    if isinstance(pairs, dict):
        table = {}
        for who, others in pairs.items():
            for other in others:
                table.setdefault(who, set()).add(other)
                table.setdefault(other, set()).add(who)
        return table
    table = {}
    for a, b in pairs:
        table.setdefault(a, set()).add(b)
        table.setdefault(b, set()).add(a)
    return table


def _table(links):
    if isinstance(links, dict) and all(isinstance(v, set) for v in links.values()):
        return links
    return link_table(links)


def neighbours(links, who):
    """Everyone directly linked to who, sorted."""
    return sorted(_table(links).get(who, set()), key=str)


def shared(links, a, b):
    """The links a and b have in common, sorted."""
    table = _table(links)
    return sorted(table.get(a, set()) & table.get(b, set()), key=str)


def suggest(links, who, count=3):
    """People who is not linked to yet, with the most shared links first.

    Returns (person, number of shared links) pairs.
    """
    table = _table(links)
    mine = table.get(who, set())
    scores = {}
    for friend in mine:
        for other in table.get(friend, set()):
            if other != who and other not in mine:
                scores[other] = scores.get(other, 0) + 1
    ranked = sorted(scores.items(), key=lambda pair: (-pair[1], str(pair[0])))
    return ranked[:count]


def bought_together(baskets, item, count=3):
    """The items most often in the same basket as item.

    Returns (other item, share of item's baskets that also hold it) pairs.
    """
    together = {}
    holding = 0
    for basket in baskets:
        basket = set(basket)
        if item not in basket:
            continue
        holding += 1
        for other in basket:
            if other != item:
                together[other] = together.get(other, 0) + 1
    if not holding:
        return []
    ranked = sorted(together.items(), key=lambda pair: (-pair[1], str(pair[0])))
    return [(other, round(times / holding, 3)) for other, times in ranked[:count]]
