"""Chance: repeatable "random" numbers made with plain arithmetic.

Each new number comes from the last one by multiplying, adding and taking
the remainder (a linear congruential generator). The same seed always gives
the same numbers, so a program gives the same split every time it runs.

Stage 1: no imports.
"""

BIG = 4294967296  # 2 ** 32


class Chance:
    """A source of repeatable chance numbers."""

    def __init__(self, seed=42):
        if not isinstance(seed, int):
            raise TypeError("the seed must be a whole number, such as 42")
        self.state = seed % BIG

    def number(self):
        """A whole number from 0 to 2**32 - 1."""
        self.state = (1664525 * self.state + 1013904223) % BIG
        return self.state

    def below(self, n):
        """A whole number from 0 to n - 1.

        Uses the leading digits of the number; the last digits of this kind
        of generator repeat in short patterns.
        """
        return self.number() * n // BIG

    def fraction(self):
        """A number from 0 up to (not including) 1."""
        return self.number() / BIG

    def pick(self, items):
        """One item, chosen by chance."""
        return items[self.below(len(items))]


def shuffle(items, chance):
    """A shuffled copy of items (Fisher-Yates: swap each item with one at or before it)."""
    items = list(items)
    for i in range(len(items) - 1, 0, -1):
        j = chance.below(i + 1)
        items[i], items[j] = items[j], items[i]
    return items


def sample(items, count, chance):
    """count items chosen by chance, without repeats."""
    return shuffle(items, chance)[:count]


def sample_with_repeats(items, count, chance):
    """count items chosen by chance, where the same item may come up again."""
    return [items[chance.below(len(items))] for _ in range(count)]
