# Chance numbers and shuffling, written out (stage 1, no imports).
# The library's ml.parts.Chance and ml.parts.shuffle are the same code.


class Chance:
    def __init__(self, seed=42):
        self.state = seed % 4294967296

    def number(self):  # a whole number from 0 to 2**32 - 1
        self.state = (1664525 * self.state + 1013904223) % 4294967296
        return self.state

    def below(self, n):  # a whole number from 0 to n - 1
        return self.number() * n // 4294967296  # leading digits; % n would reuse weak last digits


def shuffle(items, chance):
    items = list(items)
    for i in range(len(items) - 1, 0, -1):  # swap each item with one at or before it
        j = chance.below(i + 1)
        items[i], items[j] = items[j], items[i]
    return items
