"""Explaining answers: reasons, importance, what_if.

Stage 1 and 2: no imports.
"""

from .chance import Chance, shuffle
from .checks import _decider, _goal_for, check
from .data import Shown, nice
from .records import Record


def reasons(model, record):
    """A plain explanation of the model's answer for one record."""
    return model.reasons(record)


def importance(model, rows, goal=None, seed=42, repeats=3):
    """How much the score drops when each input column is shuffled (permutation importance).

    A column the model relies on causes a big drop; one it ignores, none.
    """
    rows = [Record(row) for row in rows]
    goal = _goal_for(model, rows, goal)
    base = check(model, rows, goal).score
    chance = Chance(seed)
    drops = []
    for name in goal.using:
        total = 0.0
        for _ in range(repeats):
            mixed = shuffle([row[name] for row in rows], chance)
            changed = []
            for row, value in zip(rows, mixed):
                new = Record(row)
                new[name] = value
                changed.append(new)
            total += base - check(model, changed, goal).score
        drops.append((name, total / repeats))
    drops.sort(key=lambda pair: -pair[1])
    lines = [f"How much the score drops when a column is shuffled (score {round(base * 100, 1)}%):"]
    for name, drop in drops:
        lines.append(f"  {name:<20} {round(drop * 100, 1):>6} points")
    shown = Shown("\n".join(lines))
    shown.drops = drops
    return shown


def what_if(model, record, column, values):
    """The model's answer as one column takes different values."""
    decide = _decider(model)
    lines = [f"What if {column} were ...?"]
    answers = []
    for value in values:
        new = Record(record)
        new[column] = value
        answer = decide(new)
        answers.append((value, answer))
        shown = nice(answer) if isinstance(answer, float) else repr(answer)
        lines.append(f"  {nice(value):>12} -> {shown}")
    result = Shown("\n".join(lines))
    result.answers = answers
    return result
