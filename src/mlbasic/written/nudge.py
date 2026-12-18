# Nudging, written out (stage 4): change one weight a little, keep the change only if the error drops.
# This reaches nearly the same line as ml.line, which solves for it directly.
# At stage 5 the same loop becomes gradient descent: the direction of each nudge is computed, not tried.
from mlbasic.parts import error, rounds


def nudge(model, practice, goal, steps=2000):
    step = 1.0
    best_error = error(model, practice, goal)
    for turn in rounds(steps):
        improved = False
        for name in model.weights:
            for change in (step, -step):
                model.weights[name] += change
                new_error = error(model, practice, goal)
                if new_error < best_error:
                    best_error, improved = new_error, True
                else:
                    model.weights[name] -= change  # undo
        if not improved:
            step = step / 2  # smaller nudges near the answer
    return model
