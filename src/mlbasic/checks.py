"""CHECK: measuring models honestly.

check, compare, cross_check, mistakes, errors, learning_curve, leak_check,
try_settings, random_settings, better, mistakes_by, thresholds, ranking,
setting_curve, pick_columns, unfamiliar, next_step, surprise.

Every result is shown beside the baseline (always the most common answer,
or always the average), so a score of 98% on data that is 98% one answer
is seen to be no better than guessing.

Stage 1 and 2: no imports.
"""

from .chance import Chance
from .data import Shown, combine, folds, is_number, nice
from .goal import Goal, as_goal
from .models.base import Model, most_common
from .records import Record, sorted_values


def _decider(model):
    if hasattr(model, "decide"):
        return model.decide
    if callable(model):
        return model
    raise TypeError("check needs a model, or a function that takes a record and returns an answer")


def _goal_for(model, rows, goal):
    if goal is None:
        goal = getattr(model, "goal", None)
        if goal is None:
            raise ValueError("this model does not know its goal; pass it: ml.check(model, exam, goal)")
    goal = as_goal(goal)
    return goal.ready(rows) if goal.kind is None or goal.using is None else goal


class Report:
    """The result of ml.check. Print it, or read .score, .right, .total and more."""

    def __init__(self, kind, lines, **numbers):
        self.kind = kind
        self.lines = lines
        for key, value in numbers.items():
            setattr(self, key, value)

    def __str__(self):
        return "\n".join(self.lines)

    __repr__ = __str__


def check(model, rows, goal=None):
    """Score a model on exam records, beside the baseline.

    Choosing between answers: how many are right, a mistakes table, and for
    each answer how often the model is right when it gives it (precision),
    how many of the real ones it finds (recall), and the balance of the two
    (the F1 score: 2 x right / (times said + real ones)). The same numbers are
    in report.per_answer.
    Predicting numbers: the average miss, the typical miss, and how much of
    the variation the model explains.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("there are no records to check on")
    goal = _goal_for(model, rows, goal)
    decide = _decider(model)
    real = [row[goal.predict] for row in rows]
    said = [decide(row) for row in rows]
    summary = getattr(model, "summary", None) or {}
    total = len(rows)

    if goal.kind == "answers":
        right = sum(1 for a, b in zip(real, said) if a == b)
        low, high = likely_range([1.0 if a == b else 0.0 for a, b in zip(real, said)])
        if "most_common" in summary:
            usual, note = summary["most_common"], "the most common practice answer"
        else:
            usual, note = most_common(real), "the most common answer in these records"
        baseline_right = sum(1 for a in real if a == usual)
        order = sorted_values(set(real) | set(said))
        table = {(a, b): 0 for a in order for b in order}
        for a, b in zip(real, said):
            table[(a, b)] += 1
        lines = [
            f"Checked on {total} records",
            f"  Right:    {right} of {total} ({_percent(right, total)}; likely {_percent(low * total, total)} "
            f"to {_percent(high * total, total)} on new records like these)",
            f"  Baseline: {baseline_right} of {total} ({_percent(baseline_right, total)}), always {usual!r}, {note}",
        ]
        if len(order) <= 12:
            width = max(6, max(len(str(answer)) for answer in order) + 2)
            lines += ["", "  Mistakes table (rows: real answer, columns: model's answer)"]
            lines.append("  " + "".ljust(width) + "".join(str(answer).rjust(width) for answer in order))
            for a in order:
                lines.append("  " + str(a).ljust(width) + "".join(str(table[(a, b)]).rjust(width) for b in order))
            lines.append("")
        per_answer = {}
        for answer in order:
            gave = sum(1 for b in said if b == answer)
            real_count = sum(1 for a in real if a == answer)
            hits = table[(answer, answer)]
            if real_count == 0 and gave == 0:
                continue
            # balance: one number that is high only when both of the others are high (the F1 score)
            balance = 2 * hits / (gave + real_count)
            per_answer[answer] = {
                "said": gave,
                "real": real_count,
                "right_when_said": hits / gave if gave else 0.0,
                "found": hits / real_count if real_count else 0.0,
                "balance": balance,
            }
            if len(order) <= 12:
                precision = f"right {hits} of {gave} times it said {answer!r}" if gave else f"never said {answer!r}"
                recall = f"found {hits} of {real_count} real {answer!r}" if real_count else f"no real {answer!r}"
                lines.append(f"  {str(answer)!s}: {precision}; {recall}; balance {_percent(balance * total, total)}")
        return Report(
            "answers",
            lines,
            score=right / total,
            low=low,
            high=high,
            right=right,
            total=total,
            baseline_score=baseline_right / total,
            table=table,
            order=order,
            per_answer=per_answer,
        )

    misses = [b - a for a, b in zip(real, said)]
    average_miss = sum(abs(m) for m in misses) / total
    low, high = likely_range([abs(m) for m in misses])
    typical_miss = (sum(m * m for m in misses) / total) ** 0.5
    if "average" in summary:
        usual, note = summary["average"], "the practice average"
    else:
        usual, note = sum(real) / total, "the average of these records"
    baseline_miss = sum(abs(a - usual) for a in real) / total
    middle = sum(real) / total
    spread = sum((a - middle) ** 2 for a in real)
    explained = 1 - sum(m * m for m in misses) / spread if spread else 0.0
    lines = [
        f"Checked on {total} records",
        f"  Average miss:  {nice(average_miss)} (likely {nice(low)} to {nice(high)} on new records like these)",
        f"  Typical miss:  {nice(typical_miss)} (larger misses count more)",
        f"  Baseline:      average miss {nice(baseline_miss)}, always {nice(usual)}, {note}",
        f"  Explains {round(explained * 100, 1)}% of the variation in {goal.predict}",
    ]
    return Report(
        "numbers",
        lines,
        score=explained,
        low=low,
        high=high,
        average_miss=average_miss,
        typical_miss=typical_miss,
        baseline_miss=baseline_miss,
        total=total,
    )


def likely_range(values, repeats=200, seed=42):
    """The range the average of values would likely fall in on new records (the bootstrap).

    Draw as many values as there are, with repeats, by chance; take the
    average; do this many times. The middle 90% of those averages is the range.
    """
    chance = Chance(seed)
    size = len(values)
    averages = []
    for _ in range(repeats):
        total = 0.0
        for _ in range(size):
            total += values[chance.below(size)]
        averages.append(total / size)
    averages.sort()
    return averages[int(repeats * 0.05)], averages[int(repeats * 0.95) - 1]


def _percent(part, whole):
    return f"{round(part / whole * 100, 1)}%"


def compare(models, rows, goal=None):
    """Check several models on the same records and list their scores.

    models is a dict such as {"tree": tree_model, "nearest": near_model} or a list.
    """
    if not isinstance(models, dict):
        models = {getattr(model, "name", f"model {i + 1}"): model for i, model in enumerate(models)}
    lines = []
    results = {}
    for name, model in models.items():
        report = check(model, rows, goal if goal is not None else getattr(model, "goal", None))
        results[name] = report
    first = next(iter(results.values()))
    label = "right" if first.kind == "answers" else "explains"
    width = max(len(str(name)) for name in results) + 2
    lines.append(f"{'model'.ljust(width)}{label}")
    for name, report in sorted(results.items(), key=lambda pair: -pair[1].score):
        lines.append(f"{str(name).ljust(width)}{round(report.score * 100, 1)}%")
    if first.kind == "answers":
        lines.append(f"{'baseline'.ljust(width)}{round(first.baseline_score * 100, 1)}%")
    shown = Shown("\n".join(lines))
    shown.reports = results
    return shown


def _maker(model):
    if isinstance(model, Model):
        return lambda rows, goal: model.fresh().learn(rows, goal)
    if isinstance(model, type) and issubclass(model, Model):
        return lambda rows, goal: model().learn(rows, goal)
    if callable(model):
        return model
    raise TypeError("pass a model such as ml.Tree(depth=3), or a function (rows, goal) -> model")


class CrossReport:
    def __init__(self, scores, kind):
        self.scores = scores
        self.kind = kind
        self.score = sum(scores) / len(scores)
        average = self.score
        self.spread = (sum((s - average) ** 2 for s in scores) / len(scores)) ** 0.5

    def __str__(self):
        label = "right" if self.kind == "answers" else "explains"
        each = ", ".join(f"{round(s * 100, 1)}%" for s in self.scores)
        return f"{label} {round(self.score * 100, 1)}% on average over {len(self.scores)} folds (each: {each})"

    __repr__ = __str__


def cross_check(model, rows, goal, count=5, seed=42):
    """Learn and check count times, each time keeping a different part aside; report the average.

    model can be an unlearned model such as ml.Tree(depth=3).
    """
    make = _maker(model)
    goal = as_goal(goal).ready(list(rows))
    scores = []
    for practice, exam in folds(rows, count, seed):
        scores.append(check(make(practice, goal), exam, goal).score)
    return CrossReport(scores, goal.kind)


def _combinations(options):
    names = list(options)
    if not names:
        return [{}]
    first, rest = names[0], {name: options[name] for name in names[1:]}
    result = []
    for value in options[first]:
        for tail in _combinations(rest):
            combo = {first: value}
            combo.update(tail)
            result.append(combo)
    return result


class Tried(Shown):
    pass


def _try(model_class, combos, rows, goal, count, seed):
    goal = as_goal(goal).ready(list(rows))
    results = []
    for settings in combos:
        report = cross_check(lambda r, g, s=settings: model_class(**s).learn(r, g), rows, goal, count, seed)
        results.append((report.score, settings))
    results.sort(key=lambda pair: -pair[0])
    label = "right" if goal.kind == "answers" else "explains"
    lines = [f"Tried {len(results)} settings with {count}-fold cross-checking ({label}, best first)"]
    for score, settings in results:
        shown = ", ".join(f"{key}={value!r}" for key, value in settings.items())
        lines.append(f"  {round(score * 100, 1)}%  {shown}")
    tried = Tried("\n".join(lines))
    tried.best = results[0][1]
    tried.best_score = results[0][0]
    tried.results = results
    return tried


def try_settings(model_class, options, rows, goal, count=5, seed=42):
    """Try every combination of settings with cross-checking; .best holds the winner.

    ml.checks.try_settings(ml.Tree, {"depth": [1, 2, 3, 4]}, practice, goal)
    """
    return _try(model_class, _combinations(options), rows, goal, count, seed)


def random_settings(model_class, options, rows, goal, tries=10, count=5, seed=42):
    """Try tries combinations of settings chosen by chance; .best holds the winner."""
    chance = Chance(seed)
    combos = []
    for _ in range(tries):
        combos.append({name: chance.pick(list(values)) for name, values in options.items()})
    return _try(model_class, combos, rows, goal, count, seed)


def mistakes(model, rows, goal=None):
    """The records the model got wrong, each with a model_said column added."""
    rows = list(rows)
    goal = _goal_for(model, rows, goal)
    decide = _decider(model)
    wrong = []
    for row in rows:
        said = decide(row)
        if said != row[goal.predict]:
            new = Record(row)
            new["model_said"] = said
            wrong.append(new)
    return wrong


def errors(model, rows, goal=None):
    """Every record with model_said and miss columns, biggest misses first (for numbers)."""
    rows = list(rows)
    goal = _goal_for(model, rows, goal)
    decide = _decider(model)
    result = []
    for row in rows:
        said = decide(row)
        new = Record(row)
        new["model_said"] = said
        new["miss"] = said - row[goal.predict]
        result.append(new)
    result.sort(key=lambda row: -abs(row["miss"]))
    return result


def learning_curve(model, practice, exam, goal, steps=5):
    """How the score changes as the model learns from more practice records."""
    make = _maker(model)
    practice = list(practice)
    goal = as_goal(goal).ready(practice)
    lines = [f"{'records':>8}  {'on practice':>11}  {'on exam':>8}"]
    points = []
    for step in range(1, steps + 1):
        size = max(2, round(len(practice) * step / steps))
        part = practice[:size]
        learned = make(part, goal)
        on_practice = check(learned, part, goal).score
        on_exam = check(learned, exam, goal).score
        points.append((size, on_practice, on_exam))
        lines.append(f"{size:>8}  {round(on_practice * 100, 1):>10}%  {round(on_exam * 100, 1):>7}%")
    lines.append("A large gap between practice and exam means the model memorises; more records usually narrow it.")
    shown = Shown("\n".join(lines))
    shown.points = points
    return shown


def leak_check(practice, goal, exam=None):
    """Warnings about common mistakes that make a model look better than it is."""
    from .models.simple import Rule

    practice = list(practice)
    goal = as_goal(goal).ready(practice)
    warnings = []
    for name in goal.using:
        values = [row[name] for row in practice]
        if len(set(values)) == len(values) and len(values) > 20:
            warnings.append(
                f"every value of {name!r} is different, so it is probably an ID. A model cannot "
                f"learn anything general from an ID; leave it out of using."
            )
    if goal.kind == "answers":
        answers = [row[goal.predict] for row in practice]
        usual = most_common(answers)
        baseline = answers.count(usual) / len(answers)
        for name in goal.using:
            single = Rule().learn([Record(row) for row in practice], Goal(goal.predict, [name], "answers"))
            score = 1 - single.mistakes / len(practice)
            if score >= 0.99 and baseline < 0.95:
                warnings.append(
                    f"{name!r} alone predicts {goal.predict!r} {round(score * 100, 1)}% right. Check that "
                    f"{name!r} is known before the answer is; if it is only known after, it leaks the answer."
                )
    else:
        answers = [row[goal.predict] for row in practice]
        for name in goal.using:
            values = [row[name] for row in practice]
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
                continue
            together = _correlation(values, answers)
            if together is not None and abs(together) > 0.99:
                warnings.append(
                    f"{name!r} moves almost exactly with {goal.predict!r} (correlation {round(together, 3)}). "
                    f"Check that it is known before the answer is."
                )
    if exam is not None:
        seen = {tuple(sorted((k, repr(v)) for k, v in row.items())) for row in practice}
        repeats = sum(1 for row in exam if tuple(sorted((k, repr(v)) for k, v in row.items())) in seen)
        if repeats:
            warnings.append(
                f"{repeats} exam records also appear in practice. The exam score will be too high; "
                "remove repeats with ml.data.remove_repeats before splitting."
            )
    if not warnings:
        return Shown("No warnings found.")
    return Shown("\n".join(f"Warning: {text}" for text in warnings))


def _correlation(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sxy / (sxx * syy) ** 0.5


__all__ = [
    "better",
    "mistakes_by",
    "thresholds",
    "ranking",
    "setting_curve",
    "pick_columns",
    "likely_range",
    "check",
    "combine",
    "compare",
    "cross_check",
    "errors",
    "leak_check",
    "learning_curve",
    "mistakes",
    "random_settings",
    "try_settings",
]


# ---------------------------------------------------------------- added in 0.2


def _outcomes(model, rows, goal):
    """For each record: 1 for right and 0 for wrong, or minus the size of the miss for numbers."""
    decide = _decider(model)
    result = []
    for row in rows:
        said = decide(row)
        if goal.kind == "answers":
            result.append(1.0 if said == row[goal.predict] else 0.0)
        else:
            result.append(-abs(said - row[goal.predict]))
    return result


def better(first, second, rows, goal=None, repeats=1000, seed=42):
    """Is the first model really better than the second, or could the difference be chance?

    Both models answer the same records. Draw records by chance with
    repeats, many times, and count how often the first stays ahead.
    """
    rows = list(rows)
    goal = _goal_for(first, rows, goal)
    a = _outcomes(first, rows, goal)
    b = _outcomes(second, rows, goal)
    gaps = [x - y for x, y in zip(a, b)]
    size = len(gaps)
    observed = sum(gaps) / size
    chance = Chance(seed)
    ahead = 0
    for _ in range(repeats):
        total = 0.0
        for _ in range(size):
            total += gaps[chance.below(size)]
        if total > 0:
            ahead += 1
        elif total == 0:
            ahead += 0.5  # a tie counts half to each model
    share = ahead / repeats
    if all(gap == 0 for gap in gaps):
        text = Shown(f"The two models give equally good answers on all {size} records.")
        text.share, text.gap = 0.5, 0.0
        return text
    if goal.kind == "answers":
        gap_text = f"{round(abs(observed) * 100, 1)} points more {'right' if observed >= 0 else 'wrong'}"
    else:
        gap_text = f"an average miss {nice(abs(observed))} {'smaller' if observed >= 0 else 'larger'}"
    if share >= 0.95:
        verdict = "The first model is very likely better on records like these."
    elif share <= 0.05:
        verdict = "The second model is very likely better on records like these."
    else:
        verdict = "The difference could easily be chance; more exam records would tell."
    text = Shown(
        f"On these {size} records the first model has {gap_text}.\n"
        f"In {round(share * 100, 1)}% of {repeats} chance redraws of the records, the first stays ahead.\n{verdict}"
    )
    text.share = share
    text.gap = observed
    return text


def mistakes_by(model, rows, column, goal=None):
    """How often the model is wrong for each value of a column (error analysis)."""
    rows = list(rows)
    goal = _goal_for(model, rows, goal)
    decide = _decider(model)
    totals, wrong = {}, {}
    for row in rows:
        key = row[column]
        totals[key] = totals.get(key, 0) + 1
        said = decide(row)
        miss = said != row[goal.predict] if goal.kind == "answers" else abs(said - row[goal.predict])
        wrong[key] = wrong.get(key, 0) + miss
    label = "wrong" if goal.kind == "answers" else "average miss"
    lines = [f"{label} by {column}:"]
    ordered = sorted(totals, key=lambda key: -(wrong[key] / totals[key]))
    for key in ordered:
        if goal.kind == "answers":
            lines.append(f"  {str(key):<16} {wrong[key]:>4} of {totals[key]:<4} ({_percent(wrong[key], totals[key])})")
        else:
            lines.append(f"  {str(key):<16} {nice(wrong[key] / totals[key]):>10} over {totals[key]} records")
    shown = Shown("\n".join(lines))
    shown.totals, shown.wrong = totals, wrong
    return shown


def _chances_for(model, rows, answer):
    if not hasattr(model, "chances"):
        raise TypeError("this needs a model that gives chances, such as tree, nearest, forest, chances or odds")
    return [model.chances(row).get(answer, 0.0) for row in rows]


def thresholds(model, rows, answer, goal=None, cutoffs=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """What happens if the model says answer only when its chance is at least a cutoff.

    A higher cutoff makes it right more often when it says answer, but it
    finds fewer of the real ones (the precision and recall trade-off).
    """
    rows = list(rows)
    goal = _goal_for(model, rows, goal)
    shares = _chances_for(model, rows, answer)
    real = [row[goal.predict] == answer for row in rows]
    real_count = sum(real)
    lines = [
        f"Saying {answer!r} only when its chance is at least the cutoff ({real_count} real {answer!r} in {len(rows)} records):",
        f"  {'cutoff':>6}  {'says it':>7}  {'right when it says it':>22}  {'finds of the real ones':>22}",
    ]
    table = []
    for cutoff in cutoffs:
        says = [share >= cutoff for share in shares]
        said = sum(says)
        hits = sum(1 for s, r in zip(says, real) if s and r)
        right_share = hits / said if said else None
        found_share = hits / real_count if real_count else None
        table.append((cutoff, said, right_share, found_share))
        right_text = f"{hits} of {said} ({_percent(hits, said)})" if said else "never says it"
        found_text = f"{hits} of {real_count} ({_percent(hits, real_count)})" if real_count else "-"
        lines.append(f"  {cutoff:>6}  {said:>7}  {right_text:>22}  {found_text:>22}")
    shown = Shown("\n".join(lines))
    shown.table = table
    return shown


def ranking(model, rows, answer, goal=None):
    """How often the model gives a real answer a higher chance than a record without it.

    This is the area under the ROC curve: 0.5 is guessing, 1.0 is perfect.
    It is worked out by ranking every record by its chance.
    """
    rows = list(rows)
    goal = _goal_for(model, rows, goal)
    shares = _chances_for(model, rows, answer)
    real = [row[goal.predict] == answer for row in rows]
    positives = sum(real)
    negatives = len(real) - positives
    if not positives or not negatives:
        raise ValueError(f"ranking needs records with and without {answer!r}")
    order = sorted(range(len(rows)), key=lambda i: shares[i])
    ranks = [0.0] * len(rows)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and shares[order[j + 1]] == shares[order[i]]:
            j += 1
        middle = (i + j) / 2 + 1  # tied chances share the average rank
        for k in range(i, j + 1):
            ranks[order[k]] = middle
        i = j + 1
    rank_total = sum(rank for rank, is_real in zip(ranks, real) if is_real)
    score = (rank_total - positives * (positives + 1) / 2) / (positives * negatives)
    shown = Shown(
        f"Gives a real {answer!r} a higher chance than a record without it {round(score * 100, 1)}% of the time "
        "(50% is guessing, 100% is perfect)."
    )
    shown.score = score
    return shown


def setting_curve(model_class, setting, values, practice, goal, count=5, seed=42):
    """Too simple or too complex? Scores on practice records and cross-checked scores for each value of a setting.

    The practice score keeps rising as a model gets more complex. The
    cross-checked score rises, then falls once the model starts memorising
    its practice records. The best value is where the cross-checked score peaks.
    """
    practice = list(practice)
    goal = as_goal(goal).ready(practice)
    points = []
    for value in values:
        learned = model_class(**{setting: value}).learn(practice, goal)
        on_practice = check(learned, practice, goal).score
        crossed = cross_check(model_class(**{setting: value}), practice, goal, count, seed).score
        points.append((value, on_practice, crossed))
    best = max(points, key=lambda point: point[2])
    label = "right" if goal.kind == "answers" else "explains"
    lines = [f"{setting:>10}  {label + ' on practice':>18}  {label + ' cross-checked':>21}"]
    for value, on_practice, crossed in points:
        mark = "  <- best" if value == best[0] else ""
        lines.append(f"{str(value):>10}  {round(on_practice * 100, 1):>17}%  {round(crossed * 100, 1):>20}%{mark}")
    first, last = points[0], points[-1]
    if best[0] == first[0] and len(points) > 1:
        lines.append("The simplest setting did best: more complex models memorise rather than learn here.")
    elif best[0] == last[0] and len(points) > 1:
        lines.append("The most complex setting did best: try larger values; the model may still be too simple.")
    else:
        lines.append(
            f"Below {best[0]!r} the model is too simple; above it, it starts memorising its practice records "
            "(the practice score rises while the cross-checked score falls)."
        )
    shown = Shown("\n".join(lines))
    shown.points = points
    shown.best = best[0]
    return shown


def pick_columns(model, practice, goal, count=None, folds=5, seed=42):
    """Choose input columns one at a time, keeping the one that helps most each time (forward selection).

    Stops when no remaining column improves the cross-checked score, or after count columns.
    """
    practice = list(practice)
    goal = as_goal(goal).ready(practice)
    chosen, remaining = [], list(goal.using)
    best_score = None
    lines = ["Adding the column that helps most, one at a time (cross-checked):"]
    while remaining and (count is None or len(chosen) < count):
        trials = []
        for column in remaining:
            trial_goal = Goal(goal.predict, chosen + [column], goal.kind)
            trials.append((cross_check(model, practice, trial_goal, folds, seed).score, column))
        trials.sort(key=lambda pair: -pair[0])
        score, column = trials[0]
        if count is None and best_score is not None and score <= best_score + 0.001:
            lines.append(f"  adding {column!r} gives {round(score * 100, 1)}%, no better: stop")
            break
        chosen.append(column)
        remaining.remove(column)
        best_score = score
        lines.append(f"  + {column:<20} {round(score * 100, 1)}%")
    lines.append(f"Chosen: {', '.join(chosen)}")
    shown = Shown("\n".join(lines))
    shown.columns = chosen
    shown.score = best_score
    return shown


class Unfamiliar(Shown):
    pass


def unfamiliar(practice, rows, goal=None, columns=None):
    """Records unlike anything in practice: numbers outside the practice range, text never seen.

    A model can only copy what its practice records show. Records outside them
    get answers that nobody checked: bias in, bias out. Pass a goal to look at
    its input columns and to find answers that never appeared in practice.
    """
    practice, rows = list(practice), list(rows)
    if goal is not None:
        goal = as_goal(goal).ready(practice)
        columns = list(goal.using)
    elif columns is None:
        columns = [name for name in practice[0]]
    seen = {}
    for column in columns:
        values = [row[column] for row in practice if column in row and row[column] is not None]
        if values and all(is_number(value) for value in values):
            seen[column] = ("numbers", min(values), max(values))
        else:
            seen[column] = ("text", set(values), None)
    flagged, by_column = [], {column: 0 for column in columns}
    for place, row in enumerate(rows):
        reasons = []
        for column in columns:
            value = row.get(column)
            kind, first, second = seen[column]
            if value is None:
                continue
            if kind == "numbers":
                if is_number(value) and (value < first or value > second):
                    reasons.append(f"{column} {nice(value)} is outside {nice(first)} to {nice(second)}")
                    by_column[column] += 1
            elif value not in first:
                reasons.append(f"{column} {value!r} never appears in practice")
                by_column[column] += 1
        if reasons:
            flagged.append((place, reasons))
    lines = [f"{len(flagged)} of {len(rows)} records are unlike every practice record"]
    for column in columns:
        if by_column[column]:
            count = by_column[column]
            lines.append(f"  {column}: {count} record{'' if count == 1 else 's'}")
    new_answers = []
    if goal is not None:
        known = {row[goal.predict] for row in practice}
        new_answers = sorted({row[goal.predict] for row in rows if goal.predict in row} - known, key=str)
        if new_answers:
            lines.append(f"  answers never seen in practice: {', '.join(repr(a) for a in new_answers)}")
    for place, reasons in flagged[:5]:
        lines.append(f"  record {place}: {'; '.join(reasons)}")
    if len(flagged) > 5:
        lines.append(f"  ... and {len(flagged) - 5} more (see .records)")
    if not flagged and not new_answers:
        lines = [f"All {len(rows)} records look like the practice records"]
    shown = Unfamiliar("\n".join(lines))
    shown.records = [place for place, _ in flagged]
    shown.reasons = dict(flagged)
    shown.new_answers = new_answers
    return shown


class Advice(Shown):
    pass


def next_step(model, practice, goal=None, aim=None, seed=42):
    """What to try next: more records, a more complex model, or a simpler one.

    Part of practice (a quarter) is set aside as a check set, so the exam
    records stay untouched while you decide. The model learns from growing
    shares of the rest. Then:
      - if it does badly even on the records it learned from (below aim, or
        hardly better than the baseline), it is too simple or the columns do
        not hold the answer; more records of the same kind will not help;
      - if it does much better on its own records than on the check set, it
        memorises: use a simpler model or shrink, or get more records;
      - if the check score is still rising as records are added, more
        records are likely to help.
    aim is the score you need, such as 0.9 (90% right, or 90% of the
    variation explained). This follows the practical methodology of
    Goodfellow, Bengio and Courville (chapter 11) and Ng.
    """
    from .data import split

    practice = list(practice)
    goal = _goal_for(model, practice, goal) if goal is None else as_goal(goal).ready(practice)
    learn_part, check_part = split(practice, keep_aside=0.25, seed=seed)
    curve = learning_curve(model, learn_part, check_part, goal, steps=4)
    size, on_learn, on_check = curve.points[-1]
    first_check = curve.points[0][2]
    middle_check = curve.points[-2][2]
    base_report = check(_maker(model)(learn_part, goal), check_part, goal)
    base = base_report.baseline_score if base_report.kind == "answers" else 0.0
    gap = on_learn - on_check
    lines = [
        f"Learned from {size} practice records, checked on {len(check_part)} others (the exam is untouched)",
        f"  On its own records:  {round(on_learn * 100, 1)}%",
        f"  On the check set:    {round(on_check * 100, 1)}%   "
        + (f"(baseline {round(base * 100, 1)}%)" if base_report.kind == "answers" else "(always the average: 0%)"),
        f"  As records were added, the check score went {round(first_check * 100, 1)}% -> "
        f"{round(middle_check * 100, 1)}% -> {round(on_check * 100, 1)}%",
        "",
    ]
    advice = []
    if aim is not None and on_check >= aim:
        advice.append(
            f"It reaches your aim of {round(aim * 100, 1)}% on the check set. Confirm it once on the exam records."
        )
    elif (aim is not None and on_learn < aim) or on_learn - base < 0.25 * (1 - base):
        advice.append(
            "Too simple: it does badly even on the records it learned from. Try a more complex model "
            "(a deeper tree, fewer neighbours) or better columns. More records of the same kind will not fix this."
        )
        if on_learn - base < 0.02:
            advice.append("It is no better than the baseline: check that the input columns can hold the answer at all.")
    else:
        if gap > 0.05:
            advice.append(
                f"Memorising: it does {round(gap * 100, 1)} points better on its own records than on new ones. "
                "Try a simpler model (a shallower tree, more neighbours, shrink=) or more records."
            )
        else:
            advice.append(
                "Not memorising: its own records and new ones score about the same. "
                "If that score is not good enough, it is too simple; try a more complex model or better columns."
            )
        if on_check - middle_check > 0.01:
            advice.append("The check score is still rising as records are added: more records would probably help.")
        else:
            advice.append("The check score has levelled off: more records of the same kind will help little.")
    lines.append("Next:")
    lines += ["  - " + item for item in advice]
    shown = Advice("\n".join(lines))
    shown.on_practice, shown.on_check, shown.gap, shown.baseline = on_learn, on_check, gap, base
    shown.advice, shown.curve = advice, curve.points
    return shown


def surprise(model, rows, goal=None):
    """How surprised the model is by the real answers, on average (cross-entropy, or log loss).

    For each record, take the chance the model gave the real answer;
    surprise = -log2(chance) bits. A sure, right answer costs 0 bits; a
    50-50 guess costs 1 bit; a confident wrong answer costs many. Unlike
    "right N of M", it rewards models whose chances are honest. A chance of 0
    would be infinitely surprising, so chances are kept at least 2**-52 (the
    smallest step between floating-point numbers near 1), as scikit-learn
    does; a certain, wrong answer then costs 52 bits. .nats gives the same in natural logarithms, which is
    scikit-learn's log_loss. Stage 3: uses math.
    """
    import math

    rows = list(rows)
    goal = _goal_for(model, rows, goal)
    if goal.kind != "answers":
        raise ValueError("surprise is for models that choose between answers")
    tiny = 2.0**-52
    bits, sure_and_wrong = [], 0
    for row in rows:
        chance = model.chances(row).get(row[goal.predict], 0.0) if hasattr(model, "chances") else None
        if chance is None:
            raise TypeError("surprise needs a model that gives chances, such as tree, nearest, forest, chances or odds")
        if chance <= 0:
            sure_and_wrong += 1
        bits.append(-math.log2(min(max(chance, tiny), 1 - tiny)))
    shares = {}
    for row in rows:
        shares[row[goal.predict]] = shares.get(row[goal.predict], 0) + 1
    base_bits = -sum(count / len(rows) * math.log2(count / len(rows)) for count in shares.values())
    average = sum(bits) / len(bits)
    lines = [
        f"Average surprise: {round(average, 3)} bits per record (lower is better; 0 means sure and right)",
        f"  Baseline: {round(base_bits, 3)} bits, giving every answer its share in these records",
    ]
    if sure_and_wrong:
        lines.append(
            f"  {sure_and_wrong} records got chance 0 for their real answer: the model was certain and wrong. "
            "Each costs 52 bits."
        )
    shown = Shown("\n".join(lines))
    shown.bits, shown.nats, shown.baseline_bits = average, average * math.log(2), base_bits
    shown.sure_and_wrong = sure_and_wrong
    return shown
