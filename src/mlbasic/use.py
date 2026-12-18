"""USE: running a finished model.

save, open_model, ask, predict_file, card.

Models are saved as readable text (the same shape as JSON), written and read
without any imports, so saving works from stage 1.
"""

from . import textfile
from .data import Shown, nice
from .records import Record, number_or_text

HEADER = "ml-BASIC model file, version 1"


def save(model, path):
    """Save a learned model to a readable text file."""
    if not getattr(model, "learned", False):
        raise ValueError("only a learned model can be saved; call .learn(practice, goal) first")
    body = {"kind": model.name, "state": model.state()}
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(HEADER + "\n")
        handle.write(textfile.write(body) + "\n")
    return path


def open_model(path):
    """Open a model saved with ml.save."""
    from .models.base import KINDS

    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    first, _, rest = text.partition("\n")
    if first.strip() != HEADER:
        raise ValueError(f"{path!r} is not an ml-BASIC model file")
    body = textfile.read(rest)
    kind = body["kind"]
    if kind not in KINDS:
        raise ValueError(f"{path!r} holds a {kind!r} model, which this version of ml-BASIC does not know")
    return KINDS[kind].from_state(body["state"])


def ask(model_or_goal, prompt=input, show=print):
    """Ask for each input column at the keyboard and return a record.

    With a learned model, also show the model's answer and reasons.
    """
    goal = getattr(model_or_goal, "goal", model_or_goal)
    if goal is None or goal.using is None:
        raise ValueError("ask needs a learned model or a goal with using=[...] columns")
    record = Record()
    for name in goal.using:
        record[name] = number_or_text(prompt(f"{name}: "))
    if hasattr(model_or_goal, "decide"):
        answer = model_or_goal.decide(record)
        shown = nice(answer) if isinstance(answer, float) else repr(answer)
        show(f"{goal.predict}: {shown}")
        show(f"because {model_or_goal.reasons(record)}")
    return record


def predict_file(model, source, out=None):
    """Add the model's answers to every row of a CSV file (stage 3: uses csv).

    Writes to out, or to the same name ending in _predicted.csv.
    """
    import csv

    from .records import load

    rows = load(source)
    column = f"{model.goal.predict}_predicted"
    for row in rows:
        row[column] = model.decide(row)
    out = out or source.rsplit(".", 1)[0] + "_predicted.csv"
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        names = list(rows[0]) if rows else []
        writer.writerow(names)
        for row in rows:
            writer.writerow([row[name] for name in names])
    return out


def _share(part):
    return f"{round(part * 100, 1)}%"


def card(model, exam, goal=None, title=None, use_for=None, not_for=None, by=None, path=None):
    """A model card: a short, plain report on what a model does, how well, and where it fails.

    It records what the model predicts and from which columns, how many
    records it learned from, its score on exam records beside the baseline,
    how it does for each answer, and (with by=column) how its mistakes are
    spread across groups. use_for and not_for are your own words about where
    it should and should not be used. Give path to also write it to a file.
    """
    from .checks import _goal_for, check, mistakes_by

    rows = list(exam)
    goal = _goal_for(model, rows, goal)
    report = check(model, rows, goal)
    lines = [f"MODEL CARD: {title or 'predicting ' + str(goal.predict)}", ""]
    lines.append(f"What it does:   predicts {goal.predict} from {', '.join(str(c) for c in goal.using)}")
    if hasattr(model, "summary"):
        lines.append(f"How it works:   {model!r}")
        if model.summary.get("records"):
            lines.append(f"Learned from:   {model.summary['records']} practice records")
    else:
        lines.append("How it works:   a rule written by hand")
    lines.append(f"Checked on:     {len(rows)} exam records it did not learn from")
    limits = ["It copies the patterns in its practice records; records unlike them may get wrong answers."]
    if report.kind == "answers":
        lines.append(
            f"Score:          right {_share(report.score)} (likely {_share(report.low)} to {_share(report.high)}); "
            f"the baseline gets {_share(report.baseline_score)}"
        )
        lines.append("For each answer:")
        for answer, numbers in report.per_answer.items():
            lines.append(
                f"  {answer!r}: right {_share(numbers['right_when_said'])} of the times it says so, "
                f"finds {_share(numbers['found'])} of the real ones, balance {_share(numbers['balance'])}"
            )
            if numbers["real"] and numbers["found"] < 0.5:
                limits.append(f"It misses most real {answer!r} records ({_share(numbers['found'])} found).")
        if report.score - report.baseline_score < 0.05:
            limits.append("It is barely better than always giving the most common answer.")
    else:
        lines.append(
            f"Score:          average miss {nice(report.average_miss)} "
            f"(likely {nice(report.low)} to {nice(report.high)}); the baseline misses by {nice(report.baseline_miss)}"
        )
        lines.append(f"                explains {_share(report.score)} of the variation in {goal.predict}")
    if by is not None:
        spread = mistakes_by(model, rows, by, goal)
        lines.append(f"Mistakes by {by}:")
        lines += str(spread).splitlines()[1:]
        if report.kind == "answers":
            overall = 1 - report.score
            for key, size in spread.totals.items():
                rate = spread.wrong[key] / size
                if size >= 5 and rate > max(2 * overall, overall + 0.1):
                    limits.append(
                        f"Mistakes are uneven: {by} {key!r} records are wrong {_share(rate)} of the time, "
                        f"against {_share(overall)} overall."
                    )
    if use_for:
        lines.append(f"Use it for:     {use_for}")
    if not_for:
        lines.append(f"Not for:        {not_for}")
    lines.append("Limits:")
    lines += ["  - " + limit for limit in limits]
    text = Shown("\n".join(lines))
    text.report = report
    if path is not None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return text
