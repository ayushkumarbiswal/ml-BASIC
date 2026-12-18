"""The GOAL part of a program: which column to predict, from which columns.

Stage 1: no imports.
"""


class Goal:
    """What a model should predict, and from which inputs.

    predict  the answer column, such as "approved"
    using    the input columns; leave it out to use every other column
    kind     "answers" (choose between answers) or "numbers" (predict a number);
             leave it out and the library decides from the data
    """

    def __init__(self, predict=None, using=None, kind=None):
        if kind not in (None, "answers", "numbers"):
            raise ValueError('kind must be "answers" or "numbers"')
        if isinstance(using, str):
            using = [using]
        self.predict = predict
        self.using = list(using) if using is not None else None
        self.kind = kind

    def __repr__(self):
        using = ", ".join(self.using) if self.using else "every other column"
        kind = f", {self.kind}" if self.kind else ""
        if self.predict is None:
            return f"<goal: group records using {using}>"
        return f"<goal: predict {self.predict!r} using {using}{kind}>"

    def ready(self, rows, need_answer=True):
        """A copy of this goal with using and kind filled in from the data."""
        if not rows:
            raise ValueError("there are no records to learn from")
        first = rows[0]
        if need_answer:
            if self.predict is None:
                raise ValueError('this model needs an answer column: ml.goal(predict="...")')
            if self.predict not in first:
                raise KeyError(
                    f"the answer column {self.predict!r} is not in the records; columns are: "
                    + ", ".join(str(key) for key in first)
                )
        using = self.using
        if using is None:
            using = [name for name in first if name != self.predict]
        for name in using:
            if name not in first:
                raise KeyError(
                    f"the input column {name!r} is not in the records; columns are: "
                    + ", ".join(str(key) for key in first)
                )
            if name == self.predict:
                raise ValueError(f"{name!r} is the answer column, so it cannot also be an input")
        kind = self.kind
        if need_answer and kind is None:
            kind = guess_kind([row[self.predict] for row in rows])
        ready = Goal(self.predict, using, kind)
        return ready

    def state(self):
        return {"predict": self.predict, "using": self.using, "kind": self.kind}


def guess_kind(values):
    """'numbers' when every answer is a number, otherwise 'answers'."""
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "answers"
    return "numbers"


def goal(predict=None, using=None, kind=None):
    """Name the answer column and the input columns.

    goal = ml.goal(predict="approved", using=["income", "debt"])
    """
    return Goal(predict, using, kind)


def as_goal(value):
    """Accept a Goal, or just the name of the answer column."""
    if isinstance(value, Goal):
        return value
    if isinstance(value, str):
        return Goal(value)
    if value is None:
        return Goal()
    raise TypeError('the goal must come from ml.goal(predict="...", using=[...])')
