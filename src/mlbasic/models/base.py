"""What every model shares.

Each model comes in two styles that give identical models:

    model = ml.tree(practice, goal, depth=3)      # function style
    model = ml.Tree(depth=3).learn(practice, goal)  # class style

Every learned model has:
    model.decide(record)   the model's answer for one record
    model(record)          the same thing
    model.reasons(record)  a plain explanation of that answer

Stage 1: no imports.
"""

from ..goal import Goal, as_goal
from ..records import ExamRecord, Record, sorted_values

KINDS = {}


def register(cls):
    """Remember a model class by name, so saved models can be opened again."""
    KINDS[cls.name] = cls
    return cls


class ExamError(ValueError):
    pass


def refuse_exam(rows):
    for row in rows:
        if isinstance(row, ExamRecord):
            raise ExamError(
                "these records were set aside for the exam by ml.split, so a model may not learn "
                "from them. Learn from the practice records and check on the exam records. When "
                "checking is finished, ml.data.combine(practice, exam) gives records for a final model."
            )


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def most_common(values, order=None):
    """The most common value; a tie goes to the value that sorts first."""
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    order = order if order is not None else sorted_values(counts)
    best, best_count = None, -1
    for value in order:
        if counts.get(value, 0) > best_count:
            best, best_count = value, counts.get(value, 0)
    return best


def check_numbers(rows, columns, model_name):
    """Make sure every input is a number, with a helpful message if not."""
    for row in rows:
        for name in columns:
            value = row[name]
            if not is_number(value):
                if value is None or value == "":
                    raise ValueError(
                        f"column {name!r} has a missing value. Fill gaps first: "
                        "step = ml.data.fill_gaps(practice); practice, exam = step(practice), step(exam)"
                    )
                raise TypeError(
                    f"{model_name} works with numbers, but column {name!r} holds {value!r}. "
                    "Turn text into numbers first with ml.data.to_numbers, or use ml.tree, which reads text."
                )


class Model:
    """The shared parts of every model. Models are made by the classes and functions in ml.models."""

    name = "model"
    stage = 1
    headline = ()
    needs_answer = True
    kinds = ("answers", "numbers")

    def __init__(self, **settings):
        self.settings = settings
        self.goal = None
        self.learned = False
        self.summary = {}

    # ---- learning
    def learn(self, rows, goal=None):
        """Learn from practice records. Returns the model itself."""
        rows = list(rows)
        refuse_exam(rows)
        goal = as_goal(goal).ready(rows, need_answer=self.needs_answer)
        if self.needs_answer and goal.kind not in self.kinds:
            if goal.kind == "numbers":
                raise ValueError(
                    f"{self.name} chooses between answers, but {goal.predict!r} holds numbers. "
                    "Use ml.tree, ml.nearest or ml.line to predict numbers, or say "
                    'ml.goal(..., kind="answers") if each number is really a label.'
                )
            raise ValueError(
                f"{self.name} predicts numbers, but {goal.predict!r} holds answers such as text. "
                "Use ml.tree, ml.nearest or ml.weights to choose between answers."
            )
        self.goal = goal
        if self.needs_answer:
            answers = [row[goal.predict] for row in rows]
            if goal.kind == "answers":
                self.summary = {"most_common": most_common(answers), "records": len(rows)}
            else:
                self.summary = {"average": sum(answers) / len(answers), "records": len(rows)}
        else:
            self.summary = {"records": len(rows)}
        self._learn(rows, goal)
        self.learned = True
        return self

    def _learn(self, rows, goal):
        raise NotImplementedError

    # ---- using
    def decide(self, record):
        """The model's answer for one record."""
        self._ready()
        return self._decide(record)

    def __call__(self, record):
        return self.decide(record)

    def decide_all(self, rows):
        """The model's answers for many records, as a list."""
        self._ready()
        return [self._decide(row) for row in rows]

    def chances(self, record):
        """The chance of each answer for this record, adding up to 1.

        Models that choose between answers give chances; they are what
        ml.checks.thresholds and ml.checks.ranking work with.
        """
        self._ready()
        return self._chances(record)

    def _chances(self, record):
        if self.goal is not None and self.goal.kind == "answers":
            return {self._decide(record): 1.0}
        raise TypeError(f"{self.name} predicts numbers, so it gives no chances")

    def reasons(self, record):
        """A plain explanation of the model's answer for one record."""
        self._ready()
        return self._reasons(record)

    def _reasons(self, record):
        return f"answer {self._decide(record)!r}"

    def _ready(self):
        if not self.learned:
            raise RuntimeError(f"this {self.name} model has not learned yet; call .learn(practice, goal) first")

    # ---- saving
    def state(self):
        """Everything needed to rebuild the model, as plain lists, dicts, text and numbers."""
        return {
            "settings": self.settings,
            "goal": self.goal.state() if self.goal else None,
            "summary": self.summary,
            "learned": self._state() if self.learned else None,
        }

    def _state(self):
        raise NotImplementedError

    def _restore(self, learned):
        raise NotImplementedError

    @classmethod
    def from_state(cls, state):
        model = cls(**state["settings"])
        goal = state["goal"]
        model.goal = Goal(goal["predict"], goal["using"], goal["kind"]) if goal else None
        model.summary = state["summary"]
        if state["learned"] is not None:
            model._restore(state["learned"])
            model.learned = True
        return model

    def fresh(self):
        """An unlearned copy with the same settings."""
        return type(self)(**self.settings)

    def __repr__(self):
        settings = ", ".join(f"{key}={self.settings[key]!r}" for key in self.headline if key in self.settings)
        settings = f" ({settings})" if settings else ""
        if not self.learned:
            return f"<{self.name} model{settings}, not learned yet>"
        target = f" predicting {self.goal.predict!r}" if self.goal and self.goal.predict else ""
        return f"<{self.name} model{settings}{target}, learned from {self.summary.get('records', '?')} records>"


def as_record(row):
    return row if isinstance(row, dict) else Record(row)
