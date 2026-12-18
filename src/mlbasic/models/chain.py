"""chain: data steps followed by a model, learned and used as one (a pipeline).

model = ml.models.chain(practice, goal,
                        steps=[ml.data.FillGaps(), ml.data.ToNumbers()],
                        model=ml.Nearest(k=5))

Each step learns from the practice records only, then passes its changed
records to the next. When deciding, the record goes through the same steps.

Stage 2: no imports.
"""

from ..data import FillGaps, Powers, Scale, Step, ToNumbers
from ..goal import as_goal
from .base import KINDS, Model, refuse_exam, register

STEP_KINDS = {"Scale": Scale, "FillGaps": FillGaps, "ToNumbers": ToNumbers, "Powers": Powers}


@register
class Chain(Model):
    """Data steps followed by a model, learned and used as one."""

    name = "chain"
    stage = 2

    def __init__(self, steps=(), model=None):
        steps = list(steps)
        for step in steps:
            if not isinstance(step, Step):
                raise TypeError("chain steps are data steps such as ml.data.Scale() or ml.data.ToNumbers()")
        if model is None or not isinstance(model, Model):
            raise TypeError("chain needs a model such as ml.Tree(depth=3)")
        super().__init__()
        self.steps = steps
        self.model = model

    def learn(self, rows, goal=None):
        rows = list(rows)
        refuse_exam(rows)
        goal = as_goal(goal).ready(rows, need_answer=self.model.needs_answer)
        self.goal = goal
        current = rows
        for step in self.steps:
            step.learn(current, goal)
            current = step(current)
            goal = step.new_goal(goal)
        self.model.learn(current, goal)
        self.summary = dict(self.model.summary)
        self.learned = True
        return self

    def _through(self, record):
        for step in self.steps:
            record = step.change(record)
        return record

    def _decide(self, record):
        return self.model._decide(self._through(record))

    def _reasons(self, record):
        return self.model._reasons(self._through(record))

    def fresh(self):
        return Chain([type(step)(**_step_settings(step)) for step in self.steps], self.model.fresh())

    def state(self):
        return {
            "settings": {},
            "goal": self.goal.state() if self.goal else None,
            "summary": self.summary,
            "learned": {
                "steps": [[type(step).__name__, step.state()] for step in self.steps],
                "model": [self.model.name, self.model.state()],
            },
        }

    @classmethod
    def from_state(cls, state):
        from ..goal import Goal

        learned = state["learned"]
        steps = [STEP_KINDS[kind].from_state(step_state) for kind, step_state in learned["steps"]]
        kind, model_state = learned["model"]
        chain = cls(steps, KINDS[kind].from_state(model_state))
        goal = state["goal"]
        chain.goal = Goal(goal["predict"], goal["using"], goal["kind"]) if goal else None
        chain.summary = state["summary"]
        chain.learned = True
        return chain

    def __repr__(self):
        names = " -> ".join([type(step).__name__ for step in self.steps] + [self.model.name])
        return f"<chain {names}{', learned' if self.learned else ', not learned yet'}>"


def _step_settings(step):
    if isinstance(step, Scale):
        return {"columns": step.columns if not step.learned else None, "how": step.how}
    if isinstance(step, FillGaps):
        return {"value": step.value}
    if isinstance(step, Powers):
        return {"columns": step.columns, "degree": step.degree, "pairs": step.pairs}
    return {}


def chain(rows, goal, steps, model):
    """Data steps followed by a model, learned as one. ml.models.chain(practice, goal, steps=[...], model=...)"""
    return Chain(steps, model).learn(rows, goal)
