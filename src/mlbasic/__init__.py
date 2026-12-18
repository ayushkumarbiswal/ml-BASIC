"""ml-BASIC: machine learning written like ordinary programming.

    import mlbasic as ml

    loans = ml.data.example("loans")                     # DATA
    practice, exam = ml.split(loans, keep_aside=0.2)
    goal = ml.goal(predict="approved", using=["income", "debt"])   # GOAL
    model = ml.tree(practice, goal, depth=3)             # LEARN
    print(ml.check(model, exam))                         # CHECK
    ml.save(model, "loans_model.txt")                    # USE

The starting set (14 names): load, split, scale, goal, baseline, tree,
weights, line, nearest, groups, check, show, save, open_model.
Everything else is in modules: ml.data, ml.models, ml.checks, ml.explain,
ml.use, ml.parts, ml.teach, ml.text, ml.images, ml.sounds, ml.series,
ml.places, ml.links.

Importing ml-BASIC loads no other module. Stage 1 functions use built-in
Python only; later stages bring in math, random, csv, json and datetime
inside the functions that need them.
"""

from . import (
    charts,
    checks,
    data,
    explain,
    images,
    links,
    models,
    parts,
    places,
    ratings,
    series,
    sounds,
    teach,
    text,
    use,
)
from .checks import check
from .data import scale, split
from .goal import Goal, goal
from .models import (
    Baseline,
    Groups,
    Line,
    Nearest,
    Tree,
    Weights,
    baseline,
    groups,
    line,
    nearest,
    tree,
    weights,
)
from .records import Dataset, Record, load
from .teach import show
from .use import open_model, save

__version__ = "0.1.0"

__all__ = [
    # starting set
    "load",
    "split",
    "scale",
    "goal",
    "baseline",
    "tree",
    "weights",
    "line",
    "nearest",
    "groups",
    "check",
    "show",
    "save",
    "open_model",
    # classes for the class style
    "Baseline",
    "Tree",
    "Weights",
    "Line",
    "Nearest",
    "Groups",
    "Goal",
    "Dataset",
    "Record",
    # modules
    "data",
    "models",
    "checks",
    "explain",
    "use",
    "parts",
    "teach",
    "text",
    "images",
    "sounds",
    "series",
    "places",
    "links",
    "ratings",
    "charts",
]
