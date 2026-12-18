"""LEARN: every model, in function style and class style.

Function style          Class style                       Standard name
baseline(rows, goal)    Baseline()                        dummy model
rule(rows, goal)        Rule()                            one-rule / decision stump
tree(rows, goal)        Tree(depth=3)                     decision tree
forest(rows, goal)      Forest(trees=50)                  random forest
boost(rows, goal)       Boost(rounds=50)                  AdaBoost
nearest(rows, goal)     Nearest(k=5)                      k-nearest neighbours
chances(rows, goal)     Chances()                         naive Bayes
weights(rows, goal)     Weights(rounds=100)               perceptron
line(rows, goal)        Line(shrink=0)                    linear / ridge regression
odds(rows, goal)        Odds(shrink=1)                    logistic regression
groups(rows, using)     Groups(count=3)                   k-means clustering
nested_groups(...)      NestedGroups(count=3)             hierarchical clustering
outliers(rows, using)   Outliers(limit=3)                 anomaly detection
main_directions(...)    MainDirections(count=2)           principal component analysis
chain(rows, goal, ...)  Chain(steps, model)               pipeline
"""

from .base import KINDS, Model
from .chain import Chain, chain
from .groups import Groups, NestedGroups, groups, nested_groups
from .linear import Line, Weights, line, weights
from .nearest import Nearest, nearest
from .probability import Chances, Odds, chances, odds
from .shape import MainDirections, Outliers, main_directions, outliers
from .simple import Baseline, Rule, baseline, rule
from .teams import Boost, Forest, boost, forest
from .tree import Tree, tree

__all__ = [
    "KINDS",
    "Baseline",
    "Boost",
    "Chain",
    "Chances",
    "Forest",
    "Groups",
    "Line",
    "MainDirections",
    "Model",
    "Nearest",
    "Odds",
    "Outliers",
    "Rule",
    "Tree",
    "Weights",
    "baseline",
    "boost",
    "chain",
    "chances",
    "forest",
    "groups",
    "nested_groups",
    "NestedGroups",
    "line",
    "main_directions",
    "nearest",
    "odds",
    "outliers",
    "rule",
    "tree",
    "weights",
]
