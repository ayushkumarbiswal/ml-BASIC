"""Teaching aids: show, same, stage.

show(ml.tree)     prints the written-out loop version of tree
show(model)       for a learned tree, prints it as Python if-statements
same(a, b, on)    confirms two models give the same answers
stage(2)          what stage 2 covers

No imports.
"""

from .data import Shown, nice

WRITTEN = {
    "baseline": "baseline",
    "rule": "rule",
    "tree": "tree",
    "nearest": "nearest",
    "weights": "weights",
    "line": "line",
    "nudge": "nudge",
    "groups": "groups",
    "check": "check",
    "split": "split",
    "scale": "scale",
    "chance": "chance",
    "shuffle": "chance",
}


def _folder():
    path = __file__
    cut = max(path.rfind("/"), path.rfind("\\"))
    return path[: cut + 1] + "written"


def _name_of(thing):
    if isinstance(thing, str):
        return thing.lower()
    name = getattr(thing, "name", None)
    if isinstance(name, str):
        return name
    return getattr(thing, "__name__", "").lower()


def show(thing):
    """Print the written-out loop version of a function, or a learned tree as code."""
    if hasattr(thing, "as_code") and getattr(thing, "learned", False):
        print(thing.as_code())
        return
    if hasattr(thing, "as_formula") and getattr(thing, "learned", False):
        print(thing.as_formula())
        return
    name = _name_of(thing)
    if name not in WRITTEN:
        known = ", ".join(sorted(set(WRITTEN)))
        print(f"There is no written-out version of {name or thing!r} yet. Written-out versions: {known}")
        return
    with open(f"{_folder()}/{WRITTEN[name]}.py", encoding="utf-8") as handle:
        print(handle.read().rstrip())


def written(name):
    """The written-out version as a module, to run it: ml.teach.written("tree").tree(practice, goal)"""
    module_name = WRITTEN[_name_of(name)]
    package = __import__(f"mlbasic.written.{module_name}")
    return getattr(package.written, module_name)


class SameReport(Shown):
    pass


def same(mine, theirs, on, goal=None, tolerance=0.0):
    """Do two models give the same answers on these records?

    tolerance  for numbers: how far apart two answers may be, as a share of
               the answer (0.01 means within 1%)
    """
    rows = list(on)
    decide_a = mine.decide if hasattr(mine, "decide") else mine
    decide_b = theirs.decide if hasattr(theirs, "decide") else theirs
    different = []
    for row in rows:
        a, b = decide_a(row), decide_b(row)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            agree = abs(a - b) <= tolerance * max(abs(b), 1e-12) if tolerance else a == b
        else:
            agree = a == b
        if not agree:
            different.append((row, a, b))
    if not different:
        report = SameReport(f"Same answers on all {len(rows)} records.")
    else:
        row, a, b = different[0]
        first = nice(a) if isinstance(a, float) else repr(a)
        second = nice(b) if isinstance(b, float) else repr(b)
        report = SameReport(
            f"Different answers on {len(different)} of {len(rows)} records. "
            f"First difference: {first} versus {second} for {dict(row)}"
        )
    report.agree = not different
    report.different = different
    return report


STAGES = {
    1: (
        "Stage 1: count and compare. No imports at all.\n"
        "Maths: counting, fractions, percentages.\n"
        "You build: your own if-rules, the baseline, accuracy, the mistakes table and model cards, a one-question\n"
        "rule found by trying every limit, and trees as stacks of questions.\n"
        "Functions: ml.load, ml.split, ml.goal, ml.baseline, ml.models.rule, ml.tree, ml.check, ml.show, ml.save,\n"
        "ml.data.describe, ml.data.labelled, ml.charts, ml.checks.setting_curve, ml.checks.mistakes_by,\n"
        "ml.checks.unfamiliar, ml.use.card, ml.teach.cycle"
    ),
    2: (
        "Stage 2: statistics and distance. The library may use math and random.\n"
        "Maths: averages, spread (standard deviation), Pythagoras.\n"
        "You build: nearest neighbours, groups (k-means), scaling, filling gaps, unusual records, picture kernels.\n"
        "Functions: ml.nearest, ml.groups, ml.models.nested_groups, ml.scale, ml.data.fill_gaps, ml.models.outliers,\n"
        "ml.checks.cross_check, ml.checks.better, ml.checks.next_step, ml.ratings, ml.images.apply_kernel,\n"
        "ml.images.pool, ml.images.shift"
    ),
    3: (
        "Stage 3: probability and logarithms. The library may also use csv, json and datetime.\n"
        "Maths: chances, Bayes' rule, logarithms, sampling.\n"
        "You build: chances (naive Bayes), text models from word counts, forests and boosting.\n"
        "Functions: ml.models.chances, ml.text.word_counts, ml.text.word_table, ml.models.forest, ml.models.boost,\n"
        "ml.checks.thresholds, ml.checks.ranking, ml.checks.surprise, ml.checks.pick_columns, ml.load('file.csv')"
    ),
    4: (
        "Stage 4: algebra, vectors and matrices.\n"
        "Maths: weighted sums, equations, matrix multiplication, elimination.\n"
        "You build: weights (the perceptron), line (least squares), odds (logistic regression),\n"
        "main directions (PCA).\n"
        "Functions: ml.weights, ml.line, ml.data.Powers, ml.models.odds, ml.models.main_directions, ml.parts.Matrix"
    ),
    5: (
        "Stage 5: calculus. Not built yet.\n"
        "Maths: slopes, gradients, the chain rule.\n"
        "Will cover: gradient descent as the computed form of nudging, small neural networks trained by\n"
        "backpropagation, early stopping and dropout, and convolutional networks with learned kernels."
    ),
}


LESSONS = [
    # (number, stage, title, what it adds, functions, program, references)
    (
        1,
        1,
        "Rules you write, rules a computer finds",
        "a model is a function from a record to an answer; learning is searching for a good one",
        "ml.load, ml.split, ml.goal, ml.models.rule, ml.tree, ml.check",
        "01_loans_first_program.py",
        [
            "Mitchell ch. 2 Concept Learning; ch. 3 Decision Tree Learning",
            "Serrano ch. 1",
            "Experience AI lesson 1 (rule-based and data-driven programming)",
            "CBSE 417 Class X Unit 2 (rule-based and learning-based approaches)",
        ],
    ),
    (
        2,
        1,
        "Look at the data first",
        "counts, ranges, middles and text charts before any model",
        "ml.data.describe, ml.data.counts, ml.charts.bars, ml.charts.histogram, ml.charts.scatter",
        "02_look_at_data.py",
        [
            "Grus: Visualizing Data; Working with Data",
            "Geron ch. 2 End-to-End Machine Learning Project",
            "CBSE 417 Class X Unit 4 Statistical Data",
        ],
    ),
    (
        3,
        1,
        "Check honestly",
        "practice and exam records, the baseline, the mistakes table (confusion matrix), precision, recall and their balance (F1)",
        "ml.split, ml.baseline, ml.check, ml.checks.mistakes, ml.checks.mistakes_by",
        "03_checking.py",
        [
            "Geron ch. 3 Classification (confusion matrices, error analysis)",
            "Mitchell ch. 5 Evaluating Hypotheses",
            "CBSE 417 Class X Unit 3 Evaluating Models",
            "Goodfellow ch. 11.1 Performance Metrics",
        ],
    ),
    (
        4,
        1,
        "Trees: stacks of questions",
        "a learned tree is if-statements; reasons follow the path",
        "ml.tree, ml.show, model.reasons",
        "04_ripe_mango.py",
        [
            "ISLP ch. 8 Tree-Based Methods",
            "Geron ch. 6 Decision Trees",
            "Mitchell ch. 3",
            "Goodfellow ch. 5.7.3 (decision trees)",
        ],
    ),
    (
        5,
        1,
        "Sorting animal cards",
        "sort cards with your own questions, then let a tree learn; different practice cards give different trees",
        "ml.data.example('animals'), ml.tree, ml.show, ml.check",
        "05_animal_cards.py",
        [
            "Michaeli, Seegerer, Kerber and Romeike, Data, Trees, and Forests (decision trees without a computer, then in software)",
            "Experience AI lesson 4 Decision trees",
        ],
    ),
    (
        6,
        1,
        "Too simple or too complex",
        "practice scores always rise with complexity; exam scores peak, then fall",
        "ml.checks.setting_curve, ml.checks.learning_curve",
        "06_too_simple_too_complex.py",
        [
            "ISLP ch. 2 Statistical Learning (the bias-variance trade-off)",
            "Grus: Machine Learning (overfitting and underfitting)",
            "Serrano ch. 4",
            "Goodfellow ch. 5.2 Capacity, Overfitting and Underfitting",
        ],
    ),
    (
        7,
        1,
        "Bias in, bias out",
        "a model only knows its practice records; kinds of record left out become mistakes",
        "ml.checks.mistakes_by, ml.checks.unfamiliar",
        "07_bias_in_bias_out.py",
        [
            "Experience AI lesson 3 Bias in, bias out",
            "Code.org CS Discoveries: Data and Machine Learning",
            "CBSE 417 Class X Unit 3 (ethical concerns in evaluation)",
        ],
    ),
    (
        8,
        1,
        "Model cards and the project cycle",
        "from problem to use in six steps; write down what a model does, how well, where it fails and what it is not for",
        "ml.teach.cycle, ml.use.card",
        "08_model_card.py",
        [
            "Experience AI lessons 5 and 6 (the project lifecycle, model cards)",
            "CBSE 417 Classes IX and X Unit 2 AI Project Cycle",
            "Mitchell, M. et al., Model Cards for Model Reporting",
        ],
    ),
    (
        9,
        1,
        "Text by counting",
        "letters and words become counts; scripts tell languages apart",
        "ml.text.words, ml.text.scripts, ml.text.letters",
        "09_which_language.py",
        [
            "Grus: Natural Language Processing",
        ],
    ),
    (
        10,
        1,
        "Networks by counting",
        "shared friends and shared baskets",
        "ml.links.suggest, ml.links.bought_together",
        "10_friends_and_baskets.py",
        [
            "Grus: Network Analysis",
            "Segaran: Programming Collective Intelligence",
        ],
    ),
    (
        11,
        2,
        "Nearest neighbours and scaling",
        "distance with Pythagoras; columns on a common range",
        "ml.nearest, ml.scale, ml.images.print_image",
        "11_handwritten_digits.py",
        [
            "ISLP ch. 2 (K-nearest neighbors)",
            "Grus: k-Nearest Neighbors",
            "Mitchell ch. 8 Instance-Based Learning",
            "Segaran ch. 8 Building Price Models",
            "Goodfellow ch. 5.7.3 (k-nearest neighbors)",
        ],
    ),
    (
        12,
        2,
        "Too many columns",
        "columns that hold nothing useful drown nearest neighbours; trees suffer much less (the curse of dimensionality)",
        "ml.nearest, ml.tree",
        "12_too_many_columns.py",
        [
            "Goodfellow ch. 5.11.1 The Curse of Dimensionality",
            "ISLP ch. 2 (K-nearest neighbors)",
        ],
    ),
    (
        13,
        2,
        "Pictures through a small window",
        "a kernel slides over a picture; blur, sharpen and edges are weighted sums of neighbours; pooling keeps the strongest pixel in each block",
        "ml.images.apply_kernel, ml.images.KERNELS, ml.images.pool",
        "13_picture_kernels.py",
        [
            "CBSE 417 Class X Unit 5 Computer Vision (kernels and convolution)",
            "Geron ch. 14 Deep Computer Vision Using Convolutional Neural Networks",
            "Goodfellow ch. 9.1 to 9.3 (convolution and pooling)",
        ],
    ),
    (
        14,
        2,
        "More practice from the same pictures",
        "a shifted picture is still the same digit: shifted copies are free practice records (dataset augmentation)",
        "ml.images.shift, ml.images.to_record, ml.images.pool",
        "14_more_pictures_from_few.py",
        [
            "Goodfellow ch. 7.4 Dataset Augmentation",
            "Geron ch. 14 (data augmentation)",
        ],
    ),
    (
        15,
        2,
        "Sound as numbers",
        "loudness and pitch measured over short windows",
        "ml.sounds.features, ml.sounds.read_wav",
        "15_sounds.py",
        [],
    ),
    (
        16,
        2,
        "Fair comparisons",
        "cross-checking, likely score ranges, and testing whether one model is really better",
        "ml.checks.cross_check, ml.checks.try_settings, ml.checks.better",
        "16_fair_comparisons.py",
        [
            "ISLP ch. 5 Resampling Methods (cross-validation, the bootstrap)",
            "Grus: Hypothesis and Inference",
            "Mitchell ch. 5",
            "Goodfellow ch. 5.3 Hyperparameters and Validation Sets",
        ],
    ),
    (
        17,
        2,
        "What to try next",
        "decide on a check set, not the exam: too simple, memorising, or short of records?",
        "ml.checks.next_step, ml.checks.learning_curve",
        "17_what_to_try_next.py",
        [
            "Goodfellow ch. 11 Practical Methodology (11.1 to 11.3)",
            "Ng, Machine Learning (Coursera), week 6 (advice for applying machine learning)",
        ],
    ),
    (
        18,
        2,
        "Groups without answers",
        "k-means and nested (hierarchical) groups",
        "ml.groups, ml.models.nested_groups",
        "18_groups.py",
        [
            "Segaran ch. 3 Discovering Groups",
            "ISLP ch. 12 Unsupervised Learning",
            "Ng, Machine Learning (Coursera), week 8",
        ],
    ),
    (
        19,
        2,
        "Places",
        "distance on the globe; the nearest place",
        "ml.places.distance_km, ml.places.nearest_place",
        "19_places.py",
        [],
    ),
    (
        20,
        2,
        "Suggestions from similar people",
        "collaborative filtering with correlation",
        "ml.ratings.similar_users, ml.ratings.suggest, ml.ratings.similar_items",
        "20_movie_suggestions.py",
        [
            "Segaran ch. 2 Making Recommendations",
            "Grus: Recommender Systems",
            "Ng, Machine Learning (Coursera), week 9",
        ],
    ),
    (
        21,
        2,
        "Unusual records",
        "values far from the average, measured in spreads",
        "ml.models.outliers",
        "21_unusual_logins.py",
        [
            "Ng, Machine Learning (Coursera), week 9 (anomaly detection)",
        ],
    ),
    (
        22,
        2,
        "Readings over time",
        "the last few readings predict the next",
        "ml.series.last_readings, ml.charts.line",
        "22_daily_sales.py",
        [],
    ),
    (
        23,
        3,
        "Words as a table",
        "cleaning text, the bag of words, and weights for words that are rare across texts (tf-idf)",
        "ml.text.normalise, ml.text.word_table, ml.text.similar_texts",
        "23_words_as_a_table.py",
        [
            "CBSE 417 Class X Unit 6 Natural Language Processing (normalisation, bag of words, TF-IDF)",
            "Grus: Natural Language Processing",
        ],
    ),
    (
        24,
        3,
        "Chances",
        "naive Bayes: how often each answer happens, and how its inputs look",
        "ml.models.chances, ml.text.word_counts",
        "24_spam_filter.py",
        [
            "Grus: Naive Bayes",
            "Mitchell ch. 6 Bayesian Learning",
            "Segaran ch. 6 Document Filtering",
        ],
    ),
    (
        25,
        3,
        "Cut-offs, ranking and surprise",
        "choosing how careful to be; the precision and recall trade-off; the ROC area; scoring chances by surprise (cross-entropy)",
        "model.chances, ml.checks.thresholds, ml.checks.ranking, ml.checks.surprise",
        "25_thresholds.py",
        [
            "Geron ch. 3 (the precision/recall trade-off, the ROC curve)",
            "Goodfellow ch. 3.13 Information Theory (cross-entropy)",
        ],
    ),
    (
        26,
        3,
        "Teams of models",
        "forests vote; boosting fixes earlier mistakes; which inputs matter",
        "ml.models.forest, ml.models.boost, ml.explain.importance",
        "26_teams_of_models.py",
        [
            "ISLP ch. 8 (bagging, random forests, boosting)",
            "Geron ch. 7 Ensemble Learning and Random Forests",
            "Goodfellow ch. 7.11 Bagging and Other Ensemble Methods",
        ],
    ),
    (
        27,
        3,
        "Which inputs to use",
        "leaks, IDs and choosing columns one at a time",
        "ml.checks.leak_check, ml.checks.pick_columns",
        "27_pick_columns.py",
        [
            "ISLP ch. 6 Linear Model Selection and Regularization",
        ],
    ),
    (
        28,
        4,
        "Weights and their limits",
        "the perceptron learns by fixing mistakes; it cannot learn exclusive or, but a second layer of weights can",
        "ml.weights",
        "28_xor_lesson.py",
        [
            "Hinton, Neural Networks for Machine Learning, lectures 2a-2e",
            "Mitchell ch. 4 Artificial Neural Networks",
            "Goodfellow ch. 6.1 Example: Learning XOR",
        ],
    ),
    (
        29,
        4,
        "A line through the data",
        "least squares by elimination, and the same line by nudging",
        "ml.line, ml.Line.blank, ml.parts.error",
        "29_house_prices.py",
        [
            "ISLP ch. 3 Linear Regression",
            "Grus: Simple Linear Regression; Multiple Regression",
            "Hinton lecture 3a",
            "Goodfellow ch. 5.1.4 (linear regression)",
        ],
    ),
    (
        30,
        4,
        "Beyond straight lines",
        "powers follow curves; shrink keeps weights small when records are few",
        "ml.data.Powers, ml.line(shrink=...)",
        "30_curves.py",
        [
            "ISLP ch. 7 Moving Beyond Linearity; ch. 6 (ridge regression)",
            "Geron ch. 4 Training Models",
            "Goodfellow ch. 5.2 and 7.1 (weight decay)",
        ],
    ),
    (
        31,
        4,
        "Odds",
        "a weighted total turned into a chance by the logistic curve",
        "ml.models.odds",
        "31_odds.py",
        [
            "ISLP ch. 4 Classification (logistic regression)",
            "Grus: Logistic Regression",
            "Hinton lecture 3c",
        ],
    ),
    (
        32,
        4,
        "Main directions",
        "many columns squeezed into a few that keep most of the variation",
        "ml.models.main_directions",
        "32_main_directions.py",
        [
            "ISLP ch. 12 (principal components)",
            "Geron ch. 8 Dimensionality Reduction",
            "Hinton lecture 15a",
            "Goodfellow ch. 2.12 Principal Components Analysis",
        ],
    ),
    (
        33,
        5,
        "Gradient descent (planned)",
        "computing the direction of each nudge instead of trying it",
        "",
        "",
        [
            "Goodfellow ch. 4.3 Gradient-Based Optimization; ch. 8",
            "Grus: Gradient Descent",
            "Geron ch. 4",
            "Hinton lectures 3 and 6",
        ],
    ),
    (
        34,
        5,
        "Neural networks (planned)",
        "layers of weights trained by backpropagation",
        "",
        "",
        [
            "Goodfellow ch. 6 Deep Feedforward Networks",
            "Hinton lectures 3d onwards",
            "Geron ch. 10",
            "Grus: Neural Networks",
        ],
    ),
    (
        35,
        5,
        "Training networks well (planned)",
        "early stopping, dropout, momentum and other ways to train without memorising",
        "",
        "",
        [
            "Goodfellow ch. 7 Regularization; ch. 8 Optimization",
            "Geron ch. 11",
            "Hinton lectures 6 and 10",
        ],
    ),
    (
        36,
        5,
        "Convolutional networks (planned)",
        "kernels whose weights are learned, then pooled, layer after layer",
        "",
        "",
        [
            "Goodfellow ch. 9 Convolutional Networks",
            "Geron ch. 14",
            "Hinton lecture 5",
        ],
    ),
]

BOOKS = [
    "ISLP: James, Witten, Hastie, Tibshirani and Taylor, An Introduction to Statistical Learning with Applications in Python (Springer, 2023)",
    "Geron: Aurelien Geron, Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd edition (O'Reilly, 2022)",
    "Grus: Joel Grus, Data Science from Scratch, 2nd edition (O'Reilly, 2019)",
    "Segaran: Toby Segaran, Programming Collective Intelligence (O'Reilly, 2007)",
    "Mitchell: Tom Mitchell, Machine Learning (McGraw-Hill, 1997)",
    "Goodfellow: Ian Goodfellow, Yoshua Bengio and Aaron Courville, Deep Learning (MIT Press, 2016)",
    "Serrano: Luis Serrano, Grokking Machine Learning (Manning, 2021)",
    "Hinton: Geoffrey Hinton, Neural Networks for Machine Learning (Coursera lectures)",
    "Ng: Andrew Ng, Machine Learning (Coursera, 2011)",
]


SCHOOL = [
    "CBSE 417: Central Board of Secondary Education, Artificial Intelligence (subject code 417), Classes IX and X",
    "CBSE 843: Central Board of Secondary Education, Artificial Intelligence (subject code 843), Classes XI and XII",
    "Experience AI: Raspberry Pi Foundation and Google DeepMind, Foundations of AI (six lessons, ages 11 to 14)",
    "Code.org: CS Discoveries, the AI and Machine Learning lessons",
    "AI4K12: Touretzky, Gardner-McCune, Martin and Seehorn, the Five Big Ideas in AI",
    "Machine Learning for Kids: Dale Lane (No Starch Press, 2021), with its Scratch website",
    "Michaeli, Seegerer, Kerber and Romeike, Data, Trees, and Forests: Decision Tree Learning in K-12 Education (2023)",
    "Mitchell, M., Wu, Zaldivar and others, Model Cards for Model Reporting (2019)",
]

CYCLE = (
    "The AI project cycle, as schools teach it, in an ml-BASIC program\n"
    "\n"
    "  1 Problem scoping   GOAL   who is it for, what is the problem, where, and why (the 4Ws);\n"
    "                             then ml.goal(predict=..., using=...)\n"
    "  2 Data acquisition  DATA   ml.load, ml.data.labelled, ml.data.example\n"
    "  3 Data exploration  DATA   ml.data.describe, ml.data.counts, ml.data.together, ml.charts\n"
    "  4 Modelling         LEARN  your own rule first, then ml.tree, ml.nearest and the rest\n"
    "  5 Evaluation        CHECK  ml.check, ml.checks.mistakes_by, ml.checks.unfamiliar\n"
    "  6 Deployment        USE    ml.save, ml.ask, ml.use.card\n"
    "\n"
    "The cycle goes round: what evaluation finds sends you back to the data or the goal."
)


def cycle():
    """The AI project cycle (problem scoping to deployment) and the ml-BASIC functions for each step."""
    print(CYCLE)


def path(number=None):
    """The learning path: lessons in order, each with its functions, program and references.

    path() lists every lesson; path(5) shows one in full.
    """
    if number is None:
        current = None
        for lesson, level, title, idea, _functions, _program, _refs in LESSONS:
            if level != current:
                current = level
                print(f"\nStage {level}")
            print(f"  {lesson:>2}. {title}: {idea}")
        print("\nml.teach.path(n) shows lesson n in full.")
        return
    for lesson, level, title, idea, functions, program, refs in LESSONS:
        if lesson == number:
            print(f"Lesson {lesson}, stage {level}: {title}")
            print(f"  What it adds: {idea}")
            if functions:
                print(f"  Functions:    {functions}")
            if program:
                print(f"  Program:      programs/{program}")
            if refs:
                print("  Read more:    " + "\n                ".join(refs))
            return
    raise ValueError(f"there is no lesson {number}; lessons are numbered 1 to {len(LESSONS)}")


def stage(number):
    """What a stage covers: the maths, what you build, and the functions."""
    if number not in STAGES:
        raise ValueError("stages are numbered 1 to 5")
    print(STAGES[number])
