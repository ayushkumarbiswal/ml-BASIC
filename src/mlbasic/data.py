"""DATA: preparing records.

split, folds, sample, combine, describe, counts, together, pick, scale,
fill_gaps, to_numbers, powers, buckets, labelled, remove_repeats, join, example.

Steps that learn something from the data (scale, fill_gaps, to_numbers)
learn it from practice records only and return a step you then apply to
both practice and exam records:

    step = ml.scale(practice, columns=["income", "debt"])
    practice, exam = step(practice), step(exam)

Stage 1 and 2: no imports.
"""

from .chance import Chance, shuffle
from .goal import Goal
from .records import ExamRecord, Record, as_record, load, same_kind, sorted_values


class Shown(str):
    """Text that prints nicely when typed at the Python prompt."""

    def __repr__(self):
        return str(self)


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_missing(value):
    return value is None or value == "" or (isinstance(value, float) and value != value)


# ---------------------------------------------------------------- splitting


def split(rows, keep_aside=0.2, seed=42, by=None, by_time=None, even_by=None):
    """Set some records aside as the exam. Returns (practice, exam).

    keep_aside  share of records for the exam, such as 0.2 for 20%
    seed        any whole number; the same seed gives the same split
    by          a column such as "customer": all of one customer's rows
                stay on the same side
    by_time     a column such as "sold_on": the latest rows go to the exam
    even_by     a column such as "approved": each answer keeps the same share
                on both sides

    Models refuse to learn from exam records.
    """
    if not 0 < keep_aside < 1:
        raise ValueError("keep_aside must be between 0 and 1, such as 0.2 for 20%")
    if sum(1 for option in (by, by_time, even_by) if option) > 1:
        raise ValueError("use only one of by, by_time and even_by")
    records = [as_record(row) for row in rows]
    total = len(records)
    if total < 2:
        raise ValueError("splitting needs at least 2 records")
    count = round(total * keep_aside)
    count = min(max(count, 1), total - 1)
    chance = Chance(seed)
    places = list(range(total))

    if by_time:
        places.sort(key=lambda i: (records[i][by_time], i))
        exam_places = places[total - count :]
        practice_places = places[: total - count]
    elif by:
        groups = {}
        for i in places:
            groups.setdefault(records[i][by], []).append(i)
        keys = shuffle(sorted_values(groups), chance)
        exam_places = []
        for key in keys:
            if len(exam_places) >= count:
                break
            exam_places.extend(groups[key])
        taken = set(exam_places)
        practice_places = shuffle([i for i in places if i not in taken], chance)
        if not practice_places:
            raise ValueError(f"every {by!r} value went to the exam; use a smaller keep_aside")
    elif even_by:
        groups = {}
        for i in places:
            groups.setdefault(records[i][even_by], []).append(i)
        exam_places, practice_places = [], []
        for key in sorted_values(groups):
            mixed = shuffle(groups[key], chance)
            share = round(len(mixed) * keep_aside)
            exam_places.extend(mixed[:share])
            practice_places.extend(mixed[share:])
        practice_places = shuffle(practice_places, chance)
        exam_places = shuffle(exam_places, chance)
    else:
        mixed = shuffle(places, chance)
        practice_places = mixed[: total - count]
        exam_places = mixed[total - count :]

    practice = [Record(records[i]) for i in practice_places]
    exam = [ExamRecord(records[i]) for i in exam_places]
    return same_kind(rows, practice), same_kind(rows, exam)


def combine(practice, exam):
    """Join practice and exam records back together, for a final model.

    Do this only after checking: the result can be learned from, because
    there is nothing left to test on.
    """
    return same_kind(practice, [Record(row) for row in list(practice) + list(exam)])


def folds(rows, count=5, seed=42):
    """Split records into count parts for cross-checking.

    Returns a list of (practice, exam) pairs; each record is in exactly one exam.
    """
    if count < 2:
        raise ValueError("folds needs a count of at least 2")
    records = [as_record(row) for row in rows]
    if len(records) < count:
        raise ValueError(f"{count} folds need at least {count} records")
    order = shuffle(range(len(records)), Chance(seed))
    parts = [order[i::count] for i in range(count)]
    pairs = []
    for i in range(count):
        exam = [ExamRecord(records[j]) for j in parts[i]]
        practice = [Record(records[j]) for k, part in enumerate(parts) if k != i for j in part]
        pairs.append((same_kind(rows, practice), same_kind(rows, exam)))
    return pairs


def sample(rows, count, seed=42):
    """count records chosen by chance."""
    records = list(rows)
    if count > len(records):
        raise ValueError(f"asked for {count} records but there are only {len(records)}")
    chosen = shuffle(range(len(records)), Chance(seed))[:count]
    return same_kind(rows, [records[i] for i in chosen])


# ---------------------------------------------------------------- looking


def describe(rows):
    """A short summary of every column: kind, missing values, range or common values."""
    records = list(rows)
    if not records:
        return Shown("no records")
    names = []
    for row in records:
        for name in row:
            if name not in names:
                names.append(name)
    lines = [f"{len(records)} records, {len(names)} columns", ""]
    width = max(len(str(name)) for name in names)
    for name in names:
        values = [row.get(name) for row in records]
        present = [value for value in values if not is_missing(value)]
        missing = len(values) - len(present)
        gap = f", {missing} missing" if missing else ""
        label = str(name).ljust(width)
        if present and all(is_number(value) for value in present):
            average = sum(present) / len(present)
            ordered = sorted(present)
            half = len(ordered) // 2
            middle = ordered[half] if len(ordered) % 2 else (ordered[half - 1] + ordered[half]) / 2
            lines.append(
                f"  {label}  numbers  {nice(min(present))} to {nice(max(present))}, "
                f"average {nice(average)}, middle {nice(middle)}{gap}"
            )
        else:
            counts = {}
            for value in present:
                counts[value] = counts.get(value, 0) + 1
            common = sorted(counts.items(), key=lambda pair: (-pair[1], str(pair[0])))[:3]
            shown = ", ".join(f"{value!r} {times}" for value, times in common)
            lines.append(f"  {label}  text     {len(counts)} different: {shown}{gap}")
    return Shown("\n".join(lines))


def nice(value):
    """A number written for people: 52000, 3.14, 0.0012."""
    if isinstance(value, bool) or not is_number(value):
        return str(value)
    if isinstance(value, int) or value == int(value) and abs(value) < 1e15:
        return f"{int(value):,}" if abs(value) >= 10000 else str(int(value))
    if abs(value) >= 100:
        return f"{value:,.1f}"
    if abs(value) >= 1:
        return f"{value:.2f}"
    return f"{value:.3g}"


def counts(rows, column):
    """How many records have each value of a column, most common first."""
    found = {}
    for row in rows:
        found[row[column]] = found.get(row[column], 0) + 1
    pairs = sorted(found.items(), key=lambda pair: (-pair[1], str(pair[0])))
    total = sum(found.values())
    width = max(len(str(value)) for value, _ in pairs) if pairs else 0
    shown = Shown(
        "\n".join(f"  {str(value):<{width}}  {count:>6}  ({round(count / total * 100, 1)}%)" for value, count in pairs)
    )
    shown.pairs = pairs
    return shown


def together(rows, columns):
    """How strongly each pair of number columns move together (correlation, -1 to 1).

    1 means they rise together, -1 that one falls as the other rises, 0 no straight-line link.
    """
    records = list(rows)
    values = {name: [row[name] for row in records] for name in columns}
    averages = {name: sum(vals) / len(vals) for name, vals in values.items()}
    spreads = {name: sum((v - averages[name]) ** 2 for v in vals) ** 0.5 for name, vals in values.items()}
    width = max(len(name) for name in columns)
    lines = [" " * width + "".join(f"{name[:9]:>10}" for name in columns)]
    table = {}
    for a in columns:
        cells = []
        for b in columns:
            top = sum((x - averages[a]) * (y - averages[b]) for x, y in zip(values[a], values[b]))
            bottom = spreads[a] * spreads[b]
            value = top / bottom if bottom else 0.0
            table[(a, b)] = value
            cells.append(f"{value:>10.2f}")
        lines.append(f"{a:<{width}}" + "".join(cells))
    shown = Shown("\n".join(lines))
    shown.table = table
    return shown


def labelled(examples, column="text", answer="answer"):
    """Records from examples sorted under labels, the way you would sort cards into piles.

        ml.data.labelled({"compliment": ["well done", "great work"],
                          "insult": ["you are slow", "that was awful"]})

    gives one record per example: {"text": "well done", "answer": "compliment"}, ...
    An example may also be a dict of columns, such as {"red": 200, "green": 160};
    then column is not used and the label is added as the answer.
    """
    rows = []
    for label, items in examples.items():
        if isinstance(items, (str, dict)):
            items = [items]
        for item in items:
            if isinstance(item, dict):
                record = Record(item)
            else:
                record = Record({column: item})
            record[answer] = label
            rows.append(record)
    return rows


def pick(rows, columns):
    """New records holding only the named columns."""
    if isinstance(columns, str):
        columns = [columns]
    return same_kind(rows, [Record({name: row[name] for name in columns}) for row in rows])


def remove_repeats(rows):
    """The records with exact repeats removed, keeping the first of each."""
    seen = set()
    kept = []
    for row in rows:
        key = tuple(sorted((str(name), repr(value)) for name, value in row.items()))
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return same_kind(rows, kept)


def join(left, right, on):
    """Add the columns of right to each record of left with the same on value."""
    index = {}
    for row in right:
        index.setdefault(row[on], row)
    joined = []
    for row in left:
        new = row.copy() if isinstance(row, Record) else Record(row)
        match = index.get(row[on])
        if match is not None:
            for name, value in match.items():
                if name != on and name not in new:
                    new[name] = value
        joined.append(new)
    return same_kind(left, joined)


def buckets(rows, column, edges, names=None, into=None):
    """Put a number column into named ranges.

    ml.data.buckets(rows, "age", [18, 40, 60], ["child", "young", "middle", "older"])
    gives age_bucket = "child" below 18, "young" from 18 below 40, and so on.
    """
    edges = list(edges)
    if names is None:
        names = [f"below {edges[0]}"] + [f"{a} to {b}" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]} and up"]
    if len(names) != len(edges) + 1:
        raise ValueError("buckets needs one more name than edges")
    into = into or f"{column}_bucket"
    result = []
    for row in rows:
        new = row.copy() if isinstance(row, Record) else Record(row)
        value = row[column]
        place = 0
        while place < len(edges) and value >= edges[place]:
            place += 1
        new[into] = names[place]
        result.append(new)
    return same_kind(rows, result)


# ---------------------------------------------------------------- learned steps


class Step:
    """A data step that learns from practice records and is applied to any records."""

    learned = False

    def learn(self, rows, goal=None):
        raise NotImplementedError

    def change(self, row):
        raise NotImplementedError

    def new_goal(self, goal):
        return goal

    def __call__(self, rows):
        if not self.learned:
            raise RuntimeError("this step has not learned from any records yet; call .learn(practice) first")
        if isinstance(rows, dict):
            return self.change(rows)
        return same_kind(rows, [self.change(row) for row in rows])

    def _copy(self, row):
        return row.copy() if isinstance(row, Record) else Record(row)


def _columns_for(rows, columns, goal, want):
    """Pick the columns a step should work on."""
    if isinstance(columns, Goal):
        goal, columns = columns, None
    if isinstance(columns, str):
        columns = [columns]
    if columns is not None:
        return list(columns)
    records = list(rows)
    names = goal.using if goal is not None and goal.using else list(records[0])
    skip = goal.predict if goal is not None else None
    chosen = []
    for name in names:
        if name == skip:
            continue
        values = [row[name] for row in records if not is_missing(row[name])]
        numeric = bool(values) and all(is_number(value) for value in values)
        if (want == "numbers" and numeric) or (want == "text" and values and not numeric) or want == "all":
            chosen.append(name)
    return chosen


class Scale(Step):
    """Puts number columns on a common range, learned from practice records.

    how="range"   0 for the smallest practice value, 1 for the largest
    how="spread"  0 for the average, 1 for one standard deviation above it
    """

    def __init__(self, columns=None, how="range"):
        if how not in ("range", "spread"):
            raise ValueError('how must be "range" or "spread"')
        self.columns = columns
        self.how = how
        self.centre = {}
        self.size = {}

    def learn(self, rows, goal=None):
        records = list(rows)
        self.columns = _columns_for(records, self.columns, goal, "numbers")
        for name in self.columns:
            values = [row[name] for row in records if not is_missing(row[name])]
            if not values:
                raise ValueError(f"column {name!r} has no values to scale")
            if not all(is_number(value) for value in values):
                raise TypeError(f"column {name!r} holds text; only number columns can be scaled")
            if self.how == "range":
                low, high = min(values), max(values)
                self.centre[name], self.size[name] = low, high - low
            else:
                average = sum(values) / len(values)
                spread = (sum((value - average) ** 2 for value in values) / len(values)) ** 0.5
                self.centre[name], self.size[name] = average, spread
        self.learned = True
        return self

    def change(self, row):
        new = self._copy(row)
        for name in self.columns:
            value = row[name]
            if is_missing(value):
                continue
            size = self.size[name]
            new[name] = (value - self.centre[name]) / size if size else 0.0
        return new

    def undo(self, name, value):
        """Turn a scaled value back into the original units."""
        size = self.size[name]
        return value * size + self.centre[name] if size else self.centre[name]

    def state(self):
        return {"columns": self.columns, "how": self.how, "centre": self.centre, "size": self.size}

    @classmethod
    def from_state(cls, state):
        step = cls(state["columns"], state["how"])
        step.centre, step.size, step.learned = state["centre"], state["size"], True
        return step


class FillGaps(Step):
    """Fills missing values: the practice average for numbers, the most common value for text."""

    def __init__(self, columns=None, value=None):
        self.columns = columns
        self.value = value
        self.fill = {}

    def learn(self, rows, goal=None):
        records = list(rows)
        self.columns = _columns_for(records, self.columns, goal, "all")
        for name in self.columns:
            if self.value is not None:
                self.fill[name] = self.value
                continue
            values = [row[name] for row in records if not is_missing(row[name])]
            if not values:
                self.fill[name] = None
            elif all(is_number(value) for value in values):
                self.fill[name] = sum(values) / len(values)
            else:
                counts = {}
                for value in values:
                    counts[value] = counts.get(value, 0) + 1
                self.fill[name] = sorted(counts.items(), key=lambda pair: (-pair[1], str(pair[0])))[0][0]
        self.learned = True
        return self

    def change(self, row):
        new = self._copy(row)
        for name in self.columns:
            if is_missing(new.get(name)):
                new[name] = self.fill[name]
        return new

    def state(self):
        return {"columns": self.columns, "value": self.value, "fill": self.fill}

    @classmethod
    def from_state(cls, state):
        step = cls(state["columns"], state["value"])
        step.fill, step.learned = state["fill"], True
        return step


class ToNumbers(Step):
    """Turns text columns into 0/1 number columns, one per value seen in practice.

    A column city with values Delhi and Pune becomes city=Delhi and city=Pune.
    A value not seen in practice gives 0 in every new column.
    """

    def __init__(self, columns=None):
        self.columns = columns
        self.values = {}

    def learn(self, rows, goal=None):
        records = list(rows)
        self.columns = _columns_for(records, self.columns, goal, "text")
        for name in self.columns:
            self.values[name] = sorted_values({row[name] for row in records if not is_missing(row[name])})
        self.learned = True
        return self

    def change(self, row):
        new = self._copy(row)
        for name in self.columns:
            value = new.pop(name, None)
            for seen in self.values[name]:
                new[f"{name}={seen}"] = 1 if value == seen else 0
        return new

    def new_goal(self, goal):
        if goal.using is None:
            return goal
        using = []
        for name in goal.using:
            if name in self.values:
                using.extend(f"{name}={seen}" for seen in self.values[name])
            else:
                using.append(name)
        return Goal(goal.predict, using, goal.kind)

    def state(self):
        return {"columns": self.columns, "values": self.values}

    @classmethod
    def from_state(cls, state):
        step = cls(state["columns"])
        step.values, step.learned = state["values"], True
        return step


class Powers(Step):
    """Adds squares (and higher powers) of number columns, and optionally their products.

    A straight-line model given area and area squared can follow a curve.
    Nothing is learned, so the same step suits practice and exam records.
    """

    def __init__(self, columns, degree=2, pairs=False):
        if degree < 2:
            raise ValueError("degree must be at least 2")
        self.columns = [columns] if isinstance(columns, str) else list(columns)
        self.degree = degree
        self.pairs = pairs
        self.learned = True

    def learn(self, rows, goal=None):
        return self

    def names(self):
        added = []
        for name in self.columns:
            for power in range(2, self.degree + 1):
                added.append(f"{name}^{power}")
        if self.pairs:
            for i, a in enumerate(self.columns):
                for b in self.columns[i + 1 :]:
                    added.append(f"{a}*{b}")
        return added

    def change(self, row):
        new = self._copy(row)
        for name in self.columns:
            for power in range(2, self.degree + 1):
                new[f"{name}^{power}"] = row[name] ** power
        if self.pairs:
            for i, a in enumerate(self.columns):
                for b in self.columns[i + 1 :]:
                    new[f"{a}*{b}"] = row[a] * row[b]
        return new

    def new_goal(self, goal):
        if goal.using is None:
            return goal
        return Goal(
            goal.predict, list(goal.using) + [name for name in self.names() if name not in goal.using], goal.kind
        )

    def state(self):
        return {"columns": self.columns, "degree": self.degree, "pairs": self.pairs}

    @classmethod
    def from_state(cls, state):
        return cls(state["columns"], state["degree"], state["pairs"])


def powers(rows, columns, degree=2, pairs=False):
    """Records with squares (and higher powers) of columns added, such as area^2.

    Use the new names in the goal: ml.goal(predict="price", using=["area", "area^2"])
    """
    step = Powers(columns, degree, pairs)
    return step(rows)


def scale(rows, columns=None, how="range"):
    """Learn number ranges from rows and return a step that scales any records.

    step = ml.scale(practice, columns=["income", "debt"])
    practice, exam = step(practice), step(exam)
    """
    goal = columns if isinstance(columns, Goal) else None
    return Scale(None if goal else columns, how).learn(rows, goal)


def fill_gaps(rows, columns=None, value=None):
    """Learn fill values from rows and return a step that fills gaps in any records."""
    goal = columns if isinstance(columns, Goal) else None
    return FillGaps(None if goal else columns, value).learn(rows, goal)


def to_numbers(rows, columns=None):
    """Learn the text values in rows and return a step that turns them into 0/1 columns."""
    goal = columns if isinstance(columns, Goal) else None
    return ToNumbers(None if goal else columns).learn(rows, goal)


def example(name):
    """A bundled example dataset, such as "loans". ml.data.example("list") names them all."""
    from .examples import example as _example

    return _example(name)


__all__ = [
    "Powers",
    "counts",
    "together",
    "powers",
    "FillGaps",
    "Scale",
    "ToNumbers",
    "buckets",
    "combine",
    "describe",
    "example",
    "fill_gaps",
    "folds",
    "join",
    "load",
    "pick",
    "remove_repeats",
    "sample",
    "scale",
    "split",
    "to_numbers",
]
