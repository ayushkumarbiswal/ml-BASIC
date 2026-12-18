"""Records and datasets.

A record is one row of data. It is a normal Python dict, so row["income"]
works, and it also lets you write row.income.

A dataset is a list of records. It can be a plain Python list, or an
ml.Dataset, which is a list with a few helpers for developers.

Stage 1: no imports.
"""


class Record(dict):
    """One row of data. Read a column as row.income or row["income"]."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            columns = ", ".join(str(key) for key in self)
            raise AttributeError(f"this record has no column called {name!r}. Its columns are: {columns}") from None

    def __setattr__(self, name, value):
        self[name] = value

    def copy(self):
        return type(self)(self)


class ExamRecord(Record):
    """A record that was set aside for the exam by ml.split.

    Models refuse to learn from exam records, so a program cannot
    accidentally test a model on rows it has already seen.
    """


def as_record(row):
    """Turn a dict into a Record, keeping exam records as they are."""
    if isinstance(row, Record):
        return row
    if isinstance(row, dict):
        return Record(row)
    raise TypeError(f"a record must be a dict such as {{'income': 52000, 'approved': 'yes'}}, not {type(row).__name__}")


def number_or_text(text):
    """Turn text from a file into a number when it looks like one."""
    if not isinstance(text, str):
        return text
    cleaned = text.strip()
    if cleaned == "":
        return None
    if cleaned.lower() in ("true", "false"):
        return cleaned.lower() == "true"
    try:
        return int(cleaned)
    except ValueError:
        pass
    try:
        return float(cleaned)
    except ValueError:
        return cleaned


class Dataset(list):
    """A list of records with column helpers.

    Everything a list does still works. A Dataset adds values(), answers(),
    column(), where(), pick(), describe(), split() and to_dicts().
    """

    def __init__(self, rows=()):
        super().__init__(as_record(row) for row in rows)

    @classmethod
    def load(cls, source, rows=None):
        return cls(load(source, rows))

    def __getitem__(self, index):
        result = super().__getitem__(index)
        if isinstance(index, slice):
            return Dataset(result)
        return result

    def __add__(self, other):
        return Dataset(list(self) + list(other))

    def columns(self):
        """The column names of the first record."""
        return list(self[0]) if self else []

    def column(self, name):
        """Every value in one column, in order."""
        return [row[name] for row in self]

    def values(self, name):
        """The different values in one column, sorted."""
        return sorted_values({row[name] for row in self})

    def answers(self, name):
        """The different answers in a column, sorted. Same as values()."""
        return self.values(name)

    def where(self, test):
        """Only the records for which test(record) is true."""
        return Dataset(row for row in self if test(row))

    def pick(self, *names):
        """New records holding only the named columns."""
        if len(names) == 1 and isinstance(names[0], (list, tuple)):
            names = names[0]
        return Dataset({name: row[name] for name in names} for row in self)

    def describe(self):
        from .data import describe

        return describe(self)

    def split(self, keep_aside=0.2, seed=42, by=None, by_time=None, even_by=None):
        from .data import split

        return split(self, keep_aside=keep_aside, seed=seed, by=by, by_time=by_time, even_by=even_by)

    def to_dicts(self):
        """Plain dicts, for handing to other libraries."""
        return [dict(row) for row in self]


def sorted_values(values):
    """Sort values that may mix numbers and text: numbers first, then text."""
    numbers = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
    others = [value for value in values if not (isinstance(value, (int, float)) and not isinstance(value, bool))]
    return sorted(numbers) + sorted(others, key=str)


def same_kind(original, rows):
    """Return rows as the same kind of list as the original."""
    if isinstance(original, Dataset):
        return Dataset(rows)
    return list(rows)


def load(source, rows=None):
    """Turn data into a list of records.

    ml.load([{"income": 52000, "approved": "yes"}, ...])
        a list of dicts

    ml.load(("income", "approved"), [(52000, "yes"), (31000, "no")])
        column names plus a list of tuples

    ml.load("loans.csv")  or  ml.load("loans.json")
        a file (stage 3: uses the csv and json modules)
    """
    if isinstance(source, str) and rows is None:
        return _load_file(source)
    if rows is not None:
        names = list(source)
        result = []
        for number, values in enumerate(rows, start=1):
            values = list(values)
            if len(values) != len(names):
                raise ValueError(f"row {number} has {len(values)} values but there are {len(names)} column names")
            result.append(Record(zip(names, values)))
        return result
    if isinstance(source, dict):
        raise TypeError("ml.load needs a list of records; wrap a single dict in [ ]")
    try:
        items = list(source)
    except TypeError:
        raise TypeError("ml.load takes a list of dicts, column names plus a list of tuples, or a file name") from None
    result = []
    for row in items:
        if hasattr(row, "keys") and not isinstance(row, dict):
            row = {key: row[key] for key in row.keys()}
        result.append(row.copy() if isinstance(row, Record) else as_record(row))
    return result


def _load_file(path):
    lower = path.lower()
    if lower.endswith(".json"):
        import json

        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            for value in data.values():
                if isinstance(value, list):
                    data = value
                    break
        return load(data)
    if lower.endswith((".csv", ".tsv", ".txt")):
        import csv

        with open(path, newline="", encoding="utf-8-sig") as handle:
            dialect = "excel-tab" if lower.endswith(".tsv") else "excel"
            reader = csv.reader(handle, dialect)
            names = next(reader)
            result = []
            for values in reader:
                if not values:
                    continue
                result.append(Record(zip(names, (number_or_text(value) for value in values))))
        return result
    raise ValueError(
        f"ml.load can read .csv, .tsv and .json files; for {path!r} read it yourself and pass a list of dicts"
    )
