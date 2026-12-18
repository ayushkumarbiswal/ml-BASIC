"""Text charts: looking at data before modelling it.

bars, histogram, scatter, line.

Charts are drawn with characters, so they work in any terminal or notebook
with nothing installed. Each returns the chart as text; print() it.

Stage 1: no imports.
"""

from .data import Shown, is_number, nice
from .records import sorted_values


def bars(data, column=None, width=40, top=None):
    """A bar for each value: how many records have it, or the numbers in a dict.

    ml.charts.bars(loans, "city")   or   ml.charts.bars({"a": 3, "b": 5})
    """
    if column is not None:
        counts = {}
        for row in data:
            counts[row[column]] = counts.get(row[column], 0) + 1
        pairs = sorted(counts.items(), key=lambda pair: (-pair[1], str(pair[0])))
    elif isinstance(data, dict):
        pairs = list(data.items())
    else:
        pairs = list(data)
    if top:
        pairs = pairs[:top]
    if not pairs:
        return Shown("(nothing to draw)")
    largest = max(abs(value) for _, value in pairs) or 1
    label_width = max(len(str(label)) for label, _ in pairs)
    lines = []
    for label, value in pairs:
        length = int(round(abs(value) / largest * width))
        lines.append(f"{str(label):>{label_width}} | {'#' * length} {nice(value)}")
    return Shown("\n".join(lines))


def histogram(data, column=None, bins=10, width=40):
    """How the values of a number column are spread: a bar for each range."""
    values = [row[column] for row in data] if column is not None else list(data)
    values = [value for value in values if is_number(value)]
    if not values:
        return Shown("(no numbers to draw)")
    low, high = min(values), max(values)
    if low == high:
        return Shown(f"every value is {nice(low)}")
    size = (high - low) / bins
    counts = [0] * bins
    for value in values:
        place = min(int((value - low) / size), bins - 1)
        counts[place] += 1
    largest = max(counts)
    labels = [f"{nice(low + i * size)} to {nice(low + (i + 1) * size)}" for i in range(bins)]
    label_width = max(len(label) for label in labels)
    lines = []
    for label, count in zip(labels, counts):
        lines.append(f"{label:>{label_width}} | {'#' * int(round(count / largest * width))} {count}")
    return Shown("\n".join(lines))


MARKS = "ox+*#@%&=~"


def scatter(rows, x, y, mark_by=None, width=60, height=18):
    """Each record as a mark at (x, y). mark_by gives each answer its own mark."""
    rows = [row for row in rows if is_number(row[x]) and is_number(row[y])]
    if not rows:
        return Shown("(no numbers to draw)")
    xs = [row[x] for row in rows]
    ys = [row[y] for row in rows]
    x_low, x_high = min(xs), max(xs)
    y_low, y_high = min(ys), max(ys)
    x_size = (x_high - x_low) or 1
    y_size = (y_high - y_low) or 1
    grid = [[" "] * width for _ in range(height)]
    marks = {}
    if mark_by is not None:
        for i, answer in enumerate(sorted_values({row[mark_by] for row in rows})):
            marks[answer] = MARKS[i % len(MARKS)]
    for row in rows:
        column = min(int((row[x] - x_low) / x_size * (width - 1) + 0.5), width - 1)
        line = height - 1 - min(int((row[y] - y_low) / y_size * (height - 1) + 0.5), height - 1)
        mark = marks[row[mark_by]] if mark_by is not None else "o"
        current = grid[line][column]
        grid[line][column] = mark if current in (" ", mark) else "?"
    left = max(len(nice(y_high)), len(nice(y_low)))
    lines = []
    for i, line in enumerate(grid):
        label = nice(y_high) if i == 0 else nice(y_low) if i == height - 1 else ""
        lines.append(f"{label:>{left}} |{''.join(line)}")
    lines.append(" " * left + " +" + "-" * width)
    lines.append(
        " " * left + f"  {nice(x_low)}" + " " * max(1, width - len(nice(x_low)) - len(nice(x_high))) + nice(x_high)
    )
    lines.append(f"  across: {x}, up: {y}")
    if marks:
        lines.append("  " + ", ".join(f"{mark} = {answer}" for answer, mark in marks.items()) + ", ? = several")
    return Shown("\n".join(lines))


def line(values, width=60, height=12, label=""):
    """Values in order (such as daily sales) drawn as a line of marks."""
    values = [value for value in values if is_number(value)]
    if not values:
        return Shown("(no numbers to draw)")
    step = max(1, len(values) // width)
    points = [sum(values[i : i + step]) / len(values[i : i + step]) for i in range(0, len(values), step)][:width]
    low, high = min(points), max(points)
    size = (high - low) or 1
    grid = [[" "] * len(points) for _ in range(height)]
    for column, value in enumerate(points):
        row = height - 1 - int((value - low) / size * (height - 1) + 0.5)
        grid[row][column] = "*"
    left = max(len(nice(high)), len(nice(low)))
    lines = []
    for i, row in enumerate(grid):
        tag = nice(high) if i == 0 else nice(low) if i == height - 1 else ""
        lines.append(f"{tag:>{left}} |{''.join(row)}")
    lines.append(" " * left + " +" + "-" * len(points))
    if step > 1:
        lines.append(f"  each mark is the average of {step} values{(' of ' + label) if label else ''}")
    return Shown("\n".join(lines))
