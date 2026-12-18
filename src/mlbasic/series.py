"""Time series: readings over time.

last_readings, moving_average, changes, date_parts.

A series becomes records by using the last few readings as the inputs and
the next reading as the answer. Then any model that predicts numbers can
forecast one step ahead.

Stage 2: no imports, except date_parts, which uses datetime (stage 3).
"""

from .records import Record


def last_readings(values, count=3, ahead=1, name="reading"):
    """Records whose inputs are the last count readings and whose answer is the reading ahead steps later.

    last_readings([5, 6, 8, 9, 12], count=2) gives
      {"reading_2_before": 5, "reading_1_before": 6, "next": 8}, ...
    """
    values = list(values)
    if len(values) < count + ahead:
        raise ValueError(f"need at least {count + ahead} readings")
    rows = []
    for i in range(count, len(values) - ahead + 1):
        row = Record()
        for back in range(count, 0, -1):
            row[f"{name}_{back}_before"] = values[i - back]
        row["next"] = values[i + ahead - 1]
        rows.append(row)
    return rows


def moving_average(values, size=7):
    """The average of each run of size readings (shorter at the start)."""
    result = []
    for i in range(len(values)):
        part = values[max(0, i - size + 1) : i + 1]
        result.append(sum(part) / len(part))
    return result


def changes(values):
    """The change from each reading to the next."""
    return [b - a for a, b in zip(values, values[1:])]


DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def date_parts(rows, column="date"):
    """Add weekday, month, day and weekend columns from a date column such as "2026-12-18".

    Stage 3: uses datetime.
    """
    from datetime import date

    result = []
    for row in rows:
        new = row.copy() if isinstance(row, Record) else Record(row)
        value = row[column]
        day = value if isinstance(value, date) else date.fromisoformat(str(value)[:10])
        new["weekday"] = DAYS[day.weekday()]
        new["month"] = day.month
        new["day"] = day.day
        new["weekend"] = day.weekday() >= 5
        result.append(new)
    return result
