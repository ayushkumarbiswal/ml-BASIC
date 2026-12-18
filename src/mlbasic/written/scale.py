# Scaling, written out (stage 2): put each column on a 0-to-1 range learned from practice records.
# ml.scale(practice, columns=[...]) learns the same ranges.


def learn_ranges(practice, columns):
    ranges = {}
    for column in columns:
        low = practice[0][column]
        high = practice[0][column]
        for row in practice:
            low = min(low, row[column])
            high = max(high, row[column])
        ranges[column] = (low, high - low)
    return ranges


def scaled(row, ranges):
    new = dict(row)
    for column, (low, size) in ranges.items():
        new[column] = (row[column] - low) / size if size else 0.0
    return new
