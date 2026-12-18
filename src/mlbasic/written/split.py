# Splitting into practice and exam records, written out (stage 1).
# ml.split(rows, keep_aside=0.2, seed=42) gives the same two lists.
from mlbasic.written.chance import Chance, shuffle


def split(rows, keep_aside=0.2, seed=42):
    count = round(len(rows) * keep_aside)  # how many records go to the exam
    count = min(max(count, 1), len(rows) - 1)  # at least 1 on each side
    places = shuffle(range(len(rows)), Chance(seed))
    practice = [rows[i] for i in places[: len(rows) - count]]
    exam = [rows[i] for i in places[len(rows) - count :]]
    return practice, exam
