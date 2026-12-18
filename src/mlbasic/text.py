"""Text: words, normalise, word_table, word_pairs, letters, scripts, word_counts,
word_weights, similar_texts.

Text becomes records by counting: words for spam or topics, letters or
scripts for telling languages apart.

Counting is stage 1 (no imports). word_counts and word_weights use
logarithms, so they are stage 3 and use math.
"""

from .data import Shown, Step, nice
from .models.base import Model, register
from .records import Record, sorted_values

BREAKS = set("।॥")


def _is_word_char(ch):
    if ch.isalnum():
        return True
    # vowel signs in Indian scripts are not letters to Python, but belong inside words
    return ord(ch) >= 0x0900 and not ch.isspace() and ch not in BREAKS


def words(text):
    """The words in a text, in lower case: "Win a FREE phone!" -> ["win", "a", "free", "phone"]"""
    found, current = [], []
    for ch in str(text).lower():
        if _is_word_char(ch):
            current.append(ch)
        elif current:
            found.append("".join(current))
            current = []
    if current:
        found.append("".join(current))
    return found


COMMON_WORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "for",
    "with",
    "from",
    "is",
    "am",
    "are",
    "was",
    "were",
    "be",
    "been",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "i",
    "me",
    "my",
    "we",
    "our",
    "you",
    "your",
    "he",
    "him",
    "his",
    "she",
    "her",
    "they",
    "them",
    "their",
    "as",
    "so",
    "do",
    "does",
    "did",
    "have",
    "has",
    "had",
    "will",
    "would",
    "can",
    "not",
    "no",
    "yes",
    "there",
    "here",
    "what",
    "which",
    "who",
    "when",
    "where",
    "how",
    "all",
}

ENDINGS = ("ingly", "edly", "ing", "ies", "ily", "ed", "ly", "es", "s")


def shorten(word):
    """Cut a common English ending so related words match: "playing", "played", "plays" -> "play".

    A plain rule, not a dictionary: it removes the longest ending from
    ENDINGS that leaves at least three letters ("ies" and "ily" become "y"). It makes
    mistakes ("news" -> "new"), which is why it is optional.
    """
    for ending in ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            stem = word[: -len(ending)]
            if ending in ("ies", "ily"):
                return stem + "y"
            if ending in ("ing", "ed") and stem[-1] == stem[-2] and stem[-1] not in "lsz":
                return stem[:-1]  # "running" -> "run", "stopped" -> "stop"
            return stem
    return word


def normalise(text, drop=COMMON_WORDS, shorten_words=False):
    """Clean a text into the words worth counting (text normalisation).

    Lower case, punctuation removed, common words such as "the" and "is"
    dropped (pass drop=() to keep them, or your own set), and with
    shorten_words=True common endings cut so "plays" and "played" match.
    """
    found = [word for word in words(text) if word not in drop]
    return [shorten(word) for word in found] if shorten_words else found


class WordTable(Shown):
    pass


def word_table(texts, weights=False, drop=COMMON_WORDS, shorten_words=False):
    """The bag-of-words table: one row per text, one column per word, counts in the cells.

    texts is a list of texts. The vocabulary is every word left after
    normalise(). With weights=True the cells hold tf-idf values instead:
    count x log10(number of texts / number of texts with the word), so a
    word found in every text scores 0. This is the form school textbooks use;
    WordWeights uses a smoothed form with natural logarithms. Read .vocabulary, .rows and .in_texts.
    """
    texts = list(texts)
    cleaned = [normalise(text, drop, shorten_words) for text in texts]
    vocabulary = []
    for found in cleaned:
        for word in found:
            if word not in vocabulary:
                vocabulary.append(word)
    in_texts = {word: sum(1 for found in cleaned if word in found) for word in vocabulary}
    rows = []
    for found in cleaned:
        row = {word: found.count(word) for word in vocabulary}
        if weights:
            import math

            row = {word: count * math.log10(len(texts) / in_texts[word]) for word, count in row.items()}
        rows.append(row)
    width = max([len(word) for word in vocabulary] + [4])
    lines = ["text  " + " ".join(word.rjust(width) for word in vocabulary)]
    for place, row in enumerate(rows, 1):
        cells = [(nice(round(row[word], 3)) if weights else str(row[word])).rjust(width) for word in vocabulary]
        lines.append(f"{place:>4}  " + " ".join(cells))
    table = WordTable("\n".join(lines))
    table.vocabulary, table.rows, table.in_texts = vocabulary, rows, in_texts
    return table


def word_pairs(text):
    """Neighbouring pairs of words: "free phone now" -> ["free phone", "phone now"]"""
    found = words(text)
    return [f"{a} {b}" for a, b in zip(found, found[1:])]


def letters(text, shares=False):
    """How often each letter appears. shares=True gives fractions that add up to 1."""
    counts = {}
    for ch in str(text).lower():
        if ch.isalpha():
            counts[ch] = counts.get(ch, 0) + 1
    if shares and counts:
        total = sum(counts.values())
        return {ch: count / total for ch, count in counts.items()}
    return counts


SCRIPTS = [
    ("Latin", 0x0041, 0x024F),
    ("Greek", 0x0370, 0x03FF),
    ("Cyrillic", 0x0400, 0x04FF),
    ("Arabic", 0x0600, 0x06FF),
    ("Devanagari", 0x0900, 0x097F),
    ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Odia", 0x0B00, 0x0B7F),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F),
    ("Chinese", 0x4E00, 0x9FFF),
]


def scripts(text):
    """The share of letters from each writing system, largest first.

    scripts("ନମସ୍କାର Hello") -> {"Odia": 0.58, "Latin": 0.42}
    """
    counts = {}
    for ch in str(text):
        if ch.isspace() or ch.isdigit():
            continue
        code = ord(ch)
        for name, low, high in SCRIPTS:
            if low <= code <= high and (name != "Latin" or ch.isalpha()):
                counts[name] = counts.get(name, 0) + 1
                break
    total = sum(counts.values())
    if not total:
        return {}
    ordered = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    return {name: count / total for name, count in ordered}


def _text_of(row, columns):
    return " ".join(str(row[column]) for column in columns if row[column] is not None)


@register
class WordCounts(Model):
    """Chooses an answer from the words in text columns (multinomial naive Bayes).

    For each answer, count how often every word appears. A new text gets the
    answer whose word counts fit it best. smoothing adds that many imaginary
    uses of every word, so an unseen word is not impossible.
    """

    name = "word_counts"
    stage = 3
    kinds = ("answers",)

    def __init__(self, smoothing=1.0, pairs=False):
        super().__init__(smoothing=smoothing, pairs=pairs)

    def _split(self, text):
        found = words(text)
        if self.settings["pairs"]:
            found += [f"{a} {b}" for a, b in zip(found, found[1:])]
        return found

    def _learn(self, rows, goal):
        self.order = sorted_values({row[goal.predict] for row in rows})
        self.counts = {answer: {} for answer in self.order}
        self.totals = {answer: 0 for answer in self.order}
        self.prior = {answer: 0 for answer in self.order}
        vocabulary = set()
        for row in rows:
            answer = row[goal.predict]
            self.prior[answer] += 1
            for word in self._split(_text_of(row, goal.using)):
                self.counts[answer][word] = self.counts[answer].get(word, 0) + 1
                self.totals[answer] += 1
                vocabulary.add(word)
        self.vocabulary_size = len(vocabulary)
        self.records = len(rows)

    def _fit(self, text, answer):
        import math

        smoothing = self.settings["smoothing"]
        total = math.log(self.prior[answer] / self.records)
        bottom = self.totals[answer] + smoothing * self.vocabulary_size
        for word in self._split(text):
            total += math.log((self.counts[answer].get(word, 0) + smoothing) / bottom)
        return total

    def _decide(self, record):
        text = _text_of(record, self.goal.using)
        best, best_fit = None, None
        for answer in self.order:
            fit = self._fit(text, answer)
            if best is None or fit > best_fit:
                best, best_fit = answer, fit
        return best

    def _chances(self, record):
        import math

        text = _text_of(record, self.goal.using)
        fits = {answer: self._fit(text, answer) for answer in self.order}
        top = max(fits.values())
        raw = {answer: math.exp(fit - top) for answer, fit in fits.items()}
        total = sum(raw.values())
        return {answer: value / total for answer, value in raw.items()}

    def _reasons(self, record):
        import math

        answer = self._decide(record)
        text = _text_of(record, self.goal.using)
        others = [other for other in self.order if other != answer]
        smoothing = self.settings["smoothing"]
        pulls = []
        for word in set(self._split(text)):
            mine = (self.counts[answer].get(word, 0) + smoothing) / (
                self.totals[answer] + smoothing * self.vocabulary_size
            )
            theirs = (
                max(
                    (self.counts[o].get(word, 0) + smoothing) / (self.totals[o] + smoothing * self.vocabulary_size)
                    for o in others
                )
                if others
                else mine
            )
            pulls.append((math.log(mine / theirs), word))
        pulls.sort(reverse=True)
        strongest = [f"{word!r}" for pull, word in pulls[:3] if pull > 0]
        if strongest:
            return f"{answer!r}: the words {', '.join(strongest)} are much more common in {answer!r} practice texts"
        return f"{answer!r}: the words fit {answer!r} practice texts best overall"

    def _state(self):
        return {
            "order": self.order,
            "counts": [[answer, words_] for answer, words_ in self.counts.items()],
            "totals": [[a, t] for a, t in self.totals.items()],
            "prior": [[a, p] for a, p in self.prior.items()],
            "vocabulary_size": self.vocabulary_size,
            "records": self.records,
        }

    def _restore(self, learned):
        self.order = learned["order"]
        self.counts = {a: c for a, c in learned["counts"]}
        self.totals = {a: t for a, t in learned["totals"]}
        self.prior = {a: p for a, p in learned["prior"]}
        self.vocabulary_size, self.records = learned["vocabulary_size"], learned["records"]


class WordWeights(Step):
    """Weights for each word: common in this text, rare across all texts (tf-idf).

    Learned from practice texts. Applied to a record, it adds a "words"
    column holding {word: weight}.
    """

    def __init__(self, column="text"):
        self.column = column
        self.rarity = {}

    def learn(self, rows, goal=None):
        import math

        rows = list(rows)
        seen_in = {}
        for row in rows:
            for word in set(words(row[self.column])):
                seen_in[word] = seen_in.get(word, 0) + 1
        total = len(rows)
        self.rarity = {word: math.log((1 + total) / (1 + count)) + 1 for word, count in seen_in.items()}
        self.learned = True
        return self

    def weights(self, text):
        counts = {}
        for word in words(text):
            if word in self.rarity:
                counts[word] = counts.get(word, 0) + 1
        raw = {word: count * self.rarity[word] for word, count in counts.items()}
        length = sum(value * value for value in raw.values()) ** 0.5
        return {word: value / length for word, value in raw.items()} if length else {}

    def change(self, row):
        new = self._copy(row)
        new["words"] = self.weights(row[self.column])
        return new


def word_weights(rows, column="text"):
    """Learn word rarity from rows; returns a step that adds word weights to any records."""
    return WordWeights(column).learn(rows)


def similar_texts(text, rows, column="text", count=3):
    """The count records whose text is most like this text (tf-idf and cosine similarity)."""
    rows = list(rows)
    step = WordWeights(column).learn(rows)
    mine = step.weights(text)
    scored = []
    for i, row in enumerate(rows):
        theirs = step.weights(row[column])
        likeness = sum(weight * theirs.get(word, 0.0) for word, weight in mine.items())
        scored.append((-likeness, i))
    scored.sort()
    result = []
    for negative, i in scored[:count]:
        found = Record(rows[i])
        found["likeness"] = round(-negative, 4)
        result.append(found)
    return result


def word_counts(rows, goal, smoothing=1.0, pairs=False):
    """Choose an answer from the words in a text (naive Bayes). ml.text.word_counts(practice, goal)"""
    return WordCounts(smoothing=smoothing, pairs=pairs).learn(rows, goal)


__all__ = [
    "WordCounts",
    "WordWeights",
    "letters",
    "nice",
    "scripts",
    "similar_texts",
    "word_counts",
    "word_pairs",
    "word_weights",
    "words",
]
