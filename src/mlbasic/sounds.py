"""Sound: recordings as lists of samples.

read_wav, Sound, windows, loudness, crossings, quiet_parts, features.

A recording becomes records by measuring short windows: how loud each one
is, and how often the wave crosses zero (a rough measure of pitch).

WAV files are read with Python's built-in byte functions; no imports.
Compressed formats such as MP3 need decoding beyond stages 1 to 4.
Stage 2.
"""

from .records import Record


class Sound:
    """A recording: rate samples per second, and the samples themselves."""

    def __init__(self, rate, samples):
        self.rate = rate
        self.samples = list(samples)

    @property
    def seconds(self):
        return len(self.samples) / self.rate

    def __repr__(self):
        return f"<sound, {round(self.seconds, 2)} seconds at {self.rate} samples a second>"


def read_wav(path):
    """Read a WAV file (uncompressed). Several channels are averaged into one."""
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path!r} is not a WAV file")
    at = 12
    rate = width = channels = None
    while at + 8 <= len(data):
        name = data[at : at + 4]
        size = int.from_bytes(data[at + 4 : at + 8], "little")
        body = data[at + 8 : at + 8 + size]
        if name == b"fmt ":
            if int.from_bytes(body[0:2], "little") not in (1, 0xFFFE):
                raise ValueError(f"{path!r} is compressed; only plain (PCM) WAV files can be read")
            channels = int.from_bytes(body[2:4], "little")
            rate = int.from_bytes(body[4:8], "little")
            width = int.from_bytes(body[14:16], "little") // 8
        elif name == b"data":
            if rate is None:
                raise ValueError(f"{path!r} has its sound before its format")
            step = width * channels
            samples = []
            for i in range(0, len(body) - step + 1, step):
                total = 0
                for c in range(channels):
                    piece = body[i + c * width : i + (c + 1) * width]
                    if width == 1:
                        total += piece[0] - 128  # 8-bit WAV stores 0 to 255
                    else:
                        total += int.from_bytes(piece, "little", signed=True)
                samples.append(total / channels if channels > 1 else total)
            return Sound(rate, samples)
        at += 8 + size + (size % 2)
    raise ValueError(f"{path!r} has no sound data")


def windows(samples, size):
    """Cut samples into pieces of size samples each (the last short piece is dropped)."""
    if isinstance(samples, Sound):
        samples = samples.samples
    return [samples[i : i + size] for i in range(0, len(samples) - size + 1, size)]


def loudness(samples):
    """The average size of the samples: 0 is silence."""
    if isinstance(samples, Sound):
        samples = samples.samples
    return sum(abs(value) for value in samples) / len(samples) if samples else 0.0


def crossings(samples):
    """The share of neighbouring samples where the wave crosses zero; higher sounds cross more often."""
    if isinstance(samples, Sound):
        samples = samples.samples
    count = 0
    for a, b in zip(samples, samples[1:]):
        if (a < 0) != (b < 0):
            count += 1
    return count / (len(samples) - 1) if len(samples) > 1 else 0.0


def quiet_parts(sound, window_ms=50, level=None):
    """The (start, end) seconds of quiet stretches. level defaults to a fifth of the average loudness."""
    size = max(1, sound.rate * window_ms // 1000)
    pieces = windows(sound.samples, size)
    loud = [loudness(piece) for piece in pieces]
    if level is None:
        level = (sum(loud) / len(loud)) / 5 if loud else 0
    parts, start = [], None
    for i, value in enumerate(loud):
        if value <= level and start is None:
            start = i
        elif value > level and start is not None:
            parts.append((start * size / sound.rate, i * size / sound.rate))
            start = None
    if start is not None:
        parts.append((start * size / sound.rate, len(loud) * size / sound.rate))
    return parts


def features(sound, answer=None, answer_column="kind"):
    """One record describing a whole clip: loudness, its peak and spread over windows, and crossings."""
    size = max(1, sound.rate // 20)
    pieces = windows(sound.samples, size) or [sound.samples]
    loud = [loudness(piece) for piece in pieces]
    average = sum(loud) / len(loud)
    record = Record(
        loudness=average,
        peak=max(loud),
        steadiness=(sum((v - average) ** 2 for v in loud) / len(loud)) ** 0.5 / (average or 1),
        crossings=crossings(sound.samples),
    )
    if answer is not None:
        record[answer_column] = answer
    return record
