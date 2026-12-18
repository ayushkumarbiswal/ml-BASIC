"""The format modules: text, images, sounds, series, places, links."""

import math
import struct
import wave

import mlbasic as ml


def test_words_keep_indian_vowel_signs():
    assert ml.text.words("ମୁଁ ସ୍କୁଲ ଯାଉଛି।") == ["ମୁଁ", "ସ୍କୁଲ", "ଯାଉଛି"]
    assert ml.text.words("Win a FREE phone!") == ["win", "a", "free", "phone"]


def test_scripts_tell_languages_apart():
    for row in ml.data.example("languages"):
        top = next(iter(ml.text.scripts(row["text"])))
        expected = {"English": "Latin", "Hindi": "Devanagari", "Odia": "Odia"}[row["language"]]
        assert top == expected


def test_similar_texts():
    rows = ml.data.example("messages")
    found = ml.text.similar_texts("you have won a free car", rows, count=3)
    assert all(row["label"] == "spam" for row in found)


def test_wav_reader_matches_wave_module(tmp_path):
    path = tmp_path / "tone.wav"
    samples = [int(10000 * math.sin(2 * math.pi * 440 * i / 8000)) for i in range(4000)]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"".join(struct.pack("<h", s) for s in samples))
    sound = ml.sounds.read_wav(str(path))
    assert sound.rate == 8000 and sound.samples == samples
    assert abs(ml.sounds.crossings(sound) - 2 * 440 / 8000) < 0.005


def test_sound_clips_can_be_told_apart():
    clips = ml.data.example("sounds")
    rows = [ml.sounds.features(clip["sound"], clip["kind"]) for clip in clips]
    practice, exam = ml.split(rows, even_by="kind")
    model = ml.tree(practice, ml.goal(predict="kind"), depth=3)
    assert ml.check(model, exam).score >= 0.9


def test_image_files(tmp_path):
    grey_path = tmp_path / "a.pgm"
    grey_path.write_text("P2\n# comment\n3 2\n255\n0 128 255\n10 20 30\n")
    image = ml.images.read_image(str(grey_path))
    assert image.rows == [[0, 128, 255], [10, 20, 30]]
    colour_path = tmp_path / "b.ppm"
    colour_path.write_bytes(b"P6\n2 1\n255\n" + bytes([255, 0, 0, 0, 0, 255]))
    picture = ml.images.read_image(str(colour_path))
    assert picture.rows == [[(255, 0, 0), (0, 0, 255)]]
    assert ml.images.colours(picture) == {"red": 127.5, "green": 0.0, "blue": 127.5}


def test_digits_and_pictures():
    digits = ml.data.example("digits")
    practice, exam = ml.split(digits, keep_aside=0.2)
    goal = ml.goal(predict="digit", kind="answers")
    model = ml.nearest(practice, goal, k=3, scaled=False)
    assert ml.check(model, exam[:120]).score >= 0.95
    lines = []
    first = digits[0]
    ml.images.print_image([first[f"p{i}"] for i in range(64)], width=8, top=16, show=lines.append)
    assert len(lines) == 8 and any("%" in line or "@" in line for line in lines)


def test_series_forecast_beats_baseline():
    sales = [row["sales"] for row in ml.data.example("sales")]
    rows = ml.series.last_readings(sales, count=7)
    practice, exam = rows[:300], rows[300:]  # forecast the last weeks from the earlier ones
    goal = ml.goal(predict="next")
    report = ml.check(ml.line(practice, goal), exam)
    assert report.average_miss < report.baseline_miss
    parts = ml.series.date_parts([{"date": "2026-12-18"}])
    assert parts[0]["weekday"] == "Friday"


def test_places():
    bhubaneswar, cuttack = (20.2961, 85.8245), (20.4625, 85.8830)
    assert 18 < ml.places.distance_km(bhubaneswar, cuttack) < 21
    closest = ml.places.nearest_place(bhubaneswar, ml.data.example("clinics"), count=2)
    assert closest[0]["distance_km"] <= closest[1]["distance_km"]


def test_links():
    pairs = ml.data.example("friends")
    suggestions = ml.links.suggest(pairs, "Aarav", count=3)
    assert suggestions and all(count >= 1 for _, count in suggestions)
    together = ml.links.bought_together(ml.data.example("baskets"), "bread")
    assert together[0][0] in {"butter", "milk", "eggs"}
