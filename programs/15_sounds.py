# Stage 2: sound as numbers. Tell claps, whistles, hums and silence apart from loudness and pitch.
import mlbasic as ml

clips = ml.data.example("sounds")  # use ml.sounds.read_wav("file.wav") for your own
rows = [ml.sounds.features(clip.sound, clip.kind) for clip in clips]
print(ml.data.describe(rows))
print()

practice, exam = ml.split(rows, even_by="kind")
model = ml.tree(practice, ml.goal(predict="kind"), depth=3)
print(ml.check(model, exam))

# TRY
# 1. Predict first: which two kinds of sound will be hardest to tell apart?
# 2. Leave out one feature from the goal. Which one matters most?
