# Lesson 23 (stage 3): words as a table.
# Clean the text, count every word in every text (the bag of words),
# then weight words that are rare across the texts (tf-idf).
import mlbasic as ml

texts = [
    "The train to Puri is running late today",
    "Is the train to Cuttack running on time?",
    "Win a free train ticket to Puri! Reply YES today",
]

print("Words:     ", ml.text.words(texts[0]))
print("Cleaned:   ", ml.text.normalise(texts[0]))
print("Shortened: ", ml.text.normalise(texts[0], shorten_words=True))

print()
print("Bag of words (counts):")
table = ml.text.word_table(texts)
print(table)

print()
print("In how many texts does each word appear?")
for word in table.vocabulary:
    print(f"  {word:<8} {table.in_texts[word]}")

print()
print("Weighted (tf-idf): count x log10(texts / texts with the word)")
print(ml.text.word_table(texts, weights=True))

# The same idea on real messages: which message is most like a new one?
messages = ml.data.remove_repeats(ml.data.example("messages"))
print()
for row in ml.text.similar_texts("free ticket, reply now to claim", messages, count=3):
    print(" ", row["label"], "|", row["text"])

# TRY
# 1. Predict first: "train" is in every text. What weight will it get? Run it and check.
# 2. Pass drop=() to word_table to keep common words. Which columns appear?
