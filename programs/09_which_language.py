# Stage 1: telling Odia, Hindi and English apart by counting which letters a sentence uses.
import mlbasic as ml

sentences = ml.data.example("languages")


def my_guess(row):  # a hand-written rule using Unicode ranges
    odia = hindi = latin = 0
    for ch in row.text:
        if "\u0b00" <= ch <= "\u0b7f":
            odia += 1
        elif "\u0900" <= ch <= "\u097f":
            hindi += 1
        elif ch.isalpha():
            latin += 1
    if odia > hindi and odia > latin:
        return "Odia"
    if hindi > latin:
        return "Hindi"
    return "English"


print(ml.check(my_guess, sentences, ml.goal(predict="language", using=["text"])))
print()
print(ml.text.scripts("ମୋ ନାମ ରାମ, मेरा नाम राम, my name is Ram"))

# TRY
# 1. Write a sentence in Odia, Hindi and English and test each one.
# 2. Find a sentence that fools the rule. Why does it fail?
