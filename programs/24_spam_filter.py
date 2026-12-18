# Stage 3: text. Count words for each answer, then pick the answer whose words fit best.
import mlbasic as ml

messages = ml.data.example("messages")
practice, exam = ml.split(messages, keep_aside=0.25, even_by="label")
goal = ml.goal(predict="label", using=["text"])

spam_filter = ml.text.word_counts(practice, goal)
print(ml.check(spam_filter, exam))
print()

ASK = False  # set to True to type your own messages
tests = ["You have won a free phone, call now", "Are you free at 5 pm?", "Your KYC expired, click the link"]
for text in tests:
    message = {"text": text}
    print(f"{text!r}: {spam_filter.decide(message)}")
    print("   because", spam_filter.reasons(message))

while ASK:
    text = input("Message (blank to stop): ")
    if not text:
        break
    message = {"text": text}
    print(spam_filter.decide(message), "because", spam_filter.reasons(message))

# TRY
# 1. Write three messages of your own, one tricky, and see what the filter says.
# 2. Predict first: which words push a message towards spam?
