# ml-BASIC and school AI courses

This page is for teachers. It sets out what school AI courses teach about machine learning, the teaching approaches they share, and where each topic sits in the ml-BASIC learning path ([path.md](path.md)).

The courses looked at:

- **CBSE Artificial Intelligence, code 417** (Classes IX and X) and **code 843** (Classes XI and XII), from India's Central Board of Secondary Education.
- **Experience AI**, six lessons for ages 11 to 14 from the Raspberry Pi Foundation and Google DeepMind.
- **Code.org CS Discoveries**, the AI and machine learning lessons for middle school.
- **Machine Learning for Kids** by Dale Lane, a book and website that add trained models to Scratch.
- **AI4K12**, the US guidelines built on the Five Big Ideas in AI.
- **Michaeli, Seegerer, Kerber and Romeike (2023)**, a tested classroom sequence for decision trees.

## Approaches the courses share

1. **A project cycle.** CBSE and Experience AI both organise work as a cycle: problem scoping (CBSE uses a 4Ws canvas: who, what, where, why), data acquisition, data exploration, modelling, evaluation and deployment. ml-BASIC programs have the same shape in five parts (DATA, GOAL, LEARN, CHECK, USE); `ml.teach.cycle()` prints how the six school stages map onto them.
2. **Rules first, then learning.** Experience AI's first lesson and CBSE Class X both contrast rule-based programs with ones that learn from data. Machine Learning for Kids builds a classroom assistant from a list of rules first, sees it fail, then trains a model. ml-BASIC lesson 1 does this in code: you write `my_rule`, check it, and compare it with a learned tree.
3. **Unplugged, then software.** Decision trees are often taught first with cards and no computer, then in a tool. Michaeli and colleagues found the card game made the move to software easier, and that students came to see training and testing as separate steps and models as fallible. Lesson 5 uses a deck of 50 animal cards (`ml.data.example("animals")`): sort them with your own questions, then let a tree learn from two different piles and see that it learns different questions.
4. **Train your own model from labelled examples.** Machine Learning for Kids, Teachable Machine and Code.org's AI for Oceans all have students sort examples under labels and train on them. `ml.data.labelled({"compliment": [...], "insult": [...]})` builds records the same way.
5. **Bias in, bias out.** Experience AI trains an apples-and-tomatoes classifier on a narrow set of pictures to show how a limited dataset makes a flawed model; Code.org teaches that collecting more data does not by itself remove bias. Lesson 7 trains on "usual" animals only, then checks on the rest. `ml.checks.mistakes_by` shows where the mistakes fall and `ml.checks.unfamiliar` lists records unlike anything in practice.
6. **Evaluation worked out by hand.** CBSE Class X has students build the confusion matrix themselves and calculate accuracy, precision, recall and F1. `ml.check` prints the mistakes table and, for each answer, precision, recall and their balance (F1), so students can check their hand calculations.
7. **Model cards.** Experience AI ends with students writing a model card for their own model; Code.org has a lesson on reading them. `ml.use.card` writes one from a model and its exam records (lesson 8).
8. **Glass boxes before black boxes.** Research from the Raspberry Pi Computing Education Research Centre sorts classroom activities by whether the system is rule-based or learned from data, and whether its logic can be seen. It suggests starting with transparent systems (if-rules, k-nearest neighbours, regression, charts) before opaque ones such as image classifiers, and teaching opaque models through testing: change the input and watch the output. Most school tools are opaque (Teachable Machine, Lobe). ml-BASIC is transparent throughout: every model can be printed as code or written out as loops, and `ml.explain.what_if` covers the testing approach.
9. **Predict, run, change.** Every ml-BASIC program ends with a TRY section that asks the learner to predict a result before running, then change something and run again.
10. **Ethics next to the technical work.** The courses put bias, fairness and societal impact beside model building, not in a separate unit. In ml-BASIC this lives in lessons 3, 7 and 8 and in `mistakes_by` and `card`.

The courses also avoid describing AI as if it thinks or intends things; Experience AI says so explicitly. The ml-BASIC messages follow this: models "say", "decide" and "give chances", and `reasons` describes the questions a model asked, not what it "thinks".

## Topic by topic

| School topic | Where it is taught | ml-BASIC lesson and functions |
| --- | --- | --- |
| Rule-based versus learning-based | CBSE 417 X Unit 2; Experience AI lesson 1 | 1: your own rule, `ml.models.rule`, `ml.tree` |
| AI project cycle, problem scoping, 4Ws | CBSE 417 IX and X Unit 2; Experience AI lesson 5 | 8: `ml.teach.cycle`, `ml.goal` |
| Data features, data acquisition | CBSE 417 IX Unit 2 | 2: `ml.load`, `ml.data.labelled`, `ml.data.describe` |
| Statistics: mean, median, charts | CBSE 417 X Unit 4 | 2: `ml.data.describe`, `ml.charts` |
| Supervised learning: classification and regression | CBSE 417 X Unit 2; CBSE 843 | 4, 11, 29: `ml.tree`, `ml.nearest`, `ml.line` |
| Decision trees | Experience AI lesson 4; Michaeli et al. | 4, 5: `ml.tree`, `ml.show` |
| Unsupervised learning: clustering | CBSE 417 X Unit 2; CBSE 843 (k-means) | 18: `ml.groups`, `ml.models.nested_groups` |
| Association | CBSE 417 X Unit 2 | 10: `ml.links.bought_together` |
| Train-test split, accuracy, error | CBSE 417 X Unit 3 | 3: `ml.split`, `ml.check` |
| Confusion matrix, precision, recall, F1 | CBSE 417 X Unit 3 | 3: `ml.check` (mistakes table, balance) |
| Bias and fairness | Experience AI lesson 3; Code.org; CBSE 417 X Unit 3 | 7: `ml.checks.mistakes_by`, `ml.checks.unfamiliar` |
| Model cards | Experience AI lesson 6; Code.org | 8: `ml.use.card` |
| Pixels, grey and RGB images | CBSE 417 X Unit 5 | 4, 11: `ml.images` |
| Kernels and convolution | CBSE 417 X Unit 5 | 13: `ml.images.apply_kernel`, `ml.images.pool` |
| Text normalisation, bag of words, TF-IDF | CBSE 417 X Unit 6 | 23: `ml.text.normalise`, `ml.text.word_table` |
| Sentiment and text classification | CBSE 417 X Unit 6 | 24: `ml.text.word_counts` |
| Linear regression, KNN, k-means in Python | CBSE 843 XI and XII | 11, 18, 29 |
| Neural networks | CBSE 417 X Unit 2; Hinton | 28 (the perceptron, and a two-layer network with chosen weights); 33 to 36 planned |
| Reinforcement learning | CBSE 417 X Unit 2 (as a category) | not covered |
| Chatbots and generative AI | CBSE 417 X Unit 6; Code.org | not covered |

## The Five Big Ideas (AI4K12)

| Big idea | In ml-BASIC |
| --- | --- |
| 1. Perception: computers sense the world | pictures and sound as numbers (lessons 4, 11, 13, 14, 15) |
| 2. Representation and reasoning | a tree is a readable set of questions (lessons 4, 5); main directions (32) |
| 3. Learning from data | the whole library |
| 4. Natural interaction | text: scripts, words, word weights (lessons 9, 23, 24) |
| 5. Societal impact | baselines, bias, uneven mistakes, model cards (lessons 3, 7, 8) |

## How ml-BASIC differs from school tools

School courses mostly use no-code tools (Teachable Machine, Lobe, Orange) or scikit-learn in a notebook. Those let students train a model quickly but hide how it learns. ml-BASIC asks students to write a little Python, and in return every step can be read: the tree prints as `if` statements, the training loops can be shown, and the checks print in plain words. It works well after a no-code introduction, when students ask how the model decided.

What it does not do: record from a webcam or microphone, use pretrained models, reinforcement learning, or generative AI.
