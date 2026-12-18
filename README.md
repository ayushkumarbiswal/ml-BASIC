# ml-BASIC

**A BASIC for the age of machine learning.**

In 1964, BASIC set out to make the computer something everyone could program, not only specialists. ml-BASIC sets out to do the same for machine learning: to make it something anyone who can write a loop can build, read, check and question, from a first `if` rule to the ideas behind neural networks.

It is a Python library that teaches machine learning through ordinary programming. A model is a function from a record to an answer. Training is a loop. A decision tree is a stack of `if` statements you can print and read. The maths arrives only when a lesson needs it, from counting to calculus, and every model can be shown as plain code. It is meant for classrooms and for small real projects, the way BASIC and COBOL once were.

```console
pip install ml-BASIC
```

Programs import it as `import mlbasic as ml`. Version 0.1 has no dependencies.

## Why this exists

### 10 PRINT "HELLO"

At four in the morning on 1 May 1964, the story goes, John Kemeny and a student sat at two terminals in the basement of College Hall at Dartmouth, typed `RUN` at the same moment, and both programs answered. Kemeny and Thomas Kurtz built BASIC, the Beginner's All-purpose Symbolic Instruction Code, on a belief that was radical then: a computer should be as open to an ordinary student as a library shelf.

The idea travelled further than they could have planned. Through the 1970s and 1980s, home computers shipped with BASIC built in. You switched one on and a cursor blinked, waiting. Children who had never seen a manual typed their names into a loop and watched them fill the screen. In 1991 QBasic came free with MS-DOS, and school computer labs kept teaching it and the BASICs that followed it for as long as Windows 7 machines filled them, into the 2010s. For decades, for millions of people, BASIC was the first formal introduction to computer science: the place where words like *variable*, *loop*, *condition* and *subroutine* stopped being words and became things you had made.

### Those of us who were there

If you were born before the 2010s, you may remember it. The computer lab with its own rules, shoes left at the door. One period a week, two students to a machine. The flowchart drawn in a notebook before you were allowed near a keyboard, and the loop dry-run on paper, variable by variable. The blue screen of QBasic. A floppy disk, and later a CD, that held everything you had ever written. The first `RUN` that worked, and the far more useful ones that did not.

Then we watched everything change. Dial-up became broadband, the desktop became the phone in your pocket, the program on a floppy became an app on a store, and now a model that writes the code for you. Each step made computers more powerful. Each step also hid a little more of how they work.

### What went missing

Machine learning is now part of almost everything we use, and almost nobody sees inside it. A beginner today meets it as three lines: import, `fit`, `predict`, and a number comes out. The alternative is a wall of matrices and derivatives. Between the two, the middle ground that BASIC gave programming has mostly gone: the place where you could see every step, change one thing, run it again, and understand why the answer changed.

What we lost was not a language. It was the habit of asking *how does it actually do that?*, and the tools that let a curious person find out. Today so much is complex, and so much is taken for granted.

### Standing on the shoulders of giants

In 1675 Isaac Newton wrote to Robert Hooke that if he had seen further, it was by standing on the shoulders of giants, an image that goes back to Bernard of Chartres in the twelfth century. ml-BASIC does not invent the ideas it teaches. It stands on three sets of shoulders:

- **Kemeny and Kurtz**, and everyone who wrote a BASIC: the conviction that the first step should be easy, and that a beginner's language can still build real things.
- **The teachers of machine learning**: Hinton's lectures, Ng's course, Mitchell's *Machine Learning*, *An Introduction to Statistical Learning*, Géron, Grus, Segaran, Serrano, and Goodfellow, Bengio and Courville's *Deep Learning*. The learning path follows the order these agree on, and every lesson names where to read more.
- **The people who bring AI into schools**: the CBSE AI courses, Experience AI, Code.org and AI4K12, whose classroom approaches shape the early lessons.

The same image has a darker side. In *Jurassic Park* (1993), Ian Malcolm turns it into an accusation: "You stood on the shoulders of geniuses." His charge is that knowledge taken without being earned carries no sense of responsibility, and gets packaged and sold before anyone understands what it is. Much of today's machine learning is used exactly that way: a model downloaded, called, trusted, and shipped, by people who were never given the chance to see how it works.

ml-BASIC takes Newton's side of the image and answers Malcolm's charge. You stand on the shoulders of giants here, but you earn the view. You write the rule yourself before a model learns one. You run the loop and watch it learn. You read the tree it built, check it on records it has never seen, compare it with a baseline that guesses, and write down where it fails before anyone uses it. Understanding comes first, and responsibility comes with it.

The ambition is large: that a student who meets machine learning through ml-BASIC comes away able to write a model, read one, test it honestly, and doubt it when it deserves doubting. And that, in the age of machine learning, `RUN` feels the way it once did.

## A first program

```python
import mlbasic as ml

# DATA
loans = ml.data.example("loans")
practice, exam = ml.split(loans, keep_aside=0.2)

# GOAL
goal = ml.goal(predict="approved", using=["income", "debt", "years_employed"])

# LEARN
model = ml.tree(practice, goal, depth=3)

# CHECK
print(ml.check(model, exam))

# USE
applicant = {"income": 48000, "debt": 9000, "years_employed": 6}
print(model.decide(applicant), "because", model.reasons(applicant))
ml.save(model, "loan_model.txt")
```

Output:

```text
Checked on 100 records
  Right:    89 of 100 (89.0%; likely 84.0% to 93.0% on new records like these)
  Baseline: 62 of 100 (62.0%), always 'yes', the most common practice answer

  Mistakes table (rows: real answer, columns: model's answer)
            no   yes
  no        32     6
  yes        5    57
  ...
yes because income is 48,000, not above 76,400; debt is 9000, not above 25,900;
income is 48,000, above 45,850; so 'yes' (33 of 42 practice records like this were 'yes')
```

`ml.show(model)` prints the learned tree as Python `if` statements, and `ml.show(ml.tree)` prints the plain-loop version of how trees are learned.

## A learning path built from standard books and school courses

`ml.teach.path()` lists 36 lessons in order (the last four planned), from writing your own `if` rule to principal component analysis, with neural networks planned last. Each lesson adds one idea, names its functions, points to a complete program, and lists where the same idea is taught in standard books and courses: *An Introduction to Statistical Learning*, Géron's *Hands-On Machine Learning*, Grus's *Data Science from Scratch*, Segaran's *Programming Collective Intelligence*, Mitchell's *Machine Learning*, Goodfellow, Bengio and Courville's *Deep Learning*, Serrano's *Grokking Machine Learning*, Hinton's neural networks lectures and Ng's Machine Learning course.

The order follows those books where they agree: look at the data and check honestly before modelling, meet overfitting early, and learn trees and nearest neighbours before models that need algebra. See [docs/path.md](https://github.com/ayushkumarbiswal/ml-BASIC/blob/main/docs/path.md).

It also takes the approaches that school AI courses share: write your own rule before a model learns one, sort animal cards by hand before a tree does, see how missing data turns into biased answers, follow the AI project cycle from problem scoping to deployment, and finish with a model card. Every program ends with a TRY section: predict, run, then change something. [docs/school.md](https://github.com/ayushkumarbiswal/ml-BASIC/blob/main/docs/school.md) lines the lessons up with the CBSE Artificial Intelligence courses (codes 417 and 843), Experience AI, Code.org and the AI4K12 Five Big Ideas.

## How it is organised

**Five parts in every program.** DATA, GOAL, LEARN, CHECK, USE. Models refuse to learn from the records `ml.split` set aside for the exam, so a program cannot test a model on rows it has already seen.

**Stages, from counting to calculus.** Imports are added stage by stage, so beginners are never asked to learn other modules first. This rule covers the library's own code only; your programs can import anything.

| Stage | Maths | Examples | The library imports |
| --- | --- | --- | --- |
| 1 | Counting, fractions | your own rules, baseline, one-question rule, tree, check, model cards | nothing |
| 2 | Averages, spread, distance | nearest neighbours, groups, scaling, outliers, picture kernels and pooling | at most `math`, `random` |
| 3 | Chances, logarithms | naive Bayes, word counts, forest, boosting, reading CSV | also `csv`, `json`, `datetime` |
| 4 | Weighted sums, equations, matrices | perceptron, least squares, logistic regression, PCA | same five |
| 5 | Calculus | gradient descent, neural networks, convolutional networks | not in 0.1 yet |

Tests check this: stage 1 code loads no modules at all.

**Every function has a written-out loop version.** `ml.show("tree")`, `ml.show("nearest")`, `ml.show("weights")` and others print plain-loop code that gives the same answers as the library. Tests check that each pair agrees.

**Two styles.** `ml.tree(practice, goal, depth=3)` trains in one call; `ml.Tree(depth=3).learn(practice, goal)` keeps settings separate from training. Both produce identical models.

**Plain names.** `tree`, `nearest`, `groups`, `line`, `chances`, `odds`. [docs/names.md](https://github.com/ayushkumarbiswal/ml-BASIC/blob/main/docs/names.md) gives the standard name and the scikit-learn equivalent of each.

## What is inside

Starting set: `load`, `split`, `scale`, `goal`, `baseline`, `tree`, `weights`, `line`, `nearest`, `groups`, `check`, `show`, `save`, `open_model`.

| Module | Covers |
| --- | --- |
| `ml.data` | loading, describing, counting, labelled examples, splitting (by chance, by person, by time, keeping answer shares), folds, scaling, filling gaps, text to numbers, powers, examples |
| `ml.charts` | bar charts, histograms, scatter plots and line charts drawn with characters |
| `ml.models` | baseline, rule, tree, forest, boost, nearest, chances, weights, line, odds, groups, nested_groups, outliers, main_directions, chain |
| `ml.checks` | check with baseline, mistakes table, precision, recall, balance (F1) and likely range; compare, better, cross_check, try_settings, setting_curve, learning_curve, next_step, thresholds, ranking, surprise, mistakes_by, unfamiliar, pick_columns, leak_check |
| `ml.explain` | reasons, importance, what_if |
| `ml.use` | save and open models (readable text files), model cards, ask at the keyboard, predict over a CSV file |
| `ml.parts` | Rule, Matrix, solve, rounds, error, distance, vote, Chance, shuffle |
| `ml.teach` | show, same, stage, path, cycle |
| `ml.text`, `ml.images`, `ml.sounds`, `ml.series`, `ml.places`, `ml.links`, `ml.ratings` | turning text (cleaning, bag of words, tf-idf), pictures (pixels, kernels, pooling, shifting), WAV sound, time series, locations, networks and ratings into records and suggestions |

The [programs folder](https://github.com/ayushkumarbiswal/ml-BASIC/tree/main/programs) has 32 complete programs, one per lesson: loan approval, looking at data, honest checking, ripe mangoes, sorting animal cards, overfitting, bias in and bias out, a model card, telling Odia, Hindi and English apart, friend suggestions, handwritten digits, too many columns, picture kernels, more practice from shifted pictures, claps and whistles, fair comparisons, what to try next, customer areas, the nearest clinic, movie suggestions, unusual logins, daily sales, words as a table, a spam filter, cut-offs, ranking and surprise, forests and boosting, choosing columns, the exclusive-or lesson from Hinton's course and Goodfellow's book, house prices, curves, logistic regression and principal components.

## Checked against scikit-learn

The test suite compares results with scikit-learn, which is used only by the tests:

- `line` and `shrink=` give the same weights as `LinearRegression` and `Ridge` (to 6 to 8 decimal places).
- `odds` gives the same weights as `LogisticRegression` (to 4 decimal places).
- `chances` and `text.word_counts` make the same predictions as `GaussianNB` and `MultinomialNB`.
- `main_directions` matches `PCA`.
- The balance in `check` equals `f1_score` for every answer, and `checks.surprise` equals `log_loss`.
- `checks.thresholds` and `checks.ranking` give exactly the precision, recall and ROC area of `precision_score`, `recall_score` and `roc_auc_score`.
- `data.Powers` matches `PolynomialFeatures`; `nested_groups` gives the same groups as `AgglomerativeClustering` for all three linkages.
- `tree`, `nearest`, `forest`, `boost` and `groups` are within a few points of their scikit-learn counterparts.

## Limits

- **Speed.** Everything is plain Python. Measured on 10 number columns: a depth-5 tree learns from 10,000 rows in 0.3 seconds and from 100,000 rows in about 10 seconds; nearest neighbours takes about 13 ms per answer against 10,000 rows. For much larger data, `docs/names.md` shows the scikit-learn equivalent of each model.
- **Formats.** PGM and PPM images, WAV sound, CSV and JSON are read directly. PNG, JPEG and MP3 need decoding that stages 1 to 4 do not allow; convert them with any package (Pillow, for example) and pass the numbers in.
- **Stage 5** (gradient descent and neural networks) is not in version 0.1.

## Bundled data

`ml.data.example("list")` names them all. `animals` is a set of 50 animal cards written for this library, with features simplified for a card game. `iris` (Fisher, 1936) and `digits` (Alpaydin and Kaynak, 1998) are real datasets from the UCI Machine Learning Repository under CC BY 4.0, credited in their files. All others are synthetic, generated from rules written in their descriptions.

## License

MIT
