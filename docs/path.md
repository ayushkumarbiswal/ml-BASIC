# The ml-BASIC learning path

Thirty-six lessons in order, the last four planned. Each stage uses only the maths of the stages before it, and each lesson adds one idea, names the functions that carry it, points to a complete program, and lists where the same idea is taught in standard books, courses and school curricula.

The order follows the books where they agree: look at the data and check honestly before modelling (Grus, Geron), meet overfitting early (ISLP chapter 2, Serrano chapter 4, Goodfellow chapter 5), learn trees and nearest neighbours before models that need algebra (Mitchell, ISLP), and leave gradient descent and neural networks for last (Hinton, Geron, Goodfellow). It differs in one deliberate way: maths comes in only when a lesson needs it, so linear and logistic regression, which most books teach early, wait for stage 4 here.

From Goodfellow, Bengio and Courville's *Deep Learning* it takes the ideas that need no calculus: the curse of dimensionality (lesson 12), pooling (13), dataset augmentation (14), the practical methodology of chapter 11 (17), cross-entropy as a score for chances (25), and the two-layer network that solves exclusive or (28). The rest of the book is the plan for stage 5.

From school curricula it takes four things: writing your own rule before any model learns one, sorting cards by hand before a tree does it (lesson 5), seeing how missing data becomes biased answers (lesson 7), and the AI project cycle ending in a model card (lesson 8). See [school.md](school.md) for how the lessons line up with the CBSE AI courses and other school programmes.

Every program ends with a TRY section: predict what will happen, run it, then change something. In Python: `ml.teach.path()` lists the lessons and `ml.teach.path(5)` shows one.

## Stage 1: count and compare (no imports)

| Lesson | What it adds | Functions | Program | Read more |
| --- | --- | --- | --- | --- |
| 1. Rules you write, rules a computer finds | a model is a function from a record to an answer; learning is searching for a good one | `ml.load`, `ml.split`, `ml.goal`, `ml.models.rule`, `ml.tree`, `ml.check` | [01_loans_first_program.py](../programs/01_loans_first_program.py) | Mitchell ch. 2 Concept Learning; ch. 3 Decision Tree Learning; Serrano ch. 1; Experience AI lesson 1 (rule-based and data-driven programming); CBSE 417 Class X Unit 2 (rule-based and learning-based approaches) |
| 2. Look at the data first | counts, ranges, middles and text charts before any model | `ml.data.describe`, `ml.data.counts`, `ml.charts.bars`, `ml.charts.histogram`, `ml.charts.scatter` | [02_look_at_data.py](../programs/02_look_at_data.py) | Grus: Visualizing Data; Working with Data; Geron ch. 2 End-to-End Machine Learning Project; CBSE 417 Class X Unit 4 Statistical Data |
| 3. Check honestly | practice and exam records, the baseline, the mistakes table (confusion matrix), precision, recall and their balance (F1) | `ml.split`, `ml.baseline`, `ml.check`, `ml.checks.mistakes`, `ml.checks.mistakes_by` | [03_checking.py](../programs/03_checking.py) | Geron ch. 3 Classification (confusion matrices, error analysis); Mitchell ch. 5 Evaluating Hypotheses; CBSE 417 Class X Unit 3 Evaluating Models; Goodfellow ch. 11.1 Performance Metrics |
| 4. Trees: stacks of questions | a learned tree is if-statements; reasons follow the path | `ml.tree`, `ml.show`, `model.reasons` | [04_ripe_mango.py](../programs/04_ripe_mango.py) | ISLP ch. 8 Tree-Based Methods; Geron ch. 6 Decision Trees; Mitchell ch. 3; Goodfellow ch. 5.7.3 (decision trees) |
| 5. Sorting animal cards | sort cards with your own questions, then let a tree learn; different practice cards give different trees | `ml.data.example('animals')`, `ml.tree`, `ml.show`, `ml.check` | [05_animal_cards.py](../programs/05_animal_cards.py) | Michaeli, Seegerer, Kerber and Romeike, Data, Trees, and Forests (decision trees without a computer, then in software); Experience AI lesson 4 Decision trees |
| 6. Too simple or too complex | practice scores always rise with complexity; exam scores peak, then fall | `ml.checks.setting_curve`, `ml.checks.learning_curve` | [06_too_simple_too_complex.py](../programs/06_too_simple_too_complex.py) | ISLP ch. 2 Statistical Learning (the bias-variance trade-off); Grus: Machine Learning (overfitting and underfitting); Serrano ch. 4; Goodfellow ch. 5.2 Capacity, Overfitting and Underfitting |
| 7. Bias in, bias out | a model only knows its practice records; kinds of record left out become mistakes | `ml.checks.mistakes_by`, `ml.checks.unfamiliar` | [07_bias_in_bias_out.py](../programs/07_bias_in_bias_out.py) | Experience AI lesson 3 Bias in, bias out; Code.org CS Discoveries: Data and Machine Learning; CBSE 417 Class X Unit 3 (ethical concerns in evaluation) |
| 8. Model cards and the project cycle | from problem to use in six steps; write down what a model does, how well, where it fails and what it is not for | `ml.teach.cycle`, `ml.use.card` | [08_model_card.py](../programs/08_model_card.py) | Experience AI lessons 5 and 6 (the project lifecycle, model cards); CBSE 417 Classes IX and X Unit 2 AI Project Cycle; Mitchell, M. et al., Model Cards for Model Reporting |
| 9. Text by counting | letters and words become counts; scripts tell languages apart | `ml.text.words`, `ml.text.scripts`, `ml.text.letters` | [09_which_language.py](../programs/09_which_language.py) | Grus: Natural Language Processing |
| 10. Networks by counting | shared friends and shared baskets | `ml.links.suggest`, `ml.links.bought_together` | [10_friends_and_baskets.py](../programs/10_friends_and_baskets.py) | Grus: Network Analysis; Segaran: Programming Collective Intelligence |

## Stage 2: statistics and distance

| Lesson | What it adds | Functions | Program | Read more |
| --- | --- | --- | --- | --- |
| 11. Nearest neighbours and scaling | distance with Pythagoras; columns on a common range | `ml.nearest`, `ml.scale`, `ml.images.print_image` | [11_handwritten_digits.py](../programs/11_handwritten_digits.py) | ISLP ch. 2 (K-nearest neighbors); Grus: k-Nearest Neighbors; Mitchell ch. 8 Instance-Based Learning; Segaran ch. 8 Building Price Models; Goodfellow ch. 5.7.3 (k-nearest neighbors) |
| 12. Too many columns | columns that hold nothing useful drown nearest neighbours; trees suffer much less (the curse of dimensionality) | `ml.nearest`, `ml.tree` | [12_too_many_columns.py](../programs/12_too_many_columns.py) | Goodfellow ch. 5.11.1 The Curse of Dimensionality; ISLP ch. 2 (K-nearest neighbors) |
| 13. Pictures through a small window | a kernel slides over a picture; blur, sharpen and edges are weighted sums of neighbours; pooling keeps the strongest pixel in each block | `ml.images.apply_kernel`, `ml.images.KERNELS`, `ml.images.pool` | [13_picture_kernels.py](../programs/13_picture_kernels.py) | CBSE 417 Class X Unit 5 Computer Vision (kernels and convolution); Geron ch. 14 Deep Computer Vision Using Convolutional Neural Networks; Goodfellow ch. 9.1 to 9.3 (convolution and pooling) |
| 14. More practice from the same pictures | a shifted picture is still the same digit: shifted copies are free practice records (dataset augmentation) | `ml.images.shift`, `ml.images.to_record`, `ml.images.pool` | [14_more_pictures_from_few.py](../programs/14_more_pictures_from_few.py) | Goodfellow ch. 7.4 Dataset Augmentation; Geron ch. 14 (data augmentation) |
| 15. Sound as numbers | loudness and pitch measured over short windows | `ml.sounds.features`, `ml.sounds.read_wav` | [15_sounds.py](../programs/15_sounds.py) |  |
| 16. Fair comparisons | cross-checking, likely score ranges, and testing whether one model is really better | `ml.checks.cross_check`, `ml.checks.try_settings`, `ml.checks.better` | [16_fair_comparisons.py](../programs/16_fair_comparisons.py) | ISLP ch. 5 Resampling Methods (cross-validation, the bootstrap); Grus: Hypothesis and Inference; Mitchell ch. 5; Goodfellow ch. 5.3 Hyperparameters and Validation Sets |
| 17. What to try next | decide on a check set, not the exam: too simple, memorising, or short of records? | `ml.checks.next_step`, `ml.checks.learning_curve` | [17_what_to_try_next.py](../programs/17_what_to_try_next.py) | Goodfellow ch. 11 Practical Methodology (11.1 to 11.3); Ng, Machine Learning (Coursera), week 6 (advice for applying machine learning) |
| 18. Groups without answers | k-means and nested (hierarchical) groups | `ml.groups`, `ml.models.nested_groups` | [18_groups.py](../programs/18_groups.py) | Segaran ch. 3 Discovering Groups; ISLP ch. 12 Unsupervised Learning; Ng, Machine Learning (Coursera), week 8 |
| 19. Places | distance on the globe; the nearest place | `ml.places.distance_km`, `ml.places.nearest_place` | [19_places.py](../programs/19_places.py) |  |
| 20. Suggestions from similar people | collaborative filtering with correlation | `ml.ratings.similar_users`, `ml.ratings.suggest`, `ml.ratings.similar_items` | [20_movie_suggestions.py](../programs/20_movie_suggestions.py) | Segaran ch. 2 Making Recommendations; Grus: Recommender Systems; Ng, Machine Learning (Coursera), week 9 |
| 21. Unusual records | values far from the average, measured in spreads | `ml.models.outliers` | [21_unusual_logins.py](../programs/21_unusual_logins.py) | Ng, Machine Learning (Coursera), week 9 (anomaly detection) |
| 22. Readings over time | the last few readings predict the next | `ml.series.last_readings`, `ml.charts.line` | [22_daily_sales.py](../programs/22_daily_sales.py) |  |

## Stage 3: probability and logarithms

| Lesson | What it adds | Functions | Program | Read more |
| --- | --- | --- | --- | --- |
| 23. Words as a table | cleaning text, the bag of words, and weights for words that are rare across texts (tf-idf) | `ml.text.normalise`, `ml.text.word_table`, `ml.text.similar_texts` | [23_words_as_a_table.py](../programs/23_words_as_a_table.py) | CBSE 417 Class X Unit 6 Natural Language Processing (normalisation, bag of words, TF-IDF); Grus: Natural Language Processing |
| 24. Chances | naive Bayes: how often each answer happens, and how its inputs look | `ml.models.chances`, `ml.text.word_counts` | [24_spam_filter.py](../programs/24_spam_filter.py) | Grus: Naive Bayes; Mitchell ch. 6 Bayesian Learning; Segaran ch. 6 Document Filtering |
| 25. Cut-offs, ranking and surprise | choosing how careful to be; the precision and recall trade-off; the ROC area; scoring chances by surprise (cross-entropy) | `model.chances`, `ml.checks.thresholds`, `ml.checks.ranking`, `ml.checks.surprise` | [25_thresholds.py](../programs/25_thresholds.py) | Geron ch. 3 (the precision/recall trade-off, the ROC curve); Goodfellow ch. 3.13 Information Theory (cross-entropy) |
| 26. Teams of models | forests vote; boosting fixes earlier mistakes; which inputs matter | `ml.models.forest`, `ml.models.boost`, `ml.explain.importance` | [26_teams_of_models.py](../programs/26_teams_of_models.py) | ISLP ch. 8 (bagging, random forests, boosting); Geron ch. 7 Ensemble Learning and Random Forests; Goodfellow ch. 7.11 Bagging and Other Ensemble Methods |
| 27. Which inputs to use | leaks, IDs and choosing columns one at a time | `ml.checks.leak_check`, `ml.checks.pick_columns` | [27_pick_columns.py](../programs/27_pick_columns.py) | ISLP ch. 6 Linear Model Selection and Regularization |

## Stage 4: algebra, vectors and matrices

| Lesson | What it adds | Functions | Program | Read more |
| --- | --- | --- | --- | --- |
| 28. Weights and their limits | the perceptron learns by fixing mistakes; it cannot learn exclusive or, but a second layer of weights can | `ml.weights` | [28_xor_lesson.py](../programs/28_xor_lesson.py) | Hinton, Neural Networks for Machine Learning, lectures 2a-2e; Mitchell ch. 4 Artificial Neural Networks; Goodfellow ch. 6.1 Example: Learning XOR |
| 29. A line through the data | least squares by elimination, and the same line by nudging | `ml.line`, `ml.Line.blank`, `ml.parts.error` | [29_house_prices.py](../programs/29_house_prices.py) | ISLP ch. 3 Linear Regression; Grus: Simple Linear Regression; Multiple Regression; Hinton lecture 3a; Goodfellow ch. 5.1.4 (linear regression) |
| 30. Beyond straight lines | powers follow curves; shrink keeps weights small when records are few | `ml.data.Powers`, `ml.line(shrink=...)` | [30_curves.py](../programs/30_curves.py) | ISLP ch. 7 Moving Beyond Linearity; ch. 6 (ridge regression); Geron ch. 4 Training Models; Goodfellow ch. 5.2 and 7.1 (weight decay) |
| 31. Odds | a weighted total turned into a chance by the logistic curve | `ml.models.odds` | [31_odds.py](../programs/31_odds.py) | ISLP ch. 4 Classification (logistic regression); Grus: Logistic Regression; Hinton lecture 3c |
| 32. Main directions | many columns squeezed into a few that keep most of the variation | `ml.models.main_directions` | [32_main_directions.py](../programs/32_main_directions.py) | ISLP ch. 12 (principal components); Geron ch. 8 Dimensionality Reduction; Hinton lecture 15a; Goodfellow ch. 2.12 Principal Components Analysis |

## Stage 5: calculus (planned)

| Lesson | What it adds | Functions | Program | Read more |
| --- | --- | --- | --- | --- |
| 33. Gradient descent (planned) | computing the direction of each nudge instead of trying it |  | planned | Goodfellow ch. 4.3 Gradient-Based Optimization; ch. 8; Grus: Gradient Descent; Geron ch. 4; Hinton lectures 3 and 6 |
| 34. Neural networks (planned) | layers of weights trained by backpropagation |  | planned | Goodfellow ch. 6 Deep Feedforward Networks; Hinton lectures 3d onwards; Geron ch. 10; Grus: Neural Networks |
| 35. Training networks well (planned) | early stopping, dropout, momentum and other ways to train without memorising |  | planned | Goodfellow ch. 7 Regularization; ch. 8 Optimization; Geron ch. 11; Hinton lectures 6 and 10 |
| 36. Convolutional networks (planned) | kernels whose weights are learned, then pooled, layer after layer |  | planned | Goodfellow ch. 9 Convolutional Networks; Geron ch. 14; Hinton lecture 5 |

## Books and courses referred to

- ISLP: James, Witten, Hastie, Tibshirani and Taylor, An Introduction to Statistical Learning with Applications in Python (Springer, 2023)
- Geron: Aurelien Geron, Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd edition (O'Reilly, 2022)
- Grus: Joel Grus, Data Science from Scratch, 2nd edition (O'Reilly, 2019)
- Segaran: Toby Segaran, Programming Collective Intelligence (O'Reilly, 2007)
- Mitchell: Tom Mitchell, Machine Learning (McGraw-Hill, 1997)
- Goodfellow: Ian Goodfellow, Yoshua Bengio and Aaron Courville, Deep Learning (MIT Press, 2016)
- Serrano: Luis Serrano, Grokking Machine Learning (Manning, 2021)
- Hinton: Geoffrey Hinton, Neural Networks for Machine Learning (Coursera lectures)
- Ng: Andrew Ng, Machine Learning (Coursera, 2011)

## School curricula and studies referred to

- CBSE 417: Central Board of Secondary Education, Artificial Intelligence (subject code 417), Classes IX and X
- CBSE 843: Central Board of Secondary Education, Artificial Intelligence (subject code 843), Classes XI and XII
- Experience AI: Raspberry Pi Foundation and Google DeepMind, Foundations of AI (six lessons, ages 11 to 14)
- Code.org: CS Discoveries, the AI and Machine Learning lessons
- AI4K12: Touretzky, Gardner-McCune, Martin and Seehorn, the Five Big Ideas in AI
- Machine Learning for Kids: Dale Lane (No Starch Press, 2021), with its Scratch website
- Michaeli, Seegerer, Kerber and Romeike, Data, Trees, and Forests: Decision Tree Learning in K-12 Education (2023)
- Mitchell, M., Wu, Zaldivar and others, Model Cards for Model Reporting (2019)

Chapter titles are given for Data Science from Scratch because its chapter numbers differ between editions. Deep Learning is free to read at deeplearningbook.org.
