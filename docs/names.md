# Plain names and their standard names

ml-BASIC uses everyday words. This table gives the standard machine learning term and the closest scikit-learn equivalent for each, so you can search for more and move to other tools when your data grows.

## Models

| ml-BASIC | Class style | Standard name | scikit-learn | Stage |
| --- | --- | --- | --- | --- |
| `ml.baseline` | `ml.Baseline()` | dummy / majority baseline | `DummyClassifier`, `DummyRegressor` | 1 |
| `ml.models.rule` | `ml.models.Rule()` | one-rule classifier (OneR), decision stump | `DecisionTreeClassifier(max_depth=1)` (uses Gini, not mistakes) | 1 |
| `ml.tree` | `ml.Tree(depth=3)` | decision tree (CART, Gini / squared error) | `DecisionTreeClassifier`, `DecisionTreeRegressor` | 1 |
| `ml.nearest` | `ml.Nearest(k=5)` | k-nearest neighbours | `KNeighborsClassifier`, `KNeighborsRegressor` | 2 |
| `ml.groups` | `ml.Groups(count=3)` | k-means clustering with k-means++ starts | `KMeans` | 2 |
| `ml.models.nested_groups` | `ml.models.NestedGroups(count=3, link="average")` | hierarchical (agglomerative) clustering; links average, closest (single), farthest (complete) | `AgglomerativeClustering` | 2 |
| `ml.models.outliers` | `ml.models.Outliers(limit=3)` | anomaly detection by z-score | (no direct equivalent; see `EllipticEnvelope`) | 2 |
| `ml.models.chances` | `ml.models.Chances()` | naive Bayes (Gaussian for numbers, categorical for text) | `GaussianNB`, `CategoricalNB` | 3 |
| `ml.text.word_counts` | `ml.text.WordCounts()` | multinomial naive Bayes | `MultinomialNB` with `CountVectorizer` | 3 |
| `ml.models.forest` | `ml.models.Forest(trees=50)` | random forest | `RandomForestClassifier`, `RandomForestRegressor` | 3 |
| `ml.models.boost` | `ml.models.Boost(rounds=50)` | AdaBoost (SAMME) with decision stumps | `AdaBoostClassifier` | 3 |
| `ml.weights` | `ml.Weights(rounds=100)` | perceptron | `Perceptron` | 4 |
| `ml.line` | `ml.Line(shrink=0)` | linear regression (least squares); ridge with `shrink` | `LinearRegression`, `Ridge(alpha=shrink)` | 4 |
| `ml.models.odds` | `ml.models.Odds(shrink=1)` | logistic regression (L2) | `LogisticRegression(C=1/shrink)` | 4 |
| `ml.models.main_directions` | `ml.models.MainDirections(count=2)` | principal component analysis | `PCA` | 4 |
| `ml.models.chain` | `ml.models.Chain(steps, model)` | pipeline | `Pipeline`, `make_pipeline` | 2 |

Every model has `decide(record)` (scikit-learn: `predict`), `decide_all(rows)`, and `reasons(record)`. Models that choose between answers also have `chances(record)` (scikit-learn: `predict_proba`). Class-style models have `learn(rows, goal)` (scikit-learn: `fit`).

## Data steps and checks

| ml-BASIC | Standard name | scikit-learn |
| --- | --- | --- |
| `ml.split(rows, keep_aside=0.2)` | train/test split | `train_test_split` |
| `ml.split(..., even_by="answer")` | stratified split | `train_test_split(stratify=...)` |
| `ml.split(..., by="customer")` | group split | `GroupShuffleSplit` |
| `ml.split(..., by_time="date")` | time-based split | `TimeSeriesSplit` (last fold) |
| `ml.data.folds` | k-fold splits | `KFold` |
| `ml.scale(how="range")` | min-max scaling | `MinMaxScaler` |
| `ml.scale(how="spread")` | standardisation (z-score) | `StandardScaler` |
| `ml.data.fill_gaps` | imputation (mean / most frequent) | `SimpleImputer` |
| `ml.data.to_numbers` | one-hot encoding | `OneHotEncoder` |
| `ml.data.Powers`, `ml.data.powers` | polynomial features | `PolynomialFeatures` |
| `ml.data.counts` | value counts | `pandas.Series.value_counts` |
| `ml.data.together` | correlation matrix | `numpy.corrcoef`, `pandas.DataFrame.corr` |
| `ml.check` | accuracy, confusion matrix, precision and recall; MAE, RMSE, R² | `accuracy_score`, `confusion_matrix`, `classification_report`, `mean_absolute_error`, `r2_score` |
| `ml.checks.cross_check` | cross-validation | `cross_val_score` |
| `ml.checks.try_settings` | grid search | `GridSearchCV` |
| `ml.checks.random_settings` | random search | `RandomizedSearchCV` |
| `ml.checks.learning_curve` | learning curve | `learning_curve` |
| `ml.checks.setting_curve` | validation curve (bias-variance) | `validation_curve` |
| `ml.checks.thresholds` | precision and recall at decision thresholds | `precision_recall_curve` |
| `ml.checks.ranking` | area under the ROC curve | `roc_auc_score` |
| likely range in `ml.check` | bootstrap confidence interval (90%) | (no direct equivalent) |
| `ml.checks.better` | paired bootstrap comparison of two models | (no direct equivalent) |
| `ml.checks.mistakes_by` | error analysis by group | (no direct equivalent) |
| `ml.checks.pick_columns` | forward stepwise feature selection | `SequentialFeatureSelector(direction="forward")` |
| `ml.explain.importance` | permutation importance | `permutation_importance` |
| `ml.text.word_weights` | tf-idf | `TfidfVectorizer` |
| `ml.text.similar_texts` | cosine similarity search | `TfidfVectorizer` + `cosine_similarity` |
| `ml.ratings.suggest`, `similar_users`, `similar_items` | user-based and item-based collaborative filtering (Pearson correlation) | (not in scikit-learn) |
| `ml.charts` | text charts: bar chart, histogram, scatter plot, line chart | matplotlib |
| `ml.checks.unfamiliar` | out-of-range and unseen-category check (a simple data-shift check) | (no direct equivalent) |
| `ml.use.card` | model card | (not in scikit-learn) |
| `ml.data.labelled` | building a labelled dataset from examples sorted under labels | (no direct equivalent) |
| `ml.images.apply_kernel` | 2-D convolution with a kernel, without flipping it, as in convolutional networks (cross-correlation) | `scipy.ndimage.correlate(mode="nearest")`, `cv2.filter2D` |
| `ml.text.normalise` | text normalisation: lower case, punctuation and stop-word removal, optional stemming | `CountVectorizer(stop_words=...)`; stemming in NLTK |
| `ml.text.shorten` | suffix-stripping stemmer (much simpler than Porter) | NLTK `PorterStemmer` |
| `ml.text.word_table` | bag of words (document-term matrix); `weights=True` gives tf-idf with log10 idf, as in school textbooks | `CountVectorizer`, `TfidfVectorizer` (smoothed, natural log) |
| `ml.teach.cycle` | the AI project cycle (problem scoping to deployment) | (not in scikit-learn) |
| `ml.checks.next_step` | diagnosing underfitting, overfitting and the need for more data on a validation set | `learning_curve` (the advice is not in scikit-learn) |
| `ml.checks.surprise` | cross-entropy (log loss), in bits; `.nats` in natural logarithms | `log_loss` |
| `ml.images.pool` | max pooling or average pooling | `torch.nn.MaxPool2d`, `AvgPool2d` |
| `ml.images.shift` | translation, for dataset augmentation | `scipy.ndimage.shift`; Keras `RandomTranslation` |

## Words used in messages

| ml-BASIC says | Usually called |
| --- | --- |
| practice records | training set |
| check set (inside `next_step`) | validation set |
| exam records | test set |
| answer column | target, label |
| input columns | features |
| mistakes table | confusion matrix |
| "right N of M times it said X" | precision |
| "found N of M real X" | recall |
| balance | F1 score (the harmonic mean of precision and recall) |
| surprise | cross-entropy, log loss |
| memorising | overfitting (high variance) |
| common words | stop words |
| average miss | mean absolute error |
| typical miss | root mean squared error |
| explains N% of the variation | R² (coefficient of determination) |
| likely N% to M% on new records like these | 90% bootstrap confidence interval |
| too simple / too complex | underfitting / overfitting (bias and variance) |
| cut-off | decision threshold |
| spread | standard deviation |
