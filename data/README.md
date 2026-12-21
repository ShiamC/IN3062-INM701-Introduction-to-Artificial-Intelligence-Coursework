# Data — Predict Students' Dropout and Academic Success

Prepared by Rusee Jeyaraj. Exploration and all the checks behind this page are in
`data_exploration.ipynb` (top folder of the repo).

## Source

- UCI Machine Learning Repository, dataset 697:
  https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (2021).
  *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5MC89
- Licence: CC BY 4.0 (free to use if cited).
- 4,424 students at the Polytechnic Institute of Portalegre, Portugal (enrolled 2008/09 – 2018/19),
  36 features, 3 classes.

## Files

| File | What it is |
|---|---|
| `data/raw/data.csv` | Original UCI file, unchanged. Separated by `;` not `,`. |
| `data/processed/train.csv` | 3,539 students (80%) — use for training and cross-validation |
| `data/processed/test.csv` | 885 students (20%) — **held out, only use at the very end** |
| `preprocessing.py` (top folder) | All loading/cleaning code; rebuild the processed files with `python preprocessing.py` |
| `figures/` (top folder) | Figures 1–5 from the exploration notebook, for the report |

## Shared settings (please don't change without telling the group)

- Labels: **Dropout = 0, Enrolled = 1, Graduate = 2** (`CLASS_NAMES` gives the names in this order).
- Split: stratified 80/20, `random_state=42`. Class proportions are the same in both files
  (32% Dropout, 18% Enrolled, 50% Graduate).
- Tuning: stratified 5-fold CV on the training file — `get_cv()`.
- Main metrics: macro-F1 and per-class recall (especially Dropout), plus confusion matrices.
  Accuracy alone is misleading because of the class imbalance.

## What was done to the data

1. **Column names tidied:** a stray tab removed from "Daytime/evening attendance" and
   "Nacionality" corrected to "Nationality". No values changed.
2. **Checked:** no missing values, no duplicate rows, no impossible values
   (e.g. more units passed than enrolled).
3. **Misleading zeros found and flagged:**
   - A semester grade of 0 means *no units passed*, not a score of zero
     (grade is 0 exactly when approved units = 0; real grades run from about 10 to 19).
   - 180 students have 0 units enrolled in both semesters, all on course 171
     (Animation and Multimedia Design) — most likely missing records for that course.
   - These rows were **kept** and five columns were added:

   | Column | Meaning |
   |---|---|
   | `no_curricular_data` | 1 if 0 units enrolled in both semesters |
   | `sem1_none_passed`, `sem2_none_passed` | 1 if 0 units passed that semester |
   | `sem1_approval_rate`, `sem2_approval_rate` | units passed ÷ units enrolled (0 if none enrolled) |

4. **Target** text labels converted to 0/1/2.
5. **Encoding and scaling** are *not* baked into the CSV files. They are done by
   `get_preprocessor()`, which must be fitted on training data only:

| `get_preprocessor(...)` | Category columns (Course, Nationality, parents' jobs, ...) | 0/1 columns | Numeric columns |
|---|---|---|---|
| `"tree"` (DT, RF) | integer codes kept (`one_hot=True` to one-hot instead) | unchanged | unchanged |
| `"nn"` (Neural Network) | one-hot; codes with < 20 training rows merged into one "infrequent" column | unchanged | standardised (mean 0, SD 1) |

## Baselines to beat (5-fold CV on the training set)

| Baseline | Accuracy | Macro-F1 | Dropout recall |
|---|---|---|---|
| Always predict Graduate | 0.499 | 0.222 | 0.000 |
| Random guess in class proportions | 0.392 | 0.338 | 0.347 |

## How to use it

Put your notebook in the **top folder** of the repo (next to `preprocessing.py`).
If your notebook is in a subfolder, add this first:

```python
import sys
sys.path.insert(0, "..")
```

Needs scikit-learn 1.2 or newer (Anaconda's is fine). Tested with scikit-learn 1.5 and 1.9,
pandas 2.2 and 3.0, TensorFlow 2.22.

### Decision Tree / Random Forest (Luka, Shiam)

```python
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_validate
from preprocessing import load_data, get_preprocessor, get_cv, CLASS_NAMES

X_train, X_test, y_train, y_test = load_data()

model = Pipeline([
    ("prep", get_preprocessor("tree")),
    ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
])
scores = cross_validate(model, X_train, y_train, cv=get_cv(),
                        scoring=["accuracy", "f1_macro"])
print(scores["test_f1_macro"].mean())
```

For tuning, put the same `model` and `cv=get_cv()` into `GridSearchCV`; parameter names
start with `clf__`, e.g. `{"clf__max_depth": [3, 5, 8, None]}`.

### Neural Network — Keras (Khalid)

```python
import numpy as np
import tensorflow as tf
from preprocessing import load_data, get_preprocessor, get_cv, get_class_weights

X_train, X_test, y_train, y_test = load_data()

# Validate with the shared CV folds; the preprocessor is fitted on each training fold only
for fold, (tr_idx, va_idx) in enumerate(get_cv().split(X_train, y_train)):
    prep = get_preprocessor("nn")
    X_tr = prep.fit_transform(X_train.iloc[tr_idx]).to_numpy("float32")
    X_va = prep.transform(X_train.iloc[va_idx]).to_numpy("float32")
    y_tr, y_va = y_train.iloc[tr_idx].to_numpy(), y_train.iloc[va_idx].to_numpy()

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(X_tr.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax"),   # 3 classes
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(X_tr, y_tr, epochs=50, batch_size=32, verbose=0,
              validation_data=(X_va, y_va),
              class_weight=get_class_weights(y_tr))
```

Labels are integers 0/1/2, so use `sparse_categorical_crossentropy`. TensorFlow is not part
of Anaconda — install it with `pip install tensorflow` in the Anaconda environment.
Avoid Keras's `validation_split=`: it takes the last 20% of rows without stratifying.

### Final test (everyone, at the end only)

```python
model.fit(X_train, y_train)                     # sklearn pipeline: fit on all training data
y_pred = model.predict(X_test)
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=CLASS_NAMES)
```

### Options worth comparing in the report

- `load_data(engineered=False)` with `get_preprocessor(..., engineered=False)` — results without the five added columns.
- `get_preprocessor("tree", one_hot=True)` — one-hot category columns for the trees.
