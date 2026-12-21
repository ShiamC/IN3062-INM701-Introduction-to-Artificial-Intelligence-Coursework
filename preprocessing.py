"""
preprocessing.py
================
Shared data preparation for the IN3062 coursework.

Dataset: "Predict Students' Dropout and Academic Success"
         UCI Machine Learning Repository, dataset 697 (CC BY 4.0)
         https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
         Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (2021).

Author of this file: Rusee Jeyaraj

Everyone in the group imports from this file, so that all three models
(Decision Tree, Random Forest, Neural Network) use exactly the same
cleaned data, the same train/test split and the same label mapping.

Quick start (from a notebook in the repo's top folder):

    from preprocessing import load_data, get_preprocessor, get_cv, CLASS_NAMES
    X_train, X_test, y_train, y_test = load_data()

    # Decision Tree / Random Forest
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier
    model = Pipeline([("prep", get_preprocessor("tree")),
                      ("clf", DecisionTreeClassifier(random_state=42))])

    # Neural Network (Keras) - fit the preprocessor on TRAINING data only
    prep = get_preprocessor("nn")
    X_train_nn = prep.fit_transform(X_train)
    X_test_nn = prep.transform(X_test)

Run this file directly (python preprocessing.py) to rebuild
data/processed/train.csv and data/processed/test.csv from data/raw/data.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# ---------------------------------------------------------------------------
# Settings shared by the whole group - please don't change these without
# telling everyone, or our results stop being comparable.
# ---------------------------------------------------------------------------
RANDOM_STATE = 42          # used for the split and the CV folds
TEST_SIZE = 0.20           # 80% train / 20% held-out test
N_FOLDS = 5                # stratified 5-fold CV on the training set

# Label mapping (same order as CLASS_NAMES)
TARGET_COL = "Target"
TARGET_MAP = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]

# File locations, worked out from where this file lives so they work
# whichever folder a notebook is run from.
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"

# ---------------------------------------------------------------------------
# Column groups
# ---------------------------------------------------------------------------
# Nominal (category) columns: stored as integer codes in the raw file, but
# the numbers are labels, not amounts (e.g. Course 9500 is not "bigger" than
# Course 171). The neural network gets these one-hot encoded.
NOMINAL_COLS = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nationality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

# Yes/no columns, already 0/1 - left as they are.
BINARY_COLS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

# Real numbers / counts. "Application order" (0 = first choice ... 9) is an
# ordered rank, so it is treated as numeric.
NUMERIC_COLS = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

# Columns created by add_engineered_features() (see that function).
ENGINEERED_BINARY_COLS = [
    "no_curricular_data",
    "sem1_none_passed",
    "sem2_none_passed",
]
ENGINEERED_NUMERIC_COLS = [
    "sem1_approval_rate",
    "sem2_approval_rate",
]
ENGINEERED_COLS = ENGINEERED_BINARY_COLS + ENGINEERED_NUMERIC_COLS

# Readable names for the Course codes (from the UCI dataset documentation),
# handy for plots and for the report.
COURSE_NAMES = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------
def load_raw(path=RAW_PATH):
    """Read the original UCI file and tidy the column names.

    The raw file is separated by semicolons (not commas), one header has a
    stray tab at the end ("Daytime/evening attendance\\t") and "Nationality"
    is misspelt "Nacionality". The data values themselves are not changed.
    """
    df = pd.read_csv(path, sep=";")
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"Nacionality": "Nationality"})
    return df


def add_engineered_features(df):
    """Add five extra columns that describe first-year progress.

    Why: in the raw data a semester grade of 0 does NOT mean the student
    scored zero. The grade is the average of the units the student passed,
    so it is 0 exactly when no units were passed (checked: grade == 0 if and
    only if approved == 0). Also, 180 students (all on course 171, Animation
    and Multimedia Design) have 0 units enrolled in both semesters, i.e. no
    first-year academic record at all - most likely a recording gap for that
    course. The flags below let the models tell these cases apart instead of
    treating them as very low grades.

    - no_curricular_data : 1 if 0 units enrolled in both semesters
    - sem1_none_passed   : 1 if 0 units approved in semester 1
    - sem2_none_passed   : 1 if 0 units approved in semester 2
    - sem1_approval_rate : units approved / units enrolled in semester 1
                           (0 when no units were enrolled)
    - sem2_approval_rate : same for semester 2
    """
    df = df.copy()
    enr1 = df["Curricular units 1st sem (enrolled)"]
    enr2 = df["Curricular units 2nd sem (enrolled)"]
    app1 = df["Curricular units 1st sem (approved)"]
    app2 = df["Curricular units 2nd sem (approved)"]

    df["no_curricular_data"] = ((enr1 == 0) & (enr2 == 0)).astype(int)
    df["sem1_none_passed"] = (app1 == 0).astype(int)
    df["sem2_none_passed"] = (app2 == 0).astype(int)
    # np.where avoids dividing by zero when no units were enrolled
    df["sem1_approval_rate"] = np.where(enr1 > 0, app1 / enr1.where(enr1 > 0, 1), 0.0)
    df["sem2_approval_rate"] = np.where(enr2 > 0, app2 / enr2.where(enr2 > 0, 1), 0.0)
    return df


def clean_data(path=RAW_PATH):
    """Load the raw file, add engineered features and encode the target.

    Returns one DataFrame with every feature plus an integer "Target"
    column (Dropout=0, Enrolled=1, Graduate=2).
    """
    df = load_raw(path)
    df = add_engineered_features(df)
    df[TARGET_COL] = df[TARGET_COL].map(TARGET_MAP)
    if df[TARGET_COL].isna().any():
        raise ValueError("Unexpected value in Target column")
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    # keep the column order tidy: original features, engineered, target
    feature_cols = NOMINAL_COLS + BINARY_COLS + NUMERIC_COLS + ENGINEERED_COLS
    original_order = [c for c in df.columns if c in feature_cols and c not in ENGINEERED_COLS]
    return df[original_order + ENGINEERED_COLS + [TARGET_COL]]


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
def make_split(save=True):
    """Make the fixed stratified 80/20 split and (optionally) save it.

    Stratified = the Dropout/Enrolled/Graduate proportions are the same in
    train and test. The split is fixed by RANDOM_STATE, so it is identical
    on every computer. The test set should only be used at the very end.
    """
    df = clean_data()
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df[TARGET_COL],
        random_state=RANDOM_STATE,
    )
    if save:
        TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(TRAIN_PATH, index=False)
        test_df.to_csv(TEST_PATH, index=False)
    return train_df, test_df


def load_data(engineered=True):
    """Load the saved split. Returns X_train, X_test, y_train, y_test.

    engineered=False drops the five engineered columns, e.g. to compare
    a model with and without them.
    """
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    drop_cols = [TARGET_COL] + ([] if engineered else ENGINEERED_COLS)
    X_train = train_df.drop(columns=drop_cols)
    X_test = test_df.drop(columns=drop_cols)
    y_train = train_df[TARGET_COL]
    y_test = test_df[TARGET_COL]
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Model-specific preprocessing
# ---------------------------------------------------------------------------
def get_preprocessor(model_type, one_hot=False, engineered=True, min_frequency=20):
    """Return an (unfitted) scikit-learn ColumnTransformer.

    model_type="tree" (Decision Tree, Random Forest)
        No scaling - trees split on thresholds, so the scale of a column
        makes no difference. Category codes are passed through as they are
        by default; set one_hot=True to one-hot encode them instead (worth
        trying as an experiment).

    model_type="nn" (Neural Network)
        Category columns are one-hot encoded and numeric columns are
        standardised (mean 0, standard deviation 1), which neural networks
        need to train well. 0/1 columns are left as they are.

    engineered: must match what you passed to load_data(). Set it to False
        if you loaded the data with load_data(engineered=False).

    min_frequency: when one-hot encoding, categories seen fewer than this
        many times in the training data are merged into one "infrequent"
        column. Several columns (e.g. Father's occupation, 46 codes) have
        many very rare codes, which would otherwise create lots of nearly
        empty columns. Categories never seen in training are also sent to
        the "infrequent" column instead of causing an error.

    IMPORTANT: fit the preprocessor on training data only (or inside each
    CV fold, which a sklearn Pipeline does automatically). Fitting it on the
    test data leaks information and makes results look better than they are.
    """
    def one_hot_encoder():
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_frequency,
            sparse_output=False,
        )

    nominal = list(NOMINAL_COLS)
    binary = BINARY_COLS + (ENGINEERED_BINARY_COLS if engineered else [])
    numeric = NUMERIC_COLS + (ENGINEERED_NUMERIC_COLS if engineered else [])

    if model_type == "tree":
        nominal_step = one_hot_encoder() if one_hot else "passthrough"
        transformers = [
            ("nominal", nominal_step, nominal),
            ("binary", "passthrough", binary),
            ("numeric", "passthrough", numeric),
        ]
    elif model_type == "nn":
        transformers = [
            ("nominal", one_hot_encoder(), nominal),
            ("binary", "passthrough", binary),
            ("numeric", StandardScaler(), numeric),
        ]
    else:
        raise ValueError('model_type must be "tree" or "nn"')

    prep = ColumnTransformer(transformers, remainder="drop",
                             verbose_feature_names_out=False)
    # Output a DataFrame with column names, so feature importances are readable
    prep.set_output(transform="pandas")
    return prep


# ---------------------------------------------------------------------------
# Helpers for evaluation
# ---------------------------------------------------------------------------
def get_cv():
    """Stratified 5-fold CV splitter with the shared random seed.
    Use it as cv=get_cv() in cross_val_score / GridSearchCV."""
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def get_class_weights(y):
    """Class weights that balance Dropout / Enrolled / Graduate.

    Returns a dict {0: w0, 1: w1, 2: w2}. Pass it as class_weight=... to
    model.fit() in Keras. For sklearn trees/forests you can simply use
    class_weight="balanced", which gives the same weights.
    """
    classes = np.array(sorted(TARGET_MAP.values()))
    weights = compute_class_weight("balanced", classes=classes, y=np.asarray(y))
    return {int(c): float(w) for c, w in zip(classes, weights)}


if __name__ == "__main__":
    train_df, test_df = make_split(save=True)
    print(f"Saved {TRAIN_PATH.relative_to(PROJECT_ROOT)}: {train_df.shape}")
    print(f"Saved {TEST_PATH.relative_to(PROJECT_ROOT)}:  {test_df.shape}")
    print("Train class counts:", train_df[TARGET_COL].value_counts().sort_index().to_dict())
    print("Test class counts: ", test_df[TARGET_COL].value_counts().sort_index().to_dict())
