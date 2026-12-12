from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (BaggingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from lusa.config import MODEL_PATH, SEED
from lusa.data import CATEGORICAL, NUMERIC, SNAPSHOT, TREND, training_rows

SHIPPED_MODEL = "Gradient boosting"
SHIPPED_USES_TREND = True


def features(use_trend: bool, use_snapshot: bool = False) -> tuple[list[str], list[str]]:
    return NUMERIC + (TREND if use_trend else []) + (SNAPSHOT if use_snapshot else []), CATEGORICAL


def _prep(numeric, scale):
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)
    return ColumnTransformer([("num", StandardScaler() if scale else "passthrough", numeric),
                              ("cat", cat, CATEGORICAL)])


def _base_models():
    return [("lr", LogisticRegression(max_iter=2000)),
            ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED)),
            ("gb", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=SEED))]


def candidates(use_trend: bool, use_snapshot: bool = False) -> dict[str, Pipeline]:
    numeric, _ = features(use_trend, use_snapshot)
    models = {
        "Logistic regression": (True, LogisticRegression(max_iter=2000)),
        "Decision tree": (False, DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=SEED)),
        "Naive Bayes": (True, GaussianNB()),
        "Random forest": (False, RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                        n_jobs=-1, random_state=SEED)),
        "Gradient boosting": (False, HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                                                    random_state=SEED)),
        "Neural network (MLP)": (True, MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                                     max_iter=200, random_state=SEED)),
        "SVM (linear, calibrated)": (True, CalibratedClassifierCV(LinearSVC(C=1.0), cv=3, method="sigmoid")),
        "Bagging (decision trees)": (False, BaggingClassifier(
            DecisionTreeClassifier(min_samples_leaf=5, random_state=SEED),
            n_estimators=50, n_jobs=-1, random_state=SEED)),
        "Voting (LR + RF + GB)": (True, VotingClassifier(_base_models(), voting="soft")),
        "Stacking (LR + RF + GB)": (True, StackingClassifier(
            _base_models(), final_estimator=LogisticRegression(max_iter=2000), cv=3,
            stack_method="predict_proba")),
    }
    return {name: Pipeline([("prep", _prep(numeric, scale)), ("clf", clf)])
            for name, (scale, clf) in models.items()}


def flat_rate(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return test["hotel"].map(train.groupby("hotel")["is_canceled"].mean()).to_numpy()


def nightly_mae(frame: pd.DataFrame, probs) -> float:
    nights = frame.assign(p=probs).groupby("arrival_date").agg(actual=("is_canceled", "sum"),
                                                              predicted=("p", "sum"))
    return float((nights["actual"] - nights["predicted"]).abs().mean())


def evaluate(frame: pd.DataFrame, probs, nightly=True) -> dict:
    y, flag = frame["is_canceled"], probs >= 0.5
    scores = {
        "brier": brier_score_loss(y, probs),
        "auc": roc_auc_score(y, probs),
        "log_loss": log_loss(y, np.clip(probs, 1e-6, 1 - 1e-6)),
        "precision@0.5": precision_score(y, flag, zero_division=0),
        "recall@0.5": recall_score(y, flag),
        "f1@0.5": f1_score(y, flag),
    }
    if nightly:
        scores["nightly_mae"] = nightly_mae(frame, probs)
    return scores


def train_shipped(df: pd.DataFrame, cutoff: date) -> dict:
    numeric, categorical = features(SHIPPED_USES_TREND, use_snapshot=True)
    rows = training_rows(df, cutoff)
    pipe = candidates(SHIPPED_USES_TREND, use_snapshot=True)[SHIPPED_MODEL]
    pipe.fit(rows[numeric + categorical], rows["is_canceled"])
    return {"pipeline": pipe, "model_name": SHIPPED_MODEL, "use_trend": SHIPPED_USES_TREND,
            "features": numeric + categorical, "trained_until": str(cutoff), "rows": len(rows)}


def save(bundle: dict, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load(path=MODEL_PATH) -> dict:
    return joblib.load(path)


def predict(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    return bundle["pipeline"].predict_proba(frame[bundle["features"]])[:, 1]
