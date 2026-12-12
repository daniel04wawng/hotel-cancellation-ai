import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from lusa import model
from lusa.config import RESULTS_DIR, SEED
from lusa.data import CATEGORICAL, LEAKY, NUMERIC, load_bookings


def main():
    df = load_bookings()
    df["reservation_status_date"] = (df["resolved_date"] - df["arrival_date"]).dt.days
    for col in ("reservation_status", "assigned_room_type", "country"):
        df[col] = df[col].fillna("unknown").astype(str)
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["is_canceled"])
    leaky_cat = ["reservation_status", "assigned_room_type", "country"]
    leaky_num = [c for c in LEAKY if c not in leaky_cat]
    rows = []
    for label, numeric, categorical in [
        ("Without the 7 leaky columns", NUMERIC, CATEGORICAL),
        ("With the 7 leaky columns", NUMERIC + leaky_num, CATEGORICAL + leaky_cat),
    ]:
        pipe = Pipeline([("prep", ColumnTransformer([
            ("num", "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False),
             categorical)])),
            ("clf", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=SEED))])
        pipe.fit(train[numeric + categorical], train["is_canceled"])
        probs = pipe.predict_proba(test[numeric + categorical])[:, 1]
        scores = model.evaluate(test, probs, nightly=False)
        rows.append({"setup": label, "auc": round(scores["auc"], 4), "brier": round(scores["brier"], 4)})
        print(f"{label}: AUC {scores['auc']:.4f}, Brier {scores['brier']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "leakage_check.csv", index=False)


if __name__ == "__main__":
    main()
