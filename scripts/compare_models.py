import sys
import time

import pandas as pd
from sklearn.model_selection import train_test_split

from lusa import model
from lusa.config import RESULTS_DIR, SEED
from lusa.data import add_trend_features, load_bookings

TEST_MONTHS = pd.date_range("2017-01-01", "2017-08-01", freq="MS")


def options():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only = next((a.split("=", 1)[1].split(";") for a in sys.argv if a.startswith("--only=")), None)
    return (args[0] if args else "both"), "--trend" in sys.argv, only


def run(train: pd.DataFrame, test: pd.DataFrame, use_trend: bool, only, nightly: bool) -> list[dict]:
    numeric, categorical = model.features(use_trend)
    rows = [{"model": "Flat historical rate (today)", **model.evaluate(test, model.flat_rate(train, test), nightly)}]
    for name, pipe in model.candidates(use_trend).items():
        if only and name not in only:
            continue
        start = time.time()
        pipe.fit(train[numeric + categorical], train["is_canceled"])
        probs = pipe.predict_proba(test[numeric + categorical])[:, 1]
        rows.append({"model": name, **model.evaluate(test, probs, nightly), "seconds": round(time.time() - start, 1)})
        print(f"  {name}: Brier {rows[-1]['brier']:.4f}", flush=True)
    return rows


def random_split(df, use_trend, only, tag):
    print("80/20 random split, stratified on the outcome", flush=True)
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["is_canceled"])
    results = pd.DataFrame(run(train, test, use_trend, only, nightly=False)).sort_values("brier")
    results.to_csv(RESULTS_DIR / f"random_split{tag}.csv", index=False)
    return results


def expanding_window(df, use_trend, only, tag):
    print("Expanding window: train on all arrivals before each month of 2017, test on that month", flush=True)
    folds = []
    for start in TEST_MONTHS:
        end = start + pd.offsets.MonthBegin(1)
        train = df[df["arrival_date"] < start]
        test = df[(df["arrival_date"] >= start) & (df["arrival_date"] < end)]
        print(f" {start:%b %Y}", flush=True)
        folds += [{"month": f"{start:%b %Y}", **r} for r in run(train, test, use_trend, only, nightly=True)]
    folds = pd.DataFrame(folds)
    folds.to_csv(RESULTS_DIR / f"expanding_window_folds{tag}.csv", index=False)
    metrics = ["brier", "auc", "log_loss", "precision@0.5", "recall@0.5", "f1@0.5", "nightly_mae"]
    summary = folds.groupby("model")[metrics].mean()
    wins = folds.loc[folds.groupby("month")["brier"].idxmin(), "model"].value_counts()
    summary["months_best"] = wins.reindex(summary.index).fillna(0).astype(int)
    summary = summary.sort_values("brier").reset_index()
    summary.to_csv(RESULTS_DIR / f"expanding_window{tag}.csv", index=False)
    return summary


def main():
    which, use_trend, only = options()
    RESULTS_DIR.mkdir(exist_ok=True)
    df = load_bookings()
    if use_trend:
        df = add_trend_features(df)
    tag = ("_trend" if use_trend else "") + ("_partial" if only else "")
    pd.set_option("display.width", 200)
    if which in ("both", "random"):
        print(random_split(df, use_trend, only, tag).round(4).to_string(index=False), "\n")
    if which in ("both", "rolling"):
        print(expanding_window(df, use_trend, only, tag).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
