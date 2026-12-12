from datetime import date, timedelta

import pandas as pd
from sklearn.inspection import permutation_importance

from lusa import model
from lusa.config import ALERT_WINDOW_DAYS, DATA_TODAY, HORIZON_NIGHTS, RESULTS_DIR
from lusa.data import add_trend_features, at_booking, load_bookings, snapshot

BOOK_DATES = [date(2017, 6, 1), date(2017, 7, 1), date(2017, 8, 1)]


def score(bundle, rows, history):
    rows = add_trend_features(rows, history=history, asof="asof_date")
    return rows.assign(p=model.predict(bundle, rows))


def nightly_error(rows, column):
    nights = rows.groupby(["hotel", "arrival_date"]).agg(actual=("is_canceled", "sum"), predicted=(column, "sum"))
    return float((nights["actual"] - nights["predicted"]).abs().mean())


def booking_day_only_model(df, cutoff):
    done = df[df["arrival_date"] < pd.Timestamp(cutoff)]
    rows = add_trend_features(at_booking(done), history=df, asof="asof_date")
    numeric, categorical = model.features(model.SHIPPED_USES_TREND, use_snapshot=True)
    pipe = model.candidates(model.SHIPPED_USES_TREND, use_snapshot=True)[model.SHIPPED_MODEL]
    pipe.fit(rows[numeric + categorical], rows["is_canceled"])
    return {"pipeline": pipe, "features": numeric + categorical}


def main():
    df = load_bookings()
    shipped = model.load()
    print(f"Shipped model trained on arrivals before {shipped['trained_until']}", flush=True)
    books, first_book = [], None
    for d in BOOK_DATES:
        now = pd.Timestamp(d)
        known = df[df["resolved_date"] < now]
        flat = known.groupby("hotel")["is_canceled"].mean()
        book = score(shipped, snapshot(df, d, HORIZON_NIGHTS), known)
        book["flat"] = book["hotel"].map(flat)
        incoming = df[(df["booked_date"] >= now) & (df["booked_date"] < now + timedelta(days=ALERT_WINDOW_DAYS))
                      & (df["arrival_date"] < now + timedelta(days=HORIZON_NIGHTS))]
        incoming = score(shipped, at_booking(incoming), known)
        row = {"book_date": str(d), "bookings_on_book": len(book),
               "predicted_cancel_rate": round(book["p"].mean(), 3),
               "actual_cancel_rate": round(book["is_canceled"].mean(), 3),
               "model_rooms_missed_per_night": round(nightly_error(book, "p"), 2),
               "flat_rate_rooms_missed_per_night": round(nightly_error(book, "flat"), 2),
               "new_requests": len(incoming),
               "new_requests_predicted_rate": round(incoming["p"].mean(), 3),
               "new_requests_actual_rate": round(incoming["is_canceled"].mean(), 3)}
        books.append(row)
        print(row, flush=True)
        if first_book is None:
            first_book = book
    books = pd.DataFrame(books)
    books.to_csv(RESULTS_DIR / "holdout_books.csv", index=False)

    old = booking_day_only_model(df, DATA_TODAY)
    old_rate = model.predict(old, first_book).mean()
    pd.DataFrame([
        {"training_rows": "Booking-day rows only (earlier version)", "predicted_cancel_rate": round(old_rate, 3),
         "actual_cancel_rate": round(first_book["is_canceled"].mean(), 3)},
        {"training_rows": "Booking-day rows + weekly snapshots (shipped)",
         "predicted_cancel_rate": round(first_book["p"].mean(), 3),
         "actual_cancel_rate": round(first_book["is_canceled"].mean(), 3)},
    ]).to_csv(RESULTS_DIR / "holdout_training_rows.csv", index=False)
    print(f"Booking-day-only model on the {BOOK_DATES[0]} book: {old_rate:.3f}", flush=True)

    imp = permutation_importance(shipped["pipeline"], first_book[shipped["features"]], first_book["is_canceled"],
                                 scoring="neg_brier_score", n_repeats=3, random_state=0, n_jobs=-1)
    drivers = (pd.DataFrame({"feature": shipped["features"], "brier_increase": imp.importances_mean})
               .sort_values("brier_increase", ascending=False))
    drivers.to_csv(RESULTS_DIR / "holdout_top_drivers.csv", index=False)
    print(drivers.head(8).to_string(index=False))
    summary = books[["predicted_cancel_rate", "actual_cancel_rate", "model_rooms_missed_per_night",
                     "flat_rate_rooms_missed_per_night"]].mean().round(3)
    print("Mean over books:", summary.to_dict())


if __name__ == "__main__":
    main()
