from datetime import date, timedelta

import numpy as np
import pandas as pd

from lusa.config import DATA_CSV

LEAKY = [
    "reservation_status", "reservation_status_date", "assigned_room_type",
    "booking_changes", "days_in_waiting_list", "country", "required_car_parking_spaces",
]

NUMERIC = [
    "lead_time", "arrival_month", "arrival_date_week_number",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
    "babies", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "adr", "total_of_special_requests", "has_company",
]
CATEGORICAL = [
    "hotel", "meal", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type", "agent",
]

SNAPSHOT = ["days_to_arrival", "days_since_booked"]
WINDOWS = {"1m": 30, "3m": 91, "6m": 182, "12m": 365}
TREND = [f"{scope}_rate_{w}" for scope in ("all", "hotel", "agent") for w in WINDOWS]
SMOOTHING = 20
NO_HISTORY_RATE = 0.37

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}


def load_bookings(path=DATA_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["arrival_month"] = df["arrival_date_month"].map(MONTHS)
    df["arrival_date"] = pd.to_datetime(dict(
        year=df["arrival_date_year"], month=df["arrival_month"], day=df["arrival_date_day_of_month"]))
    df["booked_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    df["resolved_date"] = pd.to_datetime(df["reservation_status_date"])
    df["agent"] = df["agent"].fillna(0).astype(int).astype(str).replace("0", "none")
    df["has_company"] = df["company"].notna().astype(int)
    df["children"] = df["children"].fillna(0).astype(int)
    df["nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["booking_id"] = df.index + 10001
    return df


def _counts_before(resolved_days, cancelled, query_days, window):
    order = np.argsort(resolved_days)
    resolved = resolved_days[order]
    cum = np.concatenate([[0], np.cumsum(cancelled[order])])
    hi = np.searchsorted(resolved, query_days, side="left")
    lo = np.searchsorted(resolved, query_days - window, side="left")
    return hi - lo, cum[hi] - cum[lo]


def _days(series) -> np.ndarray:
    return pd.to_datetime(series).values.astype("datetime64[D]").astype(np.int64)


def add_trend_features(df: pd.DataFrame, history: pd.DataFrame | None = None,
                       asof: str = "booked_date") -> pd.DataFrame:
    out = df.copy()
    history = df if history is None else history
    query = _days(out[asof])
    resolved = _days(history["resolved_date"])
    cancelled = history["is_canceled"].to_numpy()

    for name, window in WINDOWS.items():
        n, k = _counts_before(resolved, cancelled, query, window)
        overall = np.where(n > 0, k / np.maximum(n, 1), NO_HISTORY_RATE)
        out[f"all_rate_{name}"] = overall
        for scope in ("hotel", "agent"):
            rate = np.empty(len(out))
            hist_groups = history.groupby(scope).indices
            for key, rows in out.groupby(scope).indices.items():
                hist_rows = hist_groups.get(key, np.array([], dtype=int))
                gn, gk = _counts_before(resolved[hist_rows], cancelled[hist_rows], query[rows], window)
                rate[rows] = (gk + SMOOTHING * overall[rows]) / (gn + SMOOTHING)
            out[f"{scope}_rate_{name}"] = rate
    return out


def snapshot(df: pd.DataFrame, asof: date, days_ahead: int) -> pd.DataFrame:
    now = pd.Timestamp(asof)
    active = df[(df["booked_date"] < now) & (df["arrival_date"] >= now)
                & (df["arrival_date"] < now + pd.Timedelta(days=days_ahead))
                & ~((df["is_canceled"] == 1) & (df["resolved_date"] < now))]
    return active.assign(asof_date=now,
                         days_to_arrival=(active["arrival_date"] - now).dt.days,
                         days_since_booked=(now - active["booked_date"]).dt.days)


def at_booking(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(asof_date=df["booked_date"], days_to_arrival=df["lead_time"], days_since_booked=0)


def training_rows(df: pd.DataFrame, cutoff: date, every_days: int = 7, days_ahead: int = 90) -> pd.DataFrame:
    done = df[df["arrival_date"] < pd.Timestamp(cutoff)]
    start = df["arrival_date"].min().date() + timedelta(days=30)
    days = [start + timedelta(days=d) for d in range(0, (cutoff - start).days, every_days)]
    frames = [at_booking(done)] + [snapshot(done, d, days_ahead) for d in days]
    return add_trend_features(pd.concat(frames, ignore_index=True), history=df, asof="asof_date")
