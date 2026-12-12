from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from lusa import model
from lusa.config import ALERT_WINDOW_DAYS, DATA_TODAY, EUR_TO_CAD, HORIZON_NIGHTS, MAX_ALERTS
from lusa.data import add_trend_features, at_booking, snapshot

AGENCY_MIN_ROOMS = 3


@dataclass
class Simulation:
    today: date
    shift: timedelta
    history: pd.DataFrame
    book: pd.DataFrame
    alerts: list[dict]


def calendar_shift(today: date) -> tuple[date, timedelta]:
    data_today = DATA_TODAY + timedelta(days=(today - DATA_TODAY).days % 7)
    return data_today, today - data_today


def _guests(row) -> str:
    kids = int(row["children"]) + int(row["babies"])
    adults = f"{int(row['adults'])} adult" + ("s" if row["adults"] != 1 else "")
    return adults + (f", {kids} child" + ("ren" if kids > 1 else "") if kids else "")


def _book_rows(frame: pd.DataFrame, shift: timedelta, status: str) -> pd.DataFrame:
    return pd.DataFrame({
        "booking_id": frame["booking_id"].astype(int),
        "hotel": frame["hotel"],
        "arrival_date": (frame["arrival_date"] + shift).dt.date.astype(str),
        "nights": frame["nights"].astype(int),
        "room_type": frame["reserved_room_type"],
        "guests": frame.apply(_guests, axis=1),
        "adults": frame["adults"].astype(int),
        "meal": frame["meal"],
        "segment": frame["market_segment"],
        "channel": frame["distribution_channel"],
        "agent": frame["agent"],
        "deposit": frame["deposit_type"].map(lambda d: "None" if d == "No Deposit" else "Paid"),
        "customer_type": frame["customer_type"],
        "special_requests": frame["total_of_special_requests"].astype(int),
        "previous_cancellations": frame["previous_cancellations"].astype(int),
        "adr": (frame["adr"] * EUR_TO_CAD).round(2),
        "lead_time": frame["lead_time"].astype(int),
        "booked_date": (frame["booked_date"] + shift).dt.date.astype(str),
        "cancel_prob": frame["cancel_prob"].round(4),
        "status": status,
    })


def _score(bundle, rows, history):
    rows = add_trend_features(rows, history=history, asof="asof_date")
    return rows.assign(cancel_prob=model.predict(bundle, rows) if len(rows) else [])


def _events(incoming: pd.DataFrame) -> list[pd.DataFrame]:
    keys = ["hotel", "agent", "booked_date", "arrival_date"]
    events = [group for _, group in incoming.groupby(keys, sort=False)]
    bundles = [e for e in events if _kind(e) != "guest"]
    guests = sorted((e for e in events if _kind(e) == "guest"), key=lambda g: g["booked_date"].iloc[0])
    chosen = bundles + guests[:max(MAX_ALERTS - len(bundles), 0)]
    return sorted(chosen, key=lambda g: (g["booked_date"].iloc[0], int(g["booking_id"].iloc[0])))[:MAX_ALERTS]


def _kind(rows: pd.DataFrame) -> str:
    if (rows["market_segment"] == "Groups").any() and len(rows) >= AGENCY_MIN_ROOMS:
        return "group"
    if rows["agent"].iloc[0] != "none" and len(rows) >= AGENCY_MIN_ROOMS:
        return "agency"
    return "guest"


def _alert(rows: pd.DataFrame, shift: timedelta, number: int) -> dict:
    first = rows.iloc[0]
    kind = _kind(rows)
    book = _book_rows(rows, shift, "Confirmed")
    return {
        "alert_id": number,
        "kind": kind,
        "hotel": first["hotel"],
        "arrival_date": book["arrival_date"].iloc[0],
        "nights": int(rows["nights"].max()),
        "rooms": len(rows),
        "agent": first["agent"],
        "channel": first["distribution_channel"],
        "deposit": book["deposit"].iloc[0],
        "guests": book["guests"].iloc[0],
        "received": book["booked_date"].iloc[0],
        "avg_prob": float(rows["cancel_prob"].mean()),
        "expected_cancellations": float(rows["cancel_prob"].sum()),
        "bookings": book,
    }


def build(bundle: dict, df: pd.DataFrame, today: date) -> Simulation:
    data_today, shift = calendar_shift(today)
    now = pd.Timestamp(data_today)
    horizon_end = now + pd.Timedelta(days=HORIZON_NIGHTS)
    known = df[df["resolved_date"] < now]

    in_house = df[(df["arrival_date"] < now) & (df["arrival_date"] + pd.to_timedelta(df["nights"], unit="D") > now)
                  & (df["is_canceled"] == 0)]
    upcoming = snapshot(df, data_today, HORIZON_NIGHTS)
    incoming = at_booking(df[(df["booked_date"] >= now) & (df["booked_date"] < now + pd.Timedelta(days=ALERT_WINDOW_DAYS))
                             & (df["arrival_date"] < horizon_end)])

    upcoming = _score(bundle, upcoming, known)
    incoming = _score(bundle, incoming, known)
    book = pd.concat([_book_rows(in_house.assign(cancel_prob=0.0), shift, "Checked in"),
                      _book_rows(upcoming, shift, "Confirmed")], ignore_index=True)

    history = pd.DataFrame({
        "booking_id": known["booking_id"].astype(int),
        "hotel": known["hotel"],
        "arrival_date": (known["arrival_date"] + shift).dt.date.astype(str),
        "resolved_date": (known["resolved_date"] + shift).dt.date.astype(str),
        "nights": known["nights"].astype(int),
        "segment": known["market_segment"],
        "channel": known["distribution_channel"],
        "agent": known["agent"],
        "deposit": known["deposit_type"],
        "adr": (known["adr"] * EUR_TO_CAD).round(2),
        "is_canceled": known["is_canceled"].astype(int),
    })

    alerts = [_alert(rows, shift, i + 1) for i, rows in enumerate(_events(incoming))]
    return Simulation(today=today, shift=shift, history=history, book=book, alerts=alerts)
