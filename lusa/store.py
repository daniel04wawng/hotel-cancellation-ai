import json
import re
import sqlite3
from datetime import date, datetime, timedelta

import pandas as pd

from lusa.config import CAPACITY, MAX_QUERY_ROWS, MIN_GROUP
from lusa.simulation import Simulation

SUMMARY_TABLES = {"nights", "agent_rules"}
DESK_TABLES = {
    "revenue": {"bookings", "nights"},
    "sales": {"bookings", "history", "agent_rules"},
}
ALLOWED_FUNCTIONS = {
    "count", "sum", "avg", "min", "max", "round", "lower", "upper", "coalesce", "nullif",
    "abs", "strftime", "date", "julianday", "substr", "cast",
}


class Store:
    def __init__(self, sim: Simulation):
        self.today = sim.today
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        sim.book.to_sql("bookings", self.db, index=False)
        sim.history.to_sql("history", self.db, index=False)
        self.db.executescript("""
            CREATE TABLE overbooking (hotel TEXT, night TEXT, extra_rooms INTEGER, PRIMARY KEY (hotel, night));
            CREATE TABLE agent_rules (agent TEXT PRIMARY KEY, deposit_required INTEGER, set_on TEXT);
            CREATE TABLE actions (id INTEGER PRIMARY KEY, at TEXT, desk TEXT, kind TEXT, title TEXT,
                                  detail TEXT, undo TEXT, undone INTEGER DEFAULT 0);
        """)
        self._refresh_nights()

    def read(self, sql: str, params=()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.db, params=params)

    def write(self, sql: str, params=()):
        self.db.execute(sql, params)

    def commit(self):
        self.db.commit()
        self._refresh_nights()

    def _refresh_nights(self):
        book = self.read("SELECT hotel, arrival_date, nights, cancel_prob, status FROM bookings "
                         "WHERE status != 'Cancelled'")
        extra = self.read("SELECT hotel, night, extra_rooms FROM overbooking")
        rows = []
        start = pd.Timestamp(self.today)
        for hotel, rooms in CAPACITY.items():
            mine = book[book["hotel"] == hotel]
            arrive = pd.to_datetime(mine["arrival_date"])
            depart = arrive + pd.to_timedelta(mine["nights"].clip(lower=1), unit="D")
            for offset in range(60):
                night = start + pd.Timedelta(days=offset)
                staying = mine[(arrive <= night) & (depart > night)]
                booked = len(staying)
                expected_cancel = float(staying["cancel_prob"].sum())
                expected = booked - expected_cancel
                key = night.date().isoformat()
                added = extra[(extra["hotel"] == hotel) & (extra["night"] == key)]["extra_rooms"].sum()
                rows.append({"hotel": hotel, "night": key, "capacity": rooms, "rooms_booked": booked,
                             "expected_cancellations": round(expected_cancel, 1),
                             "expected_occupied": round(expected, 1),
                             "rooms_free": round(rooms - expected, 1),
                             "overbooking_allowed": int(added),
                             "status": night_status(booked, expected, rooms)})
        self.db.execute("DROP TABLE IF EXISTS nights")
        pd.DataFrame(rows).to_sql("nights", self.db, index=False)

    def nights(self, hotel: str | None = None, days: int = 14) -> pd.DataFrame:
        end = (self.today + timedelta(days=days)).isoformat()
        sql, params = "SELECT * FROM nights WHERE night < ?", [end]
        if hotel:
            sql, params = sql + " AND hotel = ?", params + [hotel]
        return self.read(sql + " ORDER BY hotel, night", params)

    def log(self, desk: str, kind: str, title: str, detail: dict, undo: list) -> int:
        cur = self.db.execute(
            "INSERT INTO actions (at, desk, kind, title, detail, undo) VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now().strftime("%H:%M:%S"), desk, kind, title, json.dumps(detail), json.dumps(undo)))
        return cur.lastrowid

    def agent_query(self, sql: str, desk: str) -> list[dict]:
        sql = sql.strip().rstrip(";").strip()
        if len(sql) > 3000 or not re.match(r"(?is)^SELECT\s", sql) or ";" in sql:
            raise ValueError("Mochi may only run one SELECT.")
        tables, touched = DESK_TABLES[desk], set()

        def authorize(action, arg1, arg2, _db, _trigger):
            if action == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ and arg1 in tables:
                touched.add(arg1)
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in ALLOWED_FUNCTIONS:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        self.db.set_authorizer(authorize)
        self.db.set_progress_handler(lambda: 1, 5_000_000)
        try:
            cursor = self.db.execute(sql)
            names = [c[0] for c in cursor.description]
            rows = cursor.fetchmany(MAX_QUERY_ROWS + 1)
        finally:
            self.db.set_authorizer(None)
            self.db.set_progress_handler(None, 0)
        if len(rows) > MAX_QUERY_ROWS:
            raise ValueError("Too many groups; ask a narrower question.")
        if touched <= SUMMARY_TABLES:
            return [dict(zip(names, r)) for r in rows]
        if "n" not in names or not re.search(r"(?i)\bCOUNT\s*\(", sql):
            raise ValueError("Questions about bookings must count them as n.")
        i = names.index("n")
        return [dict(zip(names, r)) for r in rows if isinstance(r[i], (int, float)) and r[i] >= MIN_GROUP]


def night_status(booked: int, expected_occupied: float, capacity: int) -> str:
    if booked > capacity:
        return "Overbooked"
    if expected_occupied >= capacity * 0.97:
        return "Sold out"
    if expected_occupied >= capacity * 0.9:
        return "Filling up"
    return "Open"


def describe_day(night: str) -> str:
    return date.fromisoformat(night).strftime("%a %d %b").replace(" 0", " ")
