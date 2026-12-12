from dataclasses import dataclass, field
from datetime import date, timedelta

import json

from lusa.config import BULK_CONFIRM_LIMIT, LIKELY
from lusa.store import Store, describe_day

@dataclass
class Proposal:
    kind: str
    title: str
    lines: list[str]
    changes: list[tuple[str, tuple]]
    undo: list[tuple[str, tuple]]
    booking_ids: list[int] = field(default_factory=list)
    alert_id: int | None = None

    @property
    def needs_second_confirm(self) -> bool:
        return len(self.booking_ids) > BULK_CONFIRM_LIMIT


def _rows(store: Store, ids: list[int]):
    marks = ",".join("?" * len(ids))
    return store.read(f"SELECT booking_id, arrival_date, nights, hotel, status FROM bookings "
                      f"WHERE booking_id IN ({marks or '?'})", ids or [-1])


def _status_change(store: Store, kind: str, ids: list[int], new_status: str, verb: str) -> Proposal:
    rows = _rows(store, ids)
    rows = rows[rows["status"].isin(["Confirmed", "Deposit requested", "Reconfirmed"])]
    ids = rows["booking_id"].astype(int).tolist()
    n = len(ids)
    lines = [f"Booking {r.booking_id}: {r.hotel}, {describe_day(r.arrival_date)}, {r.nights} nights"
             for r in rows.head(8).itertuples()]
    if n > 8:
        lines.append(f"and {n - 8} more")
    return Proposal(
        kind=kind,
        title=f"Are you sure you want to {verb} {n} booking{'s' if n != 1 else ''}?",
        lines=lines,
        changes=[("UPDATE bookings SET status = ? WHERE booking_id = ?", (new_status, i)) for i in ids],
        undo=[("UPDATE bookings SET status = ? WHERE booking_id = ?", (r.status, int(r.booking_id)))
              for r in rows.itertuples()],
        booking_ids=ids)


def request_deposit(store, ids):
    return _status_change(store, "request_deposit", ids, "Deposit requested", "request a deposit from")


def mark_reconfirmed(store, ids):
    return _status_change(store, "mark_reconfirmed", ids, "Reconfirmed", "mark as reconfirmed")


def cancel_bookings(store, ids):
    return _status_change(store, "cancel_bookings", ids, "Cancelled", "cancel and release the rooms for")


def accept_request(store: Store, alert: dict, with_deposit: bool) -> Proposal:
    book = alert["bookings"].assign(status="Deposit requested" if with_deposit else "Confirmed")
    cols = list(book.columns)
    insert = f"INSERT INTO bookings ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
    ids = book["booking_id"].astype(int).tolist()
    terms = " with a deposit" if with_deposit else ""
    return Proposal(
        kind="accept_request",
        title=f"Accept request #{alert['alert_id']}{terms}?",
        lines=[f"{alert['rooms']} room{'s' if alert['rooms'] > 1 else ''} at the {alert['hotel']}, "
               f"{describe_day(alert['arrival_date'])} for {alert['nights']} nights",
               f"Chance of cancelling: {alert['avg_prob']:.0%}"],
        changes=[(insert, tuple(_plain(v) for v in row)) for row in book.itertuples(index=False)],
        undo=[("DELETE FROM bookings WHERE booking_id = ?", (i,)) for i in ids],
        booking_ids=ids, alert_id=alert["alert_id"])


def decline_request(alert: dict) -> Proposal:
    return Proposal(kind="decline_request", title=f"Decline request #{alert['alert_id']}?",
                    lines=[f"{alert['rooms']} room{'s' if alert['rooms'] > 1 else ''} at the {alert['hotel']}, "
                           f"{describe_day(alert['arrival_date'])}"],
                    changes=[], undo=[], alert_id=alert["alert_id"])


def set_overbooking(store: Store, hotel: str, night: str, rooms: int) -> Proposal:
    before = store.read("SELECT extra_rooms FROM overbooking WHERE hotel = ? AND night = ?", (hotel, night))
    night_row = store.read("SELECT * FROM nights WHERE hotel = ? AND night = ?", (hotel, night))
    lines = [f"{hotel}, {describe_day(night)}: allow up to {rooms} rooms beyond capacity"]
    if len(night_row):
        r = night_row.iloc[0]
        lines.append(f"Expected cancellations that night: about {r.expected_cancellations:.0f}")
    undo = ([("UPDATE overbooking SET extra_rooms = ? WHERE hotel = ? AND night = ?",
              (int(before.iloc[0, 0]), hotel, night))] if len(before)
            else [("DELETE FROM overbooking WHERE hotel = ? AND night = ?", (hotel, night))])
    return Proposal(kind="set_overbooking", title=f"Set overbooking for {describe_day(night)} to {rooms} rooms?",
                    lines=lines,
                    changes=[("INSERT OR REPLACE INTO overbooking (hotel, night, extra_rooms) VALUES (?, ?, ?)",
                              (hotel, night, int(rooms)))],
                    undo=undo)


def agent_deposit_rule(store: Store, agent: str, required: bool) -> Proposal:
    before = store.read("SELECT deposit_required FROM agent_rules WHERE agent = ?", (agent,))
    undo = ([("UPDATE agent_rules SET deposit_required = ? WHERE agent = ?", (int(before.iloc[0, 0]), agent))]
            if len(before) else [("DELETE FROM agent_rules WHERE agent = ?", (agent,))])
    verb = "Require" if required else "Stop requiring"
    return Proposal(kind="agent_deposit_rule", title=f"{verb} a deposit on agent {agent}'s new bookings?",
                    lines=[f"Applies to new requests from agent {agent} from today"],
                    changes=[("INSERT OR REPLACE INTO agent_rules (agent, deposit_required, set_on) VALUES (?, ?, ?)",
                              (agent, int(required), store.today.isoformat()))],
                    undo=undo)


def execute(store: Store, proposal: Proposal, desk: str) -> int:
    for sql, params in proposal.changes:
        store.write(sql, params)
    action_id = store.log(desk, proposal.kind, proposal.title.rstrip("?"),
                          {"lines": proposal.lines, "alert_id": proposal.alert_id,
                           "booking_ids": proposal.booking_ids},
                          [list(u) for u in proposal.undo])
    store.commit()
    return action_id


def undo(store: Store, action_id: int) -> dict:
    row = store.read("SELECT undo, detail, undone FROM actions WHERE id = ?", (action_id,))
    if not len(row) or row.iloc[0]["undone"]:
        return {}
    for sql, params in json.loads(row.iloc[0]["undo"]):
        store.write(sql, tuple(params))
    store.write("UPDATE actions SET undone = 1 WHERE id = ?", (action_id,))
    store.commit()
    return json.loads(row.iloc[0]["detail"])


def find_bookings(store: Store, hotel: str | None = None, date_from: str | None = None,
                  date_to: str | None = None, agent: str | None = None, likely_only: bool = False,
                  without_deposit: bool = False) -> list[int]:
    sql = "SELECT booking_id FROM bookings WHERE status IN ('Confirmed', 'Reconfirmed')"
    params = []
    for column, op, value in (("hotel", "=", hotel), ("arrival_date", ">=", date_from),
                              ("arrival_date", "<=", date_to), ("agent", "=", agent)):
        if value:
            sql += f" AND {column} {op} ?"
            params.append(value)
    if likely_only:
        sql += " AND cancel_prob >= ?"
        params.append(LIKELY)
    if without_deposit:
        sql += " AND deposit = 'None'"
    return store.read(sql + " ORDER BY cancel_prob DESC", params)["booking_id"].astype(int).tolist()


def advise(store: Store, alert: dict) -> tuple[str, str]:
    start = date.fromisoformat(alert["arrival_date"])
    nights = [(start + timedelta(days=d)).isoformat() for d in range(max(alert["nights"], 1))]
    marks = ",".join("?" * len(nights))
    stay = store.read(f"SELECT night, status, rooms_free FROM nights WHERE hotel = ? AND night IN ({marks})",
                      [alert["hotel"], *nights])
    rule = store.read("SELECT deposit_required FROM agent_rules WHERE agent = ?", (alert["agent"],))
    full = stay[stay["status"].isin(["Sold out", "Overbooked"])]
    tight = stay[stay["rooms_free"] < alert["rooms"]]
    risk = alert["avg_prob"]
    if len(full) or len(tight):
        night = describe_day((full if len(full) else tight)["night"].iloc[0])
        return "Decline", f"We expect to be full on {night}, so there isn't room for {alert['rooms']} more."
    if len(rule) and rule.iloc[0, 0]:
        return "Accept with deposit", f"Agent {alert['agent']} now needs a deposit on new bookings."
    if risk >= LIKELY:
        return "Accept with deposit", f"It's likely to cancel ({risk:.0%}), so ask for a deposit first."
    if (stay["status"] == "Filling up").any() and risk >= 0.3:
        return "Accept with deposit", f"Those nights are filling up and there's a {risk:.0%} chance it cancels."
    odds = "it's unlikely to cancel" if risk < 0.3 else "the chance it cancels is moderate"
    return "Accept", f"There's room, and {odds} ({risk:.0%})."


def _plain(value):
    return value.item() if hasattr(value, "item") else value
