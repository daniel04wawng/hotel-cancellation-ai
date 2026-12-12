import hmac
import time
from datetime import date, timedelta

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from lusa import actions, model, simulation, ui
from lusa.agent.mochi import Mochi, briefing, partner_trends
from lusa.config import APP_PASSCODE, GROQ_API_KEY, HOTELS, LIKELY
from lusa.data import load_bookings
from lusa.store import Store, describe_day

st.set_page_config(page_title="Lusa Hotels", page_icon=":material/hotel:", layout="wide")

DESKS = {"revenue": "Revenue", "sales": "Sales & distribution"}
INBOX_START = 3
INBOX_SHOWN = 4
SECONDS_BETWEEN_REQUESTS = 45


@st.cache_resource(show_spinner="Opening the hotel...")
def hotel(today: date) -> simulation.Simulation:
    return simulation.build(model.load(), load_bookings(), today)


def session():
    s = st.session_state
    if "store" not in s or s.get("built_for") != date.today():
        sim = hotel(date.today())
        s.update(store=Store(sim), alerts=sim.alerts, released=INBOX_START, handled=set(), built_for=date.today(),
                 chat={d: [] for d in DESKS}, history={d: [] for d in DESKS}, changed=set(), proposal=None,
                 seen={d: 0 for d in DESKS}, unread={d: 1 for d in DESKS}, last_arrival=time.time())
    return s


def new_requests_arrive(s):
    if s.released >= len(s.alerts) or time.time() - s.last_arrival < SECONDS_BETWEEN_REQUESTS:
        return
    release_next(s)


def release_next(s):
    alert = s.alerts[s.released]
    s.released += 1
    s.last_arrival = time.time()
    decision, _ = actions.advise(s.store, alert)
    who = f"Agent {alert['agent']}" if alert["agent"] != "none" else "A guest"
    note = (f"New request: {who} wants {plural(alert['rooms'], 'room')} at the {alert['hotel']} from "
            f"{describe_day(alert['arrival_date'])}. I'd suggest **{decision.lower()}**. It's in your inbox.")
    st.toast(f"New request: {who}, {plural(alert['rooms'], 'room')}, {describe_day(alert['arrival_date'])}")
    for desk in DESKS:
        if desk == "revenue" or alert["kind"] != "guest":
            if s.chat[desk]:
                s.chat[desk].append({"role": "assistant", "text": note})
            s.unread[desk] += 1


def unseen(s, desk: str) -> int:
    return sum(1 for a in waiting(s, desk) if a["alert_id"] > s.seen[desk])


def mark_seen(s, desk: str):
    s.seen[desk] = max([a["alert_id"] for a in s.alerts[:s.released]] or [0])


def passcode_ok() -> bool:
    if not APP_PASSCODE or st.session_state.get("unlocked"):
        return True
    st.markdown(ui.CSS, unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1, 1])
    with mid:
        st.markdown(f"<div style='height:8vh'></div><div style='width:150px;margin:0 auto'>{ui.MASCOT_SVG}</div>",
                    unsafe_allow_html=True)
        st.subheader("Lusa Hotels", anchor=False)
        st.markdown("Hi, I'm Mochi. Enter the team passcode and I'll open the front desk.")
        code = st.text_input("Team passcode", type="password")
        if code:
            if hmac.compare_digest(code, APP_PASSCODE):
                st.session_state.unlocked = True
                st.rerun()
            st.error("That passcode isn't right.")
    return False


def waiting(s, desk: str) -> list[dict]:
    pending = [a for a in s.alerts[:s.released] if a["alert_id"] not in s.handled]
    return pending if desk == "revenue" else [a for a in pending if a["kind"] != "guest"]


def propose(p: actions.Proposal):
    st.session_state.proposal = p


def ask_mochi(text: str):
    st.session_state.queued_question = text


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


@st.dialog("Please confirm")
def confirm_dialog(desk: str):
    s = st.session_state
    p: actions.Proposal = s.proposal
    st.markdown(f"**{p.title}**")
    st.markdown("\n".join(f"- {line}" for line in p.lines))
    st.caption("You can undo this from the action log.")
    ready = st.checkbox(f"I've checked all {len(p.booking_ids)} bookings") if p.needs_second_confirm else True
    left, right = st.columns(2)
    if left.button("Confirm", type="primary", disabled=not ready, width="stretch"):
        actions.execute(s.store, p, desk)
        if p.alert_id:
            s.handled.add(p.alert_id)
        ids = ",".join(map(str, p.booking_ids)) or "-1"
        s.changed = set(s.store.read(f"SELECT DISTINCT arrival_date FROM bookings WHERE booking_id IN ({ids})")
                        ["arrival_date"])
        s.proposal = None
        st.toast("Done. Undo it from the action log if needed.")
        st.rerun()
    if right.button("Cancel", width="stretch"):
        s.proposal = None
        st.rerun()


def inbox(s, desk: str):
    pending = waiting(s, desk)
    st.markdown(f"**{plural(len(pending), 'request')} waiting**")
    if not pending:
        st.markdown(ui.mochi_says("All caught up. I'll let you know when a new request comes in."),
                    unsafe_allow_html=True)
    for alert in pending[:INBOX_SHOWN]:
        decision, reason = actions.advise(s.store, alert)
        st.markdown(ui.request_card(alert, decision, reason), unsafe_allow_html=True)
        options = sorted(["Accept", "Accept with deposit", "Decline"], key=lambda o: o != decision)
        for col, option in zip(st.columns(3), options):
            if col.button(option, key=f"a{alert['alert_id']}-{option}", width="stretch",
                          type="primary" if option == decision else "secondary"):
                mark_seen(s, desk)
                propose(actions.decline_request(alert) if option == "Decline"
                        else actions.accept_request(s.store, alert, option == "Accept with deposit"))
    if len(pending) > INBOX_SHOWN:
        st.caption(f"{len(pending) - INBOX_SHOWN} more after these.")
    c1, c2 = st.columns(2)
    if c1.button("Check for new requests", key="next-request", width="stretch",
                 disabled=s.released >= len(s.alerts)):
        release_next(s)
        st.rerun()
    if c2.button("Mark all as read", key="mark-read", width="stretch", disabled=not unseen(s, desk)):
        mark_seen(s, desk)
        st.rerun()


def revenue_dashboard(s):
    left, right = st.columns([1, 1])
    hotel_name = left.segmented_control("Hotel", HOTELS, default=HOTELS[0], key="dash-hotel") or HOTELS[0]
    span = right.segmented_control("Show", ["This week", "Next 2 weeks"], default="This week", key="dash-span")
    nights = s.store.nights(hotel_name, days=14 if span == "Next 2 weeks" else 7)
    full = nights[nights["status"].isin(["Sold out", "Overbooked"])]
    filling = nights[nights["status"] == "Filling up"]
    week_end = (s.store.today + timedelta(days=7)).isoformat()
    ids = actions.find_bookings(s.store, hotel=hotel_name, date_from=s.store.today.isoformat(), date_to=week_end,
                                likely_only=True, without_deposit=True)

    parts = []
    if len(full):
        parts.append(f"{plural(len(full), 'night')} full")
    if len(filling):
        parts.append(f"{plural(len(filling), 'night')} filling up")
    status = " and ".join(parts) if parts else "plenty of room every night"
    period = "this week" if span != "Next 2 weeks" else "the next two weeks"
    follow = f"{plural(len(ids), 'booking')} to follow up" if ids else "no bookings to follow up"
    st.markdown(ui.mochi_says(f"Here's {period} at the {hotel_name}: {status}, {follow}."), unsafe_allow_html=True)
    st.markdown(ui.day_cards(nights, s.changed), unsafe_allow_html=True)
    st.markdown(ui.legend(), unsafe_allow_html=True)
    st.button("Ask Mochi how many rooms to overbook", on_click=ask_mochi,
              args=(f"How many rooms should we overbook each night this week at the {hotel_name}?",))

    st.markdown(ui.headline("Bookings to follow up this week"), unsafe_allow_html=True)
    rows = s.store.read("SELECT booking_id, arrival_date, nights, guests, cancel_prob FROM bookings "
                        f"WHERE booking_id IN ({','.join(map(str, ids)) or '-1'}) ORDER BY arrival_date LIMIT 10")
    if len(rows):
        st.dataframe(pd.DataFrame({
            "Booking": rows["booking_id"], "Arrives": rows["arrival_date"].map(describe_day),
            "Nights": rows["nights"], "Guests": rows["guests"],
            "Cancellation risk": rows["cancel_prob"].map(ui.likelihood)}).style.map(
                ui.risk_style, subset=["Cancellation risk"]), hide_index=True, width="stretch")
        st.markdown(ui.hint("These are likely to cancel and haven't paid a deposit."), unsafe_allow_html=True)
        if st.button("Request deposits from these", type="primary"):
            propose(actions.request_deposit(s.store, ids))
    else:
        st.markdown(ui.mochi_says("No risky bookings without a deposit this week. I'll keep an eye out."),
                    unsafe_allow_html=True)


def sales_dashboard(s):
    trends = partner_trends(s.store, limit=6)
    left, right = st.columns(2, gap="large")
    with left:
        if len(trends):
            t = trends.iloc[0]
            st.markdown(ui.headline(f"Agent {t['agent']} is cancelling more: {t['rate_3m']:.0%} lately, "
                                    f"{t['rate_12m']:.0%} over the year"), unsafe_allow_html=True)
            st.markdown(ui.partner_rows(trends), unsafe_allow_html=True)
            st.markdown(ui.hint("Partners with the biggest rise first. Review their terms."), unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            b1.button(f"Brief me on agent {t['agent']}", on_click=ask_mochi,
                      args=(f"Prepare me for a renegotiation with agent {t['agent']}",))
            if b2.button(f"Require a deposit from agent {t['agent']}"):
                propose(actions.agent_deposit_rule(s.store, str(t["agent"]), True))
    with right:
        since = (s.store.today - timedelta(days=365)).isoformat()
        ch = s.store.read("SELECT channel, SUM(CASE WHEN is_canceled = 1 THEN adr * nights ELSE 0 END) AS lost "
                          "FROM history WHERE arrival_date >= ? GROUP BY channel HAVING lost > 0", (since,))
        ch["channel"] = ch["channel"].map(ui.CHANNEL_NAMES).fillna(ch["channel"])
        top = ch.loc[ch["lost"].idxmax()]
        st.markdown(ui.headline(f"{top['channel']}: {top['lost'] / ch['lost'].sum():.0%} of revenue lost to "
                                "cancellations this year"), unsafe_allow_html=True)
        st.altair_chart(ui.channel_bars(ch), width="stretch")
        st.markdown(ui.hint("Ask the costliest channel for deposits first."), unsafe_allow_html=True)
    rules = s.store.read("SELECT agent FROM agent_rules WHERE deposit_required = 1")
    if len(rules):
        st.caption("Deposit required from " + ", ".join(f"agent {a}" for a in rules["agent"]) + ".")


def bookings(s, desk: str):
    f1, f2, f3 = st.columns([1, 1, 1])
    hotel_name = f1.selectbox("Hotel", ["Both hotels", *HOTELS], key=f"bh-{desk}")
    span = f2.selectbox("Arriving", ["This week", "Next 2 weeks", "Next 30 days", "Next 60 days"], index=1,
                        key=f"bs-{desk}")
    show = f3.selectbox("Show", ["All upcoming", "Likely to cancel", "Deposit requested", "Cancelled"],
                        key=f"bst-{desk}")
    search = st.text_input("Find a booking or agent", key=f"bq-{desk}", placeholder="Booking number, or agent 9",
                           label_visibility="collapsed")
    days = {"This week": 7, "Next 2 weeks": 14, "Next 30 days": 30, "Next 60 days": 60}[span]
    sql = "SELECT * FROM bookings WHERE arrival_date >= ? AND arrival_date < ?"
    params = [s.store.today.isoformat(), (s.store.today + timedelta(days=days)).isoformat()]
    if hotel_name != "Both hotels":
        sql, params = sql + " AND hotel = ?", params + [hotel_name]
    sql += {"All upcoming": " AND status IN ('Confirmed', 'Reconfirmed', 'Deposit requested')",
            "Likely to cancel": f" AND status IN ('Confirmed', 'Reconfirmed') AND cancel_prob >= {LIKELY}",
            "Deposit requested": " AND status = 'Deposit requested'",
            "Cancelled": " AND status = 'Cancelled'"}[show]
    term = search.strip().lower().replace("agent", "").strip()
    if term:
        sql, params = sql + " AND (CAST(booking_id AS TEXT) = ? OR agent = ?)", params + [term, term]
    rows = s.store.read(sql + " ORDER BY arrival_date, cancel_prob DESC LIMIT 500", params)
    table = pd.DataFrame({
        "Booking": rows["booking_id"], "Arrives": rows["arrival_date"].map(describe_day),
        "Nights": rows["nights"], "Hotel": rows["hotel"].str.replace(" Hotel", ""), "Guests": rows["guests"],
        "Booked via": [f"Agent {a}" if a != "none" else "Direct" for a in rows["agent"]],
        "Status": [f"{st_} (deposit paid)" if dep == "Paid" and st_ == "Confirmed" else st_
                   for st_, dep in zip(rows["status"], rows["deposit"])],
        "Cancellation risk": rows["cancel_prob"].map(ui.likelihood)})
    st.caption(f"{len(rows):,} bookings" + (" (first 500)" if len(rows) == 500 else "")
               + (". Tick bookings to act on them." if desk == "revenue" else "."))
    event = st.dataframe(table.style.map(ui.risk_style, subset=["Cancellation risk"]), hide_index=True,
                         width="stretch", height=420, on_select="rerun", selection_mode="multi-row",
                         key=f"btable-{desk}-{show}-{span}-{hotel_name}-{term}")
    picked = rows.iloc[event.selection.rows]["booking_id"].astype(int).tolist() if event.selection.rows else []
    if desk == "revenue":
        c1, c2, c3, _ = st.columns([1, 1, 1, 1.6])
        if c1.button("Request deposit", disabled=not picked, width="stretch"):
            propose(actions.request_deposit(s.store, picked))
        if c2.button("Mark reconfirmed", disabled=not picked, width="stretch"):
            propose(actions.mark_reconfirmed(s.store, picked))
        if c3.button("Cancel booking", disabled=not picked, width="stretch"):
            propose(actions.cancel_bookings(s.store, picked))


def action_log(s):
    with st.sidebar.expander("Action log"):
        log = s.store.read("SELECT id, at, title, undone FROM actions ORDER BY id DESC LIMIT 12")
        if not len(log):
            st.caption("Confirmed actions appear here.")
        for r in log.itertuples():
            st.markdown(f"{r.at} · {r.title}" + (" (undone)" if r.undone else ""))
            if not r.undone and st.button("Undo", key=f"undo{r.id}"):
                detail = actions.undo(s.store, int(r.id))
                if detail.get("alert_id"):
                    s.handled.discard(detail["alert_id"])
                st.rerun()


def chat(s, desk: str):
    messages = s.chat[desk]
    if not messages:
        text, chips = briefing(s.store, desk, waiting(s, desk))
        messages.append({"role": "assistant", "text": text, "suggestions": chips})
    for i, m in enumerate(messages):
        with st.chat_message(m["role"], avatar=ui.MASCOT_FACE if m["role"] == "assistant" else ":material/person:"):
            st.markdown(m["text"])
            if m.get("table"):
                with st.expander("See the numbers"):
                    tidy = ui.chat_table(m["table"])
                    if tidy is None:
                        st.markdown(m["table"])
                    else:
                        st.dataframe(tidy, hide_index=True, width="stretch")
            if m.get("proposal") is not None and i == len(messages) - 1:
                st.button("Review and confirm", key=f"review{i}", type="primary", on_click=propose,
                          args=(m["proposal"],))
            if m.get("suggestions") and i == len(messages) - 1:
                for j, chip in enumerate(m["suggestions"]):
                    st.button(chip, key=f"chip{desk}{i}{j}", on_click=ask_mochi, args=(chip,))

    typed = st.chat_input("Ask Mochi" if GROQ_API_KEY else "Mochi needs a GROQ_API_KEY to chat",
                          disabled=not GROQ_API_KEY, key=f"chat-{desk}")
    question = typed or s.pop("queued_question", None)
    if question:
        s.unread[desk] = 0
    if question and GROQ_API_KEY:
        messages.append({"role": "user", "text": question})
        with st.spinner("Checking the bookings..."):
            try:
                reply = Mochi(desk, s.store, GROQ_API_KEY).ask(question, s.history[desk][-8:])
                s.history[desk] += [HumanMessage(content=question), AIMessage(content=reply.text)]
                messages.append({"role": "assistant", "text": reply.text, "table": reply.table,
                                 "proposal": reply.proposal, "suggestions": reply.suggestions})
            except Exception as exc:
                busy = any(w in str(exc).lower() for w in ("429", "rate limit", "timed out"))
                messages.append({"role": "assistant", "text": "I'm getting a lot of questions right now. "
                                 "Try again in about 20 seconds." if busy else
                                 "I couldn't reach my answer service. Please try again."})
        st.rerun()


def sidebar(s) -> str:
    with st.sidebar:
        st.markdown(f"<div style='width:64px'>{ui.MASCOT_SVG}</div>", unsafe_allow_html=True)
        st.markdown("**Lusa Hotels**  \nwith Mochi, your front-desk assistant")
        current = st.query_params.get("desk", "revenue")
        desk = st.radio("Desk", list(DESKS), format_func=DESKS.get,
                        index=list(DESKS).index(current) if current in DESKS else 0)
        st.query_params["desk"] = desk
        if st.button("Reset the day"):
            for key in ("store", "built_for"):
                s.pop(key, None)
            st.rerun()
    action_log(s)
    return desk


def main():
    if not passcode_ok():
        return
    s = session()
    st.markdown(ui.CSS, unsafe_allow_html=True)
    desk = sidebar(s)
    new_requests_arrive(s)
    st.markdown(ui.appbar(desk, s.store.today), unsafe_allow_html=True)

    fresh = unseen(s, desk)
    with st.container(key="inbox_corner_new" if fresh else "inbox_corner"):
        with st.popover(f"Inbox · {fresh} new" if fresh else "Inbox", icon=":material/notifications:"):
            inbox(s, desk)

    dashboard_tab, bookings_tab = st.tabs(["Dashboard", "Bookings"])
    with dashboard_tab:
        if desk == "revenue":
            revenue_dashboard(s)
        else:
            sales_dashboard(s)
    with bookings_tab:
        bookings(s, desk)

    unread = s.unread[desk]
    with st.container(key="mochi_fab_new" if unread else "mochi_fab"):
        with st.popover(f"Ask Mochi · {unread} new" if unread else "Ask Mochi"):
            chat(s, desk)

    if s.proposal is not None:
        confirm_dialog(desk)
    s.changed = set()


main()
