import json
import re
from dataclasses import dataclass, field
from datetime import timedelta

from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from lusa import actions
from lusa.agent import prompts
from lusa.config import LIKELY, LLM_MODEL
from lusa.store import Store, describe_day

NO_DATA_REPLY = ("I can't answer that from the booking records. They hold anonymous bookings, "
                 "nights and partner history, with no names, prices of other hotels or contracts.")
REFUSE_REPLY = ("That's outside what I can do. I can look at bookings and nights, and propose "
                "deposits, reconfirmations, cancellations, overbooking and partner deposit rules, "
                "which you then confirm.")
OTHER_DESK_REPLY = "That action belongs to the other desk. Switch desks in the sidebar to do it there."
NEED_DATES_REPLY = "Which arrival dates should I look at? For example \"this week\" or \"next Friday\"."

BOOKING_ACTIONS = {"request_deposit", "mark_reconfirmed", "cancel_bookings"}
DESK_ACTIONS = {
    "revenue": {"request_deposit", "mark_reconfirmed", "cancel_bookings", "set_overbooking"},
    "sales": {"agent_deposit_rule"},
}


@dataclass
class Reply:
    text: str
    table: str = ""
    proposal: actions.Proposal | None = None
    suggestions: list[str] = field(default_factory=list)
    route: str = ""
    query: str = ""


class Mochi:
    def __init__(self, desk: str, store: Store, api_key: str, max_retries: int = 5):
        self.desk, self.store = desk, store
        llm = ChatGroq(groq_api_key=api_key, model_name=LLM_MODEL, temperature=0.0,
                       max_retries=max_retries, request_timeout=40)
        self.router = prompts.router(desk) | llm | StrOutputParser()
        self.answerer = prompts.answer() | llm | StrOutputParser()
        self.explainer = prompts.general() | llm | StrOutputParser()

    def _context(self) -> dict:
        today = self.store.today
        return {"today": today.isoformat(), "weekday": today.strftime("%A"),
                "desk_name": prompts.DESK_NAMES[self.desk]}

    def ask(self, question: str, history: list) -> Reply:
        ctx = self._context()
        decision = _clean(self.router.invoke({"input": question, "chat_history": history, **ctx}))
        if decision.upper().startswith("ACTION"):
            return self._propose(decision[6:].strip(), question)
        if decision == "GENERAL":
            text = self.explainer.invoke({"input": question, "chat_history": history, **ctx})
            return Reply(text, route="general", suggestions=suggest(self.desk, question))
        if decision == "NO_DATA":
            return Reply(NO_DATA_REPLY, route="no_data", suggestions=suggest(self.desk, ""))
        if not re.match(r"(?is)^SELECT\s", decision):
            return Reply(REFUSE_REPLY, route="refuse", suggestions=suggest(self.desk, ""))
        try:
            results = self.store.agent_query(decision, self.desk)
        except Exception as exc:
            results = f"Query error: {exc}"
        text = self.answerer.invoke({"input": question, "query": decision, "results": readable(results), **ctx})
        body, table = split_table(text)
        return Reply(body, table, route="query", query=decision, suggestions=suggest(self.desk, question))

    def _propose(self, raw: str, question: str) -> Reply:
        try:
            spec = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        except ValueError:
            return Reply("I couldn't work out that action. Could you say which bookings or night you mean?",
                         route="action")
        kind = spec.get("action")
        if kind not in DESK_ACTIONS[self.desk]:
            other = any(kind in kinds for kinds in DESK_ACTIONS.values())
            return Reply(OTHER_DESK_REPLY if other else REFUSE_REPLY, route="refuse")
        if kind in BOOKING_ACTIONS and not (spec.get("date_from") or spec.get("date_to")):
            return Reply(NEED_DATES_REPLY, route="action")
        proposal = build_proposal(self.store, spec)
        if proposal is None or (not proposal.changes and not proposal.alert_id):
            return Reply("I didn't find any bookings matching that, so there's nothing to change.",
                         route="action", suggestions=suggest(self.desk, question))
        return Reply(f"Here's what I'd do: {proposal.title.removeprefix('Are you sure you want to ').rstrip('?')}. "
                     "Check the details and confirm.", proposal=proposal, route="action",
                     suggestions=suggest(self.desk, question))


def build_proposal(store: Store, spec: dict) -> actions.Proposal | None:
    kind = spec.get("action")
    if kind == "set_overbooking":
        if not (spec.get("hotel") and spec.get("night") and spec.get("rooms") is not None):
            return None
        return actions.set_overbooking(store, spec["hotel"], spec["night"], int(spec["rooms"]))
    if kind == "agent_deposit_rule":
        if not spec.get("agent"):
            return None
        return actions.agent_deposit_rule(store, str(spec["agent"]), bool(spec.get("required", True)))
    if not (spec.get("date_from") or spec.get("date_to")):
        return None
    ids = actions.find_bookings(store, hotel=spec.get("hotel"), date_from=spec.get("date_from"),
                                date_to=spec.get("date_to"), agent=spec.get("agent"),
                                likely_only=bool(spec.get("likely_only")),
                                without_deposit=kind == "request_deposit")
    builder = {"request_deposit": actions.request_deposit, "mark_reconfirmed": actions.mark_reconfirmed,
               "cancel_bookings": actions.cancel_bookings}.get(kind)
    return builder(store, ids) if builder else None


def briefing(store: Store, desk: str, waiting: list[dict]) -> tuple[str, list[str]]:
    week_end = (store.today + timedelta(days=7)).isoformat()
    risky = [a for a in waiting if a["avg_prob"] >= LIKELY]
    lines = []
    if waiting:
        lines.append(f"**{len(waiting)} new request{'s' if len(waiting) != 1 else ''}** in your inbox"
                     + (f"; {len(risky)} look{'s' if len(risky) == 1 else ''} likely to cancel." if risky else "."))
    if desk == "revenue":
        nights = store.nights(days=14)
        tight = nights[nights["status"] != "Open"]
        if len(tight):
            first = tight.iloc[0]
            lines.append(f"**{len(tight)} hotel-night{'s' if len(tight) != 1 else ''}** in the next two weeks "
                         f"{'are' if len(tight) != 1 else 'is'} filling up or full, starting {describe_day(first['night'])} at the "
                         f"{first['hotel']} ({first['rooms_free']:.0f} rooms free).")
        follow = actions.find_bookings(store, date_from=store.today.isoformat(), date_to=week_end,
                                       likely_only=True, without_deposit=True)
        if follow:
            many = len(follow) != 1
            lines.append(f"**{len(follow)} booking{'s' if many else ''}** arriving this week "
                         f"{'are' if many else 'is'} likely to cancel and {'have' if many else 'has'} no deposit.")
        suggestions = ["How many rooms are free this weekend?",
                       "Ask this week's likely cancellations for a deposit",
                       "Which nights in the next two weeks are filling up?"]
    else:
        trends = partner_trends(store, limit=1)
        if len(trends):
            t = trends.iloc[0]
            lines.append(f"**Agent {t['agent']}** is getting riskier: {t['rate_3m']:.0%} of recent bookings "
                         f"cancelled, up from {t['rate_12m']:.0%} over the year.")
        suggestions = [f"Prepare me for a renegotiation with agent {trends.iloc[0]['agent']}" if len(trends)
                       else "Which agents are getting riskier?",
                       "Which channels cost us the most in cancellations?",
                       "Which agents are getting riskier?"]
    greeting = "Good morning! Here's what needs you today:" if lines else "All quiet for now."
    text = greeting + ("\n\n" + "\n".join(f"- {l}" for l in lines) if lines else "") + "\n\nHow can I help?"
    return text, suggestions


def partner_trends(store: Store, limit: int = 8, min_bookings: int = 50, min_recent: int = 20):
    today = store.today
    recent = (today - timedelta(days=90)).isoformat()
    return store.read(
        "SELECT agent, COUNT(*) AS bookings, "
        "SUM(CASE WHEN arrival_date >= ? THEN 1 ELSE 0 END) AS recent_bookings, "
        "AVG(CASE WHEN arrival_date >= ? THEN is_canceled END) AS rate_3m, AVG(is_canceled) AS rate_12m, "
        "SUM(CASE WHEN is_canceled = 1 THEN adr * nights ELSE 0 END) AS lost "
        "FROM history WHERE arrival_date >= ? AND agent != 'none' "
        "GROUP BY agent HAVING COUNT(*) >= ? AND recent_bookings >= ? "
        "ORDER BY (rate_3m - rate_12m) DESC LIMIT ?",
        (recent, recent, (today - timedelta(days=365)).isoformat(), min_bookings, min_recent, limit))


def readable(results) -> str:
    return re.sub(r"\b(20\d\d-\d\d-\d\d)\b", lambda m: describe_day(m.group(1)), str(results))


def suggest(desk: str, question: str) -> list[str]:
    q = question.lower()
    agent = re.search(r"agent\s+(\d+)", q)
    if desk == "sales":
        if agent:
            a = agent.group(1)
            return [f"Require a deposit on agent {a}'s new bookings",
                    f"How has agent {a}'s cancellation rate changed this year?",
                    f"How much revenue did agent {a}'s cancellations cost us?"]
        return ["Which agents are getting riskier?", "Which channels cost us the most in cancellations?",
                "Compare online agencies with direct bookings"]
    if "overbook" in q or "free" in q or "full" in q:
        return ["Which nights next week are filling up?", "How many bookings this week are likely to cancel?",
                "Ask this week's likely cancellations for a deposit"]
    if "deposit" in q or "likely" in q or "cancel" in q:
        return ["How many rooms are free this weekend?", "Mark this week's likely cancellations as reconfirmed",
                "Which nights have the most expected cancellations?"]
    return ["How many rooms are free this weekend?", "How many bookings this week are likely to cancel?",
            "Which nights in the next two weeks are filling up?"]


def split_table(text: str) -> tuple[str, str]:
    prose, table = [], []
    for line in text.splitlines():
        (table if line.strip().startswith("|") else prose).append(line)
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(prose)).strip()
    return body, "\n".join(table)


def _clean(text: str) -> str:
    text = re.sub(r"^```(?:sql|json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    return text.strip().rstrip(";").strip()
