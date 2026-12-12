import base64
import html
import re

import altair as alt
import pandas as pd

from lusa.config import LIKELY, ROOT, UNLIKELY
from lusa.store import describe_day

STATUS_STYLE = {
    "Open": ("#E9F5EE", "#1D6B3F"),
    "Filling up": ("#FDF3DE", "#8A5A00"),
    "Sold out": ("#FBE8E5", "#A33A2A"),
    "Overbooked": ("#EFE9FA", "#5B3A92"),
}
STATUS_LABELS = {"Open": "Room to sell", "Filling up": "Filling up", "Sold out": "Sold out", "Overbooked": "Overbooked"}
MAY_CANCEL_HELP = ("May cancel: how many of that night's bookings the forecast expects to cancel. "
                   "You can sell a few of those rooms again.")
INK, MUTED, LINE, BRAND = "#1C2530", "#6B6F76", "#E4DED2", "#1E4D6B"

MASCOT_SVG = re.sub(r"<!--.*?-->", "", (ROOT / "assets" / "mascot.svg").read_text(), flags=re.S).strip()
MASCOT_FACE = str(ROOT / "assets" / "mascot_face.png")
FACE_URI = "data:image/png;base64," + base64.b64encode((ROOT / "assets" / "mascot_face_small.png").read_bytes()).decode()

CSS = """
<style>
.st-key-mochi_fab button::before, .st-key-mochi_fab_new button::before {
    content: ""; width: 26px; height: 26px; margin-right: 6px; border-radius: 50%; background: #fff url(__FACE__) center/22px no-repeat; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; padding-bottom: 7rem; max-width: 1160px; }
@keyframes fade-in { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
@keyframes flash { 0% { background-color: #FFF4D6; } 100% { background-color: var(--bg); } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
.appbar { display: flex; align-items: center; gap: 14px; padding: 2px 0 12px; border-bottom: 1px solid #E4DED2;
          margin-bottom: 8px; padding-right: 190px; }
.appbar svg { height: 52px; width: auto; flex: none; }
.appbar .hotel { font-family: Fraunces, Georgia, serif; font-size: 24px; font-weight: 600; color: #1C2530; line-height: 1.1; }
.appbar .desk { font-size: 13px; font-weight: 600; color: #8A6D3B; text-transform: uppercase; letter-spacing: .08em; }
.appbar .date { font-size: 13px; color: #6B6F76; margin-top: 2px; }
.mochi-says { display: flex; gap: 10px; align-items: center; font-size: 14px; color: #3D4652; margin: 8px 0; }
.mochi-says img { width: 34px; height: 34px; border-radius: 50%; background: #fff; border: 1px solid #E4DED2; }
.headline { font-size: 15px; font-weight: 600; color: #1F2937; margin: 10px 0 6px; }
.hint { font-size: 13px; color: #6B7280; margin: 6px 0 4px; }
.request { border: 1px solid #E4DED2; border-radius: 10px; padding: 10px 12px; margin: 8px 0 4px;
           animation: fade-in .25s ease-out; background: #fff; }
.request .kind { font-size: 11.5px; color: #6B7280; font-weight: 600; }
.request .what { font-size: 14px; font-weight: 600; color: #1F2937; margin: 2px 0; }
.request .meta { font-size: 12.5px; color: #6B7280; }
.request .advice { font-size: 13px; color: #1F2937; margin-top: 6px; }
.legend { display: flex; flex-wrap: wrap; align-items: center; gap: 16px; margin: 10px 0 4px;
          font-size: 12.5px; color: #4B5563; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 14px; height: 14px; border-radius: 4px; background: var(--bg); border: 2px solid var(--fg); }
.legend .help { cursor: help; border-bottom: 1px dotted #9CA3AF; }
.summary { font-size: 16px; color: #1C2530; margin: 6px 0 14px; line-height: 1.5; }
.days { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 10px; }
.day { border-radius: 10px; padding: 12px 10px; background: var(--bg); color: var(--fg);
       animation: fade-in .3s ease-out; }
.day.changed { animation: flash 1.8s ease-out; }
.day .d { font-size: 13px; color: #374151; font-weight: 600; }
.day .n { font-size: 24px; font-weight: 700; line-height: 1.25; margin-top: 4px; }
.day .u { font-size: 12.5px; color: #374151; }
.day .s { font-size: 12px; font-weight: 600; margin-top: 6px; }
.day .c { font-size: 12px; color: #4B5563; }
.partners { border: 1px solid #E4DED2; border-radius: 10px; overflow: hidden; background: #fff; }
.partner { display: flex; align-items: center; gap: 12px; padding: 9px 12px; border-top: 1px solid #F0F1F3;
           font-size: 13.5px; color: #374151; }
.partner:first-child { border-top: none; }
.partner .name { font-weight: 600; color: #1F2937; width: 80px; }
.partner .rate { flex: 1; }
.partner .change { font-weight: 600; width: 70px; text-align: right; }
.up { color: #A33A2A; } .down { color: #1D6B3F; }
div[data-testid="stChatMessage"] { padding: 6px 4px; animation: fade-in .25s ease-out; }
.st-key-inbox_corner { position: fixed; top: 1rem; right: 1.6rem; z-index: 999990; width: auto !important; }
.st-key-mochi_fab { position: fixed; bottom: 1.4rem; right: 1.6rem; z-index: 999990; width: auto !important; }
.st-key-mochi_fab button { background: #1E4D6B; color: #fff; border: none; padding: 0.45rem 1.1rem 0.45rem 0.5rem;
                           box-shadow: 0 6px 18px -8px rgba(17,24,39,.5); }
.st-key-mochi_fab button:hover, .st-key-mochi_fab button:focus { background: #24476B; color: #fff; }
.st-key-inbox_corner_new button::after, .st-key-mochi_fab_new button::after {
    content: ""; position: absolute; top: -3px; right: -3px; width: 11px; height: 11px; border-radius: 50%;
    background: #D93025; border: 2px solid #fff; animation: fade-in .3s ease-out; }
.st-key-inbox_corner_new button, .st-key-mochi_fab_new button { position: relative; }
.st-key-inbox_corner_new { position: fixed; top: 1rem; right: 1.6rem; z-index: 999990; width: auto !important; }
.st-key-mochi_fab_new { position: fixed; bottom: 1.4rem; right: 1.6rem; z-index: 999990; width: auto !important; }
.st-key-mochi_fab_new button { background: #1E4D6B; color: #fff; border: none; padding: 0.45rem 1.1rem 0.45rem 0.5rem;
                               box-shadow: 0 6px 18px -8px rgba(17,24,39,.5); }
.st-key-mochi_fab_new button:hover, .st-key-mochi_fab_new button:focus { background: #24476B; color: #fff; }
div[data-testid="stPopoverBody"] { width: min(540px, 94vw); max-height: 74vh; overflow-y: auto; }
@media (max-width: 760px) { .days { grid-template-columns: repeat(4, minmax(0, 1fr)); }
                            .appbar { padding-right: 0; flex-wrap: wrap; } }
</style>
"""
CSS = CSS.replace("__FACE__", FACE_URI)


def appbar(desk: str, today) -> str:
    label = "Revenue desk" if desk == "revenue" else "Sales & distribution desk"
    day = today.strftime("%A %d %B %Y").replace(" 0", " ")
    return (f"<div class='appbar'>{MASCOT_SVG}<div><div class='desk'>{label}</div>"
            f"<div class='hotel'>Lusa Hotels</div><div class='date'>{day}</div></div></div>")


def mochi_says(text: str) -> str:
    return f"<div class='mochi-says'><img src='{FACE_URI}' alt=''><span>{html.escape(text)}</span></div>"


def headline(text: str) -> str:
    return f"<div class='headline'>{html.escape(text)}</div>"


def hint(text: str) -> str:
    return f"<div class='hint'>{html.escape(text)}</div>"


def likelihood(p: float) -> str:
    if p >= 0.85:
        return f"Very likely ({p:.0%})"
    if p >= LIKELY:
        return f"Likely ({p:.0%})"
    if p >= UNLIKELY:
        return f"Possible ({p:.0%})"
    return f"Unlikely ({p:.0%})"


def request_card(alert: dict, decision: str, reason: str) -> str:
    kinds = {"guest": "Booking request", "agency": "Agency allotment", "group": "Group block"}
    rooms = f"{alert['rooms']} room{'s' if alert['rooms'] > 1 else ''}"
    who = f"Agent {alert['agent']}" if alert["agent"] != "none" else "Direct"
    what = (f"{who}: {rooms}, {alert['hotel']}, {describe_day(alert['arrival_date'])}, "
            f"{alert['nights']} night{'s' if alert['nights'] != 1 else ''}")
    meta = f"{alert['guests']} · deposit {alert['deposit'].lower()} · cancellation risk {likelihood(alert['avg_prob']).lower()}"
    return (f"<div class='request'><div class='kind'>{kinds[alert['kind']]} #{alert['alert_id']}</div>"
            f"<div class='what'>{html.escape(what)}</div><div class='meta'>{html.escape(meta)}</div>"
            f"<div class='advice'><b>Suggested: {decision}.</b> {html.escape(reason)}</div></div>")


def day_cards(nights: pd.DataFrame, changed: set[str]) -> str:
    cards = []
    for r in nights.itertuples():
        bg, fg = STATUS_STYLE[r.status]
        free = max(int(round(r.rooms_free)), 0)
        full = r.status in ("Sold out", "Overbooked")
        flash = " changed" if r.night in changed else ""
        may_cancel = int(round(r.expected_cancellations))
        cards.append(f"<div class='day{flash}' style='--bg:{bg};--fg:{fg}'>"
                     f"<div class='d'>{describe_day(r.night)}</div>"
                     f"<div class='n'>{'Full' if full else free}</div>"
                     f"<div class='u'>{'' if full else 'rooms free'}</div>"
                     f"<div class='s'>{STATUS_LABELS[r.status]}</div>"
                     f"<div class='c'>about {may_cancel} may cancel</div></div>")
    return f"<div class='days'>{''.join(cards)}</div>"


def partner_rows(trends: pd.DataFrame) -> str:
    rows = []
    for t in trends.itertuples():
        change = (t.rate_3m - t.rate_12m) * 100
        rows.append(f"<div class='partner'><div class='name'>Agent {t.agent}</div>"
                    f"<div class='rate'>{t.rate_3m:.0%} cancelled in the last 3 months, {t.rate_12m:.0%} over the year"
                    f"</div><div class='change {'up' if change > 0 else 'down'}'>{change:+.0f} pts</div></div>")
    return f"<div class='partners'>{''.join(rows)}</div>"


def _style(chart):
    return (chart.configure(font="Inter").configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#F0F1F3", domain=False,
                            labelFontSize=12, ticks=False)
            .configure_legend(disable=True))


def channel_bars(channels: pd.DataFrame) -> alt.Chart:
    data = channels.assign(label=channels["lost"].map(lambda v: f"C${v / 1e6:.1f}M" if v >= 1e6 else f"C${v / 1e3:.0f}K"))
    base = alt.Chart(data).encode(
        y=alt.Y("channel:N", sort="-x", title=None),
        x=alt.X("lost:Q", title=None, axis=None),
        tooltip=[alt.Tooltip("channel:N", title="Channel"), alt.Tooltip("label:N", title="Revenue lost")])
    bars = base.mark_bar(color=BRAND, cornerRadiusTopRight=2, cornerRadiusBottomRight=2)
    labels = base.mark_text(align="left", dx=6, fontSize=12, color=INK).encode(text="label:N")
    return _style((bars + labels).properties(height=200))


CHANNEL_NAMES = {"TA/TO": "Travel agents", "Direct": "Direct", "Corporate": "Corporate",
                 "GDS": "Booking systems (GDS)", "Undefined": "Other"}


RISK_COLOURS = {"Very likely": "#FBE8E5", "Likely": "#FBE8E5", "Possible": "#FDF3DE"}


def risk_style(value: str) -> str:
    colour = next((c for word, c in RISK_COLOURS.items() if str(value).startswith(word)), None)
    return f"background-color: {colour}" if colour else ""


def legend() -> str:
    items = "".join(f"<span><i style='--bg:{STATUS_STYLE[k][0]};--fg:{STATUS_STYLE[k][1]}'></i>{label}</span>"
                    for k, label in STATUS_LABELS.items())
    return (f"<div class='legend'>{items}<span class='help' title='{html.escape(MAY_CANCEL_HELP)}'>"
            f"&#9432; What does \"may cancel\" mean?</span></div>")


COLUMN_NAMES = {
    "n": "Bookings", "night": "Night", "arrival_date": "Night", "hotel": "Hotel", "capacity": "Rooms in hotel",
    "rooms_booked": "Rooms booked", "expected_cancellations": "Likely cancellations",
    "expected_occupied": "Expected occupied", "rooms_free": "Rooms free", "overbooking_allowed": "Overbooking",
    "status": "Status", "agent": "Agent", "channel": "Channel", "segment": "Segment",
    "cancel_rate_pct": "Cancel rate %", "predicted_cancel_rate_pct": "Predicted cancel rate %",
    "lost_revenue_eur": "Revenue lost (C$)", "booked_revenue_eur": "Booked revenue (C$)",
    "lost_revenue_cad": "Revenue lost (C$)", "booked_revenue_cad": "Booked revenue (C$)",
    "lost": "Revenue lost (C$)", "adr": "Room rate (C$)",
}


def chat_table(markdown: str) -> pd.DataFrame | None:
    rows = [[c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
            for line in markdown.splitlines() if line.strip().startswith("|")]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r if c)]
    if len(rows) < 2:
        return None
    width = len(rows[0])
    df = pd.DataFrame([r[:width] + [""] * (width - len(r)) for r in rows[1:]], columns=rows[0])
    df.columns = [COLUMN_NAMES.get(c.lower(), c.replace("_", " ").capitalize()) for c in df.columns]
    for col in df.columns:
        values = pd.to_numeric(df[col].str.replace(",", "").str.rstrip("%"), errors="coerce")
        if values.notna().all():
            df[col] = values.round(0).astype(int) if (values.round(1) % 1 == 0).all() or values.abs().max() >= 20 \
                else values.round(1)
        else:
            df[col] = df[col].map(lambda v: describe_day(v) if re.fullmatch(r"20\d\d-\d\d-\d\d", v) else v)
    extras = [c for c in ("Rooms in hotel", "Expected occupied", "Overbooking") if c in df.columns]
    return df.drop(columns=extras[:max(len(df.columns) - 4, 0)])
