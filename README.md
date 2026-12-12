# Mochi: an AI assistant for hotels

Mochi helps a hotel's revenue and sales teams see cancellations coming. It predicts which bookings
will cancel, shows each night's outlook, scores new requests as they arrive, answers questions in
plain English, and carries out actions (deposits, cancellations, overbooking, partner rules) only
after a person confirms them.

Built for Programming for Business Applications. The hotel (Lusa Hotels) is fictional;
the bookings are the public Hotel Booking Demand dataset (Antonio, Almeida and Nunes, 2019, CC BY 4.0),
replayed as if they were arriving now.

## Run it from a clean checkout

You need Python 3.13 and a free Groq API key (https://console.groq.com) for the chat.

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
echo "GROQ_API_KEY=your-key-here" > .env
streamlit run app.py
```

The app opens at http://localhost:8501. Without a Groq key everything works except Mochi's chat.
The trained model is included in `models/`, so no training is needed to run the app.

## What's in the repository

| Path | What it is |
| --- | --- |
| `app.py` | The Streamlit app: dashboard and bookings tabs, inbox (top right), Mochi (bottom right) |
| `lusa/config.py` | Settings: file paths, hotel sizes, risk thresholds, the simulated "today" |
| `lusa/data.py` | Loads the bookings, removes leaky fields, builds trend features and booking-book snapshots |
| `lusa/model.py` | The candidate models, the evaluation metrics, and the shipped model |
| `lusa/simulation.py` | Turns the historical data into today's booking book, history and incoming requests |
| `lusa/store.py` | Each session's in-memory database, the per-night outlook, and Mochi's read-only query gate |
| `lusa/actions.py` | Proposed actions, the confirmation gate, the action log and undo, and request advice |
| `lusa/agent/prompts.py` | Mochi's system prompts for each desk (router, answer, general) |
| `lusa/agent/mochi.py` | Mochi: routing, answers, action proposals, briefings and suggested questions |
| `lusa/ui.py` | Styles, cards and charts |
| `scripts/train.py` | Retrains the shipped model and saves it to `models/cancel_model.joblib` |
| `scripts/compare_models.py` | Compares all candidate models with a random split and a monthly expanding window |
| `scripts/leakage_check.py` | Shows what the 7 dropped columns do: AUC 1.00 with them, 0.90 without |
| `scripts/evaluate_holdout.py` | Scores the shipped model on three unseen booking books against today's flat rate |
| `scripts/agent_eval.py` | Runs 8 query-gate checks, then 24 scripted questions through Mochi (needs a Groq key; `--gates-only` skips them) |
| `scripts/app_smoke.py` | Loads both desks headlessly and records any errors |
| `scripts/value_estimate.py` | Turns the measured forecast gain into the yearly value range, with its assumptions |
| `data/hotel_bookings.csv` | The final dataset (119,390 bookings, July 2015 to August 2017) |
| `models/cancel_model.joblib` | The trained model the app uses |
| `results/` | Model comparison results |

## How it works

1. **Data.** Fields only known after a guest arrives or cancels (status, status date, assigned room,
   booking changes, waiting days, country, parking) are removed so the model can't see the answer.
2. **Model.** Ten model types were compared, each with and without rolling 1, 3, 6 and 12-month
   cancellation trends, on an 80/20 random split and on a monthly expanding window over 2017. Models
   were ranked by Brier score (are the predicted chances right?) and by nightly forecast error.
   Gradient boosting with trend features won the expanding window.
3. **Shipped model.** The same algorithm is trained on weekly snapshots of the booking book, so it
   knows how long each booking has been on the book and how soon it arrives. A booking that has
   survived for weeks is less likely to cancel than a new one; snapshots capture that.
4. **Simulation.** The app treats 1 June 2017 as today (shifted to today's real date, same weekday).
   Bookings made before then form the book; bookings made after arrive as new requests.
5. **Mochi.** A router prompt turns each message into a read-only SQL query, a proposed action, or a
   plain answer. Queries can only read that desk's tables and return totals for 5 or more bookings.
   Actions are shown on a confirmation card and only a click carries them out.

## Retrain or re-run the comparison

```bash
python -m scripts.train                       # about 3 minutes
python -m scripts.compare_models --trend      # about 45 minutes for all models
python -m scripts.leakage_check
python -m scripts.evaluate_holdout
python -m scripts.agent_eval
python -m scripts.value_estimate
python -m scripts.app_smoke
```

## Deploying

The app runs on Railway: `railway.json` holds the start command and health check. Set
`GROQ_API_KEY` and, optionally, `APP_PASSCODE` (a team passcode) as Railway variables.

## Built now vs needed for production

| Built now | Needed for a real roll-out |
| --- | --- |
| Simulated booking book and request stream | A live feed from the hotel's booking system |
| Actions change an in-memory copy, with undo | Write-back to the booking system, with audit export |
| Open link, optional team passcode | Single sign-on and per-user roles |
| Manual retraining script | Scheduled monthly retraining with drift alerts |
| Hotel sizes from the busiest night in the data (226 and 187 rooms) | The hotel's real room inventory |
