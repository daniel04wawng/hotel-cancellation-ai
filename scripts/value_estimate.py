import pandas as pd

from lusa.config import EUR_TO_CAD, RESULTS_DIR
from lusa.data import load_bookings
from lusa.model import SHIPPED_MODEL

FLAT = "Flat historical rate (today)"
SHARE_THAT_COSTS_A_NIGHT_LOW = 0.5
SHARE_WALKED_HIGH = 0.5
WALK_COST_MULTIPLE = 3


def main():
    comparison = pd.read_csv(RESULTS_DIR / "all_models_with_trend.csv").set_index("model")
    fewer_rooms = comparison.loc[FLAT, "nightly_mae"] - comparison.loc[SHIPPED_MODEL, "nightly_mae"]
    df = load_bookings()
    room_rate = df.loc[df["is_canceled"] == 0, "adr"].mean() * EUR_TO_CAD
    low = fewer_rooms * SHARE_THAT_COSTS_A_NIGHT_LOW * room_rate * 365
    high_multiple = (1 - SHARE_WALKED_HIGH) + SHARE_WALKED_HIGH * WALK_COST_MULTIPLE
    high = fewer_rooms * high_multiple * room_rate * 365
    out = pd.DataFrame([{
        "fewer_rooms_misjudged_per_night": round(fewer_rooms, 2),
        "average_room_rate_cad": round(room_rate, 1),
        "low_assumption": f"{SHARE_THAT_COSTS_A_NIGHT_LOW:.0%} of misjudged rooms cost one night",
        "high_assumption": f"every misjudged room costs a night; {SHARE_WALKED_HIGH:.0%} are walked guests "
                           f"at {WALK_COST_MULTIPLE}x",
        "value_low_cad_per_year": round(low, -3),
        "value_high_cad_per_year": round(high, -3),
    }])
    out.to_csv(RESULTS_DIR / "value_estimate.csv", index=False)
    print(out.T.to_string(header=False))


if __name__ == "__main__":
    main()
