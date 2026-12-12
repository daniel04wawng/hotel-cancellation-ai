import pandas as pd
from streamlit.testing.v1 import AppTest

from lusa.config import RESULTS_DIR, ROOT

DESKS = ("revenue", "sales")


def main():
    rows = []
    for desk in DESKS:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
        app.query_params["desk"] = desk
        app.run()
        errors = [str(e.value) for e in app.exception]
        rows.append({"desk": desk, "loaded_without_errors": not errors, "errors": " | ".join(errors)[:300]})
        print(f"{desk}: {'OK' if not errors else errors}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "app_smoke.csv", index=False)


if __name__ == "__main__":
    main()
