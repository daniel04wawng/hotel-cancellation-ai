from lusa import model
from lusa.config import DATA_TODAY, MODEL_PATH
from lusa.data import load_bookings


def main():
    df = load_bookings()
    bundle = model.train_shipped(df, DATA_TODAY)
    model.save(bundle)
    print(f"Trained {bundle['model_name']} on {bundle['rows']:,} snapshot rows of arrivals before "
          f"{bundle['trained_until']}; saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
