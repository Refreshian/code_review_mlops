import pandas as pd
from src.data import load_data
from src.cleaning import clean_data
from src.features import add_time_features


def test_load_data():
    df = load_data("data/uber.csv")
    assert not df.empty


def test_clean_data_removes_negative_fares():
    df = pd.DataFrame(
        {
            "fare_amount": [10.0, -5.0, 15.0],
            "pickup_datetime": ["2020-01-01 10:00:00"] * 3,
        }
    )
    cleaned = clean_data(df)
    assert (cleaned["fare_amount"] > 0).all()


def test_clean_data_drops_missing_values():
    df = pd.DataFrame(
        {
            "fare_amount": [10.0, None, 15.0],
            "pickup_datetime": ["2020-01-01 10:00:00", "2020-01-01 11:00:00", None],
        }
    )
    cleaned = clean_data(df)
    assert cleaned.isna().sum().sum() == 0


def test_add_time_features_creates_hour_and_day_of_week():
    df = pd.DataFrame({"pickup_datetime": ["2020-01-01 10:00:00"]})
    result = add_time_features(df)
    assert "hour" in result.columns
    assert "day_of_week" in result.columns
    assert "pickup_datetime" not in result.columns
