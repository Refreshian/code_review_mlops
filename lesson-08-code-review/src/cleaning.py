import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["fare_amount", "pickup_datetime"])
    df = df[df["fare_amount"] > 0]
    df = df[df["fare_amount"] < 500]
    df = df.drop_duplicates()
    return df
