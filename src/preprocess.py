import pandas as pd

df = pd.read_csv("../data/solar_data_full.csv")
df = df.drop(columns=["datasetId", "endTime"])
df["startTime"] = pd.to_datetime(df["startTime"], utc=True)
df = df.sort_values("startTime").reset_index(drop=True)

full_range = pd.date_range(
    start=df["startTime"].min(),
    end=df["startTime"].max(),
    freq="15min",
)

df = df.set_index("startTime").reindex(full_range)
df["value"] = df["value"].fillna(0)
df.index.name = "startTime"
df["value"] = df["value"].clip(lower=0)
df.to_csv("../data/solar_data_clean.csv")