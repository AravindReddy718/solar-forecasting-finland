import pandas as pd
import numpy as np
# pyrefly: ignore [missing-import]
import pvlib

df = pd.read_csv("../data/solar_data_clean.csv", index_col="startTime", parse_dates=True)

df.index = df.index.tz_convert("Europe/Helsinki")

df["hour"] = df.index.hour
df["minute"] = df.index.minute
df["day"] = df.index.day
df["month"] = df.index.month
df["day_of_week"] = df.index.dayofweek
df["day_of_year"] = df.index.dayofyear

df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["day_of_year_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
df["day_of_year_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

df["lag_15min"] = df["value"].shift(1)
df["lag_1hr"] = df["value"].shift(4)
df["lag_24hr"] = df["value"].shift(96)
df["lag_7d"] = df["value"].shift(672)

df["rolling_mean_1hr"] = df["value"].rolling(window=4).mean()
df["rolling_std_1hr"] = df["value"].rolling(window=4).std()
df["rolling_min_1hr"] = df["value"].rolling(window=4).min()
df["rolling_max_1hr"] = df["value"].rolling(window=4).max()

df["rolling_mean_3hr"] = df["value"].rolling(window=12).mean()
df["rolling_std_3hr"] = df["value"].rolling(window=12).std()
df["rolling_min_3hr"] = df["value"].rolling(window=12).min()
df["rolling_max_3hr"] = df["value"].rolling(window=12).max()

df["diff"] = df["value"] - df["lag_15min"]

LATITUDE = 60.17
LONGITUDE = 24.94

solar_position = pvlib.solarposition.get_solarposition(
    time=df.index,
    latitude=LATITUDE,
    longitude=LONGITUDE,
)

df["solar_elevation"] = solar_position["elevation"]
df["daylight_flag"] = (df["solar_elevation"] > 0).astype(int)

df = df.dropna()

df["target"] = df["value"].shift(-1)
df = df.dropna(subset=["target"])

df.to_csv("../data/solar_data_features.csv")