import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../data/solar_data_clean.csv", index_col="startTime", parse_dates=True)

# ---------------------------------------------------------------
# 1. Single day close-up (already done, kept for reference)
# ---------------------------------------------------------------
one_day = df.loc["2025-09-15"]
plt.figure(figsize=(10, 4))
plt.plot(one_day.index, one_day["value"])
plt.title("Solar Generation — 2025-09-15")
plt.xlabel("Time (UTC)")
plt.ylabel("Value")
plt.savefig("../plots/2025-09-15.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 2. One month close-up (already done, kept for reference)
# ---------------------------------------------------------------
one_month = df.loc["2025-09"]
plt.figure(figsize=(14, 4))
plt.plot(one_month.index, one_month["value"])
plt.title("Solar Generation — September 2025")
plt.xlabel("Date")
plt.ylabel("Value")
plt.savefig("../plots/september_2025.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 3. Zero-generation days
#    A day is "fully zero" if its MAX value that day is 0 —
#    not just mean/sum, since a mostly-cloudy day would also be
#    near-zero on those but isn't the same as "never generated".
# ---------------------------------------------------------------
daily_max = df["value"].resample("1D").max()
zero_days = daily_max[daily_max == 0]
print(f"Fully zero-generation days: {len(zero_days)}")
print(zero_days)
print()

# ---------------------------------------------------------------
# 4. Distribution of all readings
#    Expect a huge spike at 0 (nighttime, ~48% of rows) plus a
#    long tail of daytime generation values.
# ---------------------------------------------------------------
plt.figure(figsize=(10, 4))
plt.hist(df["value"], bins=100)
plt.title("Distribution of Solar Generation Values")
plt.xlabel("Value")
plt.ylabel("Count")
plt.savefig("../plots/value_distribution.png", dpi=150)
plt.close()

# Same histogram but excluding exact zeros, so the daytime shape
# isn't dwarfed by the nighttime spike
daytime_values = df[df["value"] > 0]["value"]
plt.figure(figsize=(10, 4))
plt.hist(daytime_values, bins=100)
plt.title("Distribution of Solar Generation Values (excluding 0)")
plt.xlabel("Value")
plt.ylabel("Count")
plt.savefig("../plots/value_distribution_nonzero.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 5. Outliers in context — which days do the high values fall on?
#    Same fence as before (Q3 + 3*IQR), but now grouped by date
#    so we can see if they cluster (real sunny peak days) or
#    scatter randomly (more suspicious).
# ---------------------------------------------------------------
q1, q3 = df["value"].quantile([0.25, 0.75])
iqr = q3 - q1
upper_fence = q3 + 3 * iqr

outliers = df[df["value"] > upper_fence]
print(f"Outlier readings above {upper_fence:.1f}: {len(outliers)}")

outliers_by_day = outliers.groupby(outliers.index.date).size().sort_values(ascending=False)
print("Outlier readings per day (top 15):")
print(outliers_by_day.head(15))
print()

# ---------------------------------------------------------------
# 6. Full year — daylight/seasonal pattern
#    Peak height and day-length should visibly shrink toward
#    winter and grow again toward summer.
# ---------------------------------------------------------------
plt.figure(figsize=(16, 4))
plt.plot(df.index, df["value"], linewidth=0.5)
plt.title("Solar Generation — Full Year")
plt.xlabel("Date")
plt.ylabel("Value")
plt.savefig("../plots/full_year.png", dpi=150)
plt.close()

print("Saved plots: 2025-09-15.png, september_2025.png, value_distribution.png,")
print("value_distribution_nonzero.png, full_year.png")