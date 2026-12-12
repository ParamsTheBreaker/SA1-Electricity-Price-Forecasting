import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import MSTL
from src.utils import set_style, save_fig, save_json

set_style()

sa1 = pd.read_csv("data/SA1_5min.csv", parse_dates=["interval_start_AEST"])
assert list(sa1.columns) == ["interval_start_AEST", "RRP", "TOTALDEMAND"]
assert sa1["RRP"].dtypes.kind == "f" and sa1["TOTALDEMAND"].dtypes.kind == "f"
# Read the data and check whether SA1_5min.csv can be read correctly

time = sa1["interval_start_AEST"]
assert time.isna().sum() == 0
assert time.is_unique and time.is_monotonic_increasing
# Uniqueness and strict monotonicity

dt = time.diff().dt.total_seconds().dropna()
assert (dt == 300).all(), dt.value_counts()
# Equal intervals

full = pd.date_range(time.min(), time.max(), freq="5min")
missing = full.difference(pd.DatetimeIndex(time))
assert len(missing) == 0
assert sa1[["RRP", "TOTALDEMAND"]].isna().sum().sum() == 0
# Find missing

per_day = time.dt.normalize().value_counts()
assert (per_day == 288).all()
assert time.duplicated().sum() == 0
# Point-in-time inspection

MPC  = {2022: 15100, 2023: 15500, 2024: 16600, 2025: 17500, 2026: 20300}
FREQ = 288
sa1["interval_start_AEST"] = pd.to_datetime(sa1["interval_start_AEST"])
sa1["year"] = sa1["interval_start_AEST"].dt.year

# Generate summary report
# storage path : results / summary_by_year.csv
def year_summary(df):
    df = df.copy()

    rows = []
    for y, sub in df.groupby("year", sort=True):
        t = sub["interval_start_AEST"]
        expected = len(pd.date_range(t.min().normalize(), t.max().normalize(), freq="D")) * FREQ
        rows.append({
            "year":        y,
            "expected":    expected,
            "real":        len(sub),
            "missing":     expected - len(sub),
            "NaN_price":   int(sub["RRP"].isna().sum()),
            "NaN_demand":  int(sub["TOTALDEMAND"].isna().sum()),
            "min_price":   sub["RRP"].min(),
            "max_price":   sub["RRP"].max(),
            "min_demand":  sub["TOTALDEMAND"].min(),
            "max_demand":  sub["TOTALDEMAND"].max(),
        })

    out = pd.DataFrame(rows).set_index("year")

    out.loc["summary"] = [
        out["expected"].sum(),
        out["real"].sum(),
        out["missing"].sum(),
        out["NaN_price"].sum(),
        out["NaN_demand"].sum(),
        df["RRP"].min(),
        df["RRP"].max(),
        df["TOTALDEMAND"].min(),
        df["TOTALDEMAND"].max(),
    ]
    return out

# summary = year_summary(sa1)
# summary.to_csv("results/summary_by_year.csv", encoding="utf-8")


price = sa1["RRP"].dropna()

# histogram
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(price, bins=200)
axes[0].set_title("RRP histogram")
axes[0].set_xlabel("RRP (AUD/MWh)")
axes[0].set_ylabel("Count")

axes[1].hist(price[price > 0], bins=200, log=True)
axes[1].set_title("RRP histogram (positive, log y)")
axes[1].set_xlabel("RRP (AUD/MWh)")
save_fig(fig, "rrp_hist")

# qq plot
fig, ax = plt.subplots(figsize=(6, 5))
stats.probplot(price, dist="norm", plot=ax)
ax.set_title("QQ plot of RRP vs Normal")
save_fig(fig, "rrp_qq")

# fourier transform of spectrum
x = sa1["RRP"].values - sa1["RRP"].mean()
freqs = np.fft.rfftfreq(len(x), d=5 / 60)
power = np.abs(np.fft.rfft(x))

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(freqs[1:], power[1:])
ax.set_xlabel("Frequency (1/hour)")
ax.set_ylabel("Power")
ax.set_title("FFT power spectrum")
ax.set_xlim(0, 1)
save_fig(fig, "fft_spectrum")

# boxplot by hour / weekday
sa1["hour"] = sa1["interval_start_AEST"].dt.hour
sa1["weekday"] = sa1["interval_start_AEST"].dt.dayofweek

fig, ax = plt.subplots(figsize=(14, 4))
sa1.boxplot(column="RRP", by="hour", ax=ax)
ax.set_title("RRP by hour")
ax.set_xlabel("Hour")
ax.set_ylabel("RRP (AUD/MWh)")
fig.suptitle("")
save_fig(fig, "rrp_by_hour")

fig, ax = plt.subplots(figsize=(10, 4))
sa1.boxplot(column="RRP", by="weekday", ax=ax)
ax.set_title("RRP by weekday")
ax.set_xlabel("Weekday (0=Mon)")
ax.set_ylabel("RRP (AUD/MWh)")
fig.suptitle("")
save_fig(fig, "rrp_by_weekday")


def stationarity(series, name=""):
    s = series.dropna()
    adf_p = adfuller(s, autolag="AIC")[1]
    kpss_p = kpss(s, regression="c", nlags="auto")[1]
    print(f"{name}: ADF p={adf_p:.4f}, KPSS p={kpss_p:.4f}")

# Full sample: hourly mean to avoid slow ADF on 420k points
sample = sa1.set_index("interval_start_AEST")["RRP"].resample("1h").mean().dropna()
stationarity(sample, "full_sample_hourly_mean")

# Year by year
rows = []
for y, sub in sa1.groupby("year"):
    s = sub.set_index("interval_start_AEST")["RRP"].resample("1h").mean().dropna()
    adf_p = adfuller(s, autolag="AIC")[1]
    kpss_p = kpss(s, regression="c", nlags="auto")[1]
    rows.append({"year": y, "adf_p": adf_p, "kpss_p": kpss_p})
    print(f"{y}: ADF p={adf_p:.4f}, KPSS p={kpss_p:.4f}")

pd.DataFrame(rows).to_csv("results/stationarity_by_year.csv", index=False)


# Use 2 weeks for plotting; full 420k points is slow
series = sa1.set_index("interval_start_AEST")["RRP"].iloc[:288 * 14]

fig, ax = plt.subplots(figsize=(12, 4))
plot_acf(series, lags=2016, ax=ax)
ax.set_title("ACF (2 weeks, lags up to 1 week)")
save_fig(fig, "acf")

fig, ax = plt.subplots(figsize=(12, 4))
plot_pacf(series, lags=288, ax=ax)
ax.set_title("PACF (lags up to 1 day)")
save_fig(fig, "pacf")


# MSTL is slow on large data; use 4 weeks
sub = sa1.set_index("interval_start_AEST")["RRP"].iloc[:288 * 28]
res = MSTL(sub, periods=(288, 2016)).fit()

fig = res.plot()
fig.set_size_inches(12, 10)
save_fig(fig, "mstl_decomposition")