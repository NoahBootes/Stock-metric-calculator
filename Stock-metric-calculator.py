# ===== SETTINGS =====
import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage

folder_path = "."
start_date = "2025-04-28"
end_date = "2025-07-25"
benchmark_file = "MSCI_april.csv"
risk_free_rate_annual = 0.07
risk_free_rate_daily = (1 + risk_free_rate_annual) ** (1 / 252) - 1
# %%


# ===== LOAD AND CLEAN DATA =====
all_files = glob.glob(os.path.join(folder_path, "*.csv"))
data_dict = {}

for file in all_files:
    etf_name = os.path.basename(file).replace(".csv", "").replace("_etf", "").replace("_april", "").upper()
    df = pd.read_csv(file)
    df.columns = df.columns.str.lower()

    # Detect price column
    price_col = None
    for col in df.columns:
        if "price" in col or "close" in col:
            price_col = col
            break
    if "date" not in df.columns or price_col is None:
        print(f"Skipping {etf_name}: No valid date/price column")
        continue

    # Clean and standardize price column
    df = df[["date", price_col]].rename(columns={price_col: "price"})
    df["price"] = df["price"].astype(str).str.replace(r"[\$,]", "", regex=True)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # Parse dates as DD/MM/YYYY (dayfirst=True)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

    # Drop bad rows
    df = df.dropna(subset=["date", "price"])

    # ✅ Flip if dates are in descending order
    if df["date"].iloc[0] > df["date"].iloc[-1]:
        df = df.sort_values("date")

    # ✅ Filter to date range
    df = df[(df["date"] >= pd.to_datetime(start_date)) & (df["date"] <= pd.to_datetime(end_date))]
    df = df.set_index("date")

    if df.empty:
        print(f"Warning: {etf_name} has no data after cleaning and filtering.")
    else:
        data_dict[etf_name] = df

# Combine all ETFs into single aligned dataframe
all_prices = pd.concat(data_dict.values(), axis=1)
all_prices.columns = list(data_dict.keys())
all_prices = all_prices.sort_index().ffill().bfill()

# Split benchmark and ETF data
benchmark = all_prices[["MSCI"]]
etfs = all_prices.drop(columns=["MSCI"], errors="ignore")

print("Data loaded and aligned:")
print(all_prices.head())



# %%
# ===== HELPER FUNCTIONS =====
def calc_cagr(prices):
    start_val, end_val = prices.iloc[0], prices.iloc[-1]
    days = (prices.index[-1] - prices.index[0]).days
    return (end_val / start_val) ** (365 / days) - 1

def calc_annual_std(returns):
    return returns.std() * np.sqrt(365)

def sharpe_ratio(returns):
    excess = returns - risk_free_rate_daily
    return np.mean(excess) / np.std(excess) * np.sqrt(365)

def sortino_ratio(returns):
    excess = returns - risk_free_rate_daily
    downside = excess[excess < 0]
    return np.mean(excess) / np.std(downside) * np.sqrt(365) if np.std(downside) != 0 else np.nan

def max_drawdown(prices):
    return (prices / prices.cummax() - 1).min()

def calmar_ratio(prices):
    mdd = abs(max_drawdown(prices))
    return calc_cagr(prices) / mdd if mdd != 0 else np.nan

def beta(y, x):
    return np.cov(y, x)[0][1] / np.var(x)

def upside_beta(y, x):
    return np.cov(y[x > 0], x[x > 0])[0][1] / np.var(x[x > 0])

def downside_beta(y, x):
    return np.cov(y[x < 0], x[x < 0])[0][1] / np.var(x[x < 0])

def treynor_ratio(cagr, beta_val):
    if beta_val is None or np.isnan(beta_val) or beta_val == 0:
        return np.nan
    return (cagr - risk_free_rate_annual) / beta_val

def alpha(y, x, b):
    return y.mean() * 365 - (risk_free_rate_annual + b * (x.mean() * 365 - risk_free_rate_annual))

def jensens_alpha(y, x, b):
    return (y.mean() * 365) - (risk_free_rate_annual + b * (x.mean() * 365 - risk_free_rate_annual))

def upside_capture(y, x):
    mask = x > 0
    if x[mask].empty or y[mask].empty:
        return np.nan
    return (y[mask].mean() / x[mask].mean()) * 100

def downside_capture(y, x):
    mask = x < 0
    if x[mask].empty or y[mask].empty:
        return np.nan
    return (y[mask].mean() / x[mask].mean()) * 100

def tracking_error(y, x):
    return (y - x).std() * np.sqrt(365)

# %%
# ===== CALCULATE METRICS =====
daily_returns = etfs.pct_change(fill_method=None).dropna()
bm_returns = benchmark.pct_change(fill_method=None).dropna()
daily_returns, bm_returns = daily_returns.align(bm_returns, join="inner", axis=0)
bm = bm_returns["MSCI"]

results = {}
for etf in daily_returns.columns:
    y = daily_returns[etf]
    prices = etfs[etf]
    
    if len(prices) < 2:
        print(f"Skipping {etf} due to insufficient data.")
        continue

    b = beta(y, bm)

    # Calculate return metrics
    total_return = ((prices.iloc[-1] / prices.iloc[0]) - 1) * 100
    cagr_val = calc_cagr(prices)
    excess_return_annual = cagr_val - risk_free_rate_annual
    treynor_val = excess_return_annual / b if b != 0 and not np.isnan(b) else np.nan

    # Capture
    uc = upside_capture(y, bm)
    dc = downside_capture(y, bm)
    cap_ratio = uc / dc if dc != 0 and not np.isnan(uc) and not np.isnan(dc) else np.nan

    results[etf] = {
        "Total Period Return (%)": total_return,
        "CAGR (%)": cagr_val * 100,
        "Annual Std Dev (%)": calc_annual_std(y) * 100,
        "Sharpe Ratio": sharpe_ratio(y),
        "Sortino Ratio": sortino_ratio(y),
        "Max Drawdown (%)": max_drawdown(prices) * 100,
        "Calmar Ratio": calmar_ratio(prices),
        "Beta": b,
        "Upside Beta": upside_beta(y, bm),
        "Downside Beta": downside_beta(y, bm),
        "Treynor Ratio": treynor_val,
        "Alpha (%)": alpha(y, bm, b) * 100,
        "Jensen's Alpha (%)": jensens_alpha(y, bm, b) * 100,
        "Upside Capture (%)": uc,
        "Downside Capture (%)": dc,
        "Capture Ratio": cap_ratio,
        "Correlation": y.corr(bm),
        "Tracking Error (%)": tracking_error(y, bm) * 100
    }

metrics_df = pd.DataFrame(results).T
print(metrics_df)


# %%

# ===== SAVE OUTPUT =====

metrics_df_T = metrics_df.T

# Save as CSV and Excel
metrics_df_T.to_csv("ETF_metrics.csv")
metrics_df_T.to_excel("ETF_metrics.xlsx")

print("Metrics saved to ETF_metrics.csv and ETF_metrics.xlsx (tickers as columns)")

# %%

# ===== PLOT AND EMBED CHARTS IN EXCEL =====


# Split columns into percent and ratio metrics
percent_metrics = [col for col in metrics_df.columns if "(%)" in col]
ratio_metrics = [col for col in metrics_df.columns if "(%)" not in col]

# Save chart images
percent_chart_path = "percent_metrics_chart.png"
ratio_chart_path = "ratio_metrics_chart.png"

# Plot percentage metrics
metrics_df[percent_metrics].plot(kind="bar", figsize=(14, 6))
plt.title("ETF Percentage Metrics Comparison")
plt.ylabel("Percentage")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(percent_chart_path)
plt.close()

# Plot ratio metrics
metrics_df[ratio_metrics].plot(kind="bar", figsize=(14, 6))
plt.title("ETF Ratio Metrics Comparison")
plt.ylabel("Value")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(ratio_chart_path)
plt.close()

# Embed images in Excel file
wb = load_workbook("ETF_metrics.xlsx")
ws = wb.active

# Insert images
ws.add_image(XLImage(percent_chart_path), "H2")
ws.add_image(XLImage(ratio_chart_path), "H30")

wb.save("ETF_metrics.xlsx")

# %%

print(f"\n=== {etf} ===")
print("Upside Capture:", uc)
print("Downside Capture:", dc)
print("Capture Ratio:", cap_ratio)
print("Correlation with benchmark:", y.corr(bm))
print("Sample ETF returns:\n", y.head(3))
print("Sample Benchmark returns:\n", bm.head(3))


