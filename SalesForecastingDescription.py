import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
import warnings
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

warnings.filterwarnings("ignore")
np.random.seed(42)

# -------- CONFIG --------
DATA_PATH = "train.csv"     # Kaggle Walmart sales dataset
PRED_HORIZON = 8            # Forecast horizon (weeks)
RANDOM_STATE = 42
# ------------------------


# -------- Feature Engineering --------
def make_features(df_in, lags=[1, 2, 3, 4, 8], rolling_windows=[3, 6]):
    df = df_in.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Time-based features
    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["weekofyear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["dayofweek"] = df["Date"].dt.dayofweek
    df["is_month_start"] = df["Date"].dt.is_month_start.astype(int)

    # Target (log transform for stability)
    df["y"] = np.log1p(df["Weekly_Sales"])

    # Lags
    for l in lags:
        df[f"lag_{l}"] = df["y"].shift(l)

    # Rolling means
    for w in rolling_windows:
        df[f"rmean_{w}"] = df["y"].shift(1).rolling(window=w).mean()

    df = df.dropna().reset_index(drop=True)
    return df


# -------- Model Selector --------
def get_model():
    try:
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, random_state=RANDOM_STATE
        )
    except:
        try:
            import xgboost as xgb
            return xgb.XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                random_state=RANDOM_STATE,
                verbosity=0,
            )
        except:
            return RandomForestRegressor(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
            )


# -------- Data Loading --------
if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    # Aggregate total weekly sales across all stores and depts
    series = (
        df.groupby("Date", as_index=False)["Weekly_Sales"]
        .sum()
        .sort_values("Date")
    )
else:
    raise FileNotFoundError("❌ train.csv not found in the script folder.")


# -------- Feature Engineering --------
df_feat = make_features(series)
X = df_feat.drop(columns=["Date", "Weekly_Sales", "y"])
y = df_feat["y"].values

# -------- Cross-validation (for validation graph) --------
tscv = TimeSeriesSplit(n_splits=4)
preds = np.zeros_like(y)

for train_idx, test_idx in tscv.split(X):
    model = get_model()
    model.fit(X.iloc[train_idx], y[train_idx])
    preds[test_idx] = model.predict(X.iloc[test_idx])

val_df = df_feat.copy()
val_df["pred_log"] = preds
val_df["pred"] = np.expm1(val_df["pred_log"])
val_df["actual"] = np.expm1(val_df["y"])

# -------- Train Final Model --------
model = get_model()
model.fit(X, y)

# -------- Forecast Future --------
full_df = pd.concat(
    [
        series[["Date", "Weekly_Sales"]],
        pd.DataFrame(
            {
                "Date": pd.date_range(
                    series["Date"].max() + pd.Timedelta(days=7),
                    periods=PRED_HORIZON,
                    freq="W-SAT",
                ),
                "Weekly_Sales": [np.nan] * PRED_HORIZON,
            }
        ),
    ],
    ignore_index=True,
)

for i in range(len(full_df)):
    if pd.isna(full_df.loc[i, "Weekly_Sales"]):
        temp = full_df.iloc[:i].copy().reset_index(drop=True)
        feats = make_features(temp)
        row_feat = feats.iloc[[-1]]
        Xpred = row_feat.drop(columns=["Date", "Weekly_Sales", "y"])
        yhat_log = model.predict(Xpred)[0]
        full_df.loc[i, "Weekly_Sales"] = np.expm1(yhat_log)

forecast = full_df[full_df["Date"] > series["Date"].max()].reset_index(drop=True)


# -------- Tkinter UI with Scroll --------
root = tk.Tk()
root.title("📊 Walmart Sales Forecasting Dashboard")
root.state("zoomed")   # Fullscreen mode

# Scrollable Canvas
canvas = tk.Canvas(root)
scrollbar = ttk.Scrollbar(root, orient="vertical", command=canvas.yview)
scroll_frame = ttk.Frame(canvas)

scroll_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
)

canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# -------- Content inside scrollable frame --------
title_label = tk.Label(
    scroll_frame,
    text="📊 Walmart Sales Forecasting Dashboard",
    font=("Arial", 26, "bold"),  # Bigger title
)
title_label.pack(pady=25)

# Forecast Table
frame = ttk.Frame(scroll_frame)
frame.pack(pady=20, fill="x")

style = ttk.Style()
style.configure("Treeview.Heading", font=("Arial", 16, "bold"))  # Header font
style.configure("Treeview", font=("Arial", 14))  # Row font size

tree = ttk.Treeview(frame, columns=("Date", "Sales"), show="headings", height=10)
tree.heading("Date", text="Date")
tree.heading("Sales", text="Forecast Sales ($)")
tree.column("Date", width=180, anchor="center")
tree.column("Sales", width=250, anchor="center")

for _, row in forecast.iterrows():
    tree.insert(
        "",
        "end",
        values=(row["Date"].strftime("%Y-%m-%d"), f"{row['Weekly_Sales']:.2f}"),
    )
tree.pack(expand=True, fill="x")

# -------- Graph 1: Validation --------
fig1, ax1 = plt.subplots(figsize=(15, 8))  # Bigger graph
ax1.plot(val_df["Date"], val_df["actual"], label="Actual", linewidth=2)
ax1.plot(val_df["Date"], val_df["pred"], linestyle="--", label="Predicted", color="orange")
ax1.set_title("Validation: Actual vs Predicted", fontsize=18)
ax1.set_xlabel("Date", fontsize=15)
ax1.set_ylabel("Weekly Sales", fontsize=15)
ax1.legend(fontsize=13)
ax1.grid(True, linestyle="--", alpha=0.6)

canvas1 = FigureCanvasTkAgg(fig1, master=scroll_frame)
canvas1.draw()
canvas1.get_tk_widget().pack(pady=20)

# -------- Graph 2: History + Forecast --------
fig2, ax2 = plt.subplots(figsize=(15, 8))  # Bigger graph
ax2.plot(series["Date"], series["Weekly_Sales"], label="History", linewidth=2)
ax2.plot(
    forecast["Date"], forecast["Weekly_Sales"],
    marker="o", linestyle="--", label="Forecast", color="red"
)
ax2.set_title(f"Forecast (Next {PRED_HORIZON} Weeks)", fontsize=18)
ax2.set_xlabel("Date", fontsize=15)
ax2.set_ylabel("Weekly Sales", fontsize=15)
ax2.legend(fontsize=13)
ax2.grid(True, linestyle="--", alpha=0.6)

canvas2 = FigureCanvasTkAgg(fig2, master=scroll_frame)
canvas2.draw()
canvas2.get_tk_widget().pack(pady=20)

# -------- Exit Handling --------
def safe_exit():
    root.quit()
    root.destroy()
    plt.close("all")
    sys.exit(0)

exit_btn = tk.Button(
    scroll_frame,
    text="Exit",
    command=safe_exit,
    bg="red",
    fg="white",
    font=("Arial", 16, "bold"),  # Bigger button font
    padx=25,
    pady=12,
)
exit_btn.pack(pady=30)

root.protocol("WM_DELETE_WINDOW", safe_exit)
root.mainloop()
