# %% Step 7: load and validate
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
Path("outputs").mkdir(exist_ok=True)

CATS = ["iphone", "mac", "ipad", "wearables", "services"]
ALL = CATS + ["total"]

df = pd.read_csv("data/apple_quarterly_revenue_2021_2025.csv")
df["qnum"] = df["quarter"].str[1].astype(int)
df = df.sort_values(["fiscal_year", "qnum"]).reset_index(drop=True)
df["label"] = df["fiscal_year"].astype(str) + " " + df["quarter"]

assert len(df) == 20
assert not df.duplicated(["fiscal_year", "quarter"]).any()
assert df[ALL].notna().all().all()
assert (df[CATS].sum(axis=1) == df["total"]).all()
print("Data validation passed")

train = df[df.fiscal_year <= 2024]   # 16 quarters
test = df[df.fiscal_year == 2025]    # 4 quarters
print(train.shape, test.shape)

# %% Step 8: EDA
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, c in zip(axes.flat, ALL):
    ax.plot(df["label"], df[c], marker="o")
    ax.set_title(c.title())
    ax.tick_params(axis="x", rotation=90)
plt.tight_layout()
plt.savefig("outputs/eda_categories.png", dpi=150)

yoy = df.set_index("label")[ALL].pct_change(4) * 100
print(yoy.round(1).dropna())

# %% Step 9: models
def naive(y, h):
    return np.repeat(y[-1], h)

def seasonal_naive(y, h, m=4):
    return np.array([y[-m + (i % m)] for i in range(h)])

def seasonal_naive_growth(y, h, m=4):
    growth = y[-m:].sum() / y[-2 * m:-m].sum()
    return seasonal_naive(y, h, m) * growth

def holt_winters(y, h, m=4):
    fit = ExponentialSmoothing(
        y, trend="add", seasonal="mul", seasonal_periods=m,
        initialization_method="estimated").fit()
    return np.asarray(fit.forecast(h))

def holt_winters_damped(y, h, m=4):
    fit = ExponentialSmoothing(
        y, trend="add", damped_trend=True, seasonal="mul",
        seasonal_periods=m, initialization_method="estimated").fit()
    return np.asarray(fit.forecast(h))

MODELS = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "seasonal_naive_growth": seasonal_naive_growth,
    "holt_winters": holt_winters,
    "holt_winters_damped": holt_winters_damped,
}

# %% Step 10: forecast FY2025 using only FY2021-2024
rows = []
for c in ALL:
    y_train = train[c].to_numpy(float)
    for name, fn in MODELS.items():
        fc = fn(y_train, 4)
        for i, (_, r) in enumerate(test.iterrows()):
            rows.append(dict(category=c, model=name,
                             fiscal_year=r.fiscal_year, quarter=r.quarter,
                             actual=float(r[c]), forecast=float(fc[i])))
res = pd.DataFrame(rows)

# bottom-up total = sum of the 5 category forecasts
bu = (res[res.category.isin(CATS)]
      .groupby(["model", "fiscal_year", "quarter"], as_index=False)[["actual", "forecast"]]
      .sum())
bu["category"] = "total_bottom_up"
res = pd.concat([res, bu], ignore_index=True)

res["var_usd"] = res.actual - res.forecast
res["var_pct"] = res.var_usd / res.forecast * 100
res.to_csv("outputs/all_forecasts.csv", index=False)

# %% Step 11: accuracy scorecard
def score(g):
    e = g.actual - g.forecast
    return pd.Series({
        "MAE": e.abs().mean(),
        "RMSE": np.sqrt((e ** 2).mean()),
        "MAPE_%": (e.abs() / g.actual).mean() * 100,
        "Bias_%": (e / g.actual).mean() * 100,   # negative = over-forecast
    })

scores = res.groupby(["category", "model"]).apply(score).round(2)
scores.to_csv("outputs/scorecard.csv")

print("MAPE % (lower is better)")
print(scores["MAPE_%"].unstack("model"))
print("\nBias % (negative = over-forecast, positive = under-forecast)")
print(scores["Bias_%"].unstack("model"))

# %% Step 12: variance analysis for the best model
best = "seasonal_naive_growth"

v = res[(res.model == best) & (res.category.isin(CATS))].copy()
grp = v.groupby(["fiscal_year", "quarter"])["var_usd"]
v["share_of_abs_var_%"] = grp.transform(lambda s: s.abs() / s.abs().sum() * 100)
v["flag_over_5pct"] = v.var_pct.abs() > 5
v = v.round(2)
v.to_csv("outputs/variance_table.csv", index=False)

print("\nFlagged variances (|var| > 5%)")
print(v[v.flag_over_5pct][["category", "quarter", "actual", "forecast", "var_usd", "var_pct"]])

print("\nTotal-level variance by quarter (best model, bottom-up)")
tot = res[(res.model == best) & (res.category == "total_bottom_up")]
print(tot[["quarter", "actual", "forecast", "var_usd", "var_pct"]].round(2))

# %% Step 13: rolling-origin backtest (1-step-ahead over the last 8 quarters)
bt = []
for c in ALL:
    y = df[c].to_numpy(float)
    for origin in range(12, 20):
        for name, fn in MODELS.items():
            bt.append(dict(category=c, model=name, label=df.label[origin],
                           actual=y[origin], forecast=fn(y[:origin], 1)[0]))
bt = pd.DataFrame(bt)
bt_scores = bt.groupby(["category", "model"]).apply(score).round(2)
bt_scores.to_csv("outputs/backtest_scorecard.csv")
print("\nBacktest MAPE % (lower is better)")
print(bt_scores["MAPE_%"].unstack("model"))

# %% Step 14: charts
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, c in zip(axes.flat, ALL):
    ax.plot(train["label"], train[c], color="gray", label="Train (actual)")
    ax.plot(test["label"], test[c], marker="o", color="black", label="FY25 actual")
    f = res[(res.model == best) & (res.category == c)]
    ax.plot(test["label"], f.forecast.values, marker="s", ls="--", color="tab:red", label="Forecast")
    ax.set_title(c.title())
    ax.tick_params(axis="x", rotation=90)
axes[0, 0].legend()
plt.tight_layout()
plt.savefig("outputs/actual_vs_forecast.png", dpi=150)

hm = v.assign(period=v.fiscal_year.astype(str) + " " + v.quarter)
pivot = hm.pivot(index="category", columns="period", values="var_pct")
plt.figure(figsize=(8, 4))
sns.heatmap(pivot, annot=True, fmt=".1f", center=0, cmap="RdYlGn")
plt.title(f"Variance % (actual vs forecast): {best}")
plt.tight_layout()
plt.savefig("outputs/variance_heatmap.png", dpi=150)
print("\nCharts saved to outputs/")


# %% Presentation visuals
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
x = np.arange(len(df)); xt = x[16:]
bu = res[(res.model == best) & (res.category == "total_bottom_up")].reset_index(drop=True)
fc_tot, act_tot = bu.forecast.values, bu.actual.values

# ---- Chart 1: WHAT we predicted ----
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(x[:16], train.total, color="gray", marker="o", label="History (FY21-24)")
ax.plot(xt, act_tot, color="black", marker="o", label="Actual FY25")
ax.plot(xt, fc_tot, color="tab:red", ls="--", marker="s", label="Our forecast")
ax.fill_between(xt, fc_tot, act_tot, color="tab:red", alpha=0.15, label="Forecast miss")
ax.axvline(15.5, color="k", lw=0.8, ls=":")
ax.text(15.6, df.total.min(), "  forecast period", va="bottom")
for i in range(4):
    pct = (act_tot[i] - fc_tot[i]) / fc_tot[i] * 100
    ax.annotate(f"{pct:+.1f}%", (xt[i], max(act_tot[i], fc_tot[i]) + 1500), ha="center", fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(df.label, rotation=90)
ax.set_ylabel("Revenue ($M)"); ax.set_title("Apple total revenue: our FY2025 forecast vs actual")
ax.legend(); plt.tight_layout(); plt.savefig("outputs/viz1_forecast_vs_actual.png", dpi=150); plt.close()

# ---- Chart 2: HOW we predicted ----
growth = train.total.values[-4:].sum() / train.total.values[-8:-4].sum()
prev = train.total.values[-4:]
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
xx = np.arange(4); w = 0.27
axes[0].bar(xx - w, prev, w, color="lightgray", label="FY24 actual")
axes[0].bar(xx, fc_tot, w, color="tab:red", label="FY25 forecast")
axes[0].bar(xx + w, act_tot, w, color="black", label="FY25 actual")
axes[0].set_xticks(xx); axes[0].set_xticklabels(test.quarter)
axes[0].set_title("The recipe: same quarter last year\n x recent growth (per category, then summed)")
axes[0].legend(); axes[0].set_ylabel("$M")

m1 = scores.loc["total"]["MAPE_%"].sort_values()
axes[1].barh(m1.index, m1.values, color=["tab:red" if i == best else "lightgray" for i in m1.index])
axes[1].set_title("Which model? FY25 error (MAPE %), total"); axes[1].invert_yaxis()

m2 = bt_scores.loc["total"]["MAPE_%"].sort_values()
axes[2].barh(m2.index, m2.values, color=["tab:red" if i == best else "lightgray" for i in m2.index])
axes[2].set_title("Does it hold up? Backtest error (MAPE %), last 8 qtrs"); axes[2].invert_yaxis()
plt.tight_layout(); plt.savefig("outputs/viz2_method.png", dpi=150); plt.close()

# ---- Chart 3: WHERE we were off (dollars, by category) ----
piv = v.pivot(index="quarter", columns="category", values="var_usd")[CATS]
ax = piv.plot(kind="bar", stacked=True, figsize=(10, 5), colormap="tab10", width=0.6)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("Actual minus forecast ($M)"); ax.set_xlabel("FY2025 quarter")
ax.set_title("Where the miss came from: dollar variance by category")
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig("outputs/viz3_miss_by_category.png", dpi=150); plt.close()

# ---- Chart 4: WHY (mechanically): assumed growth vs real growth ----
rows4 = []
for c in CATS + ["total"]:
    assumed = (train[c].values[-4:].sum() / train[c].values[-8:-4].sum() - 1) * 100
    actual = (test[c].sum() / train[c].values[-4:].sum() - 1) * 100
    rows4.append((c, assumed, actual))
g = pd.DataFrame(rows4, columns=["category", "assumed", "actual"]).set_index("category")
ax = g.plot(kind="bar", figsize=(10, 5), color=["lightgray", "black"], width=0.7)
ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("Growth vs prior year (%)")
ax.set_title("What we assumed vs what happened (FY25 growth)")
ax.legend(["Growth the model assumed (FY24 vs FY23)", "Actual FY25 growth"])
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig("outputs/viz4_assumed_vs_actual_growth.png", dpi=150); plt.close()

# ---- Chart 5: category x quarter variance heatmap ----
hm = v.pivot(index="category", columns="quarter", values="var_pct").loc[CATS]
plt.figure(figsize=(7, 4.5))
sns.heatmap(hm, annot=True, fmt=".1f", center=0, cmap="RdYlGn", cbar_kws={"label": "Variance %"})
plt.title("Variance % by category and quarter (green = Apple beat forecast)")
plt.tight_layout(); plt.savefig("outputs/viz5_heatmap.png", dpi=150); plt.close()
print("Saved viz1-viz5 to outputs/")

# %% Chart: FY2025 forecast vs actual (total revenue)
tot = res[(res.model == best) & (res.category == "total_bottom_up")].reset_index(drop=True)

labels = ["Q1 (Oct-Dec)", "Q2 (Jan-Mar)", "Q3 (Apr-Jun)", "Q4 (Jul-Sep)"]
forecast_b = tot.forecast / 1000   # convert $M to $B
actual_b = tot.actual / 1000

xpos = np.arange(4)
w = 0.38

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(xpos - w/2, forecast_b, w, label="Our forecast", color="tab:red")
ax.bar(xpos + w/2, actual_b, w, label="Actual (Apple reported)", color="black")

# label each pair with the % miss
for i in range(4):
    pct = (tot.actual[i] - tot.forecast[i]) / tot.forecast[i] * 100
    ax.text(xpos[i], max(forecast_b[i], actual_b[i]) + 2, f"{pct:+.1f}%",
            ha="center", fontweight="bold")

ax.set_xticks(xpos)
ax.set_xticklabels(labels)
ax.set_ylabel("Revenue ($B)")
ax.set_xlabel("FY2025 quarter")
ax.set_title("Apple FY2025 total revenue: our forecast vs actual")
ax.set_ylim(0, 145)
ax.legend()
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("outputs/forecast_vs_actual_bar.png", dpi=150)
plt.show()



# %% Step 15: Forecast FY2026 using FY2021–2025 data

# Use all 20 historical quarters
train_2026 = df.copy()

# Forecast each product category
forecast_2026 = pd.DataFrame({
    "fiscal_year": [2026] * 4,
    "quarter": ["Q1", "Q2", "Q3", "Q4"]
})

for category in CATS:
    historical = train_2026[category].to_numpy(dtype=float)

    predictions = seasonal_naive_growth(historical, 4)

    forecast_2026[category] = predictions.round(2)

# Add the category forecasts to get total revenue
forecast_2026["total"] = forecast_2026[CATS].sum(axis=1)

# Save forecast results
forecast_2026.to_csv(
    "outputs/apple_2026_forecast.csv",
    index=False
)

print("\nApple FY2026 Revenue Forecast (USD millions):")
print(forecast_2026.to_string(index=False))




# %% Step 16: Compare FY2026 forecast with actual revenue

# Load Apple's actual FY2026 revenue
actual_2026 = pd.read_csv(
    "data/apple_quarterly_revenue_2026_actual.csv"
)

# Combine predictions and actual results
comparison_2026 = forecast_2026.merge(
    actual_2026,
    on=["fiscal_year", "quarter"],
    suffixes=("_forecast", "_actual"),
    validate="one_to_one"
)

# Calculate total revenue differences
comparison_2026["variance"] = (
    comparison_2026["total_actual"]
    - comparison_2026["total_forecast"]
)

comparison_2026["variance_pct"] = (
    comparison_2026["variance"]
    / comparison_2026["total_forecast"]
) * 100

# Display results
print("\nFY2026 Forecast vs Actual (USD millions):")

print(comparison_2026[
    ["quarter", "total_forecast", "total_actual",
     "variance", "variance_pct"]
].round(2).to_string(index=False))

# Save comparison
comparison_2026.to_csv(
    "outputs/2026_comparison.csv",
    index=False
)




# %% Step 17: FY2026 variance by product category

# Calculate annual forecasts and actual revenue
category_results = []

for category in CATS:
    predicted = comparison_2026[f"{category}_forecast"].sum()
    actual = comparison_2026[f"{category}_actual"].sum()

    difference = actual - predicted
    variance_pct = (difference / predicted) * 100

    category_results.append({
        "category": category,
        "forecast": predicted,
        "actual": actual,
        "variance": difference,
        "variance_pct": variance_pct
    })

category_results = pd.DataFrame(category_results)

# Print results in USD billions
print("\nFY2026 Revenue Variance by Category (USD billions):")

display_results = category_results.copy()

for col in ["forecast", "actual", "variance"]:
    display_results[col] = display_results[col] / 1000

print(display_results.round(2).to_string(index=False))

# Save results
category_results.to_csv(
    "outputs/2026_category_variance.csv",
    index=False
)

# Create a bar chart showing revenue differences
plt.figure(figsize=(10, 6))

plt.bar(
    category_results["category"],
    category_results["variance"] / 1000
)

plt.axhline(0, color="black", linewidth=0.8)

plt.title("Apple FY2026: Actual Revenue Minus Forecast")
plt.xlabel("Product Category")
plt.ylabel("Revenue Difference (USD billions)")

plt.tight_layout()
plt.savefig("outputs/2026_category_variance.png", dpi=150)
plt.show()




# %% Step 18: FY2026 scenario analysis

iphone_2025 = df.loc[
    df["fiscal_year"] == 2025, "iphone"
].sum()

base_iphone = forecast_2026["iphone"].sum()
base_total = forecast_2026["total"].sum()

other_revenue = base_total - base_iphone

base_growth = (base_iphone / iphone_2025 - 1) * 100

scenarios = pd.DataFrame({
    "scenario": ["Downside", "Base Case", "Upside"],
    "iphone_growth_pct": [0, base_growth, 15]
})

scenarios["iphone_revenue"] = iphone_2025 * (
    1 + scenarios["iphone_growth_pct"] / 100
)

scenarios["total_revenue"] = (
    scenarios["iphone_revenue"] + other_revenue
)

scenarios["change_vs_base"] = (
    scenarios["total_revenue"] - base_total
)

print("\nFY2026 Scenario Analysis (USD millions):")
print(scenarios.round(2).to_string(index=False))

scenarios.to_csv(
    "outputs/2026_scenario_analysis.csv",
    index=False
)

# Scenario comparison chart
fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    scenarios["scenario"],
    scenarios["total_revenue"] / 1000,
    color=["indianred", "gray", "seagreen"]
)

ax.bar_label(bars, fmt="$%.1fB", padding=4)
ax.set_title("Apple FY2026 Revenue Scenarios")
ax.set_ylabel("Total Revenue (USD billions)")
ax.set_ylim(0, scenarios["total_revenue"].max() / 1000 * 1.15)

plt.tight_layout()
plt.savefig("outputs/2026_scenario_analysis.png", dpi=150)
plt.show()




# %% Step 19: Illustrative cash impact of revenue scenarios

cash_collection_rate = 0.90
cash_cost_rate = 0.60
inventory_investment_rate = 0.10

cash_scenarios = scenarios.copy()

cash_scenarios["cash_collections_change"] = (
    cash_scenarios["change_vs_base"]
    * cash_collection_rate
)

cash_scenarios["cash_cost_change"] = (
    cash_scenarios["change_vs_base"]
    * cash_cost_rate
)

cash_scenarios["inventory_investment_change"] = (
    cash_scenarios["change_vs_base"]
    * inventory_investment_rate
)

cash_scenarios["estimated_net_cash_impact"] = (
    cash_scenarios["cash_collections_change"]
    - cash_scenarios["cash_cost_change"]
    - cash_scenarios["inventory_investment_change"]
)

print("\nIllustrative Cash Impact (USD millions):")

print(cash_scenarios[
    ["scenario", "change_vs_base",
     "cash_collections_change", "cash_cost_change",
     "inventory_investment_change",
     "estimated_net_cash_impact"]
].round(2).to_string(index=False))

cash_scenarios.to_csv(
    "outputs/2026_cash_scenarios.csv",
    index=False
)




# %% Step 20: Final presentation visuals

# Chart 1: FY2026 forecast vs actual

x = np.arange(4)
w = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    x - w/2,
    comparison_2026["total_forecast"] / 1000,
    w, label="Forecast", color="tab:red"
)

ax.bar(
    x + w/2,
    comparison_2026["total_actual"] / 1000,
    w, label="Actual", color="black"
)

for i in range(4):
    pct = comparison_2026["variance_pct"].iloc[i]

    height = max(
        comparison_2026["total_forecast"].iloc[i],
        comparison_2026["total_actual"].iloc[i]
    ) / 1000

    ax.text(
        x[i], height + 2, f"{pct:+.1f}%",
        ha="center", fontweight="bold"
    )

ax.set_xticks(x)
ax.set_xticklabels(comparison_2026["quarter"])
ax.set_title("Apple FY2026: Forecast vs Actual Revenue")
ax.set_ylabel("Revenue (USD billions)")
ax.set_ylim(
    0, comparison_2026["total_actual"].max() / 1000 * 1.15
)
ax.legend()

plt.tight_layout()
plt.savefig("outputs/2026_forecast_vs_actual.png", dpi=150)
plt.close()


# Chart 2: Model accuracy comparison

model_errors = scores.loc[
    "total_bottom_up", "MAPE_%"
].sort_values()

model_names = {
    "naive": "Naive",
    "seasonal_naive": "Seasonal Naive",
    "seasonal_naive_growth": "Seasonal Naive + Growth",
    "holt_winters": "Holt-Winters",
    "holt_winters_damped": "Damped Holt-Winters"
}

fig, ax = plt.subplots(figsize=(10, 5))

colors = [
    "seagreen" if model == "seasonal_naive_growth"
    else "lightgray"
    for model in model_errors.index
]

bars = ax.barh(
    [model_names.get(m, m) for m in model_errors.index],
    model_errors.values,
    color=colors
)

ax.bar_label(bars, fmt="%.2f%%", padding=4)
ax.invert_yaxis()
ax.set_xlim(0, model_errors.max() * 1.2)
ax.set_title("FY2025 Forecasting Model Accuracy")
ax.set_xlabel("MAPE (%) - Lower is Better")

plt.tight_layout()
plt.savefig("outputs/model_accuracy_comparison.png", dpi=150)
plt.close()


# Chart 3: Estimated cash impact

fig, ax = plt.subplots(figsize=(9, 5))

cash_values = (
    cash_scenarios["estimated_net_cash_impact"] / 1000
)

bars = ax.bar(
    cash_scenarios["scenario"],
    cash_values,
    color=["indianred", "gray", "seagreen"]
)

ax.bar_label(bars, fmt="%+.2fB", padding=4)
ax.axhline(0, color="black", linewidth=0.8)

ax.set_title("Illustrative Cash Impact vs Base Case")
ax.set_ylabel("Estimated Cash Impact (USD billions)")
ax.margins(y=0.2)

plt.tight_layout()
plt.savefig("outputs/2026_cash_impact.png", dpi=150)
plt.show()

print("\nFinal presentation charts saved successfully.")
