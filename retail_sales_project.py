 
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error, accuracy_score, f1_score,
                             confusion_matrix, mean_absolute_percentage_error)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")

USE_OWN_CSV = None          # e.g. "superstore.csv"
OUT_DIR = "outputs"
CHART_DIR = os.path.join(OUT_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

 
def generate_dataset(seed=42, n_orders=4500):
    rng = np.random.default_rng(seed)
    catalog = {
        "Furniture": {"Chairs": (150, 600, .18), "Tables": (200, 900, .05),
                      "Bookcases": (100, 500, .10), "Furnishings": (15, 120, .25)},
        "Office Supplies": {"Paper": (5, 40, .40), "Binders": (5, 60, .30),
                            "Storage": (20, 200, .15), "Art": (5, 50, .30),
                            "Appliances": (30, 500, .20)},
        "Technology": {"Phones": (100, 900, .18), "Accessories": (15, 150, .25),
                       "Copiers": (500, 3000, .30), "Machines": (200, 1500, .05)},
    }
    sub_weights = {"Paper": 5, "Binders": 5, "Art": 3, "Storage": 3, "Appliances": 2,
                   "Chairs": 2, "Tables": 1.5, "Bookcases": 1.2, "Furnishings": 3,
                   "Phones": 2, "Accessories": 3.5, "Copiers": .4, "Machines": .8}
    flat = [(c, s, *v) for c, d in catalog.items() for s, v in d.items()]
    sw = np.array([sub_weights[f[1]] for f in flat], float); sw /= sw.sum()

    # Order dates with growth + seasonality (Nov/Dec peak, Sep bump)
    days = pd.date_range("2022-01-01", "2025-12-31")
    season = {1: .75, 2: .75, 3: .95, 4: .9, 5: .95, 6: .95,
              7: .9, 8: .95, 9: 1.3, 10: 1.0, 11: 1.6, 12: 1.7}
    w = np.array([season[d.month] * (1 + .22 * (d.year - 2022)) for d in days])
    w /= w.sum()
    order_dates = rng.choice(days, n_orders, p=w)

    regions = ["West", "East", "Central", "South"]
    rp = [.32, .29, .22, .17]
    n_cust = 900
    cust_ids = [f"CU-{i:04d}" for i in range(1, n_cust + 1)]
    cust_seg = dict(zip(cust_ids, rng.choice(
        ["Consumer", "Corporate", "Home Office"], n_cust, p=[.52, .30, .18])))
    cust_w = rng.pareto(2.2, n_cust) + 1; cust_w /= cust_w.sum()  # a few big buyers

    rows = []
    for i, od in enumerate(order_dates):
        oid = f"ORD-{pd.Timestamp(od).year}-{i + 1:05d}"
        cust = rng.choice(cust_ids, p=cust_w)
        region = rng.choice(regions, p=rp)
        ship = pd.Timestamp(od) + pd.Timedelta(days=int(rng.integers(2, 8)))
        # Central region is discounted more aggressively
        dp = [.45, .15, .15, .12, .08, .05] if region != "Central" else [.20, .12, .18, .22, .16, .12]
        for _ in range(rng.integers(1, 5)):
            c, s, lo, hi, m = flat[rng.choice(len(flat), p=sw)]
            price = round(float(rng.uniform(lo, hi)), 2)
            qty = int(rng.integers(1, 8))
            disc = float(rng.choice([0, .1, .2, .3, .4, .5], p=dp))
            sales = round(price * qty * (1 - disc), 2)
            rate = m - 0.75 * disc + rng.normal(0, .03)
            rows.append([oid, pd.Timestamp(od), ship, cust, cust_seg[cust], region,
                         c, s, f"{s} item #{rng.integers(1, 40)}", sales, qty,
                         disc, round(sales * rate, 2)])
    cols = ["Order ID", "Order Date", "Ship Date", "Customer ID", "Segment", "Region",
            "Category", "Sub-Category", "Product Name", "Sales", "Quantity",
            "Discount", "Profit"]
    return pd.DataFrame(rows, columns=cols)


if USE_OWN_CSV:
    df = pd.read_csv(USE_OWN_CSV, parse_dates=["Order Date"], encoding="latin-1")
    DATA_NOTE = f"User-supplied dataset: {USE_OWN_CSV}"
else:
    df = generate_dataset()
    df.to_csv(os.path.join(OUT_DIR, "retail_sales_data.csv"), index=False)
    DATA_NOTE = "Synthetic Superstore-style retail dataset (seed=42)"
 
raw_rows = len(df)
df = df.drop_duplicates()
df = df.dropna(subset=["Order Date", "Sales", "Profit"])
df["Order Date"] = pd.to_datetime(df["Order Date"])
df["Year"] = df["Order Date"].dt.year
df["Month"] = df["Order Date"].dt.month
df["YearMonth"] = df["Order Date"].dt.to_period("M")
df["Weekday"] = df["Order Date"].dt.day_name()
df["Profit Margin"] = df["Profit"] / df["Sales"]
df["Is Loss"] = (df["Profit"] < 0).astype(int)
df["Unit Price"] = df["Sales"] / (df["Quantity"] * (1 - df["Discount"]).replace(0, 1))
clean_rows = len(df)

 
total_sales, total_profit = df["Sales"].sum(), df["Profit"].sum()
overall_margin = total_profit / total_sales
n_orders, n_customers = df["Order ID"].nunique(), df["Customer ID"].nunique()
aov = df.groupby("Order ID")["Sales"].sum().mean()

yearly = df.groupby("Year")[["Sales", "Profit"]].sum()
yearly["Growth %"] = yearly["Sales"].pct_change() * 100
cat = df.groupby("Category")[["Sales", "Profit"]].sum()
cat["Margin %"] = cat["Profit"] / cat["Sales"] * 100
sub = df.groupby("Sub-Category")[["Sales", "Profit"]].sum().sort_values("Profit")
sub["Margin %"] = sub["Profit"] / sub["Sales"] * 100
reg = df.groupby("Region")[["Sales", "Profit"]].sum()
reg["Margin %"] = reg["Profit"] / reg["Sales"] * 100
seg = df.groupby("Segment")[["Sales", "Profit"]].sum()
seg["Margin %"] = seg["Profit"] / seg["Sales"] * 100
disc = df.groupby("Discount").agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"),
                                  Margin=("Profit Margin", "mean"),
                                  LossRate=("Is Loss", "mean"))
monthly = df.groupby("YearMonth")["Sales"].sum()
monthly.index = monthly.index.to_timestamp()
month_season = df.groupby("Month")["Sales"].sum()
cust_sales = df.groupby("Customer ID")["Sales"].sum().sort_values(ascending=False)
top10_share = cust_sales.head(int(len(cust_sales) * .10)).sum() / cust_sales.sum() * 100
loss_share = df["Is Loss"].mean() * 100
loss_amount = df.loc[df["Profit"] < 0, "Profit"].sum()
central_disc = df[df["Region"] == "Central"]["Discount"].mean() * 100
other_disc = df[df["Region"] != "Central"]["Discount"].mean() * 100
hi_disc = df[df["Discount"] >= .3]
hi_disc_profit = hi_disc["Profit"].sum()

# RFM customer segmentation
snap = df["Order Date"].max() + pd.Timedelta(days=1)
rfm = df.groupby("Customer ID").agg(
    Recency=("Order Date", lambda x: (snap - x.max()).days),
    Frequency=("Order ID", "nunique"), Monetary=("Sales", "sum"))
rfm["R"] = pd.qcut(rfm["Recency"], 4, labels=[4, 3, 2, 1]).astype(int)
rfm["F"] = pd.qcut(rfm["Frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
rfm["M"] = pd.qcut(rfm["Monetary"], 4, labels=[1, 2, 3, 4]).astype(int)
rfm["Score"] = rfm[["R", "F", "M"]].sum(axis=1)
rfm["Tier"] = pd.cut(rfm["Score"], [0, 5, 8, 10, 12],
                     labels=["At Risk", "Regular", "Loyal", "Champions"])
rfm_summary = rfm.groupby("Tier").agg(Customers=("Monetary", "size"),
                                      Revenue=("Monetary", "sum"))
rfm_summary["Revenue %"] = rfm_summary["Revenue"] / rfm_summary["Revenue"].sum() * 100

# ----------------------------------------------------------------------
# 4. VISUALISATIONS
# ----------------------------------------------------------------------
def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, name), dpi=140); plt.close()

# 1 Monthly sales trend
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(monthly.index, monthly.values, marker="o", ms=3, lw=1.6)
ax.plot(monthly.index, monthly.rolling(3).mean(), lw=2.5, label="3-month moving avg")
ax.set(title="Monthly Sales Trend", ylabel="Sales ($)"); ax.legend()
save("01_monthly_sales_trend.png")

# 2 Yearly sales vs profit
yearly[["Sales", "Profit"]].plot(kind="bar", figsize=(7, 4.5))
plt.title("Yearly Sales vs Profit"); plt.ylabel("$"); plt.xticks(rotation=0)
save("02_yearly_sales_profit.png")

# 3 Category sales & profit
cat[["Sales", "Profit"]].plot(kind="bar", figsize=(7, 4.5))
plt.title("Sales & Profit by Category"); plt.ylabel("$"); plt.xticks(rotation=0)
save("03_category_performance.png")

# 4 Sub-category profit
fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#d62728" if v < 0 else "#2ca02c" for v in sub["Profit"]]
ax.barh(sub.index, sub["Profit"], color=colors)
ax.set(title="Total Profit by Sub-Category", xlabel="Profit ($)")
save("04_subcategory_profit.png")

# 5 Discount vs profit
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].bar((disc.index * 100).astype(int).astype(str) + "%", disc["Profit"],
            color=["#2ca02c" if v > 0 else "#d62728" for v in disc["Profit"]])
axes[0].set(title="Total Profit by Discount Level", ylabel="Profit ($)")
axes[1].bar((disc.index * 100).astype(int).astype(str) + "%", disc["LossRate"] * 100,
            color="#ff7f0e")
axes[1].set(title="Share of Loss-Making Lines by Discount", ylabel="% of lines")
save("05_discount_impact.png")

# 6 Region performance
reg[["Sales", "Profit"]].plot(kind="bar", figsize=(7, 4.5))
plt.title("Sales & Profit by Region"); plt.xticks(rotation=0)
save("06_region_performance.png")

# 7 Seasonality heatmap (year x month)
pivot = df.pivot_table(index="Year", columns="Month", values="Sales", aggfunc="sum")
plt.figure(figsize=(11, 3.8))
sns.heatmap(pivot, cmap="YlGnBu", annot=True, fmt=".0f", cbar_kws={"label": "Sales ($)"})
plt.title("Sales Seasonality Heatmap (Year x Month)")
save("07_seasonality_heatmap.png")

# 8 Correlation heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(df[["Sales", "Quantity", "Discount", "Profit", "Profit Margin"]].corr(),
            annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Matrix")
save("08_correlation_matrix.png")

# ----------------------------------------------------------------------
# 5. MODEL A: MONTHLY SALES FORECAST (trend + seasonality regression)
# ----------------------------------------------------------------------
m = monthly.reset_index(); m.columns = ["ds", "y"]
m["t"] = np.arange(len(m)); m["month"] = m["ds"].dt.month


def design(frame):
    X = pd.get_dummies(frame["month"].astype(pd.CategoricalDtype(range(1, 13))),
                       prefix="m", drop_first=True).astype(float)
    X["t"] = frame["t"].values
    return X


HOLD = 6
train, test = m.iloc[:-HOLD], m.iloc[-HOLD:]
lr = LinearRegression().fit(design(train), train["y"])
pred = lr.predict(design(test))
mae = mean_absolute_error(test["y"], pred)
mape = mean_absolute_percentage_error(test["y"], pred) * 100
naive = m["y"].shift(12).iloc[-HOLD:]                       # seasonal-naive baseline
naive_mape = mean_absolute_percentage_error(test["y"], naive) * 100

lr_full = LinearRegression().fit(design(m), m["y"])
future = pd.DataFrame({"ds": pd.date_range(m["ds"].iloc[-1] + pd.offsets.MonthBegin(1),
                                           periods=6, freq="MS")})
future["t"] = np.arange(len(m), len(m) + 6); future["month"] = future["ds"].dt.month
future["y"] = lr_full.predict(design(future))
resid_sd = np.std(m["y"] - lr_full.predict(design(m)))

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(m["ds"], m["y"], label="Actual")
ax.plot(test["ds"], pred, "--", lw=2, label=f"Backtest (MAPE {mape:.1f}%)")
ax.plot(future["ds"], future["y"], "-o", lw=2, label="6-month forecast")
ax.fill_between(future["ds"], future["y"] - 1.96 * resid_sd,
                future["y"] + 1.96 * resid_sd, alpha=.2)
ax.set(title="Monthly Sales Forecast", ylabel="Sales ($)"); ax.legend()
save("09_sales_forecast.png")

# ----------------------------------------------------------------------
# 6. MODEL B: PREDICT LOSS-MAKING TRANSACTIONS (Random Forest)
# ----------------------------------------------------------------------
feat = df[["Category", "Sub-Category", "Region", "Segment", "Discount",
           "Quantity", "Unit Price", "Month"]]
X = pd.get_dummies(feat, drop_first=True)
y = df["Is Loss"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)
rf = RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced",
                            random_state=42, n_jobs=-1).fit(Xtr, ytr)
yp = rf.predict(Xte)
acc, f1 = accuracy_score(yte, yp), f1_score(yte, yp)
cm = confusion_matrix(yte, yp)
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)

fig, ax = plt.subplots(figsize=(8, 5))
imp[::-1].plot(kind="barh", ax=ax, color="#1f77b4")
ax.set(title="Top Drivers of Loss-Making Sales (Random Forest)")
save("10_loss_drivers.png")

# ----------------------------------------------------------------------
# 7. REPORT
# ----------------------------------------------------------------------
worst = sub.head(3); best = sub.tail(3)[::-1]
best_month = month_season.idxmax(); worst_month = month_season.idxmin()
mn = lambda i: pd.Timestamp(2000, int(i), 1).strftime("%B")
fmt = lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"
tbl = lambda d: d.to_markdown(floatfmt=",.1f")

report = f"""# Retail Sales Analysis & Prediction — Project Report

**Domain:** Retail  |  **Data:** {DATA_NOTE}
**Period:** {df['Order Date'].min():%b %Y} – {df['Order Date'].max():%b %Y}  |  **Rows after cleaning:** {clean_rows:,} (raw {raw_rows:,})

## 1. Objective
Analyse retail transaction data end to end to (1) understand sales and profit drivers,
(2) find where the business loses money, (3) forecast upcoming sales, and
(4) recommend concrete actions.

## 2. Methodology
1. **Data preparation** – removed duplicates/nulls, parsed dates, engineered Year, Month,
   Profit Margin, Unit Price and a loss flag.
2. **EDA** – trends, category/region/segment performance, discount effects, seasonality.
3. **Customer analysis** – RFM scoring (Recency, Frequency, Monetary).
4. **Forecasting** – linear trend + monthly seasonality regression, validated on a
   6-month hold-out against a seasonal-naive baseline.
5. **Classification** – Random Forest to predict which transaction lines lose money.

## 3. Key Metrics
| Metric | Value |
|---|---|
| Total sales | {fmt(total_sales)} |
| Total profit | {fmt(total_profit)} |
| Overall profit margin | {overall_margin:.1%} |
| Orders / Customers | {n_orders:,} / {n_customers:,} |
| Average order value | {fmt(aov)} |
| Loss-making lines | {loss_share:.1f}% of lines, costing {fmt(abs(loss_amount))} |

## 4. Findings

### 4.1 Growth
{tbl(yearly)}

![Yearly](charts/02_yearly_sales_profit.png)
![Trend](charts/01_monthly_sales_trend.png)

### 4.2 Category, Sub-Category, Region, Segment
{tbl(cat)}

{tbl(reg)}

{tbl(seg)}

* Most profitable sub-categories: **{', '.join(best.index)}**.
* Least profitable / loss-making: **{', '.join(worst.index)}**.

![Category](charts/03_category_performance.png)
![Sub-category](charts/04_subcategory_profit.png)
![Region](charts/06_region_performance.png)

### 4.3 Discounting is the biggest profit leak
{tbl(disc[['Sales', 'Profit', 'LossRate']].assign(LossRate=disc['LossRate'] * 100))}

* Lines discounted **30% or more** generated a combined profit of **{fmt(hi_disc_profit)}**.
* The Central region averages a **{central_disc:.1f}%** discount vs **{other_disc:.1f}%** elsewhere.

![Discount](charts/05_discount_impact.png)

### 4.4 Seasonality
Peak month: **{mn(best_month)}**; weakest month: **{mn(worst_month)}**. Q4 (Nov–Dec) and
September are consistently strong in every year.

![Seasonality](charts/07_seasonality_heatmap.png)

### 4.5 Customers
* The top 10% of customers account for **{top10_share:.1f}%** of sales.

{tbl(rfm_summary)}

## 5. Predictive Modelling

### 5.1 Sales forecast
* Hold-out (last {HOLD} months) MAE **{fmt(mae)}**, MAPE **{mape:.1f}%**
  (seasonal-naive baseline MAPE {naive_mape:.1f}%).
* Next 6 months forecast: {', '.join(f"{d:%b %Y}: {fmt(v)}" for d, v in zip(future['ds'], future['y']))}.

![Forecast](charts/09_sales_forecast.png)

### 5.2 Loss-making transaction classifier
* Accuracy **{acc:.1%}**, F1 (loss class) **{f1:.2f}**.
* Confusion matrix [[TN, FP], [FN, TP]]: {cm.tolist()}
* Top drivers: {', '.join(imp.index[:5])}.

![Drivers](charts/10_loss_drivers.png)

## 6. Conclusions & Recommendations
1. **Cap discounts at ~20%.** Deep discounts (30%+) turn otherwise healthy products
   into losses; a discount-approval rule would remove most loss-making lines.
2. **Fix the Central region's discount policy** – it discounts far more than other
   regions and earns a visibly lower margin.
3. **Reprice or rationalise {', '.join(worst.index[:2])}** – thin base margins cannot
   absorb discounts.
4. **Stock and staff for Q4 and September**, using the forecast for inventory planning.
5. **Protect the top-customer base** (Champions / Loyal tiers) with loyalty offers
   and run win-back campaigns for the At Risk tier.
6. **Deploy the loss classifier** as a pre-checkout/quote check that flags
   likely-loss deals for manager review.

## 7. Limitations & Next Steps
* Forecast uses a simple trend + seasonality model; try Prophet/SARIMA with more history.
* Add cost-of-goods, returns and marketing spend for a richer profitability view.
* Re-run this script on real company data by setting `USE_OWN_CSV`.
"""
with open(os.path.join(OUT_DIR, "REPORT.md"), "w") as f:
    f.write(report)

print(report)
