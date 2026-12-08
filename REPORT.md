# Retail Sales Analysis & Prediction — Project Report

**Domain:** Retail  |  **Data:** Synthetic Superstore-style retail dataset (seed=42)
**Period:** Jan 2022 – Dec 2025  |  **Rows after cleaning:** 11,255 (raw 11,255)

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
| Total sales | $6,748,272 |
| Total profit | $518,101 |
| Overall profit margin | 7.7% |
| Orders / Customers | 4,500 / 873 |
| Average order value | $1,500 |
| Loss-making lines | 21.7% of lines, costing $213,467 |

## 4. Findings

### 4.1 Growth
|   Year |       Sales |    Profit |   Growth % |
|-------:|------------:|----------:|-----------:|
|   2022 | 1,335,495.8 | 110,626.6 |      nan   |
|   2023 | 1,553,276.1 | 131,292.2 |       16.3 |
|   2024 | 1,824,516.3 | 130,106.8 |       17.5 |
|   2025 | 2,034,984.2 | 146,074.9 |       11.5 |

![Yearly](charts/02_yearly_sales_profit.png)
![Trend](charts/01_monthly_sales_trend.png)

### 4.2 Category, Sub-Category, Region, Segment
| Category        |       Sales |    Profit |   Margin % |
|:----------------|------------:|----------:|-----------:|
| Furniture       | 2,356,955.1 |  58,613.5 |        2.5 |
| Office Supplies | 1,411,760.1 | 186,414.1 |       13.2 |
| Technology      | 2,979,557.2 | 273,073.0 |        9.2 |

| Region   |       Sales |    Profit |   Margin % |
|:---------|------------:|----------:|-----------:|
| Central  | 1,356,648.5 |  21,192.0 |        1.6 |
| East     | 2,062,056.2 | 186,959.7 |        9.1 |
| South    | 1,133,267.1 |  95,059.2 |        8.4 |
| West     | 2,196,300.6 | 214,889.7 |        9.8 |

| Segment     |       Sales |    Profit |   Margin % |
|:------------|------------:|----------:|-----------:|
| Consumer    | 3,848,080.6 | 288,259.0 |        7.5 |
| Corporate   | 1,863,029.3 | 148,309.1 |        8.0 |
| Home Office | 1,037,162.5 |  81,532.6 |        7.9 |

* Most profitable sub-categories: **Copiers, Phones, Chairs**.
* Least profitable / loss-making: **Tables, Machines, Bookcases**.

![Category](charts/03_category_performance.png)
![Sub-category](charts/04_subcategory_profit.png)
![Region](charts/06_region_performance.png)

### 4.3 Discounting is the biggest profit leak
|   Discount |       Sales |    Profit |   LossRate |
|-----------:|------------:|----------:|-----------:|
|        0.0 | 3,147,828.3 | 564,641.3 |        0.4 |
|        0.1 |   967,493.8 |  89,995.9 |        5.6 |
|        0.2 | 1,002,336.0 |  20,929.3 |       17.0 |
|        0.3 |   856,122.2 | -43,700.2 |       41.5 |
|        0.4 |   474,447.7 | -54,988.4 |       71.5 |
|        0.5 |   300,044.5 | -58,777.4 |       85.9 |

* Lines discounted **30% or more** generated a combined profit of **-$157,466**.
* The Central region averages a **23.6%** discount vs **13.7%** elsewhere.

![Discount](charts/05_discount_impact.png)

### 4.4 Seasonality
Peak month: **December**; weakest month: **January**. Q4 (Nov–Dec) and
September are consistently strong in every year.

![Seasonality](charts/07_seasonality_heatmap.png)

### 4.5 Customers
* The top 10% of customers account for **35.1%** of sales.

| Tier      |   Customers |     Revenue |   Revenue % |
|:----------|------------:|------------:|------------:|
| At Risk   |       238.0 |   504,953.6 |         7.5 |
| Regular   |       313.0 | 1,665,040.9 |        24.7 |
| Loyal     |       156.0 | 1,468,594.6 |        21.8 |
| Champions |       166.0 | 3,109,683.3 |        46.1 |

## 5. Predictive Modelling

### 5.1 Sales forecast
* Hold-out (last 6 months) MAE **$19,987**, MAPE **11.4%**
  (seasonal-naive baseline MAPE 11.7%).
* Next 6 months forecast: Jan 2026: $131,966, Feb 2026: $143,668, Mar 2026: $189,546, Apr 2026: $177,920, May 2026: $178,981, Jun 2026: $176,052.

![Forecast](charts/09_sales_forecast.png)

### 5.2 Loss-making transaction classifier
* Accuracy **94.0%**, F1 (loss class) **0.87**.
* Confusion matrix [[TN, FP], [FN, TP]]: [[2063, 139], [29, 583]]
* Top drivers: Discount, Unit Price, Sub-Category_Paper, Sub-Category_Tables, Category_Office Supplies.

![Drivers](charts/10_loss_drivers.png)

## 6. Conclusions & Recommendations
1. **Cap discounts at ~20%.** Deep discounts (30%+) turn otherwise healthy products
   into losses; a discount-approval rule would remove most loss-making lines.
2. **Fix the Central region's discount policy** – it discounts far more than other
   regions and earns a visibly lower margin.
3. **Reprice or rationalise Tables, Machines** – thin base margins cannot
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
