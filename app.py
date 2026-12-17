import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# SALES INTELLIGENCE & DECISION SUPPORT SYSTEM
# Descriptive | Diagnostic | Predictive | Prescriptive | KPI
# ============================================================

st.set_page_config(
    page_title="Sales Intelligence & Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------- STYLE ---------------------------
st.markdown("""
<style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e5e7eb;
        padding: 14px 16px; border-radius: 12px;
    }
    div[data-testid="stMetric"] label {font-weight: 600;}
    .section-note {
        padding: 12px 16px; background: #f1f5f9;
        border-left: 4px solid #2563eb; border-radius: 7px;
        margin: 8px 0 18px 0;
    }
</style>
""", unsafe_allow_html=True)

st.title("📊 Sales Intelligence & Decision Support System")
st.caption("A unified analytics platform: understand performance, diagnose drivers, forecast outcomes, and recommend actions.")

# ---------------------- DEMO DATA ----------------------------
@st.cache_data
def make_demo_data():
    rng = np.random.default_rng(27)
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    products = {
        "Laptop": (58000, "Electronics"),
        "Mobile": (24000, "Electronics"),
        "Tablet": (18000, "Electronics"),
        "Headphones": (2800, "Accessories"),
        "Keyboard": (1500, "Accessories"),
        "Office Chair": (8500, "Furniture"),
        "Desk": (12000, "Furniture")
    }
    regions = ["North", "South", "East", "West"]
    segments = ["Consumer", "Corporate", "Small Business"]
    ship_modes = ["Standard", "Express", "Same Day"]
    rows = []
    order_num = 10000

    for date in dates:
        n = int(rng.integers(3, 10))
        season = 1 + 0.16 * np.sin(2 * np.pi * (date.month - 1) / 12)
        if date.month in [10, 11, 12]:
            season *= 1.18
        for _ in range(n):
            product = rng.choice(list(products), p=[.16, .22, .12, .16, .12, .12, .10])
            price, category = products[product]
            qty = int(rng.integers(1, 6))
            discount = float(rng.choice([0, .05, .10, .15, .20], p=[.36, .25, .22, .12, .05]))
            unit_price = price * rng.uniform(.90, 1.10)
            sales = unit_price * qty * (1 - discount) * season
            margin = rng.uniform(.10, .31)
            profit = sales * margin - (sales * discount * .12)
            order_num += 1
            rows.append({
                "Order ID": f"ORD-{order_num}",
                "Order Date": date,
                "Product": product,
                "Category": category,
                "Region": rng.choice(regions),
                "State": rng.choice(["Telangana", "Karnataka", "Maharashtra", "Delhi", "Tamil Nadu", "Gujarat", "West Bengal"]),
                "City": rng.choice(["Hyderabad", "Bengaluru", "Mumbai", "Delhi", "Chennai", "Pune", "Kolkata"]),
                "Segment": rng.choice(segments),
                "Ship Mode": rng.choice(ship_modes, p=[.60, .30, .10]),
                "Customer ID": f"C{int(rng.integers(1001, 1601))}",
                "Quantity": qty,
                "Unit Price": round(unit_price, 2),
                "Discount": discount,
                "Sales": round(sales, 2),
                "Profit": round(profit, 2)
            })
    return pd.DataFrame(rows)

# ---------------------- DATA UPLOAD --------------------------
st.sidebar.header("⚙️ Data & Filters")
uploaded = st.sidebar.file_uploader("Upload sales CSV", type=["csv"])

if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
        data_source = "Uploaded CSV"
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")
        st.stop()
else:
    raw = make_demo_data()
    data_source = "Built-in demonstration data"
    st.sidebar.info("No CSV uploaded. Showing demonstration data.")

# ---------------------- COLUMN NORMALIZATION -----------------
def find_col(columns, candidates):
    lookup = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None

date_col = find_col(raw.columns, ["Order Date", "Date", "Invoice Date", "Transaction Date"])
sales_col = find_col(raw.columns, ["Sales", "Revenue", "Amount", "Total Sales"])
if date_col is None or sales_col is None:
    st.error("The CSV must contain a date column (e.g. Order Date) and a sales column (e.g. Sales).")
    st.info("Rename your columns to 'Order Date' and 'Sales', then upload again.")
    st.stop()

rename_map = {date_col: "Order Date", sales_col: "Sales"}
for target, aliases in {
    "Product": ["Product", "Product Name", "Item"],
    "Category": ["Category", "Product Category"],
    "Region": ["Region", "Market", "Area"],
    "State": ["State", "Province"],
    "City": ["City", "Town"],
    "Segment": ["Segment", "Customer Segment"],
    "Ship Mode": ["Ship Mode", "Shipping Mode", "Delivery Type"],
    "Customer ID": ["Customer ID", "Customer", "Client ID"],
    "Order ID": ["Order ID", "Order Number", "Invoice ID"],
    "Quantity": ["Quantity", "Qty", "Units"],
    "Unit Price": ["Unit Price", "Price"],
    "Discount": ["Discount", "Discount Rate"],
    "Profit": ["Profit", "Net Profit", "Gross Profit"]
}.items():
    found = find_col(raw.columns, aliases)
    if found is not None and found not in rename_map:
        rename_map[found] = target

df = raw.rename(columns=rename_map).copy()
df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce", dayfirst=False)
df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
df = df.dropna(subset=["Order Date", "Sales"])
df = df[df["Sales"] >= 0].copy()

if df.empty:
    st.error("No valid records remain after parsing Order Date and Sales.")
    st.stop()

# Create optional dimensions where source does not include them
optional_defaults = {
    "Product": "Unknown Product", "Category": "Uncategorized",
    "Region": "Unknown Region", "State": "Unknown", "City": "Unknown",
    "Segment": "Unknown Segment", "Ship Mode": "Unknown",
    "Customer ID": "Unknown Customer", "Order ID": None,
    "Quantity": 1, "Unit Price": np.nan, "Discount": 0.0
}
for col, default in optional_defaults.items():
    if col not in df.columns:
        df[col] = default

df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(1)
df["Discount"] = pd.to_numeric(df["Discount"], errors="coerce").fillna(0)
# Convert common percentage-style discounts (e.g. 10 or 10%) to decimal.
if df["Discount"].dropna().size and df["Discount"].max() > 1:
    df["Discount"] = df["Discount"] / 100

profit_was_estimated = "Profit" not in df.columns
if profit_was_estimated:
    # Estimate only for exploratory demonstration; replace with actual profit for business decisions.
    df["Profit"] = df["Sales"] * 0.20
else:
    df["Profit"] = pd.to_numeric(df["Profit"], errors="coerce")
    if df["Profit"].isna().all():
        df["Profit"] = df["Sales"] * 0.20
        profit_was_estimated = True
    else:
        df["Profit"] = df["Profit"].fillna(0)

if df["Order ID"].isna().all():
    # Each row is treated as an order when there is no order identifier.
    df["Order ID"] = [f"ROW-{i}" for i in range(len(df))]
else:
    df["Order ID"] = df["Order ID"].fillna("Unknown Order")

df["Month"] = df["Order Date"].dt.to_period("M").dt.to_timestamp()
df["Year"] = df["Order Date"].dt.year
df["Quarter"] = "Q" + df["Order Date"].dt.quarter.astype(str)
df["Day Name"] = df["Order Date"].dt.day_name()
df["Profit Margin"] = np.where(df["Sales"] != 0, df["Profit"] / df["Sales"], 0)
df["Discount Band"] = pd.cut(
    df["Discount"].clip(0, 1),
    bins=[-0.001, 0.001, 0.05, 0.10, 0.15, 1.0],
    labels=["No discount", "0–5%", "5–10%", "10–15%", "15%+"]
)

# ---------------------- GLOBAL FILTERS -----------------------
st.sidebar.subheader("🔎 Global Filters")
min_date = df["Order Date"].min().date()
max_date = df["Order Date"].max().date()
date_value = st.sidebar.date_input(
    "Order date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)
if isinstance(date_value, (tuple, list)) and len(date_value) == 2:
    start_date, end_date = date_value
else:
    start_date, end_date = min_date, max_date

filtered = df[
    (df["Order Date"].dt.date >= start_date) &
    (df["Order Date"].dt.date <= end_date)
].copy()

filter_columns = ["Region", "State", "City", "Category", "Product", "Segment", "Ship Mode"]
for col in filter_columns:
    options = sorted(filtered[col].dropna().astype(str).unique().tolist())
    selected = st.sidebar.multiselect(f"{col} filter", options, default=options, key=f"filter_{col}")
    filtered = filtered[filtered[col].astype(str).isin(selected)]

if "All" not in []:
    pass

if filtered.empty:
    st.warning("No data matches the selected filters. Adjust the filters in the sidebar.")
    st.stop()

st.sidebar.caption(f"Source: {data_source}")
st.sidebar.caption(f"Filtered rows: {len(filtered):,} / {len(df):,}")

if profit_was_estimated:
    st.warning("Profit is not present in your CSV. The app is estimating Profit as 20% of Sales for demonstration only. Upload actual Profit values before using profit-based recommendations.")

# ---------------------- COMMON HELPERS -----------------------
def money(value):
    return f"₹{value:,.0f}"

def monthly_series(frame, metric):
    return frame.set_index("Order Date")[metric].resample("MS").sum().reset_index()

def empty_chart_message(message):
    st.info(message)

# ---------------------- NAVIGATION ----------------------------
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "📚 Analytics modules",
    [
        "🏠 Executive KPI Dashboard",
        "📈 Descriptive Analytics",
        "🩺 Diagnostic Analytics",
        "🔮 Predictive Analytics",
        "🎯 Prescriptive Analytics",
        "🗂️ Data Explorer"
    ]
)

# ---------------------- KPI CALCULATIONS ----------------------
revenue = filtered["Sales"].sum()
profit = filtered["Profit"].sum()
orders = filtered["Order ID"].nunique()
customers = filtered["Customer ID"].nunique()
units = filtered["Quantity"].sum()
aov = revenue / orders if orders else 0
margin = profit / revenue if revenue else 0
discount_avg = filtered["Discount"].mean()

# Compare with immediately preceding equal-length period
period_days = max((end_date - start_date).days + 1, 1)
previous_start = pd.Timestamp(start_date) - pd.Timedelta(days=period_days)
previous_end = pd.Timestamp(start_date) - pd.Timedelta(days=1)
previous = df[
    (df["Order Date"].dt.date >= previous_start.date()) &
    (df["Order Date"].dt.date <= previous_end.date())
]
if previous.empty:
    revenue_growth = np.nan
    profit_growth = np.nan
else:
    prev_revenue = previous["Sales"].sum()
    prev_profit = previous["Profit"].sum()
    revenue_growth = (revenue - prev_revenue) / abs(prev_revenue) if prev_revenue else np.nan
    profit_growth = (profit - prev_profit) / abs(prev_profit) if prev_profit else np.nan

# ============================================================
# 1. EXECUTIVE KPI DASHBOARD
# ============================================================
if page == "🏠 Executive KPI Dashboard":
    st.header("Executive KPI Dashboard")
    st.markdown('<div class="section-note">A high-level view of sales, profitability, customer activity and performance against the previous equal-length period.</div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Revenue", money(revenue), None if pd.isna(revenue_growth) else f"{revenue_growth:+.1%} vs previous")
    k2.metric("Profit", money(profit), None if pd.isna(profit_growth) else f"{profit_growth:+.1%} vs previous")
    k3.metric("Profit Margin", f"{margin:.1%}")
    k4.metric("Orders", f"{orders:,}")

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Average Order Value", money(aov))
    k6.metric("Customers", f"{customers:,}")
    k7.metric("Units Sold", f"{units:,.0f}")
    k8.metric("Average Discount", f"{discount_avg:.1%}")

    st.markdown("---")
    left, right = st.columns([1.6, 1])
    with left:
        st.subheader("Revenue and Profit Trend")
        trend = filtered.groupby("Month", as_index=False).agg(Revenue=("Sales", "sum"), Profit=("Profit", "sum"))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trend["Month"], y=trend["Revenue"], name="Revenue", mode="lines+markers", line=dict(width=3)))
        fig.add_trace(go.Scatter(x=trend["Month"], y=trend["Profit"], name="Profit", mode="lines+markers", yaxis="y2"))
        fig.update_layout(template="plotly_white", height=390, hovermode="x unified",
                          yaxis=dict(title="Revenue (₹)"),
                          yaxis2=dict(title="Profit (₹)", overlaying="y", side="right"),
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Revenue by Category")
        cat = filtered.groupby("Category", as_index=False)["Sales"].sum().sort_values("Sales", ascending=False)
        fig = px.pie(cat, names="Category", values="Sales", hole=.55, template="plotly_white")
        fig.update_layout(height=390, legend_title="")
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Top 10 Products")
        top_products = filtered.groupby("Product", as_index=False).agg(Revenue=("Sales", "sum")).nlargest(10, "Revenue")
        fig = px.bar(top_products.sort_values("Revenue"), x="Revenue", y="Product", orientation="h",
                     text_auto=".2s", template="plotly_white")
        fig.update_layout(height=390, xaxis_title="Revenue (₹)", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Regional Performance")
        reg = filtered.groupby("Region", as_index=False).agg(Revenue=("Sales", "sum"), Profit=("Profit", "sum"))
        fig = px.bar(reg, x="Region", y=["Revenue", "Profit"], barmode="group", template="plotly_white")
        fig.update_layout(height=390, yaxis_title="Amount (₹)")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("KPI Definitions")
    kpi_help = pd.DataFrame([
        ["Revenue", "Sum of sales value", "Higher is generally better"],
        ["Profit", "Sum of profit values", "Higher is generally better"],
        ["Profit Margin", "Profit ÷ Revenue", "Higher is generally better"],
        ["Average Order Value", "Revenue ÷ distinct orders", "Track with conversion and volume"],
        ["Revenue Growth", "(Current − Previous) ÷ Previous", "Positive indicates growth"],
        ["Average Discount", "Mean discount rate", "Interpret alongside margin and volume"]
    ], columns=["KPI", "Calculation", "Interpretation"])
    st.dataframe(kpi_help, use_container_width=True, hide_index=True)

# ============================================================
# 2. DESCRIPTIVE ANALYTICS
# ============================================================
elif page == "📈 Descriptive Analytics":
    st.header("Descriptive Analytics")
    st.markdown('<div class="section-note">What happened? Summarize historical performance and discover patterns across time, products, customers and locations.</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Time Trends", "Product & Category", "Customer & Segment", "Geography & Operations"])

    with tab1:
        freq = st.selectbox("Time aggregation", ["Daily", "Weekly", "Monthly", "Quarterly", "Yearly"], index=2)
        tmp = filtered.set_index("Order Date")
        rule = {"Daily": "D", "Weekly": "W-MON", "Monthly": "MS", "Quarterly": "QS", "Yearly": "YS"}[freq]
        time_data = tmp.resample(rule).agg(Revenue=("Sales", "sum"), Profit=("Profit", "sum"), Orders=("Order ID", "nunique")).reset_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=time_data["Order Date"], y=time_data["Revenue"], name="Revenue", mode="lines+markers"), secondary_y=False)
        fig.add_trace(go.Scatter(x=time_data["Order Date"], y=time_data["Profit"], name="Profit", mode="lines+markers"), secondary_y=True)
        fig.update_layout(template="plotly_white", height=450, hovermode="x unified")
        fig.update_yaxes(title_text="Revenue (₹)", secondary_y=False)
        fig.update_yaxes(title_text="Profit (₹)", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("Monthly seasonality")
        seasonal = filtered.groupby(filtered["Order Date"].dt.month)["Sales"].mean().reindex(range(1, 13))
        fig = px.bar(x=seasonal.index, y=seasonal.values, labels={"x": "Month number", "y": "Average sales"},
                     template="plotly_white", title="Average daily order-line sales by month")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(time_data, use_container_width=True, hide_index=True)

    with tab2:
        a, b = st.columns(2)
        with a:
            p = filtered.groupby("Product", as_index=False).agg(Revenue=("Sales", "sum"), Profit=("Profit", "sum"), Units=("Quantity", "sum"))
            fig = px.treemap(p, path=["Product"], values="Revenue", color="Profit", color_continuous_scale="RdYlGn",
                             title="Product revenue and profit")
            fig.update_layout(template="plotly_white", height=450)
            st.plotly_chart(fig, use_container_width=True)
        with b:
            c = filtered.groupby("Category", as_index=False).agg(Revenue=("Sales", "sum"), Profit=("Profit", "sum"))
            fig = px.bar(c, x="Category", y=["Revenue", "Profit"], barmode="group", template="plotly_white",
                         title="Category performance")
            fig.update_layout(height=450)
            st.plotly_chart(fig, use_container_width=True)
        st.subheader("Product performance table")
        p["Profit Margin"] = np.where(p["Revenue"] != 0, p["Profit"] / p["Revenue"], 0)
        st.dataframe(p.sort_values("Revenue", ascending=False), use_container_width=True, hide_index=True)

    with tab3:
        seg = filtered.groupby("Segment", as_index=False).agg(Revenue=("Sales", "sum"), Profit=("Profit", "sum"),
                                                               Orders=("Order ID", "nunique"), Customers=("Customer ID", "nunique"))
        fig = px.bar(seg, x="Segment", y="Revenue", color="Profit", color_continuous_scale="Blues",
                     hover_data=["Orders", "Customers"], template="plotly_white", title="Segment performance")
        st.plotly_chart(fig, use_container_width=True)
        cust = filtered.groupby("Customer ID", as_index=False).agg(Revenue=("Sales", "sum"), Orders=("Order ID", "nunique"))
        cust = cust.nlargest(15, "Revenue")
        fig = px.bar(cust, x="Customer ID", y="Revenue", color="Orders", template="plotly_white",
                     title="Top 15 customers by revenue")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(seg, use_container_width=True, hide_index=True)

    with tab4:
        geo = filtered.groupby(["Region", "State"], as_index=False).agg(Revenue=("Sales", "sum"), Profit=("Profit", "sum"))
        fig = px.treemap(geo, path=["Region", "State"], values="Revenue", color="Profit",
                         color_continuous_scale="RdYlGn", title="Revenue by region and state")
        fig.update_layout(template="plotly_white", height=450)
        st.plotly_chart(fig, use_container_width=True)
        ship = filtered.groupby("Ship Mode", as_index=False).agg(Orders=("Order ID", "nunique"), Revenue=("Sales", "sum"))
        fig = px.bar(ship, x="Ship Mode", y="Orders", color="Revenue", template="plotly_white", title="Orders by shipping mode")
        st.plotly_chart(fig, use_container_width=True)

    st.download_button("⬇️ Download filtered descriptive data", filtered.to_csv(index=False),
                       "descriptive_filtered_data.csv", "text/csv")

# ============================================================
# 3. DIAGNOSTIC ANALYTICS
# ============================================================
elif page == "🩺 Diagnostic Analytics":
    st.header("Diagnostic Analytics")
    st.markdown('<div class="section-note">Why did it happen? Explore relationships, discount effects, profit leakage, unusual periods and factors associated with sales performance. These are diagnostic clues, not proof of causation.</div>', unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["Driver Analysis", "Discount & Profit", "Anomalies"])

    with t1:
        numeric = filtered.select_dtypes(include=np.number)
        if len(numeric.columns) >= 2:
            corr = numeric.corr(numeric_only=True)
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                            aspect="auto", title="Correlation matrix")
            fig.update_layout(template="plotly_white", height=550)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("At least two numeric columns are needed for correlation analysis.")

        x_options = ["Quantity", "Discount", "Sales", "Profit"]
        x_col = st.selectbox("Compare sales against", x_options, index=0)
        fig = px.scatter(filtered, x=x_col, y="Sales", color="Category", size="Quantity",
                         hover_data=["Product", "Region", "Order Date"], trendline="ols",
                         title=f"Sales relationship with {x_col}", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Revenue and profit contribution")
        driver = st.selectbox("Break down by", ["Product", "Category", "Region", "Segment", "Ship Mode"])
        d = filtered.groupby(driver, as_index=False).agg(Revenue=("Sales", "sum"), Profit=("Profit", "sum"))
        d["Profit Margin"] = np.where(d["Revenue"] != 0, d["Profit"] / d["Revenue"], 0)
        fig = px.scatter(d, x="Revenue", y="Profit", size="Revenue", color="Profit Margin",
                         hover_name=driver, template="plotly_white", title=f"{driver} revenue vs profit")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(d.sort_values("Profit"), use_container_width=True, hide_index=True)

    with t2:
        disc = filtered.groupby("Discount Band", observed=False, as_index=False).agg(
            Revenue=("Sales", "sum"), Profit=("Profit", "sum"), Avg_Discount=("Discount", "mean"),
            Orders=("Order ID", "nunique"))
        disc["Profit Margin"] = np.where(disc["Revenue"] != 0, disc["Profit"] / disc["Revenue"], 0)
        fig = px.bar(disc, x="Discount Band", y=["Revenue", "Profit"], barmode="group",
                     template="plotly_white", title="Revenue and profit by discount band")
        st.plotly_chart(fig, use_container_width=True)
        fig = px.line(disc, x="Discount Band", y="Profit Margin", markers=True,
                      template="plotly_white", title="Profit margin by discount band")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(disc, use_container_width=True, hide_index=True)

    with t3:
        daily = filtered.groupby("Order Date", as_index=False).agg(Revenue=("Sales", "sum"), Profit=("Profit", "sum"))
        if len(daily) >= 7:
            window = st.slider("Anomaly rolling window (days)", 3, min(30, max(3, len(daily)//2)), min(7, max(3, len(daily)//2)))
            daily["Rolling Mean"] = daily["Revenue"].rolling(window, min_periods=3).mean()
            daily["Rolling Std"] = daily["Revenue"].rolling(window, min_periods=3).std()
            daily["Z Score"] = (daily["Revenue"] - daily["Rolling Mean"]) / daily["Rolling Std"].replace(0, np.nan)
            threshold = st.slider("Anomaly threshold (absolute z-score)", 1.0, 4.0, 2.0, 0.25)
            daily["Anomaly"] = daily["Z Score"].abs() >= threshold
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=daily["Order Date"], y=daily["Revenue"], name="Daily revenue", mode="lines"))
            anomalies = daily[daily["Anomaly"]]
            fig.add_trace(go.Scatter(x=anomalies["Order Date"], y=anomalies["Revenue"], name="Potential anomalies",
                                     mode="markers", marker=dict(size=10, symbol="x")))
            fig.update_layout(template="plotly_white", height=430, title="Potential unusual revenue days")
            st.plotly_chart(fig, use_container_width=True)
            st.write(f"Potential unusual days detected: **{len(anomalies)}**")
            st.dataframe(anomalies[["Order Date", "Revenue", "Rolling Mean", "Z Score"]], use_container_width=True, hide_index=True)
        else:
            st.info("More daily observations are needed for anomaly analysis.")

# ============================================================
# 4. PREDICTIVE ANALYTICS
# ============================================================
elif page == "🔮 Predictive Analytics":
    st.header("Predictive Analytics")
    st.markdown('<div class="section-note">What may happen next? Train a time-ordered baseline model and forecast future monthly revenue from lagged sales patterns.</div>', unsafe_allow_html=True)

    forecast_horizon = st.slider("Forecast horizon (months)", 1, 12, 3)
    model_choice = st.selectbox("Model", ["Random Forest", "Extra Trees"])
    monthly = filtered.set_index("Order Date")["Sales"].resample("MS").sum().reset_index()
    monthly.columns = ["Date", "Sales"]

    # Keep missing calendar months as zero sales for a continuous series.
    if not monthly.empty:
        full_months = pd.date_range(monthly["Date"].min(), monthly["Date"].max(), freq="MS")
        monthly = (monthly.set_index("Date").reindex(full_months, fill_value=0)
                   .rename_axis("Date").reset_index())

    if len(monthly) < 12:
        st.warning("Select at least 12 months of data for this monthly forecasting example.")
    else:
        def make_features(series_df):
            z = series_df.copy()
            z["Month"] = z["Date"].dt.month
            z["Year"] = z["Date"].dt.year
            z["Quarter"] = z["Date"].dt.quarter
            for lag in [1, 2, 3, 6, 12]:
                z[f"Lag_{lag}"] = z["Sales"].shift(lag)
            z["Rolling_3"] = z["Sales"].shift(1).rolling(3).mean()
            z["Rolling_6"] = z["Sales"].shift(1).rolling(6).mean()
            return z.dropna().reset_index(drop=True)

        model_data = make_features(monthly)
        feature_cols = ["Month", "Year", "Quarter", "Lag_1", "Lag_2", "Lag_3",
                        "Lag_6", "Lag_12", "Rolling_3", "Rolling_6"]
        split = max(int(len(model_data) * .8), 1)
        if len(model_data) - split < 2:
            split = len(model_data) - 2

        X_train, X_test = model_data[feature_cols].iloc[:split], model_data[feature_cols].iloc[split:]
        y_train, y_test = model_data["Sales"].iloc[:split], model_data["Sales"].iloc[split:]

        if len(X_train) < 5 or len(X_test) == 0:
            st.warning("Not enough training/test rows after feature engineering.")
        else:
            if model_choice == "Random Forest":
                model = RandomForestRegressor(n_estimators=300, max_depth=7, min_samples_leaf=2, random_state=42)
            else:
                from sklearn.ensemble import ExtraTreesRegressor
                model = ExtraTreesRegressor(n_estimators=300, max_depth=7, min_samples_leaf=2, random_state=42)

            model.fit(X_train, y_train)
            test_pred = model.predict(X_test)

            mae = mean_absolute_error(y_test, test_pred)
            rmse = np.sqrt(mean_squared_error(y_test, test_pred))
            r2 = r2_score(y_test, test_pred)
            scale = float(y_train.max() - y_train.min())
            nmae = mae / scale if scale > 0 else np.nan
            nrmse = rmse / scale if scale > 0 else np.nan

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("MAE", f"₹{mae:,.0f}")
            m2.metric("RMSE", f"₹{rmse:,.0f}")
            m3.metric("Normalized MAE", f"{nmae:.3f}" if pd.notna(nmae) else "N/A")
            m4.metric("Normalized RMSE", f"{nrmse:.3f}" if pd.notna(nrmse) else "N/A")
            m5.metric("R² Score", f"{r2:.3f}")
            st.caption("Normalized MAE/RMSE are divided by the training target range; lower is better. R² can be negative.")

            test_results = pd.DataFrame({
                "Date": model_data["Date"].iloc[split:].values,
                "Actual Sales": y_test.values,
                "Predicted Sales": test_pred
            })
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=test_results["Date"], y=test_results["Actual Sales"], name="Actual", mode="lines+markers"))
            fig.add_trace(go.Scatter(x=test_results["Date"], y=test_results["Predicted Sales"], name="Predicted", mode="lines+markers"))
            fig.update_layout(template="plotly_white", height=430, title="Holdout: actual vs predicted monthly sales", hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)
            with st.expander("View holdout prediction table"):
                st.dataframe(test_results, use_container_width=True, hide_index=True)

            # Refit on all engineered history for future forecasts.
            final_model = model
            all_X = model_data[feature_cols]
            all_y = model_data["Sales"]
            final_model.fit(all_X, all_y)

            history = monthly.copy()
            future_rows = []
            for step in range(1, forecast_horizon + 1):
                next_date = history["Date"].iloc[-1] + pd.offsets.MonthBegin(1)
                vals = {
                    "Date": next_date,
                    "Sales": np.nan,
                    "Month": next_date.month,
                    "Year": next_date.year,
                    "Quarter": next_date.quarter,
                    "Lag_1": history["Sales"].iloc[-1],
                    "Lag_2": history["Sales"].iloc[-2],
                    "Lag_3": history["Sales"].iloc[-3],
                    "Lag_6": history["Sales"].iloc[-6] if len(history) >= 6 else history["Sales"].mean(),
                    "Lag_12": history["Sales"].iloc[-12] if len(history) >= 12 else history["Sales"].mean(),
                    "Rolling_3": history["Sales"].tail(3).mean(),
                    "Rolling_6": history["Sales"].tail(6).mean()
                }
                row = pd.DataFrame([{c: vals[c] for c in feature_cols}])
                pred = max(0.0, float(final_model.predict(row)[0]))
                vals["Sales"] = pred
                future_rows.append({"Date": next_date, "Forecast Sales": pred})
                history = pd.concat([history, pd.DataFrame([{"Date": next_date, "Sales": pred}])], ignore_index=True)

            forecast = pd.DataFrame(future_rows)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=monthly["Date"], y=monthly["Sales"], name="Historical", mode="lines+markers"))
            fig.add_trace(go.Scatter(x=forecast["Date"], y=forecast["Forecast Sales"], name="Forecast",
                                     mode="lines+markers", line=dict(dash="dash", width=3)))
            fig.update_layout(template="plotly_white", height=460, title="Future monthly revenue forecast", hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)

            f1, f2 = st.columns(2)
            f1.metric("Forecast revenue total", f"₹{forecast['Forecast Sales'].sum():,.0f}")
            f2.metric("Average monthly forecast", f"₹{forecast['Forecast Sales'].mean():,.0f}")
            st.dataframe(forecast, use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download forecast CSV", forecast.to_csv(index=False),
                               "sales_forecast.csv", "text/csv")

            imp = pd.DataFrame({"Feature": feature_cols, "Importance": final_model.feature_importances_}).sort_values("Importance")
            fig = px.bar(imp, x="Importance", y="Feature", orientation="h", title="Forecast model feature importance",
                         template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

# ============================================================
# 5. PRESCRIPTIVE ANALYTICS
# ============================================================
elif page == "🎯 Prescriptive Analytics":
    st.header("Prescriptive Analytics")
    st.markdown('<div class="section-note">What should we do? Translate the filtered sales data into practical, rule-based actions for products, regions, discounts and inventory planning.</div>', unsafe_allow_html=True)

    st.info("Recommendations are decision-support suggestions based on the selected data. They are not causal estimates or guaranteed outcomes.")

    p1, p2 = st.columns(2)
    with p1:
        top_n = st.slider("Number of products to review", 3, 20, 8)
    with p2:
        target_stock_days = st.slider("Inventory coverage target (days)", 7, 90, 30)

    product_rec = filtered.groupby("Product", as_index=False).agg(
        Revenue=("Sales", "sum"), Profit=("Profit", "sum"),
        Units=("Quantity", "sum"), Orders=("Order ID", "nunique"),
        Discount=("Discount", "mean")
    )
    product_rec["Margin"] = np.where(product_rec["Revenue"] != 0, product_rec["Profit"] / product_rec["Revenue"], 0)
    total_days = max((filtered["Order Date"].max() - filtered["Order Date"].min()).days + 1, 1)
    product_rec["Units per Day"] = product_rec["Units"] / total_days
    product_rec["Suggested Stock"] = np.ceil(product_rec["Units per Day"] * target_stock_days).astype(int)
    product_rec["Action"] = np.select(
        [
            (product_rec["Margin"] > product_rec["Margin"].median()) & (product_rec["Revenue"] > product_rec["Revenue"].median()),
            (product_rec["Margin"] < 0),
            (product_rec["Discount"] > filtered["Discount"].median()) & (product_rec["Margin"] < product_rec["Margin"].median()),
            product_rec["Revenue"] < product_rec["Revenue"].median()
        ],
        [
            "Prioritize availability and consider promotion",
            "Review costs, pricing and supplier terms",
            "Reduce discount leakage; test smaller discounts",
            "Review demand and consider a targeted campaign"
        ],
        default="Maintain current approach and monitor"
    )
    st.subheader("1. Product actions and stock planning")
    st.dataframe(product_rec.sort_values("Revenue", ascending=False).head(top_n), use_container_width=True, hide_index=True)

    fig = px.scatter(product_rec, x="Revenue", y="Margin", size="Units", color="Action",
                     hover_name="Product", title="Product portfolio: revenue vs margin",
                     template="plotly_white")
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("2. Regional resource allocation")
    region_rec = filtered.groupby("Region", as_index=False).agg(
        Revenue=("Sales", "sum"), Profit=("Profit", "sum"),
        Units=("Quantity", "sum"), Orders=("Order ID", "nunique")
    )
    region_rec["Margin"] = np.where(region_rec["Revenue"] != 0, region_rec["Profit"] / region_rec["Revenue"], 0)
    region_rec["Revenue Share"] = region_rec["Revenue"] / region_rec["Revenue"].sum()
    region_rec["Suggested Attention"] = np.select(
        [
            (region_rec["Margin"] < region_rec["Margin"].median()) & (region_rec["Revenue"] > region_rec["Revenue"].median()),
            (region_rec["Margin"] >= region_rec["Margin"].median()) & (region_rec["Revenue"] >= region_rec["Revenue"].median()),
            region_rec["Revenue"] < region_rec["Revenue"].median()
        ],
        [
            "Investigate margin leakage",
            "Protect service levels; consider measured expansion",
            "Test localized demand generation"
        ],
        default="Monitor performance"
    )
    fig = px.bar(region_rec, x="Region", y="Revenue Share", color="Margin",
                 hover_data=["Revenue", "Profit", "Suggested Attention"],
                 title="Regional revenue share and margin", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(region_rec, use_container_width=True, hide_index=True)

    st.subheader("3. Suggested management actions")
    actions = []
    if margin < 0:
        actions.append(("Urgent", "Overall profit is negative. Audit product costs, discounting, returns and fulfillment expenses."))
    elif margin < 0.10:
        actions.append(("High", "Profit margin is below 10%. Review cost-to-serve and discount policies before pursuing volume growth."))
    else:
        actions.append(("Normal", "Overall margin is positive. Protect profitable products while monitoring volume and customer retention."))

    if discount_avg > 0.12:
        actions.append(("High", "Average discount is above 12%. Compare conversion and margin by discount band; reduce blanket promotions if they erode profit."))
    else:
        actions.append(("Normal", "Average discount is not especially high in this filtered period. Continue monitoring discount-level profitability."))

    if not product_rec.empty:
        best = product_rec.sort_values("Profit", ascending=False).iloc[0]
        worst = product_rec.sort_values("Profit").iloc[0]
        actions.append(("Opportunity", f"Highest total-profit product: {best['Product']} ({money(best['Profit'])}). Review availability and repeat demand."))
        actions.append(("Review", f"Lowest total-profit product: {worst['Product']} ({money(worst['Profit'])}). Investigate pricing, costs and demand before changing assortment."))

    for priority, action in actions:
        st.markdown(f"**{priority}:** {action}")

    st.download_button("⬇️ Download prescriptive action table",
                       product_rec.to_csv(index=False),
                       "product_action_recommendations.csv", "text/csv")

# ============================================================
# 6. DATA EXPLORER
# ============================================================
elif page == "🗂️ Data Explorer":
    st.header("Data Explorer")
    st.write("Inspect the source dataset after applying the global filters.")
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(filtered):,}")
    b.metric("Columns", f"{len(filtered.columns):,}")
    c.metric("Missing cells", f"{int(filtered.isna().sum().sum()):,}")

    with st.expander("Filtered data preview", expanded=True):
        st.dataframe(filtered, use_container_width=True, hide_index=True)
    with st.expander("Descriptive statistics"):
        st.dataframe(filtered.describe(include="all").T, use_container_width=True)
    with st.expander("Missing values by column"):
        missing = filtered.isna().sum().rename("Missing values").reset_index(names="Column")
        st.dataframe(missing, use_container_width=True, hide_index=True)

    st.download_button("⬇️ Download filtered dataset", filtered.to_csv(index=False),
                       "filtered_sales_data.csv", "text/csv")

# ----------------------------- FOOTER ------------------------
st.sidebar.markdown("---")
st.sidebar.caption("Sales Intelligence & Decision Support System")
st.sidebar.caption("Descriptive • Diagnostic • Predictive • Prescriptive • KPI")
