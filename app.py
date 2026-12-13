"""
Finance Pilot v0.1 — Your First Python Web App!

This app loads expense data (from a CSV file), lets you filter it,
visualizes spending by category, and flags potential duplicate charges.
"""

from pathlib import Path
import pandas as pd
import streamlit as st

# 1. PAGE SETUP: Configure the browser tab title and wide layout
st.set_page_config(page_title="Finance Pilot", page_icon="🧾", layout="wide")
st.title("🧾 Finance Pilot — Personal Finance Intelligence (v0.1)")
st.caption("Upload a CSV of expenses or explore the built-in sample data.")

# 2. SIDEBAR: Let the user upload their own CSV or use our sample file
st.sidebar.header("1. Load Your Data")
uploaded_file = st.sidebar.file_uploader("Upload an expenses CSV", type=["csv"])

SAMPLE_DATA_PATH = Path(__file__).parent / "data" / "sample_expenses.csv"

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("Loaded your uploaded CSV!")
else:
    df = pd.read_csv(SAMPLE_DATA_PATH)
    st.sidebar.info("Using sample_expenses.csv")

# Clean up data types so math and dates work reliably
df["date"] = pd.to_datetime(df["date"])
df["amount"] = pd.to_numeric(df["amount"])

# 3. FILTERS: Filter transactions by category and search text
st.sidebar.header("2. Filter Transactions")
all_categories = sorted(df["category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Categories",
    options=all_categories,
    default=all_categories,
)
search_query = st.sidebar.text_input("Search merchant or item", placeholder="e.g., Milk, Netflix")

# Apply the filters to our DataFrame (table)
filtered_df = df[df["category"].isin(selected_categories)]
if search_query:
    mask = (
        filtered_df["merchant"].str.contains(search_query, case=False, na=False)
        | filtered_df["item"].str.contains(search_query, case=False, na=False)
    )
    filtered_df = filtered_df[mask]

# 4. SUMMARY METRICS: Show key numbers at the top
total_spend = filtered_df["amount"].sum()
tx_count = len(filtered_df)
avg_spend = filtered_df["amount"].mean() if tx_count > 0 else 0.0

col1, col2, col3 = st.columns(3)
col1.metric("Total Spend", f"${total_spend:,.2f}")
col2.metric("Transactions", f"{tx_count}")
col3.metric("Average Purchase", f"${avg_spend:,.2f}")

st.divider()

# 5. SMART ALERT (Rule-Based Anomaly Detection v0.1): Spot duplicate charges
duplicates = filtered_df[
    filtered_df.duplicated(subset=["date", "merchant", "item", "amount"], keep=False)
]
if not duplicates.empty:
    st.warning(
        f"⚠️ Potential Duplicate Charges Detected ({len(duplicates)} matching rows)! "
        "Review these transactions below:"
    )
    st.dataframe(duplicates, width="stretch", hide_index=True)

# 6. CHARTS: Visualize spending by category and over time
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Spending by Category")
    if not filtered_df.empty:
        by_category = (
            filtered_df.groupby("category")["amount"]
            .sum()
            .sort_values(ascending=False)
        )
        st.bar_chart(by_category)
    else:
        st.info("No transactions match your current filters.")

with chart_col2:
    st.subheader("Daily Spending Trend")
    if not filtered_df.empty:
        by_date = filtered_df.groupby("date")["amount"].sum().sort_index()
        st.line_chart(by_date)
    else:
        st.info("No transactions match your current filters.")

# 7. FULL TRANSACTION TABLE
st.subheader("All Transactions")
display_df = filtered_df.sort_values("date", ascending=False).copy()
display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
st.dataframe(display_df, width="stretch", hide_index=True)
