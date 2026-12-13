"""
Finance Pilot v0.2a — Persistent SQLite Database + Add Expense Form!

What's new in v0.2a:
- All expenses are saved permanently in a local SQLite database (finance_pilot.db)
- You can add new expenses right inside the app (sidebar form)
- You can import CSV files directly into the database
- You can delete mistaken or duplicate charges by ID
"""

from datetime import date
from pathlib import Path
import pandas as pd
import streamlit as st

import db

DEFAULT_CATEGORIES = [
    "Groceries",
    "Dining",
    "Transport",
    "Utilities",
    "Subscriptions",
    "Shopping",
    "Health",
    "Entertainment",
    "Other",
]

# 1. PAGE & DATABASE SETUP
st.set_page_config(page_title="Finance Pilot", page_icon="🧾", layout="wide")
st.title("🧾 Finance Pilot — Personal Finance Intelligence (v0.2a)")
st.caption("Backed by SQLite — your expenses are now saved permanently on your computer.")

SAMPLE_DATA_PATH = Path(__file__).parent / "data" / "sample_expenses.csv"
db.init_db()
db.seed_sample_data_if_empty(SAMPLE_DATA_PATH)

# 2. SIDEBAR: Add New Expense Form (writes to SQLite!)
st.sidebar.header("1. Add New Expense")
with st.sidebar.form("add_expense_form", clear_on_submit=True):
    tx_date = st.date_input("Date", value=date.today())
    merchant = st.text_input("Merchant", placeholder="e.g., Trader Joe's")
    item = st.text_input("Item", placeholder="e.g., Coffee Beans")
    amount = st.number_input("Amount ($)", min_value=0.01, step=0.50, format="%.2f")
    category = st.selectbox("Category", options=DEFAULT_CATEGORIES)
    submitted = st.form_submit_button("💾 Save Expense", width="stretch")

    if submitted:
        if not merchant.strip() or not item.strip():
            st.sidebar.error("Please enter both a Merchant and an Item.")
        else:
            db.add_transaction(
                date=tx_date.strftime("%Y-%m-%d"),
                merchant=merchant,
                item=item,
                amount=amount,
                category=category,
                source="manual",
            )
            st.sidebar.success(f"Saved: {merchant} (${amount:.2f})")
            st.rerun()

# 3. SIDEBAR: Import CSV into SQLite
st.sidebar.header("2. Import CSV to Database")
uploaded_file = st.sidebar.file_uploader("Upload an expenses CSV", type=["csv"])
if uploaded_file is not None:
    if st.sidebar.button("📥 Import Uploaded Rows", width="stretch"):
        try:
            csv_df = pd.read_csv(uploaded_file)
            added = db.import_csv_dataframe(csv_df)
            st.sidebar.success(f"Imported {added} transactions into SQLite!")
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Could not import CSV: {exc}")

# 4. LOAD ALL DATA FROM SQLITE
df = db.get_all_transactions()

if df.empty:
    st.info("Your database is empty. Add your first expense in the sidebar!")
    st.stop()

df["date"] = pd.to_datetime(df["date"])
df["amount"] = pd.to_numeric(df["amount"])

# 5. SIDEBAR: Filters
st.sidebar.header("3. Filter Transactions")
all_categories = sorted(df["category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Categories",
    options=all_categories,
    default=all_categories,
)
search_query = st.sidebar.text_input("Search merchant or item", placeholder="e.g., Milk, Netflix")

filtered_df = df[df["category"].isin(selected_categories)]
if search_query:
    mask = (
        filtered_df["merchant"].str.contains(search_query, case=False, na=False)
        | filtered_df["item"].str.contains(search_query, case=False, na=False)
    )
    filtered_df = filtered_df[mask]

# 6. SUMMARY METRICS
total_spend = filtered_df["amount"].sum()
tx_count = len(filtered_df)
avg_spend = filtered_df["amount"].mean() if tx_count > 0 else 0.0

col1, col2, col3 = st.columns(3)
col1.metric("Total Spend", f"${total_spend:,.2f}")
col2.metric("Transactions", f"{tx_count}")
col3.metric("Average Purchase", f"${avg_spend:,.2f}")

st.divider()

# 7. DUPLICATE CHARGE DETECTOR
duplicates = filtered_df[
    filtered_df.duplicated(subset=["date", "merchant", "item", "amount"], keep=False)
]
if not duplicates.empty:
    dup_display = duplicates.copy()
    dup_display["date"] = dup_display["date"].dt.strftime("%Y-%m-%d")
    st.warning(
        f"⚠️ Potential Duplicate Charges Detected ({len(duplicates)} matching rows)! "
        "Note the ID below if you want to delete a duplicate:"
    )
    st.dataframe(dup_display, width="stretch", hide_index=True)

# 8. CHARTS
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

# 9. FULL TRANSACTION TABLE + DELETE BY ID
st.subheader("All Transactions")
display_df = filtered_df.sort_values(["date", "id"], ascending=[False, False]).copy()
display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
st.dataframe(display_df, width="stretch", hide_index=True)

with st.expander("🗑️ Delete a Transaction"):
    tx_ids = display_df["id"].tolist()
    if tx_ids:
        del_col1, del_col2 = st.columns([3, 1])
        tx_to_delete = del_col1.selectbox(
            "Select Transaction ID to delete",
            options=tx_ids,
            format_func=lambda i: (
                f"ID #{i} — "
                f"{display_df.loc[display_df['id'] == i, 'date'].values[0]} | "
                f"{display_df.loc[display_df['id'] == i, 'merchant'].values[0]} — "
                f"{display_df.loc[display_df['id'] == i, 'item'].values[0]} "
                f"(${display_df.loc[display_df['id'] == i, 'amount'].values[0]:.2f})"
            ),
        )
        if del_col2.button("Delete", type="primary", width="stretch"):
            db.delete_transaction(tx_to_delete)
            st.success(f"Deleted transaction #{tx_to_delete}.")
            st.rerun()
