"""
Finance Pilot v0.3 — SQLite + Gemini Vision AI + Local ML Auto-Categorizer!

What's new in v0.3:
- New Tab 3: Local scikit-learn ML Auto-Categorizer (TF-IDF + scaled amount + LogisticRegression)
- Train / Retrain button combining starter seed data + your real SQLite transactions
- Honest 80/20 stratified evaluation: Accuracy, Macro-F1, per-category report, Confusion Matrix
- Explainability view: see the exact words the model learned for each category
- Sidebar "Auto (ML Predict)" option to automatically categorize new expenses locally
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

AUTO_CATEGORY_OPTION = "✨ Auto (ML Predict)"

# 1. PAGE & DATABASE SETUP
st.set_page_config(page_title="Finance Pilot", page_icon="🧾", layout="wide")
st.title("🧾 Finance Pilot — Personal Finance Intelligence (v0.3)")
st.caption(
    "Powered by SQLite + Gemini Vision AI + Local scikit-learn ML — "
    "scan receipts, auto-categorize expenses, and track spending."
)

DATA_DIR = Path(__file__).parent / "data"
SAMPLE_DATA_PATH = DATA_DIR / "sample_expenses.csv"
SAMPLE_RECEIPT_PATH = DATA_DIR / "sample_receipt.png"

db.init_db()
db.seed_sample_data_if_empty(SAMPLE_DATA_PATH)

# 2. SIDEBAR: Add New Expense Form (with optional ML Auto-Predict!)
st.sidebar.header("1. Add New Expense")
with st.sidebar.form("add_expense_form", clear_on_submit=True):
    tx_date = st.date_input("Date", value=date.today())
    merchant = st.text_input("Merchant", placeholder="e.g., Starbucks #4021")
    item = st.text_input("Item", placeholder="e.g., Iced Latte")
    amount = st.number_input("Amount ($)", min_value=0.01, step=0.50, format="%.2f")
    category_choice = st.selectbox(
        "Category",
        options=[AUTO_CATEGORY_OPTION] + DEFAULT_CATEGORIES,
    )
    submitted = st.form_submit_button("💾 Save Expense", width="stretch")

    if submitted:
        if not merchant.strip() or not item.strip():
            st.sidebar.error("Please enter both a Merchant and an Item.")
        else:
            chosen_category = category_choice
            ml_note = ""
            if category_choice == AUTO_CATEGORY_OPTION:
                from ml import categorizer

                if not categorizer.model_exists():
                    metrics = categorizer.train_categorizer(db.get_all_transactions())
                    db.log_model_run(
                        "categorizer",
                        metrics["accuracy"],
                        metrics["macro_f1"],
                        metrics["train_rows"],
                        metrics["test_rows"],
                    )
                pred_cat, pred_conf, _ = categorizer.predict_category(merchant, item, amount)
                chosen_category = pred_cat
                ml_note = f" (ML predicted: {pred_cat} @ {pred_conf * 100:.0f}%)"

            db.add_transaction(
                date=tx_date.strftime("%Y-%m-%d"),
                merchant=merchant,
                item=item,
                amount=amount,
                category=chosen_category,
                source="manual",
            )
            st.sidebar.success(f"Saved: {merchant} (${amount:.2f}){ml_note}")
            st.rerun()

# 3. SIDEBAR: Import CSV into SQLite
st.sidebar.header("2. Import CSV to Database")
uploaded_csv = st.sidebar.file_uploader("Upload an expenses CSV", type=["csv"])
if uploaded_csv is not None:
    if st.sidebar.button("📥 Import Uploaded Rows", width="stretch"):
        try:
            csv_df = pd.read_csv(uploaded_csv)
            added = db.import_csv_dataframe(csv_df)
            st.sidebar.success(f"Imported {added} transactions into SQLite!")
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Could not import CSV: {exc}")

# 4. LOAD ALL DATA FROM SQLITE
df = db.get_all_transactions()
if not df.empty:
    df["date"] = pd.to_datetime(df["date"])
    df["amount"] = pd.to_numeric(df["amount"])

# 5. SIDEBAR: Filters (applied to Dashboard tab)
st.sidebar.header("3. Filter Dashboard")
all_categories = sorted(df["category"].dropna().unique().tolist()) if not df.empty else []
selected_categories = st.sidebar.multiselect(
    "Categories",
    options=all_categories,
    default=all_categories,
)
search_query = st.sidebar.text_input("Search merchant or item", placeholder="e.g., Milk, Netflix")

# 6. MAIN TABS
tab_dashboard, tab_scanner, tab_ml = st.tabs(
    ["📊 Dashboard", "📸 Scan Receipt (AI Vision)", "🤖 ML Categorizer (scikit-learn)"]
)

# ---------------- TAB 1: DASHBOARD ----------------
with tab_dashboard:
    if df.empty:
        st.info("Your database is empty. Add an expense in the sidebar or scan a receipt!")
    else:
        filtered_df = df[df["category"].isin(selected_categories)]
        if search_query:
            mask = (
                filtered_df["merchant"].str.contains(search_query, case=False, na=False)
                | filtered_df["item"].str.contains(search_query, case=False, na=False)
            )
            filtered_df = filtered_df[mask]

        # Summary KPI metrics
        total_spend = filtered_df["amount"].sum()
        tx_count = len(filtered_df)
        avg_spend = filtered_df["amount"].mean() if tx_count > 0 else 0.0

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Spend", f"${total_spend:,.2f}")
        col2.metric("Transactions", f"{tx_count}")
        col3.metric("Average Purchase", f"${avg_spend:,.2f}")

        st.divider()

        # Duplicate charge detector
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

        # Charts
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

        # Full transaction table + delete by ID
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

# ---------------- TAB 2: AI RECEIPT SCANNER ----------------
with tab_scanner:
    st.subheader("Upload a Receipt Photo to Extract Expenses Automatically")
    st.write(
        "Gemini Vision reads your receipt into strict **Pydantic JSON**, verifies the math, "
        "and lets you review or edit any item before saving it to your database."
    )

    upload_col, sample_col = st.columns([3, 1])
    uploaded_img = upload_col.file_uploader(
        "Upload a receipt image (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )
    use_sample = sample_col.button("🧪 Load Sample Receipt", width="stretch")

    if uploaded_img is not None:
        st.session_state["active_receipt_bytes"] = uploaded_img.getvalue()
        st.session_state["active_receipt_mime"] = uploaded_img.type or "image/jpeg"
        st.session_state["active_receipt_name"] = uploaded_img.name
    elif use_sample and SAMPLE_RECEIPT_PATH.exists():
        st.session_state["active_receipt_bytes"] = SAMPLE_RECEIPT_PATH.read_bytes()
        st.session_state["active_receipt_mime"] = "image/png"
        st.session_state["active_receipt_name"] = "sample_receipt.png"
        st.session_state.pop("parsed_receipt", None)
        st.session_state.pop("math_warning", None)

    if "active_receipt_bytes" in st.session_state:
        img_col, extract_col = st.columns([1, 1.4])

        with img_col:
            st.image(
                st.session_state["active_receipt_bytes"],
                caption=st.session_state.get("active_receipt_name", "Receipt"),
                width="stretch",
            )
            if st.button("✨ Extract Receipt with Gemini Vision", type="primary", width="stretch"):
                with st.spinner("Reading receipt with Gemini Vision AI..."):
                    try:
                        import receipt_parser

                        parsed, math_warning = receipt_parser.parse_receipt_image(
                            st.session_state["active_receipt_bytes"],
                            mime_type=st.session_state["active_receipt_mime"],
                        )
                        st.session_state["parsed_receipt"] = parsed
                        st.session_state["math_warning"] = math_warning
                    except Exception as exc:
                        st.error(f"Extraction failed: {exc}")

        with extract_col:
            if "parsed_receipt" in st.session_state:
                parsed = st.session_state["parsed_receipt"]
                math_warning = st.session_state.get("math_warning")

                st.success(
                    f"Extracted **{len(parsed.items)} items** | "
                    f"Confidence: **{parsed.confidence.upper()}** | "
                    f"Receipt Total: **${parsed.total:,.2f}**"
                )
                if math_warning:
                    st.warning(f"⚠️ {math_warning}")
                if parsed.notes:
                    st.info(f"AI Notes: {parsed.notes}")

                meta_col1, meta_col2 = st.columns(2)
                edited_merchant = meta_col1.text_input("Merchant", value=parsed.merchant)
                edited_date = meta_col2.text_input("Date (YYYY-MM-DD)", value=parsed.date)

                items_df = pd.DataFrame(
                    [
                        {"item": it.item, "amount": float(it.amount), "category": it.category}
                        for it in parsed.items
                    ]
                )
                st.caption("Review or fix any row below before saving:")
                edited_df = st.data_editor(
                    items_df,
                    num_rows="dynamic",
                    width="stretch",
                    column_config={
                        "item": st.column_config.TextColumn("Item", required=True),
                        "amount": st.column_config.NumberColumn(
                            "Amount ($)", min_value=0.0, step=0.01, format="$%.2f", required=True
                        ),
                        "category": st.column_config.SelectboxColumn(
                            "Category", options=DEFAULT_CATEGORIES, required=True
                        ),
                    },
                )

                include_tax = False
                if parsed.tax > 0:
                    include_tax = st.checkbox(
                        f"Also save Sales Tax (${parsed.tax:.2f}) as a separate row",
                        value=False,
                    )

                if st.button("💾 Save Reviewed Items to Database", type="primary", width="stretch"):
                    saved_count = 0
                    for _, row in edited_df.dropna(subset=["item", "amount"]).iterrows():
                        db.add_transaction(
                            date=edited_date.strip(),
                            merchant=edited_merchant.strip(),
                            item=str(row["item"]).strip(),
                            amount=float(row["amount"]),
                            category=str(row["category"]).strip(),
                            source="receipt_ai",
                        )
                        saved_count += 1

                    if include_tax and parsed.tax > 0:
                        db.add_transaction(
                            date=edited_date.strip(),
                            merchant=edited_merchant.strip(),
                            item="Sales Tax",
                            amount=float(parsed.tax),
                            category="Other",
                            source="receipt_ai",
                        )
                        saved_count += 1

                    st.session_state.pop("parsed_receipt", None)
                    st.session_state.pop("math_warning", None)
                    st.success(f"Saved {saved_count} receipt items to SQLite! Check the Dashboard tab.")
                    st.rerun()
            else:
                st.info("Click **✨ Extract Receipt with Gemini Vision** on the left to scan this receipt.")
    else:
        st.info("Upload a receipt photo above—or click **🧪 Load Sample Receipt** to try it right now!")

# ---------------- TAB 3: LOCAL ML CATEGORIZER ----------------
with tab_ml:
    from ml import categorizer

    st.subheader("Train & Evaluate Your Local Transaction Auto-Categorizer")
    st.write(
        "This supervised **scikit-learn** pipeline combines **TF-IDF text features** "
        "(`merchant + item`) with **log-scaled amount** inside a `LogisticRegression` classifier—running "
        "100% locally on your computer in milliseconds (zero API cost)."
    )

    train_col, info_col = st.columns([1, 2])
    if train_col.button("🚀 Train / Retrain Model", type="primary", width="stretch"):
        with st.spinner("Training scikit-learn model on seed data + your SQLite transactions..."):
            metrics = categorizer.train_categorizer(db.get_all_transactions())
            db.log_model_run(
                model_name="categorizer",
                accuracy=metrics["accuracy"],
                macro_f1=metrics["macro_f1"],
                training_rows=metrics["train_rows"],
                test_rows=metrics["test_rows"],
            )
            st.success(
                f"Model trained! Held-out Test Accuracy: {metrics['accuracy'] * 100:.1f}% | "
                f"Macro-F1: {metrics['macro_f1'] * 100:.1f}%"
            )
            st.rerun()

    saved_metrics = categorizer.load_saved_metrics()
    if saved_metrics:
        info_col.info(
            f"Current model trained on **{saved_metrics['total_rows']} rows** "
            f"({saved_metrics['seed_rows']} starter seed + {saved_metrics['user_rows']} from your SQLite DB)."
        )
    else:
        info_col.warning("No model trained yet—click **🚀 Train / Retrain Model** on the left to train v1!")

    st.divider()

    # Live Prediction Playground
    st.subheader("🧪 Test Your Local Model Live")
    with st.form("ml_predict_form"):
        p_col1, p_col2, p_col3 = st.columns([2, 2, 1])
        test_merchant = p_col1.text_input("Merchant", value="SQ *BLUE BOTTLE COFFEE")
        test_item = p_col2.text_input("Item / Description", value="Iced Oat Latte")
        test_amount = p_col3.number_input("Amount ($)", min_value=0.01, value=6.25, step=0.50)
        run_pred = st.form_submit_button("🔮 Predict Category Locally", width="stretch")

    if run_pred:
        if not categorizer.model_exists():
            st.warning("Click **🚀 Train / Retrain Model** above first!")
        else:
            pred_cat, pred_conf, top3 = categorizer.predict_category(
                test_merchant, test_item, test_amount
            )
            res_col1, res_col2 = st.columns([1, 1.5])
            res_col1.metric("Predicted Category", pred_cat, f"{pred_conf * 100:.1f}% confidence")
            prob_df = pd.DataFrame(
                [{"Category": c, "Confidence (%)": round(p * 100, 1)} for c, p in top3]
            ).set_index("Category")
            res_col2.bar_chart(prob_df)

    # Model Evaluation Metrics & Explainability
    if saved_metrics:
        st.divider()
        st.subheader("📈 Honest Model Evaluation (Unseen 20% Test Split)")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{saved_metrics['accuracy'] * 100:.1f}%")
        m2.metric("Macro-F1 Score", f"{saved_metrics['macro_f1'] * 100:.1f}%")
        m3.metric("Train Rows (80%)", f"{saved_metrics['train_rows']}")
        m4.metric("Test Rows (20%)", f"{saved_metrics['test_rows']}")

        eval_col1, eval_col2 = st.columns(2)
        with eval_col1:
            st.markdown("**Per-Category Precision, Recall & F1**")
            st.dataframe(
                pd.DataFrame(saved_metrics["per_class"]),
                width="stretch",
                hide_index=True,
            )

        with eval_col2:
            st.markdown("**What Words Did the Model Learn? (Explainability)**")
            words_rows = [
                {"Category": cat, "Top Learned Keywords": ", ".join(words)}
                for cat, words in saved_metrics["top_words"].items()
            ]
            st.dataframe(pd.DataFrame(words_rows), width="stretch", hide_index=True)

        with st.expander("🔍 Confusion Matrix (Rows = Actual, Columns = Predicted)"):
            cm_df = pd.DataFrame(
                saved_metrics["confusion_matrix"],
                index=saved_metrics["labels"],
                columns=saved_metrics["labels"],
            )
            st.dataframe(cm_df, width="stretch")

        runs_df = db.get_model_runs()
        if not runs_df.empty:
            with st.expander("🗂️ Training Run History (logged in SQLite `model_runs`)"):
                st.dataframe(runs_df, width="stretch", hide_index=True)
