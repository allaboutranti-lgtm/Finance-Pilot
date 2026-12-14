"""
Finance Pilot v0.5 — Full-Stack Local AI/ML + Grounded Tool-Calling Finance Copilot!

What's new in v0.5:
- New Tab 5: 💬 AI Finance Copilot (Reading + Writing)
  - Tool-calling Gemini agent backed by strictly read-only SQLite SQL (exact math!)
  - Semantic Vector Search using Gemini Embeddings (`gemini-embedding-001`) + NumPy Cosine Similarity
  - Live tool-call inspector showing every SQL query & tool result transparently
  - AI Monthly Financial Report Writer with 1-click Markdown download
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
st.title("🧾 Finance Pilot — Personal Finance Intelligence (v0.5)")
st.caption(
    "SQLite + Gemini Vision + Local scikit-learn ML + Isolation Forest + Time-Series Forecasting + "
    "Grounded AI Copilot (SQL Tools & Embeddings)."
)

DATA_DIR = Path(__file__).parent / "data"
SAMPLE_DATA_PATH = DATA_DIR / "sample_expenses.csv"
SAMPLE_RECEIPT_PATH = DATA_DIR / "sample_receipt.png"
SAMPLE_HISTORY_PATH = DATA_DIR / "sample_history.csv"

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
tab_dashboard, tab_scanner, tab_ml, tab_forecast, tab_copilot = st.tabs(
    [
        "📊 Dashboard",
        "📸 Scan Receipt (AI Vision)",
        "🤖 ML Categorizer",
        "📈 Anomalies & Forecast",
        "💬 AI Copilot",
    ]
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

# ---------------- TAB 4: ANOMALIES & TIME-SERIES FORECASTING ----------------
with tab_forecast:
    from ml import anomalies, forecaster

    st.subheader("🚨 1. Unsupervised Anomaly & Price-Spike Detection")
    st.write(
        "Combines **item-level price tracking** (catching silent grocery inflation) with "
        "**Isolation Forest** (unsupervised ML that flags unusual spending spikes without needing labeled fraud data)."
    )

    if not db.has_source("demo_history") and SAMPLE_HISTORY_PATH.exists():
        demo_col1, demo_col2 = st.columns([2.5, 1])
        demo_col1.info(
            "Tip: Time-series forecasting & Isolation Forest shine with multi-month history. "
            "Load our 6-month realistic demo history (Jul–Dec 2026) to see them in full action!"
        )
        if demo_col2.button("📅 Load 6-Month Demo History", type="primary", width="stretch"):
            added = db.load_demo_history(SAMPLE_HISTORY_PATH)
            st.success(f"Loaded {added} historical transactions into SQLite!")
            st.rerun()

    raw_df = db.get_all_transactions()

    # 1A. Price-Spike Alerts
    price_spikes = anomalies.detect_price_spikes(raw_df, min_pct_increase=10.0)
    st.markdown("**📈 Item Price-Inflation Alerts (Same Store, Same Item ≥ +10%)**")
    if not price_spikes.empty:
        st.warning(f"Detected {len(price_spikes)} item(s) whose latest price jumped above historical average!")
        st.dataframe(price_spikes, width="stretch", hide_index=True)
    else:
        st.success("No item price spikes detected yet.")

    # 1B. Isolation Forest Spending Anomalies (with interactive Sensitivity slider!)
    st.markdown("**🌲 Isolation Forest Unusual Spending Detector**")
    sensitivity = st.slider(
        "Anomaly Sensitivity (contamination % — lower = stricter, higher = catches more outliers)",
        min_value=2,
        max_value=15,
        value=5,
        step=1,
        format="%d%%",
    )
    flagged_anomalies = anomalies.detect_spending_anomalies(
        raw_df,
        contamination=sensitivity / 100.0,
    )
    if not flagged_anomalies.empty:
        st.error(f"Flagged {len(flagged_anomalies)} unusual transaction(s) for review:")
        st.dataframe(flagged_anomalies, width="stretch", hide_index=True)
    else:
        st.success("No unusual spending spikes flagged at this sensitivity level.")

    st.divider()

    # 2. Time-Series Spend Forecasting
    st.subheader("🔮 2. Time-Series Spending Forecaster (Zero Data Leakage)")
    st.write(
        "Uses a **Gradient Boosted Regressor** with lag (`t-1`, `t-2`, `t-4`) and shifted rolling features, "
        "evaluated on a strict **chronological train/test split** and benchmarked against a simple rolling baseline."
    )

    fcst = forecaster.forecast_spending(raw_df, horizon_weeks=4)
    if not fcst["ready"]:
        st.warning(fcst["message"])
        st.caption("Click **📅 Load 6-Month Demo History** above (or import a multi-month CSV) to unlock forecasting.")
    else:
        f1, f2, f3, f4 = st.columns(4)
        f1.metric(
            "Projected Next 30 Days",
            f"${fcst['projected_30d']:,.2f}",
            f"± ${fcst['band_30d']:,.2f}",
        )
        delta_vs_base = fcst["baseline_mae"] - fcst["ml_mae"]
        f2.metric(
            "ML Weekly Error (MAE)",
            f"${fcst['ml_mae']:,.2f}",
            f"${delta_vs_base:,.2f} better than baseline" if delta_vs_base >= 0 else f"${-delta_vs_base:,.2f} worse",
        )
        f3.metric("Naive Baseline MAE", f"${fcst['baseline_mae']:,.2f}")
        f4.metric("Chronological Split", f"{fcst['train_weeks']}w train / {fcst['test_weeks']}w test")

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            st.markdown("**Backtest on Unseen Future Weeks (Actual vs. Predicted)**")
            bt = fcst["backtest_df"].set_index("week_start")
            st.line_chart(bt[["actual_spend", "ml_predicted", "baseline_predicted"]])

        with f_col2:
            st.markdown("**Next 4 Weeks Forecast (with ± Error Band)**")
            st.dataframe(fcst["forecast_df"], width="stretch", hide_index=True)

        st.markdown("**Projected Next-30-Day Spend by Category**")
        st.dataframe(fcst["category_forecast"], width="stretch", hide_index=True)

# ---------------- TAB 5: GROUNDED AI FINANCE COPILOT ----------------
with tab_copilot:
    st.subheader("💬 Grounded AI Finance Copilot (SQL Tools + Embeddings + Report Writer)")
    st.write(
        "Ask questions in plain English—the agent runs **read-only SQL** for exact math, "
        "**Gemini embeddings** for semantic item search, and reads your **Phase 4 ML anomalies & forecast**."
    )

    chat_col, tools_col = st.columns([1.6, 1])

    # ---- LEFT COLUMN: GROUNDED CHAT ----
    with chat_col:
        st.markdown("**Ask Your Finances Anything**")
        if "copilot_messages" not in st.session_state:
            st.session_state["copilot_messages"] = []

        # Quick starter prompts
        q_col1, q_col2, q_col3 = st.columns(3)
        quick_prompt = None
        if q_col1.button("🏆 Top 3 categories?", width="stretch"):
            quick_prompt = "What are my top 3 spending categories by total spend, with exact totals and transaction counts?"
        if q_col2.button("☕ Find caffeine items", width="stretch"):
            quick_prompt = "Use semantic search to find all my caffeine or coffee purchases and add up how much I spent."
        if q_col3.button("🚨 ML alerts & forecast", width="stretch"):
            quick_prompt = "Summarize my current ML price spikes, spending anomalies, and next 30-day forecast."

        with st.form("copilot_chat_form", clear_on_submit=True):
            user_question = st.text_input(
                "Ask a question",
                placeholder="e.g., How much did I spend on Groceries vs Dining?",
                label_visibility="collapsed",
            )
            send_col, clear_col = st.columns([3, 1])
            send_clicked = send_col.form_submit_button("✨ Ask Copilot", type="primary", width="stretch")
            clear_clicked = clear_col.form_submit_button("Clear Chat", width="stretch")

        if clear_clicked:
            st.session_state["copilot_messages"] = []
            st.rerun()

        active_q = quick_prompt or (user_question.strip() if send_clicked and user_question.strip() else None)
        if active_q:
            with st.spinner("Copilot is running SQL / semantic tools..."):
                try:
                    from copilot import agent

                    history_for_model = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state["copilot_messages"]
                    ]
                    answer, trace = agent.ask_copilot(active_q, chat_history=history_for_model)
                    st.session_state["copilot_messages"].append({"role": "user", "content": active_q})
                    st.session_state["copilot_messages"].append(
                        {"role": "assistant", "content": answer, "trace": trace}
                    )
                except Exception as exc:
                    st.error(f"Copilot error: {exc}")

        # Display chat history (newest conversation stays readable)
        for msg in st.session_state["copilot_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("trace"):
                    with st.expander(f"🛠️ Inspect {len(msg['trace'])} Tool Call(s) Executed"):
                        for step_idx, step in enumerate(msg["trace"], start=1):
                            st.markdown(f"**Step {step_idx}: `{step['tool']}`**")
                            if step["args"]:
                                st.code(step["args"], language="json")
                            st.json(step["result"])

    # ---- RIGHT COLUMN: SEMANTIC SEARCH LAB + REPORT WRITER ----
    with tools_col:
        st.markdown("**🔍 Semantic Vector Search Lab**")
        st.caption("Matches by *meaning* using 768-d Gemini embeddings + NumPy cosine similarity.")
        with st.form("semantic_search_form"):
            sem_query = st.text_input("Concept query", value="dairy and breakfast")
            sem_k = st.slider("Top matches", min_value=3, max_value=12, value=5)
            sem_run = st.form_submit_button("🔎 Search by Meaning", width="stretch")

        if sem_run and sem_query.strip():
            with st.spinner("Embedding & computing cosine similarity..."):
                try:
                    from copilot import embeddings

                    sem_df = embeddings.semantic_search(sem_query, top_k=sem_k)
                    if not sem_df.empty:
                        st.dataframe(
                            sem_df[["date", "merchant", "item", "amount", "similarity"]],
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.info("No transactions to search.")
                except Exception as exc:
                    st.error(f"Embedding search failed: {exc}")

        st.divider()

        st.markdown("**📝 AI Financial Report Writer**")
        st.caption("Auto-drafts a grounded Markdown review from SQL totals + ML anomalies & forecast.")
        if st.button("✨ Draft Monthly Financial Review", type="primary", width="stretch"):
            with st.spinner("Gathering verified SQL + ML data and drafting report..."):
                try:
                    from copilot import agent

                    st.session_state["monthly_report_md"] = agent.generate_monthly_report()
                except Exception as exc:
                    st.error(f"Report generation failed: {exc}")

        if "monthly_report_md" in st.session_state:
            report_md = st.session_state["monthly_report_md"]
            st.download_button(
                "⬇️ Download Report (.md)",
                data=report_md,
                file_name="finance_pilot_monthly_review.md",
                mime="text/markdown",
                width="stretch",
            )
            with st.expander("📄 Read Drafted Report", expanded=True):
                st.markdown(report_md)
