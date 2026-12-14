"""
copilot/agent.py — Grounded Tool-Calling AI Finance Copilot (v0.5)

Concepts you will learn here:
1. Tool Calling (Agent Loop): letting an LLM decide *which* Python tool to run,
   executing the tool safely in Python, and feeding exact results back to the LLM
2. Defense-in-Depth SQL Guardrails:
   - Static SQL check (only SELECT / WITH allowed; blocks DELETE/DROP/INSERT/UPDATE)
   - SQLite Read-Only URI mode (`mode=ro`) enforced at the database engine level
3. Zero-Hallucination Financial Math: SQL computes every sum/average/count; the LLM
   only explains the verified numbers!
4. Combining SQL + Semantic Vector Search + Local ML Insights inside one agent
"""

import json
import os
import re
import sqlite3
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

import db
from copilot import embeddings
from ml import anomalies, forecaster

load_dotenv()

CHAT_MODEL = "gemini-3.5-flash-lite"

FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|PRAGMA|ATTACH|DETACH|VACUUM)\b",
    re.IGNORECASE,
)


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise ValueError("Missing GEMINI_API_KEY in .env.")
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# TOOL 1: STRICTLY READ-ONLY SQL ANALYTICS (Exact Financial Math!)
# ---------------------------------------------------------------------------
def run_readonly_sql(sql_query: str) -> dict[str, Any]:
    """
    Execute a strictly read-only SQLite SELECT query against the `transactions` table.
    Schema: transactions(id, date TEXT 'YYYY-MM-DD', merchant, item, amount REAL, category, source, created_at)
    """
    cleaned = sql_query.strip().rstrip(";").strip()
    if ";" in cleaned:
        return {"error": "Multiple SQL statements are not allowed."}
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        return {"error": "Only read-only SELECT queries are permitted."}
    if FORBIDDEN_SQL.search(cleaned):
        return {"error": "Write or schema-modifying SQL keywords are blocked."}

    # Defense-in-depth: open SQLite in true read-only URI mode!
    ro_uri = f"file:{db.DB_PATH.as_posix()}?mode=ro"
    try:
        with sqlite3.connect(ro_uri, uri=True) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(cleaned)
            rows = [dict(r) for r in cursor.fetchmany(50)]
            return {"row_count": len(rows), "rows": rows}
    except Exception as exc:
        return {"error": f"SQL error: {exc}"}


# ---------------------------------------------------------------------------
# TOOL 2: SEMANTIC VECTOR SEARCH (Embeddings + Cosine Similarity)
# ---------------------------------------------------------------------------
def semantic_search_transactions(query: str, top_k: int = 8) -> dict[str, Any]:
    """
    Find transactions by conceptual meaning using Gemini text embeddings and cosine similarity.
    Great for broad concepts like 'caffeine', 'dairy', 'car maintenance', or 'streaming'.
    """
    try:
        safe_k = min(max(int(top_k), 1), 20)
        res_df = embeddings.semantic_search(query, top_k=safe_k)
        if res_df.empty:
            return {"matches": []}
        records = res_df[
            ["id", "date", "merchant", "item", "category", "amount", "similarity"]
        ].to_dict(orient="records")
        return {"matches": records}
    except Exception as exc:
        return {"error": f"Semantic search error: {exc}"}


# ---------------------------------------------------------------------------
# TOOL 3: LIVE LOCAL ML INSIGHTS (Anomalies + Price Spikes + Forecast)
# ---------------------------------------------------------------------------
def get_ml_insights() -> dict[str, Any]:
    """
    Retrieve live outputs from Finance Pilot's local ML models:
    - Item price-inflation spikes
    - Isolation Forest spending anomalies
    - 30-day Time-Series spending forecast
    """
    df = db.get_all_transactions()
    spikes = anomalies.detect_price_spikes(df, min_pct_increase=10.0)
    outliers = anomalies.detect_spending_anomalies(df, contamination=0.05)
    fcst = forecaster.forecast_spending(df, horizon_weeks=4)

    forecast_summary: dict[str, Any] = {"ready": fcst["ready"]}
    if fcst["ready"]:
        forecast_summary.update(
            {
                "projected_next_30d": fcst["projected_30d"],
                "error_band_30d": fcst["band_30d"],
                "ml_weekly_mae": fcst["ml_mae"],
                "baseline_weekly_mae": fcst["baseline_mae"],
                "beats_baseline": fcst["beats_baseline"],
                "next_4_weeks": fcst["forecast_df"].to_dict(orient="records"),
            }
        )
    else:
        forecast_summary["message"] = fcst["message"]

    return {
        "price_spikes": spikes.to_dict(orient="records") if not spikes.empty else [],
        "spending_anomalies": (
            outliers.head(10).to_dict(orient="records") if not outliers.empty else []
        ),
        "spending_forecast": forecast_summary,
    }


TOOL_REGISTRY = {
    "run_readonly_sql": run_readonly_sql,
    "semantic_search_transactions": semantic_search_transactions,
    "get_ml_insights": get_ml_insights,
}

SYSTEM_INSTRUCTION = """You are Finance Pilot, a sharp, helpful personal finance AI copilot.

CRITICAL RULES:
1. NEVER guess or do mental math over transactions. ALWAYS call `run_readonly_sql` to compute exact totals, counts, averages, monthly comparisons, or category breakdowns.
2. Table schema:
   transactions(id INTEGER, date TEXT 'YYYY-MM-DD', merchant TEXT, item TEXT, amount REAL, category TEXT, source TEXT, created_at TEXT)
3. Use `semantic_search_transactions` when the user asks about a broad concept (e.g. "caffeine", "dairy", "car costs") where exact SQL LIKE keywords might miss items.
4. Use `get_ml_insights` when the user asks about anomalies, price inflation, unusual spikes, or spending forecasts.
5. Cite exact dollar amounts, dates, merchants, and counts from your tool results. Keep answers concise, clear, and well-formatted."""


def ask_copilot(
    question: str,
    chat_history: list[dict[str, str]] | None = None,
    max_tool_steps: int = 5,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Explicit agentic tool-calling loop!
    Returns (final_answer_markdown, tool_trace_list) so the UI can display
    every SQL query and tool call transparently.
    """
    client = _get_client()

    contents: list[types.Content] = []
    if chat_history:
        # Include recent conversation turns (last 6 messages) for follow-up context
        for msg in chat_history[-6:]:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])])
            )

    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=question)])
    )

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[run_readonly_sql, semantic_search_transactions, get_ml_insights],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.1,
    )

    tool_trace: list[dict[str, Any]] = []

    for _ in range(max_tool_steps):
        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=contents,
            config=config,
        )

        # If the model wants to call one or more tools, execute them safely!
        if response.function_calls:
            # Append the model's function-call turn to conversation state
            if response.candidates and response.candidates[0].content:
                contents.append(response.candidates[0].content)

            tool_response_parts = []
            for fc in response.function_calls:
                fn_name = fc.name
                fn_args = dict(fc.args) if fc.args else {}
                fn = TOOL_REGISTRY.get(fn_name)

                if fn is None:
                    result: dict[str, Any] = {"error": f"Unknown tool: {fn_name}"}
                else:
                    result = fn(**fn_args)

                tool_trace.append(
                    {
                        "tool": fn_name,
                        "args": fn_args,
                        "result": result,
                    }
                )
                tool_response_parts.append(
                    types.Part.from_function_response(name=fn_name, response=result)
                )

            contents.append(types.Content(role="user", parts=tool_response_parts))
        else:
            return (response.text or "I couldn't generate a response."), tool_trace

    return (
        "I reached the maximum tool-call steps while analyzing your data. "
        "Try asking a slightly more specific question!",
        tool_trace,
    )


def generate_monthly_report() -> str:
    """
    Writing Copilot feature: gather exact SQL summaries + Phase 4 ML insights
    and draft a clean, downloadable Markdown Monthly Financial Review & Action Plan.
    """
    client = _get_client()

    monthly_sql = run_readonly_sql(
        """
        SELECT substr(date, 1, 7) AS month,
               COUNT(*) AS tx_count,
               ROUND(SUM(amount), 2) AS total_spend
        FROM transactions
        GROUP BY month
        ORDER BY month DESC
        LIMIT 6
        """
    )
    category_sql = run_readonly_sql(
        """
        SELECT category,
               COUNT(*) AS tx_count,
               ROUND(SUM(amount), 2) AS total_spend,
               ROUND(AVG(amount), 2) AS avg_spend
        FROM transactions
        GROUP BY category
        ORDER BY total_spend DESC
        """
    )
    top_merchants_sql = run_readonly_sql(
        """
        SELECT merchant,
               COUNT(*) AS visits,
               ROUND(SUM(amount), 2) AS total_spend
        FROM transactions
        GROUP BY merchant
        ORDER BY total_spend DESC
        LIMIT 8
        """
    )
    ml_data = get_ml_insights()

    grounding_payload = json.dumps(
        {
            "monthly_totals": monthly_sql,
            "category_breakdown": category_sql,
            "top_merchants": top_merchants_sql,
            "ml_insights": ml_data,
        },
        indent=2,
    )

    prompt = (
        "Write a crisp, executive-style **Personal Financial Review & Budget Action Plan** "
        "in clean Markdown using ONLY the verified SQL & ML data below (never invent numbers).\n\n"
        "Include these 4 sections:\n"
        "1. **Executive Snapshot** (key totals, top spending categories, monthly trend)\n"
        "2. **Alerts & Anomalies** (highlight price-inflation spikes and Isolation Forest outliers)\n"
        "3. **Next 30-Day Forecast** (cite the ML forecast & error band if available)\n"
        "4. **3 Concrete Budget Recommendations** (specific, dollar-backed actions)\n\n"
        f"VERIFIED DATA:\n```json\n{grounding_payload}\n```"
    )

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    return response.text or "Could not generate report."
