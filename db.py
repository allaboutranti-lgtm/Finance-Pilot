"""
db.py — SQLite Database Layer for Finance Pilot (v0.2a)

Concepts you will learn here:
1. Separating data logic (db.py) from UI logic (app.py)
2. Creating a relational SQL table (CREATE TABLE)
3. CRUD operations: Create (INSERT), Read (SELECT), Delete (DELETE)
4. Parameterized SQL queries (?, ?, ?) to prevent SQL injection bugs
"""

from pathlib import Path
import sqlite3
import pandas as pd

# Store the SQLite database file right inside our project folder
# (Remember: *.db is in .gitignore so your personal data never goes to GitHub!)
DB_PATH = Path(__file__).parent / "finance_pilot.db"


def get_connection() -> sqlite3.Connection:
    """Open a connection to our local SQLite database file."""
    return sqlite3.connect(DB_PATH)


def init_db() -> None:
    """Create the transactions and model_runs tables if they do not exist yet."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                merchant TEXT NOT NULL,
                item TEXT NOT NULL,
                amount REAL NOT NULL,
                category TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'manual',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                accuracy REAL NOT NULL,
                macro_f1 REAL NOT NULL,
                training_rows INTEGER NOT NULL,
                test_rows INTEGER NOT NULL,
                trained_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS item_embeddings (
                transaction_id INTEGER PRIMARY KEY,
                normalized_text TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def seed_sample_data_if_empty(csv_path: Path) -> int:
    """Load sample_expenses.csv once if the database is brand new (0 rows)."""
    with get_connection() as conn:
        row_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        if row_count > 0 or not csv_path.exists():
            return 0

        df = pd.read_csv(csv_path)
        rows = [
            (
                str(r["date"]),
                str(r["merchant"]),
                str(r["item"]),
                float(r["amount"]),
                str(r["category"]),
                "sample",
            )
            for _, r in df.iterrows()
        ]
        conn.executemany(
            """
            INSERT INTO transactions (date, merchant, item, amount, category, source)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        return len(rows)


def get_all_transactions() -> pd.DataFrame:
    """Read all saved transactions from SQLite into a pandas DataFrame."""
    with get_connection() as conn:
        return pd.read_sql_query(
            """
            SELECT id, date, merchant, item, amount, category, source
            FROM transactions
            ORDER BY date DESC, id DESC
            """,
            conn,
        )


def add_transaction(
    date: str,
    merchant: str,
    item: str,
    amount: float,
    category: str,
    source: str = "manual",
) -> None:
    """Insert a single new expense into the database."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO transactions (date, merchant, item, amount, category, source)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (date, merchant.strip(), item.strip(), float(amount), category.strip(), source),
        )


def import_csv_dataframe(df: pd.DataFrame) -> int:
    """Bulk-insert rows from an uploaded CSV DataFrame into SQLite."""
    required = {"date", "merchant", "item", "amount", "category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

    rows = [
        (
            str(r["date"]),
            str(r["merchant"]).strip(),
            str(r["item"]).strip(),
            float(r["amount"]),
            str(r["category"]).strip(),
            "csv",
        )
        for _, r in df.iterrows()
    ]
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT INTO transactions (date, merchant, item, amount, category, source)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def delete_transaction(tx_id: int) -> None:
    """Delete a transaction by its unique ID."""
    with get_connection() as conn:
        conn.execute("DELETE FROM transactions WHERE id = ?", (int(tx_id),))


def has_source(source_name: str) -> bool:
    """Check whether any transactions with the given source are already loaded."""
    with get_connection() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE source = ?",
            (source_name,),
        ).fetchone()[0]
        return count > 0


def load_demo_history(csv_path: Path) -> int:
    """Load 6-month sample_history.csv once (idempotent via source='demo_history')."""
    if has_source("demo_history") or not csv_path.exists():
        return 0
    df = pd.read_csv(csv_path)
    rows = [
        (
            str(r["date"]),
            str(r["merchant"]).strip(),
            str(r["item"]).strip(),
            float(r["amount"]),
            str(r["category"]).strip(),
            "demo_history",
        )
        for _, r in df.iterrows()
    ]
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT INTO transactions (date, merchant, item, amount, category, source)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def log_model_run(
    model_name: str,
    accuracy: float,
    macro_f1: float,
    training_rows: int,
    test_rows: int,
) -> None:
    """Save metrics for a trained ML model run (lightweight experiment tracking)."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO model_runs (model_name, accuracy, macro_f1, training_rows, test_rows)
            VALUES (?, ?, ?, ?, ?)
            """,
            (model_name, float(accuracy), float(macro_f1), int(training_rows), int(test_rows)),
        )


def get_model_runs() -> pd.DataFrame:
    """Return all past model training runs, newest first."""
    with get_connection() as conn:
        return pd.read_sql_query(
            """
            SELECT id, model_name, accuracy, macro_f1, training_rows, test_rows, trained_at
            FROM model_runs
            ORDER BY id DESC
            """,
            conn,
        )


def get_cached_embeddings(model_name: str) -> dict[int, tuple[str, str]]:
    """Return {transaction_id: (normalized_text, vector_json)} already embedded."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT transaction_id, normalized_text, vector_json
            FROM item_embeddings
            WHERE model_name = ?
            """,
            (model_name,),
        ).fetchall()
    return {int(r[0]): (str(r[1]), str(r[2])) for r in rows}


def upsert_embeddings(rows: list[tuple[int, str, str, str]]) -> None:
    """Save (transaction_id, normalized_text, vector_json, model_name) rows."""
    if not rows:
        return
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO item_embeddings
                (transaction_id, normalized_text, vector_json, model_name)
            VALUES (?, ?, ?, ?)
            """,
            rows,
        )
