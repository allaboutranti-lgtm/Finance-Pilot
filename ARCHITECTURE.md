# Finance Pilot — System Architectural Design

This blueprint shows how every component of **Finance Pilot** connects together—marking what is **already live (`v0.2b`)** versus what we will **plug in next (`Phase 3` through `Phase 6`)**.

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    subgraph UI["1. Web Interface (Streamlit - localhost:8501)"]
        ui_dash["Dashboard and Charts (LIVE)"]
        ui_scan["AI Receipt Scanner Tab (LIVE)"]
        ui_ml["ML Categorizer and Forecasts (Phase 3-4)"]
        ui_chat["AI Finance Copilot Chat (Phase 5)"]
    end

    subgraph INGEST["2. Ingestion and Multimodal Vision Layer"]
        csv_in["Manual Form and CSV Import (LIVE)"]
        vision["receipt_parser.py: Gemini Vision + Pydantic (LIVE)"]
        guardrail["Math Guardrail and Human Review (LIVE)"]
    end

    subgraph DATA["3. Data and Storage Layer"]
        db_mod["db.py: SQLite CRUD Module (LIVE)"]
        sqlite[("finance_pilot.db: Local SQLite (LIVE)")]
        pg[("PostgreSQL + pgvector (Phase 6 Upgrade)")]
    end

    subgraph ML["4. Local Machine Learning Engine (Python)"]
        ml_cat["Auto-Categorizer: TF-IDF + scikit-learn (Phase 3)"]
        ml_anom["Anomaly and Price-Spike Detector (Phase 4)"]
        ml_fcst["Spending Forecaster: Time-Series LightGBM (Phase 4)"]
        ml_reg["Saved Models and MLflow Registry (Phase 3-6)"]
    end

    subgraph AGENT["5. AI Finance Copilot (Phase 5)"]
        embed["Item Embeddings and Semantic Search"]
        sql_tool["Read-Only SQL Tool (Exact Financial Math)"]
        llm_agent["Tool-Calling LLM Orchestrator"]
    end

    ui_dash --> csv_in
    ui_scan --> vision
    vision --> guardrail
    csv_in --> db_mod
    guardrail --> db_mod

    db_mod <--> sqlite
    sqlite -. "Phase 6 Migration" .-> pg

    sqlite --> ui_dash
    sqlite --> ml_cat
    sqlite --> ml_anom
    sqlite --> ml_fcst

    ml_cat <--> ml_reg
    ml_anom <--> ml_reg
    ml_fcst <--> ml_reg

    ml_cat --> ui_ml
    ml_anom --> ui_dash
    ml_fcst --> ui_ml

    ui_chat <--> llm_agent
    llm_agent --> sql_tool
    llm_agent --> embed
    sql_tool <--> sqlite
    embed <--> pg
```

---

## 2. End-to-End Lifecycle of a Receipt (Data Flywheel)

```mermaid
sequenceDiagram
    actor User
    participant App as Streamlit UI (app.py)
    participant Vision as Vision AI (receipt_parser.py)
    participant DB as Database (db.py / SQLite)
    participant ML as Local ML Models (Phase 3-4)
    participant Copilot as AI Copilot (Phase 5)

    User->>App: Upload receipt photo (JPG/PNG)
    App->>Vision: Send image bytes + Pydantic schema
    Vision-->>App: Structured JSON (items, tax, total) + Math Check
    App-->>User: Show editable review table
    User->>App: Confirm or fix any item/category and click Save
    App->>DB: INSERT rows into transactions (source = receipt_ai)
    DB-->>App: Refresh KPIs, charts, and duplicate alerts

    Note over DB,ML: Phase 3-4: Local ML Learning Loop
    DB->>ML: Feed labeled transactions + user corrections
    ML-->>App: Predict categories, flag price spikes, forecast spend

    Note over User,Copilot: Phase 5: Grounded AI Q&A
    User->>Copilot: "How much did I spend on groceries this month?"
    Copilot->>DB: Execute read-only SQL aggregation (exact math)
    DB-->>Copilot: Exact rows and totals
    Copilot-->>User: Accurate answer citing real transactions
```

---

## 3. Data Schema Evolution (`finance_pilot.db`)

```mermaid
erDiagram
    TRANSACTIONS {
        int id PK
        text date
        text merchant
        text item
        real amount
        text category
        text source "sample | manual | csv | receipt_ai"
        text created_at
    }

    USER_CORRECTIONS {
        int id PK
        int transaction_id FK
        text predicted_category
        text corrected_category
        text corrected_at
    }

    MODEL_RUNS {
        int id PK
        text model_name "categorizer | forecaster"
        real accuracy
        real macro_f1
        int training_rows
        text trained_at
    }

    ITEM_EMBEDDINGS {
        int id PK
        int transaction_id FK
        text normalized_text
        blob vector "Phase 5-6: pgvector"
    }

    TRANSACTIONS ||--o{ USER_CORRECTIONS : "logs human fixes (Phase 3)"
    TRANSACTIONS ||--o| ITEM_EMBEDDINGS : "enables semantic search (Phase 5)"
```

---

## 4. Component-to-File & AI/ML Skill Map

| Layer | Project File(s) | Status | What It Does | AI/ML Engineering Skill Learned |
| :--- | :--- | :---: | :--- | :--- |
| **Web UI** | `app.py` | Live (`v0.2b`) | Dashboard, filters, charts, manual form, receipt scanner tab | Building interactive data & AI apps in pure Python |
| **Data Layer** | `db.py` | Live (`v0.2a`) | SQLite schema, CRUD operations, safe parameterized SQL | Relational schemas, SQL, data provenance |
| **Vision AI** | `receipt_parser.py` | Live (`v0.2b`) | Gemini Vision extraction, Pydantic JSON validation, math checks | Multimodal LLMs, structured outputs, verification guardrails |
| **Secrets & Env** | `.env.example`, `.gitignore` | Live (`v0.2b`) | Keeps API keys and personal `.db` off GitHub | Security hygiene & reproducible environments |
| **Supervised ML** | `ml/categorizer.py` | Phase 3 (`v0.3`) | Trains local `scikit-learn` classifier on merchant + item + amount | Feature engineering (TF-IDF), train/test split, Macro-F1, confusion matrix |
| **Anomaly & Forecast** | `ml/anomalies.py`, `ml/forecaster.py` | Phase 4 (`v0.4`) | Catches price jumps/unusual charges + predicts monthly spend | Unsupervised ML (Isolation Forest) & time-series splits |
| **AI Copilot** | `copilot/agent.py` | Phase 5 (`v0.5`) | Answers financial questions via SQL tools + drafts budget reports | Tool calling, embeddings/vector search, grounded generation |
| **Production MLOps** | `api/`, `Dockerfile`, `tests/` | Phase 6 (`v1.0`) | FastAPI backend, MLflow tracking, Postgres + `pgvector`, `pytest` evals | Model serving, experiment tracking, automated AI evaluation, Docker |
