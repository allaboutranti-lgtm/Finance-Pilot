# Finance Pilot — End-to-End Personal Finance & Receipt Intelligence (v1.0)

An end-to-end **AI/ML Engineering** application built 100% in Python that pairs each problem with the right tool:
**Multimodal Vision AI** for receipt photos, **SQLite** for exact financial math, **local classical ML models** (`scikit-learn`) for categorization, anomaly detection, and time-series forecasting, a **tool-calling AI Copilot** with semantic embeddings, and a **FastAPI** serving layer backed by automated **`pytest` ML evaluations** and **Docker**.

👉 See [ARCHITECTURE.md](ARCHITECTURE.md) for system diagrams, receipt data-flow sequence, and database schema.

---

## Core Capabilities

| Layer | Module | What It Does |
| :--- | :--- | :--- |
| **Web Dashboard** | `app.py` (Streamlit) | Interactive KPIs, category & trend charts, manual entry, CSV import, duplicate alerts |
| **Multimodal Vision AI** | `receipt_parser.py` | Extracts receipt photos into strict **Pydantic JSON** via Gemini Vision + deterministic math check (`sum(items) + tax == total`) + human-in-the-loop review |
| **Supervised ML** | `ml/categorizer.py` | Local `scikit-learn` pipeline (`TF-IDF` + `log1p(amount)` + `LogisticRegression`) with 80/20 stratified evals, Macro-F1, Confusion Matrix, and keyword explainability |
| **Unsupervised & Time-Series ML** | `ml/anomalies.py`, `ml/forecaster.py` | Item price-inflation tracker, **Isolation Forest** spending outlier detector, and **Gradient Boosted** time-series forecaster (chronological split, beats naive rolling baseline by ~45% MAE) |
| **Grounded AI Copilot** | `copilot/agent.py`, `copilot/embeddings.py` | Explicit tool-calling agent with **read-only SQLite SQL** (defense-in-depth), **768-d Gemini embeddings + NumPy cosine similarity**, transparent tool traces, and Markdown report writer |
| **Production API & MLOps** | `api/main.py`, `tests/`, `Dockerfile`, `.github/workflows/ci.yml` | **FastAPI** ML serving REST API (`/docs`), automated **`pytest` quality & security gates**, GitHub Actions CI, and Docker Compose |

---

## Quickstart (Local)

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure your Gemini API key (never commit .env!)
cp .env.example .env
# Edit .env and paste your GEMINI_API_KEY

# 3. Run the Streamlit Web App (http://localhost:8501)
streamlit run app.py

# 4. Run the FastAPI ML Serving API (Swagger UI: http://localhost:8000/docs)
uvicorn api.main:app --port 8000

# 5. Run the automated ML Evaluation & Security Suite
pytest -v
```

## Quickstart (Docker Compose)

```bash
docker compose up --build
# Streamlit UI -> http://localhost:8501
# FastAPI Docs -> http://localhost:8000/docs
```
