# Finance Pilot — Reproducible Production Container (Streamlit UI + FastAPI ML Server)
FROM python:3.12-slim

WORKDIR /app

# Avoid Python .pyc clutter and buffer delays in container logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501 8000

# Default entrypoint runs the Streamlit UI; docker-compose overrides command for the FastAPI service
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
