# Lanka Civic AI backend (FastAPI) for Google Cloud Run.
# Also used by the weekday sync Cloud Run Job (command: python -m pipeline.run_sync).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Cloud Run scales to zero, so the in-process APScheduler cron is unreliable there.
    # The Mon-Fri sync runs as a Cloud Run Job triggered by Cloud Scheduler instead.
    DISABLE_SCHEDULER=true

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY backend ./backend
COPY pipeline ./pipeline
COPY data ./data
COPY eval ./eval

# Run as a non-root user
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# Cloud Run injects $PORT (default 8080)
CMD exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8080} --proxy-headers --forwarded-allow-ips="*"
