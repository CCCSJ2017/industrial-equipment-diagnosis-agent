FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    TOOL_TIMEOUT_SECONDS=5 \
    EQUIPMENT_DATABASE_PATH=/app/outputs/equipment_operations.db \
    DATABASE_URL="" \
    REDIS_URL="" \
    SYNC_PUBLIC_DATA=0 \
    AGENT_TOOL_PLANNER=deterministic

WORKDIR /app
COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY data ./data
COPY run_project.py README.md ./
RUN pip install --no-cache-dir -r requirements.txt && \
    useradd --create-home --uid 10001 appuser && \
    mkdir -p /app/outputs && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000
VOLUME ["/app/outputs"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "run_project.py", "--serve", "--agent", "--host", "0.0.0.0", "--port", "8000"]
