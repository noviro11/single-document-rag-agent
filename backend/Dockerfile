# Backend image: FastAPI + Pydantic AI agent. Build context = project root (see docker-compose.yml),
# so paths below are relative to the project root.
FROM python:3.12-slim

# Don't write .pyc files; print logs immediately instead of buffering them.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYDANTIC_AI_NO_BANNER=1

WORKDIR /app

# Copy requirements FIRST and install, then copy the code. Docker caches each step ("layer"),
# so editing Python files later doesn't re-run the slow pip install.
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend/ backend/

EXPOSE 8080
# 0.0.0.0 = accept connections from outside the container (127.0.0.1 would only accept its own).
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8080"]
