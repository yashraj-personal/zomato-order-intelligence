FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install pinned CPU dependencies first so source changes keep this layer cached.
COPY requirements-api.txt ./requirements-api.txt
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements-api.txt

# Runtime code, real saved models, required source data and Part D settings.
COPY app/ ./app/
COPY data/ ./data/
COPY guardrails/ ./guardrails/
COPY mlops/ ./mlops/
COPY models/ ./models/
COPY prompts/ ./prompts/
COPY reports/ ./reports/
COPY src/ ./src/
COPY scripts/ ./scripts/

# Rebuild the small policy retrieval index from the committed corpus so the
# hosted support endpoint works even though local Chroma files are gitignored.
# Keep the image's retrieval index reproducible and avoid model downloads at
# build time. Runtime provider settings remain available to the API container.
RUN ZOI_OFFLINE=1 python scripts/partD_build_index.py

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s --retries=3 CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8000')+'/health', timeout=2)"
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
