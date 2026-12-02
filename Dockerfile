FROM python:3.12-slim
WORKDIR /srv
RUN useradd --create-home --shell /sbin/nologin appuser
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Optional name model: docker compose build reads SPACY_MODEL from .env
ARG SPACY_MODEL=""
RUN if [ -n "$SPACY_MODEL" ]; then \
      pip install --no-cache-dir "spacy==3.8.18" \
        "https://github.com/explosion/spacy-models/releases/download/${SPACY_MODEL}-3.8.0/${SPACY_MODEL}-3.8.0-py3-none-any.whl"; \
    fi
COPY lgpd_guard lgpd_guard
COPY app app
USER appuser
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers ${UVICORN_WORKERS:-1}"]
