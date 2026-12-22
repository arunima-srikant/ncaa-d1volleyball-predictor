# Container for the prediction API.
#
#   docker build -t vbpredict .
#   docker run --rm -p 8000:8000 vbpredict
#   then open http://127.0.0.1:8000/docs
#
# Needs the committed model/ folder (python -m vbpredict.export).

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# XGBoost uses OpenMP, which the slim image does not include.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first: this layer is cached until requirements-serve.txt changes,
# so code-only edits rebuild in seconds.
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Application code and the trained model bundle.
COPY src ./src
COPY model ./model
ENV PYTHONPATH=/app/src \
    VBPREDICT_MODEL_DIR=/app/model

# Run as a normal user, not root.
RUN useradd --create-home --uid 1000 appuser
USER appuser

# Render sets PORT (10000 by default); locally it falls back to 8000.
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ['PORT'], timeout=4)"

CMD ["sh", "-c", "exec uvicorn vbpredict.api:create_app --factory --host 0.0.0.0 --port ${PORT}"]
