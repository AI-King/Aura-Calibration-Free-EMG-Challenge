# Stage 1: Build React + TypeScript UI (zero Node runtime shipped in final image!)
FROM node:20-alpine AS ui-builder
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Slim Python CPU Inference Server
FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    AURA_ARTIFACTS_DIR=/app/artifacts

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.5.1+cpu \
    fastapi==0.112.1 \
    uvicorn[standard]==0.30.6 \
    numpy scipy lightgbm xgboost pydantic

COPY app/ ./app/
COPY --from=ui-builder /static ./static/
COPY artifacts/ ./artifacts/

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
