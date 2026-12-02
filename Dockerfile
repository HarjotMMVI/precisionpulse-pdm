FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ ./configs/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY dashboard/ ./dashboard/
RUN pip install --no-cache-dir --no-deps -e .

# Pre-train demo baseline artifacts inside container if none mounted
RUN python -m precisionpulse.models.train --mode demo

EXPOSE 8000 8501

CMD ["uvicorn", "precisionpulse.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
