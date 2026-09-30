FROM python:3.12.8-slim-bookworm

WORKDIR /app

# Dependências
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libfaiss-dev \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

CMD ["python", "preprocess.py"]

