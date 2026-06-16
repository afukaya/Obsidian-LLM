FROM python:3.11-slim

WORKDIR /app

# Dependências
RUN apt-get update && apt-get install -y \
    build-essential \
    libfaiss-dev \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY preprocess.py chat_ui.py utils.py ./

CMD ["python", "preprocess.py"]
