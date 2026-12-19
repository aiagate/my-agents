FROM python:3.13-slim
ENV TZ=Asia/Tokyo

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash ca-certificates curl file fonts-noto-cjk git jq poppler-data poppler-utils ripgrep sqlite3 tesseract-ocr tesseract-ocr-jpn tzdata unzip wget xz-utils zip zstd \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.29 /uv /uvx /usr/local/bin/
RUN uv pip install --system --no-cache requests beautifulsoup4 Pillow PyYAML pdfplumber
