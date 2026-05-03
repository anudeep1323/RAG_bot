FROM python:3.11-slim

# System deps for OCR and PDF processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (Docker layer caching)
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[ui]"

# Copy source code
COPY src/ src/
COPY scripts/ scripts/
COPY data/ data/

# Default: run the Streamlit UI (Element 7)
EXPOSE 8501
CMD ["streamlit", "run", "scripts/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
