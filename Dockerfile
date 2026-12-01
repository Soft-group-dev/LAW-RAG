FROM python:3.11-slim AS builder

# Set working directory
WORKDIR /app

# Install system dependencies (for faiss and pdf processing)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    libopenblas-dev \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first for caching
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the source code
COPY . ./

# Expose FastAPI application port
EXPOSE 8501

# Healthcheck to monitor server responsiveness
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8501/api/stats || exit 1

# Use a non‑root user for security
RUN useradd -m appuser && chown -R appuser /app
USER appuser

# Default command – run production ASGI FastAPI server
CMD ["uvicorn", "web_server:app", "--host", "0.0.0.0", "--port", "8501", "--workers", "1"]

