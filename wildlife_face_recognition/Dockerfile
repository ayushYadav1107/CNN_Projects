# Use Python 3.11 slim as base
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV TF_CPP_MIN_LOG_LEVEL=2

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for Docker cache optimization
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Train the model during Docker build if weights don't exist
# AFHQ dataset is ~500MB, training runs with reduced epochs on CPU
RUN python -c "\
import os; \
os.environ['FAST_BUILD'] = '1'; \
if not os.path.exists('wildlife_model.keras'): \
    print('==> Training wildlife model...'); \
    exec(open('train.py').read()); \
    print('==> Model training complete!'); \
else: \
    print('==> Model weights found, skipping training.') \
"

# Expose port (Render uses PORT env var)
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT:-5000}/health')" || exit 1

# Start with gunicorn
CMD gunicorn --bind 0.0.0.0:${PORT:-5000} --timeout 120 --workers 1 --threads 2 app:app
