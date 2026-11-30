FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/data WEIGHTS_DIR=/app/weights YOLO_CONFIG_DIR=/tmp/Ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# CPU-only PyTorch keeps the image ~2 GB smaller; set TORCH_INDEX to a CUDA index for GPU builds
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --default-timeout=1000 --retries 10 torch torchvision --index-url ${TORCH_INDEX}
COPY requirements.txt .
RUN pip install --default-timeout=1000 --retries 10 -r requirements.txt \
    && pip uninstall -y opencv-python \
    && pip install --default-timeout=1000 --force-reinstall --no-deps opencv-python-headless \
    && python -c "import cv2, ultralytics; print('cv2', cv2.__version__)"
COPY backend ./backend
COPY frontend ./frontend
COPY eval ./eval
COPY scripts ./scripts
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs http://localhost:8000/api/health || exit 1
CMD ["sh", "-c", "python scripts/download_weights.py && uvicorn backend.app.main:app --host 0.0.0.0 --port 8000"]
