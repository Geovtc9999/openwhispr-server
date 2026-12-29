FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=16

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
      "faster-whisper==1.2.1" \
      "av<15" \
      "fastapi>=0.115,<1.0" \
      "uvicorn[standard]>=0.30,<1.0" \
      "python-multipart>=0.0.9,<1.0"

# Pre-download the multilingual Whisper turbo model into a flat local directory
# so the container never needs to reach Hugging Face at runtime.
ARG MODEL_SIZE=large-v3-turbo
RUN python -c "from faster_whisper.utils import download_model; download_model('${MODEL_SIZE}', output_dir='/opt/models/model')"

WORKDIR /app
COPY app /app

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips=*"]
