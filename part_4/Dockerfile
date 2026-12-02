# Part 4 evaluators in a Linux x86_64 container. Docker Desktop on macOS/Windows
# and ARM images are not validated. GPU passthrough requires NVIDIA Container Toolkit.
#   docker build -t rime-part4 .
#   docker run --rm --gpus all -v "$PWD/inputs:/data" -v "$PWD/results:/out" -v hf-cache:/root/.cache \
#       rime-part4 bash run_part4.sh /data/test_set /out/test_set
# Drop --gpus all to run on CPU (slow). The hf-cache volume keeps the ~14 GB of weights between runs.
FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
ENV PYTHONNOUSERSITE=1 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1
RUN pip install "pip==24.2" && pip install -r requirements.txt
COPY . .
ENV PY=python
CMD ["python", "scripts/check_setup.py"]
