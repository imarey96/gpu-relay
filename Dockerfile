# Same OS and Python as the final image, so the venv can be copied and both stages build in parallel.
FROM ubuntu:24.04 AS venv
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /
RUN python3 -m venv /srv/venv && /srv/venv/bin/pip install --no-cache-dir -r /requirements.txt

FROM ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:1626a2b4224eb377afd993594a26a9b33aac5c4bc90fad3c642735eec585af30
RUN apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*
COPY --from=venv /srv/venv /srv/venv
WORKDIR /srv
COPY app /srv/app
# llama-server only finds its libraries on its own when started from /app.
ENV PYTHONUNBUFFERED=1 HOME=/tmp LD_LIBRARY_PATH=/app:/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/local/cuda/lib64
USER 1000:1000
ENTRYPOINT []
CMD ["/srv/venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
