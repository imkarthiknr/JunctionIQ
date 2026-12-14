# JunctionIQ: the simulation API and the dashboard in one image.
#
#   docker build -t junctioniq .
#   docker run --rm -p 8000:8000 junctioniq        # then open http://localhost:8000
#
# PyTorch comes from its CPU-only index, which keeps the image free of the
# ~3 GB of CUDA libraries that PyPI's Linux wheels pull in. Build with
# --build-arg TORCH_INDEX= to take torch from PyPI as locked instead.

FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.13-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir "uv>=0.11,<0.12"
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY docs/pypi.md ./docs/
COPY src ./src
RUN set -eu; \
    if [ -n "$TORCH_INDEX" ]; then \
      skip=$(python -c 'import tomllib; names = [p["name"] for p in tomllib.load(open("uv.lock", "rb"))["package"]]; print(" ".join("--no-install-package " + n for n in names if n in ("torch", "triton") or n.startswith(("nvidia-", "cuda-"))))'); \
      version=$(python -c 'import tomllib; print(next(p["version"] for p in tomllib.load(open("uv.lock", "rb"))["package"] if p["name"] == "torch"))'); \
      uv sync --frozen --no-dev --no-editable --extra api $skip; \
      uv pip install --python /opt/venv/bin/python "torch==${version}" --index-url "$TORCH_INDEX"; \
    else \
      uv sync --frozen --no-dev --no-editable --extra api; \
    fi; \
    rm -rf /root/.cache

# SUMO's libraries link against X11, OpenGL and libatomic, even when run without a GUI.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libx11-6 libxext6 libxrender1 libgl1 libatomic1 libexpat1 \
 && rm -rf /var/lib/apt/lists/*

COPY models ./models
COPY results ./results
COPY --from=web /web/dist ./web/dist

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app
ENV JUNCTIONIQ_HOME=/app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["junctioniq", "serve", "--host", "0.0.0.0", "--port", "8000"]
