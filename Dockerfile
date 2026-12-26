# syntax=docker/dockerfile:1
#
# M4 containerization: one multi-stage build, two runtime targets.
#
#   core  torch-free services (requirements-core.txt)
#           scheduler      python -m app.workers.scheduler      (default CMD)
#           WorkerManager  python -m app.workers.worker_manager
#           maintenance    python -m app.workers.maintenance
#   ml    services that load MobileNetV2 (requirements-ml.txt)
#           API            python -m uvicorn app.main:app ...   (default CMD)
#           gRPC worker    python -m app.workers.inference_server
#
# Build:  docker build --target core -t ml-serving-core .
#         docker build --target ml   -t ml-serving-ml   .
#
# No .env, credentials or job images are copied (.dockerignore excludes them);
# every setting comes from the container environment at runtime.

ARG PYTHON_IMAGE=python:3.11-slim-bookworm

# ---------------------------------------------------------------------------
# base: interpreter and settings shared by every stage.
# ---------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS base
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_INPUT=1

# ---------------------------------------------------------------------------
# core-builder: virtual environment for the torch-free services.
# ---------------------------------------------------------------------------
FROM base AS core-builder
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements-core.txt /tmp/req/
# The pip cache lives in a BuildKit cache mount: reused across builds, never
# stored in an image layer.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/req/requirements-core.txt \
 && pip check

# ---------------------------------------------------------------------------
# ml-builder: CPU-only PyTorch, the ML group and the MobileNetV2 weights.
# ---------------------------------------------------------------------------
FROM base AS ml-builder
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.14.1+cpu
ARG TORCHVISION_VERSION=0.29.1+cpu
# SHA-256 of mobilenet_v2-7ebf99e0.pth (MobileNet_V2_Weights.DEFAULT).
ARG MOBILENET_V2_SHA256=7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# 1. The CPU pair, from the CPU index only (plain PyPI would give CUDA builds).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url "${TORCH_INDEX_URL}" \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"

# 2. The ML group from PyPI. The constraints file pins the +cpu builds, so if
#    anything tried to replace them with PyPI (CUDA) wheels, pip would fail
#    the build instead of swapping them.
COPY requirements-core.txt requirements-ml.txt /tmp/req/
RUN --mount=type=cache,target=/root/.cache/pip \
    printf 'torch==%s\ntorchvision==%s\n' "${TORCH_VERSION}" "${TORCHVISION_VERSION}" \
        > /tmp/cpu-constraints.txt \
 && pip install -r /tmp/req/requirements-ml.txt -c /tmp/cpu-constraints.txt \
 && pip check

# 3. Fail the build unless the result is the CPU-only build.
RUN python - <<'PY'
import importlib.metadata as md
import torch

cuda_dists = sorted(
    d.metadata["Name"] for d in md.distributions()
    if d.metadata["Name"].lower().startswith(("nvidia", "cuda", "triton"))
)
assert not cuda_dists, f"CUDA packages installed: {cuda_dists}"
assert torch.__version__ == "2.14.1+cpu", torch.__version__
assert torch.version.cuda is None, torch.version.cuda
print("CPU-only torch", torch.__version__)
PY

# 4. Download the weights into the image and check the file's full SHA-256
#    (torchvision itself does not verify it).
ENV TORCH_HOME=/opt/torch-cache
RUN python - <<PY
import hashlib, os
from torch.hub import get_dir
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
path = os.path.join(get_dir(), "checkpoints",
                    os.path.basename(MobileNet_V2_Weights.DEFAULT.url))
digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
assert digest == "${MOBILENET_V2_SHA256}", f"weight hash mismatch: {digest}"
print("weights OK", path, digest)
PY

# ---------------------------------------------------------------------------
# runtime: non-root user and the image folder, shared by both targets.
# ---------------------------------------------------------------------------
FROM base AS runtime
RUN groupadd --gid 10001 app \
 && useradd --uid 10001 --gid app --create-home --home-dir /home/app \
        --shell /usr/sbin/nologin app \
 && mkdir -p /data/images \
 && chown app:app /data/images
# IMAGE_STORAGE_DIR: the code default (data/images) would resolve to
# /app/data/images, which the non-root user cannot write. Compose may override.
ENV PATH=/opt/venv/bin:$PATH \
    IMAGE_STORAGE_DIR=/data/images
WORKDIR /app

# ---------------------------------------------------------------------------
# core target: scheduler (default), WorkerManager, maintenance.
# ---------------------------------------------------------------------------
FROM runtime AS core
COPY --from=core-builder /opt/venv /opt/venv
# Application source last, so a code change does not rebuild dependencies.
COPY app/ /app/app/
USER app
EXPOSE 50052
CMD ["python", "-m", "app.workers.scheduler"]

# ---------------------------------------------------------------------------
# ml target: API (default) and gRPC inference worker.
# ---------------------------------------------------------------------------
FROM runtime AS ml
COPY --from=ml-builder /opt/venv /opt/venv
COPY --from=ml-builder /opt/torch-cache /opt/torch-cache
ENV TORCH_HOME=/opt/torch-cache
COPY app/ /app/app/
USER app
EXPOSE 8000 50051
# --no-proxy-headers: the API's rate limiter (M3R) keys on the TCP peer
# address; X-Forwarded-For must not change it.
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
