# ARM64 validation image: mimics the AM67A board userland (Ubuntu 22.04, Python 3.10,
# numpy 1.21.5 from apt) WITHOUT TI parts (no TIDL, no TI Edge AI SDK).
# Build on an aarch64 host. onnxruntime is CPU-only from pip.
# Base pinned by multi-arch index digest (same index as training/tidl/Dockerfile; contains linux/arm64/v8).
# Pinned 2026-12-11; earlier ARM64 runs used the unpinned ubuntu:22.04 tag of their day.
FROM ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-numpy python3-pip python3-venv \
      bash coreutils iproute2 util-linux procps rsync ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# onnxruntime 1.15.1: newest 1.15.x with cp310 manylinux aarch64 wheel.
# --no-deps keeps apt numpy 1.21.5; add only the minimal runtime deps explicitly, pinned (also --no-deps so
# pip cannot pull a newer numpy). Versions resolve together with onnxruntime 1.15.1 for cp310 aarch64
# (checked with `uv pip compile --python-platform aarch64-unknown-linux-gnu --python-version 3.10`).
# Earlier runs installed these unpinned; their exact versions were not recorded.
ARG ORT_VERSION=1.15.1
RUN pip3 install --no-deps onnxruntime==${ORT_VERSION} \
    && pip3 install --no-deps flatbuffers==23.5.26 packaging==23.1 protobuf==3.20.3 sympy==1.12 mpmath==1.3.0 \
         coloredlogs==15.0.1 humanfriendly==10.0 \
    && python3 -c "import numpy, onnxruntime as o; print('numpy', numpy.__version__, 'ort', o.__version__)"
WORKDIR /repo
