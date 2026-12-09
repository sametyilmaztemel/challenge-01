# ARM64 validation image: mimics the AM67A board userland (Ubuntu 22.04, Python 3.10,
# numpy 1.21.5 from apt) WITHOUT TI parts (no TIDL, no TI Edge AI SDK).
# Build on an aarch64 host. onnxruntime is CPU-only from pip.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-numpy python3-pip python3-venv \
      bash coreutils iproute2 util-linux procps rsync ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# onnxruntime 1.15.1: newest 1.15.x with cp310 manylinux aarch64 wheel.
# --no-deps keeps apt numpy 1.21.5; add only the minimal runtime deps explicitly.
ARG ORT_VERSION=1.15.1
RUN pip3 install --no-deps onnxruntime==${ORT_VERSION} \
    && pip3 install flatbuffers packaging protobuf sympy mpmath coloredlogs humanfriendly \
    && python3 -c "import numpy, onnxruntime as o; print('numpy', numpy.__version__, 'ort', o.__version__)"
WORKDIR /repo
