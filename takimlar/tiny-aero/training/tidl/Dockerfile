# TIDL 11.00 (edgeai-tidl-tools tag 11_00_06_00, organizer-recommended in forum topic 984) x86_64 compile + host-emulation image for AM67A (J722S).
# Minimal path: TI onnxruntime_tidl wheel + TIDL_TOOLS/AM67A tarball only (no torch/requirements_pc.txt).
FROM ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb

ARG TIDL_REL=11_00_06_00
ARG TIDL_BASE=https://software-dl.ti.com/jacinto7/esd/tidl-tools/${TIDL_REL}
ARG ORT_WHL=onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl
ARG ORT_WHL_SHA256=d96e1f8823cecf58444924103d98697d8d7df96007b604eb613f437e2d3b64ab
ARG TOOLS_SHA256=24506b955d2059ebf6890d3b8be507dc0f3e427d2f54a99ead6eab762386e318
# 11_00_08_00 alternative: TOOLS_SHA256=8d07b62367f0955c223660a6a17ce38b7c1f23b3f4536dea1fb2266609b9ce7d (same ORT wheel)

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip ca-certificates curl libyaml-cpp0.7 libglib2.0-0 libgomp1 graphviz \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/ti && cd /opt/ti \
    && curl -fsSLO ${TIDL_BASE}/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/${ORT_WHL} \
    && echo "${ORT_WHL_SHA256}  ${ORT_WHL}" | sha256sum -c - \
    && curl -fsSL -o tidl_tools.tar.gz ${TIDL_BASE}/TIDL_TOOLS/AM67A/tidl_tools.tar.gz \
    && echo "${TOOLS_SHA256}  tidl_tools.tar.gz" | sha256sum -c - \
    && tar xzf tidl_tools.tar.gz && rm tidl_tools.tar.gz \
    && python3 -m pip install numpy==1.23.0 protobuf==3.20.3 onnx==1.14.0 pyyaml==6.0.1 flatbuffers==1.12 \
    && python3 -m pip install ./${ORT_WHL} numpy==1.23.0 protobuf==3.20.3 && rm ${ORT_WHL} \
    && echo "${TIDL_REL}" > /opt/ti/TIDL_REL

ENV TIDL_TOOLS_PATH=/opt/ti/tidl_tools \
    LD_LIBRARY_PATH=/opt/ti/tidl_tools \
    SOC=am67a

COPY compile_tidl.py emulate_compare.py /opt/tiny_aero_tidl/
WORKDIR /work
