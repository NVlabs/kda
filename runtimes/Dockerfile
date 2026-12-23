# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build once from the repository root with docker build -f runtimes/Dockerfile -t kda .
ARG BASE_IMAGE=nvidia/cuda:13.2.0-devel-ubuntu24.04@sha256:f9492f2eea77fbc3d0c14fa8738f35946b42da72917bf5959d284ca39b4f209a
ARG GPU_TOOLCHAIN=toolchain
FROM ghcr.io/astral-sh/uv:0.11.19@sha256:b46b03ddfcfbf8f547af7e9eaefdf8a39c8cebcba7c98858d3162bd28cf536f6 AS uv

FROM rust:1.100.1-slim-bookworm@sha256:47145dcd375f5f2a29b245a79009b5a341c6001cf42e9bff5f5e5ab9f4abf16a AS humanize
COPY --from=uv /uv /uvx /usr/local/bin/
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates make perl g++ pkg-config
ENV UV_PYTHON_INSTALL_DIR=/opt/humanize/python
RUN uv python install --no-bin 3.13.13
WORKDIR /build
COPY launcher/humanize.rev /opt/humanize/revision
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=bind,source=launcher/build-humanize.sh,target=/build-humanize.sh \
    bash /build-humanize.sh
COPY launcher/launch.py /opt/humanize/venv/lib/python3.13/site-packages/kda_fence.py
RUN echo 'import kda_fence' > /opt/humanize/venv/lib/python3.13/site-packages/kda_fence.pth \
    && /opt/humanize/venv/bin/python -P -c 'from hmz.runtime.flowing import harnessing; assert harnessing.fenced.tightened'

FROM ${BASE_IMAGE} AS toolchain

COPY --from=uv /uv /uvx /usr/local/bin/

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       ca-certificates curl git gnupg jq unzip \
    && rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,target=/root/.cache/uv \
    uv python install --install-dir /opt/uv-python --no-bin 3.12.13

WORKDIR /opt/kda
COPY src/kda/resources/gpu_env/pyproject.toml src/kda/resources/gpu_env/uv.lock ./
COPY src/kda/resources/gpu_env/verify_cutlass_install.py scripts/verify_cutlass_install.py

# flash-kda compiles CUTLASS kernels against torch with build isolation off, so
# sync twice: everything but flash-kda first, then flash-kda with torch present.
# The build box has no GPU, so the target arch is set explicitly; it defaults to
# B300 = sm_103a and can be overridden per fleet (e.g. --build-arg
# FLASH_KDA_CUDA_ARCHS=100a for B200 hosts).
# Some NVIDIA aarch64 wheels (nvidia-cusparselt-cu13) record their platform as
# sbsa, which uv pip check takes for another platform: name it aarch64 first.
ARG FLASH_KDA_CUDA_ARCHS=103a
RUN --mount=type=cache,target=/root/.cache/uv \
    python_path="$(find /opt/uv-python -type f -path '*/bin/python3.12' -print -quit)" \
    && test -n "${python_path}" \
    && UV_PROJECT_ENVIRONMENT=/opt/kda/.venv \
       uv sync --frozen --no-install-project --no-install-package flash-kda \
       --python "${python_path}" \
    && UV_PROJECT_ENVIRONMENT=/opt/kda/.venv \
       FLASH_KDA_CUDA_ARCHS="${FLASH_KDA_CUDA_ARCHS}" \
       uv sync --frozen --no-install-project --python "${python_path}" \
    && uv pip install --python /opt/kda/.venv/bin/python \
       --reinstall --no-deps nvidia-cutlass-dsl-libs-base==4.6.0 \
    && uv pip install --python /opt/kda/.venv/bin/python \
       --reinstall --no-deps nvidia-cutlass-dsl-libs-cu13==4.6.0 \
    && sed -i 's/^\(Tag: .*\)_sbsa$/\1_aarch64/' \
       /opt/kda/.venv/lib/python3.12/site-packages/*.dist-info/WHEEL \
    && uv pip check --python /opt/kda/.venv/bin/python \
    && PYTHONDONTWRITEBYTECODE=1 \
       /opt/kda/.venv/bin/python scripts/verify_cutlass_install.py

ENV UV_PROJECT_ENVIRONMENT=/opt/kda/.venv
ENV PATH=/opt/kda/.venv/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV LD_LIBRARY_PATH=/opt/kda/.venv/lib/python3.12/site-packages/nvidia/cu13/lib/:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64

# Keep the profiler and its Python report API aligned with kernel-profiling.
ARG NSIGHT_COMPUTE=2026.3.1
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       nsight-compute-${NSIGHT_COMPUTE} \
    && rm -rf /var/lib/apt/lists/* \
    && { ncu --version | grep -q "Version ${NSIGHT_COMPUTE}" \
         || { ncu --version >&2; echo "expected Nsight Compute ${NSIGHT_COMPUTE}" >&2; exit 1; }; }

# Make the Nsight Compute Python SDK of that ncu available to report-analysis helpers
# without changing PYTHONPATH, which derived toolchain images also use.
RUN python -c "import sysconfig; from pathlib import Path; \
Path(sysconfig.get_path('purelib'), 'kda_ncu_report.pth').write_text('/opt/nvidia/nsight-compute/${NSIGHT_COMPUTE}/extras/python\n')" \
    && python -c "import ncu_report, sys; f = ncu_report.__file__; sys.exit(0 if '/${NSIGHT_COMPUTE}/' in f else 'ncu_report is ' + f)"

# The aarch64 CUDA image has no nsys (the x86_64 one links the copy Nsight Compute
# bundles): install the toolkit's Nsight Systems where it is missing.
RUN command -v nsys >/dev/null || { apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       "cuda-nsight-systems-$(echo "${CUDA_VERSION}" | cut -d. -f1,2 | tr . -)" \
    && rm -rf /var/lib/apt/lists/*; } \
    && nsys --version

ENTRYPOINT []
CMD ["/bin/bash"]

# Optional worker-only target for clusters that omit the agent CLIs.
FROM ${GPU_TOOLCHAIN} AS slurm
COPY pyproject.toml README.md LICENSE /opt/kda-src/
COPY src /opt/kda-src/src

# Install the native gpu-run client for Slurm allocations; no Docker broker.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/kda/.venv/bin/python /opt/kda-src \
    && uv pip check --python /opt/kda/.venv/bin/python \
    && ncu --version \
    && nsys --version

# The same image runs the agent, jobs and judge in separate containers.
FROM ${GPU_TOOLCHAIN} AS kda
# Claude Code's container flag supports Docker's mapped UID 0.
ARG CLAUDE_CODE
ARG CODEX
ENV IS_SANDBOX=1 DISABLE_AUTOUPDATER=1
RUN --mount=type=cache,target=/root/.npm \
    --mount=type=bind,source=launcher/install-clis.sh,target=/tmp/install-clis.sh \
    sh /tmp/install-clis.sh @moonshot-ai/kimi-code@0.27.0

# Pin the same release on both architectures using the publisher's SHA-512 hashes.
RUN --mount=type=tmpfs,target=/tmp \
    case "$(dpkg --print-architecture)" in \
        amd64) path=linux-x64/cli_linux_x64.tar.gz; sha=30b9f46b8d3574f6b264ea4599d98ef026e32b46e0bcb1605221d8e2796968adf7ab5e5fafefde73719bca5fc3cc481fdc2716061d0463c76961533e3ebcf2c0 ;; \
        arm64) path=linux-arm/cli_linux_arm64.tar.gz; sha=285b61051acd1d6ff45caf837e7ec8c967fd19ebaae3f9f497f1e1518d90c7eed0cff59a5d210d59f52488655868e405f4fef4cd3d9c9908cd7288edf75cd474 ;; \
        *) exit 1 ;; esac \
    && curl -fsSL "https://storage.googleapis.com/antigravity-public/antigravity-cli/1.6.1-5833254750781440/$path" -o /tmp/agy.tar.gz \
    && echo "$sha  /tmp/agy.tar.gz" | sha512sum -c - \
    && tar xzf /tmp/agy.tar.gz -C /tmp antigravity \
    && install -m755 /tmp/antigravity /usr/local/bin/agy \
    && test "$(agy --version)" = 1.6.1

# Humanize has its own Python 3.13 interpreter. The GPU interpreter stays on 3.12.
COPY --from=humanize /opt/humanize /opt/humanize
RUN ln -s /opt/humanize/venv/bin/hmz /usr/local/bin/hmz && hmz --version
COPY src/kda/resources/gpu-run /usr/local/bin/gpu-run
RUN chmod 0755 /usr/local/bin/gpu-run

ENTRYPOINT []
CMD ["/bin/bash"]
