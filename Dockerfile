# syntax=docker/dockerfile:1.7
# Two-stage CUDA 13.5 container build for Sparkles (NVIDIA DGX Spark GB10, sm_121a).
#
# Mirrors the spark-arena/dgx-ds4 sparkrun container contract:
#   - Verified linux/arm64 CUDA 13.5 devel builder -> slim CUDA 13.5 runtime image
#   - Installs /usr/local/bin/sparkles_server and /usr/local/bin/sparkles
#   - Zero libcuda.so DT_NEEDED linkage (VMM uses dlopen at runtime)
#   - WORKDIR /data (weights mount point) and NO ENTRYPOINT

ARG CUDA_VERSION="13.5.0"
ARG UBUNTU_VERSION="24.04"

# ---------------------------------------------------------------------------
# Stage 1: build sparkles_server and sparkles CLI from source
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG BUILD_JOBS=4
ARG ENABLE_QWEN4=1
ARG ENABLE_INKLING2=1
ARG ENABLE_M5=1
ARG CUDA_ARCH=sm_121a

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update && apt-get install -y --no-install-recommends \
        binutils \
        build-essential \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile ./
COPY src/ ./src/

# Build only server + pure-C11 CLI with bounded parallelism and explicit SM121a gencode.
RUN ARCH_SUFFIX="${CUDA_ARCH#sm_}" && \
    make -j"${BUILD_JOBS}" server cli \
        CUDA_HOME="${CUDA_HOME}" \
        ARCH_FLAG="-gencode arch=compute_${ARCH_SUFFIX},code=${CUDA_ARCH}" \
        ENABLE_QWEN4="${ENABLE_QWEN4}" \
        ENABLE_INKLING2="${ENABLE_INKLING2}" \
        ENABLE_M5="${ENABLE_M5}" && \
    if readelf -d build/sparkles_server | grep -q 'NEEDED.*libcuda\.so'; then \
        echo "ERROR: sparkles_server must not have DT_NEEDED on libcuda.so" >&2; \
        readelf -d build/sparkles_server | grep 'NEEDED' >&2; \
        exit 1; \
    fi && \
    mkdir -p /opt/sparkles/bin && \
    install -m 0755 build/sparkles_server /opt/sparkles/bin/sparkles_server && \
    install -m 0755 build/sparkles /opt/sparkles/bin/sparkles

# ---------------------------------------------------------------------------
# Stage 2: slim CUDA 13.5 runtime (includes cudart + cuBLAS/cuBLASLt, no nvcc)
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/sparkles/bin/ /usr/local/bin/

# Conventional mount point for pre-placed model weights and caches.
WORKDIR /data

ENV PATH=/usr/local/bin:$PATH

# No ENTRYPOINT, deliberately. sparkrun runs `docker run <image> bash -c <cmd>`
# (or `sleep infinity` + `docker exec`); a consuming ENTRYPOINT would intercept
# those arguments and prevent the workload from starting.
CMD ["sparkles", "serve", "--help"]
