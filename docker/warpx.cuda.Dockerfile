# syntax=docker/dockerfile:1
# Self-contained WarpX CUDA active-sampling and transfer-learning image.
# Pretrained transfer-learning weights and the WarpX flag space are generated during the
# build (e.g. in CI) and copied into the final image without shipping training data.
# Uses Clang 22 + CMake 3.31 + NVIDIA CUDA devel toolkit so build flags reach both CPU and GPU code.

ARG CMAKE_VERSION=3.31.6
ARG LOCAL_MODEL=bayes-pairs
ARG PRETRAINED_MODEL=support-vector
ARG TRANSFER=nothing-fixed
ARG PRETRAIN_APPS="llama.cpp gromacs milc"
ARG PRETRAIN_ON=
ARG PRETRAIN_SEED=0
ARG EXCLUDE=
ARG PRETRAIN_EXCLUDE_PERCENT=0
ARG PRETRAIN_EXCLUDE_SEED=0
ARG APP_PROPERTIES=
ARG ABSTRACT_FLAGS=

FROM docker.io/library/ubuntu:24.04 AS warpx-src
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git python3 \
    && rm -rf /var/lib/apt/lists/*
# WarpX development (not 26.11): AMReX_ARRAY4_64BIT_INDEX does not exist in the 26.11 release.
# Keep shallow .git metadata so ml/live_warpx.py can record exact commit hashes.
RUN set -e; get() { \
      git init -q "/opt/src/$1"; \
      git -C "/opt/src/$1" fetch -q --depth 1 "https://github.com/$2.git" "$3"; \
      git -C "/opt/src/$1" checkout -q FETCH_HEAD; \
      test "$(git -C "/opt/src/$1" rev-parse HEAD)" = "$3"; \
    }; \
    get warpx BLAST-WarpX/warpx 2bb8b5011038e16901afd7383e67a2ea1184ccb6; \
    get amrex AMReX-Codes/amrex 64a828cfcb32adf20607ac8137ab9959ae6b9cb2; \
    get picsar ECP-WarpX/picsar 9eea6a765436e49d8334592126ddbee5ace3627f; \
    get vir-simd mattkretz/vir-simd f936143148fbd8b9b2967238ab4aa267175f4d31
COPY warpx/patch_warpx.py /tmp/patch_warpx.py
RUN python3 /tmp/patch_warpx.py /opt/src/warpx \
    && rm /tmp/patch_warpx.py

FROM docker.io/library/ubuntu:24.04 AS cmake-bin
ARG TARGETARCH
ARG CMAKE_VERSION
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && case "${TARGETARCH}" in \
        amd64) cmake_arch="x86_64" ;; \
        arm64) cmake_arch="aarch64" ;; \
        *) echo "unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac \
    && mkdir -p /opt/cmake \
    && curl -fsSL "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-${cmake_arch}.tar.gz" \
        | tar -xz --strip-components=1 -C /opt/cmake

FROM docker.io/library/ubuntu:24.04 AS python-env
ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*
COPY ml/requirements.txt /tmp/requirements.txt
RUN python3 -m venv "$VIRTUAL_ENV" \
    && pip install --no-cache-dir -r /tmp/requirements.txt \
    && pip check \
    && python -c "import catboost, joblib, numpy, pandas, sklearn" \
    && rm /tmp/requirements.txt

FROM python-env AS generator
ARG TARGETARCH
ARG LOCAL_MODEL
ARG PRETRAINED_MODEL
ARG TRANSFER
ARG PRETRAIN_APPS
ARG PRETRAIN_ON
ARG PRETRAIN_SEED
ARG EXCLUDE
ARG PRETRAIN_EXCLUDE_PERCENT
ARG PRETRAIN_EXCLUDE_SEED
ARG APP_PROPERTIES
ARG ABSTRACT_FLAGS
ENV GP_WARNINGS_LOG=/tmp/gp-warnings.log
WORKDIR /workspace
COPY ml/ ml/
COPY properties/ properties/
COPY warpx/flags.json warpx/flags.json
COPY llama/flags.json llama/flags.json
COPY gromacs/flags.json gromacs/flags.json
COPY milc/flags.json milc/flags.json
COPY warpx/results/ warpx/results/
COPY llama/results/ llama/results/
COPY gromacs/results/ gromacs/results/
COPY milc/results/ milc/results/
COPY docker/warpx_sample.py /usr/local/bin/sample
RUN python /usr/local/bin/sample prepare \
    --model "${LOCAL_MODEL}" \
    --pretrained "${PRETRAINED_MODEL}" \
    --transfer "${TRANSFER}" \
    --pretrain-apps "${PRETRAIN_APPS}" \
    --pretrain-on "${PRETRAIN_ON}" \
    --app-properties "${APP_PROPERTIES}" \
    --abstract-flags "${ABSTRACT_FLAGS}" \
    --arch "${TARGETARCH}" \
    --seed "${PRETRAIN_SEED}" \
    --exclude "${EXCLUDE}" \
    --exclude-percent "${PRETRAIN_EXCLUDE_PERCENT:-0}" \
    --exclude-seed "${PRETRAIN_EXCLUDE_SEED:-0}" \
    --data warpx/results \
    --output /opt/sampler

# The devel image includes nvcc, ptxas, and CUDA headers required by Clang CUDA builds.
FROM docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/cmake/bin:/usr/local/bin:/usr/local/cuda/bin:$PATH \
    CUDA_HOME=/usr/local/cuda \
    PYTHONUNBUFFERED=1 \
    GP_WARNINGS_LOG=/tmp/gp-warnings.log \
    ACTIVE_SAMPLING_DEVICE=cuda \
    WARPX_SRC=/opt/src/warpx \
    AMREX_SRC=/opt/src/amrex \
    PICSAR_SRC=/opt/src/picsar \
    VIR_SIMD_SRC=/opt/src/vir-simd \
    SAMPLER_DIR=/opt/sampler \
    OUTPUT_DIR=/data

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    gnupg \
    ninja-build \
    pkg-config \
    python3 \
    util-linux \
    && curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
        | gpg --dearmor -o /usr/share/keyrings/llvm-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/llvm-archive-keyring.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-22 main" \
        > /etc/apt/sources.list.d/llvm-22.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    clang-22 \
    libomp-22-dev \
    lld-22 \
    llvm-22 \
    && for tool in clang clang++ lld ld.lld llvm-ar llvm-ranlib llvm-nm llvm-objdump; do \
        ln -sf "/usr/bin/${tool}-22" "/usr/local/bin/${tool}"; \
    done \
    && apt-get purge -y --auto-remove gnupg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=cmake-bin /opt/cmake /opt/cmake
COPY --from=python-env /opt/venv /opt/venv
COPY --from=warpx-src /opt/src /opt/src
COPY --from=generator /opt/sampler /opt/sampler

RUN cmake -S /opt/src/vir-simd -B /tmp/vir -DCMAKE_INSTALL_PREFIX=/usr/local -DBUILD_TESTING=OFF \
    && cmake --install /tmp/vir \
    && rm -rf /tmp/vir

WORKDIR /workspace
COPY ml/ ml/
COPY warpx/flags.json warpx/flags.json
COPY warpx/inputs_bench_3d warpx/inputs_bench_3d
COPY properties/GPT_6.2_Medium/ properties/GPT_6.2_Medium/
COPY llm_baseline/GPT_6.2_Medium/warpx/ llm_baseline/GPT_6.2_Medium/warpx/
COPY --chmod=755 baselines/warpx_local.py /usr/local/bin/warpx_baseline
COPY --chmod=755 docker/warpx_sample.py /usr/local/bin/sample

RUN mkdir -p /data /var/tmp/dphpc-work \
    && python -c "import catboost, joblib, numpy, pandas, sklearn" \
    && clang --version && clang++ --version && cmake --version && nvcc --version \
    && test -f "${WARPX_SRC}/CMakeLists.txt" \
    && test -f "${AMREX_SRC}/CMakeLists.txt" \
    && test -d "${PICSAR_SRC}" \
    && test -f /workspace/warpx/inputs_bench_3d \
    && test -f "${SAMPLER_DIR}/config.json" \
    && test -f "${SAMPLER_DIR}/space.json" \
    && /usr/local/bin/sample --help \
    && /usr/local/bin/warpx_baseline --help

ENTRYPOINT ["/usr/local/bin/sample"]
CMD []
