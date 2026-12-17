# syntax=docker/dockerfile:1
# Self-contained llama.cpp CUDA active-sampling image.
# Pretrained ML weights and flag space are generated during the build (e.g. in CI)
# from llama/results/ and copied into the final image without shipping the training data.
# Uses Clang 22 + CMake 3.31 + patched llama.cpp so build flags reach both CPU and GPU code.

ARG LLAMA_COMMIT=922f53ed33365630999867c218fefef9a3d9fd22
ARG GGUF_NAME=qwen2.5-3b-instruct-q4_k_m.gguf
ARG GGUF_URL=https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/${GGUF_NAME}
ARG CMAKE_VERSION=3.31.6
ARG LOCAL_MODEL=gaussian-process
ARG PRETRAINED_MODEL=hardware
ARG PRETRAIN_SEED=0
ARG EXCLUDE=
ARG PRETRAIN_EXCLUDE_PERCENT=0
ARG PRETRAIN_EXCLUDE_SEED=0

FROM docker.io/library/ubuntu:24.04 AS llama-src
ARG LLAMA_COMMIT
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
COPY llama/clang-cuda.patch /tmp/clang-cuda.patch
RUN git init -q /opt/llama.cpp \
    && git -C /opt/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git -C /opt/llama.cpp fetch --depth 1 origin "${LLAMA_COMMIT}" \
    && git -C /opt/llama.cpp checkout --detach "${LLAMA_COMMIT}" \
    && git -C /opt/llama.cpp apply /tmp/clang-cuda.patch \
    && rm -rf /opt/llama.cpp/.git /tmp/clang-cuda.patch

FROM docker.io/library/ubuntu:24.04 AS gguf
ARG GGUF_NAME
ARG GGUF_URL
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/gguf \
    && curl --fail --location --retry 5 --retry-delay 5 \
        --output "/opt/gguf/${GGUF_NAME}" "${GGUF_URL}" \
    && test -s "/opt/gguf/${GGUF_NAME}"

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
ARG PRETRAIN_SEED
ARG EXCLUDE
ARG PRETRAIN_EXCLUDE_PERCENT
ARG PRETRAIN_EXCLUDE_SEED
ENV GP_WARNINGS_LOG=/tmp/gp-warnings.log
WORKDIR /workspace
COPY ml/ ml/
COPY llama/flags.json llama/flags.json
COPY llama/results/ llama/results/
COPY docker/sample.py /usr/local/bin/sample
RUN python /usr/local/bin/sample prepare \
    --model "${LOCAL_MODEL}" \
    --pretrained "${PRETRAINED_MODEL}" \
    --arch "${TARGETARCH}" \
    --seed "${PRETRAIN_SEED}" \
    --exclude "${EXCLUDE}" \
    --exclude-percent "${PRETRAIN_EXCLUDE_PERCENT:-0}" \
    --exclude-seed "${PRETRAIN_EXCLUDE_SEED:-0}" \
    --data llama/results \
    --output /opt/sampler

# The devel image includes nvcc, ptxas, and CUDA headers required by Clang CUDA builds.
FROM docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04
ARG GGUF_NAME

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/cmake/bin:/usr/local/bin:/usr/local/cuda/bin:$PATH \
    CUDA_HOME=/usr/local/cuda \
    PYTHONUNBUFFERED=1 \
    GP_WARNINGS_LOG=/tmp/gp-warnings.log \
    ACTIVE_SAMPLING_DEVICE=cuda \
    LLAMA_SOURCE=/opt/llama.cpp \
    LLAMA_CLANG_SRC=/opt/llama.cpp \
    LLAMA_GGUF_DIR=/opt/gguf \
    SAMPLER_DIR=/opt/sampler \
    OUTPUT_DIR=/data

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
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
COPY --from=llama-src /opt/llama.cpp /opt/llama.cpp
COPY --from=gguf /opt/gguf /opt/gguf
COPY --from=generator /opt/sampler /opt/sampler

WORKDIR /workspace
COPY ml/ ml/
COPY llama/flags.json llama/flags.json

# Application properties for --transfer application (ml/transfer.py)
COPY properties/GPT_6.2_Medium/ properties/GPT_6.2_Medium/
COPY llama/llama_gpu_bench-random.py llama/llama_gpu_bench-profile.py llama/filter_llama_performance_flags.py llama/
COPY --chmod=755 runner.sh /usr/local/bin/runner
COPY --chmod=755 docker/sample.py /usr/local/bin/sample

RUN mkdir -p /data /var/tmp/dphpc-work \
    && ln -s /opt/gguf /var/tmp/dphpc-work/gguf \
    && python -c "import catboost, joblib, numpy, pandas, sklearn" \
    && clang --version && clang++ --version && cmake --version && nvcc --version \
    && grep -q 'CMAKE_CUDA_COMPILER_ID STREQUAL "Clang"' "${LLAMA_SOURCE}/ggml/src/ggml-cuda/CMakeLists.txt" \
    && test -s "${LLAMA_GGUF_DIR}/${GGUF_NAME}" \
    && test -f "${SAMPLER_DIR}/config.json" \
    && test -f "${SAMPLER_DIR}/space.json" \
    && /usr/local/bin/sample --help

ENTRYPOINT ["/usr/local/bin/sample"]
CMD []
