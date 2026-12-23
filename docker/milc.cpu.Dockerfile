# syntax=docker/dockerfile:1
# Self-contained MILC CPU active-sampling image (su3_rhmd_hisq, 8^4 lattice, as the CPU campaigns).
# Pretrained ML weights and the flag space are generated during the build from milc/results/;
# the training data is not shipped in the final image. Runs need no network:
# MILC source, thermalized lattice, toolchain and Python packages are all inside.
#   docker build -f docker/milc.cpu.Dockerfile -t dphpc26:milc-cpu .
#   docker run --rm -v ./out:/data dphpc26:milc-cpu --steps 25

ARG MILC_COMMIT=551dc47950876bda2ff784dde86eff0d861b6997
ARG CMAKE_VERSION=3.31.6
ARG LOCAL_MODEL=gaussian-process
ARG PRETRAINED_MODEL=hardware
ARG PRETRAIN_SEED=0
ARG EXCLUDE=
ARG PRETRAIN_EXCLUDE_PERCENT=0
ARG PRETRAIN_EXCLUDE_SEED=0

FROM docker.io/library/ubuntu:24.04 AS milc-src
ARG MILC_COMMIT
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
# .git is kept: every run records the source commit (git rev-parse HEAD)
RUN git init -q /opt/src/milc \
    && git -C /opt/src/milc remote add origin https://github.com/milc-qcd/milc_qcd.git \
    && git -C /opt/src/milc fetch -q --depth 1 origin "${MILC_COMMIT}" \
    && git -C /opt/src/milc checkout -q --detach "${MILC_COMMIT}" \
    && test "$(git -C /opt/src/milc rev-parse HEAD)" = "${MILC_COMMIT}"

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
COPY milc/flags.json milc/active-sampling-space.json milc/inputs_bench.template milc/
# .dockerignore passes only the four files per run the loader reads (source.yml, system.json, build.json, benchmark.json)
COPY milc/results/ milc/results/
COPY docker/sample.py /usr/local/bin/sample
RUN python /usr/local/bin/sample prepare \
    --app milc \
    --device cpu \
    --model "${LOCAL_MODEL}" \
    --pretrained "${PRETRAINED_MODEL}" \
    --arch "${TARGETARCH}" \
    --seed "${PRETRAIN_SEED}" \
    --exclude "${EXCLUDE}" \
    --exclude-percent "${PRETRAIN_EXCLUDE_PERCENT:-0}" \
    --exclude-seed "${PRETRAIN_EXCLUDE_SEED:-0}" \
    --data milc/results \
    --output /opt/sampler

FROM docker.io/library/ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/cmake/bin:/usr/lib/llvm-22/bin:/usr/local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    GP_WARNINGS_LOG=/tmp/gp-warnings.log \
    ACTIVE_SAMPLING_APP=milc \
    ACTIVE_SAMPLING_DEVICE=cpu \
    MILC_SRC=/opt/src/milc \
    MILC_DATA=/opt/milc-data \
    LLVM_BIN=/usr/lib/llvm-22/bin \
    SAMPLER_DIR=/opt/sampler \
    OUTPUT_DIR=/data

# clang 22 (as the CUDA campaigns and the llama.cpp images); lld for -flto and -fuse-ld=lld, llvm for
# llvm-ar/llvm-objdump (code hash), libomp for OMP=ON, ninja for MILC's CMake, lscpu for the thread count.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    gnupg \
    ninja-build \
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
    && apt-get purge -y --auto-remove gnupg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=cmake-bin /opt/cmake /opt/cmake
COPY --from=python-env /opt/venv /opt/venv
COPY --from=milc-src /opt/src/milc /opt/src/milc
COPY --from=generator /opt/sampler /opt/sampler
# Thermalized lattice of the CPU campaigns (same file as every MILC CPU run in milc/results)
COPY milc/data/lattice.l8888 milc/data/lattice.l8888.info /opt/milc-data/

WORKDIR /workspace
COPY ml/ ml/
COPY milc/flags.json milc/active-sampling-space.json milc/inputs_bench.template milc/
COPY --chmod=755 docker/sample.py /usr/local/bin/sample

RUN mkdir -p /data /var/tmp/dphpc-work \
    && echo "c708abefd858b155f31065e90ffc67151b6a003672a236ef6123853a012910a1  /opt/milc-data/lattice.l8888" | sha256sum -c - \
    && git config --system --add safe.directory '*' \
    && git -C "${MILC_SRC}" rev-parse HEAD \
    && test -f "${MILC_SRC}/ks_imp_rhmc/test/rationals.sample.su3_rhmc_hisq" \
    && python -c "import catboost, joblib, numpy, pandas, sklearn" \
    && clang --version && clang++ --version && ld.lld --version && cmake --version && ninja --version \
    && test -f "${SAMPLER_DIR}/config.json" \
    && test -f "${SAMPLER_DIR}/space.json" \
    && /usr/local/bin/sample --help

ENTRYPOINT ["/usr/local/bin/sample"]
CMD []
