# syntax=docker/dockerfile:1
# Self-contained MILC + QUDA CUDA active-sampling image (su3_rhmd_hisq on the GPU, 16^4 lattice,
# as the GPU campaigns). Clang 22 compiles MILC, QUDA's host code AND its CUDA code, so build flags
# reach the GPU kernels (ml/live_milc.py). Pretrained ML weights and the flag space are generated
# during the build from milc/results/; the training data is not shipped in the final image.
# Runs need no network: MILC + QUDA sources, QUDA's CMake downloads (CPM: Eigen, CCCL), the
# thermalized lattice, toolchain and Python packages are all inside.
#   docker build -f docker/milc.cuda.Dockerfile -t dphpc26:milc-cuda .
#   docker run --rm --gpus all -v ./out:/data dphpc26:milc-cuda --steps 25

ARG MILC_COMMIT=551dc47950876bda2ff784dde86eff0d861b6997
ARG QUDA_COMMIT=af7e15080e247795ef076b6d9284478755a9a683
ARG CMAKE_VERSION=3.31.6
ARG LOCAL_MODEL=gaussian-process
ARG PRETRAINED_MODEL=hardware
ARG PRETRAIN_SEED=0
ARG EXCLUDE=
ARG PRETRAIN_EXCLUDE_PERCENT=0
ARG PRETRAIN_EXCLUDE_SEED=0

FROM docker.io/library/ubuntu:24.04 AS sources
ARG MILC_COMMIT
ARG QUDA_COMMIT
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
# .git is kept: every run records the source commits (git rev-parse HEAD)
RUN git init -q /opt/src/milc \
    && git -C /opt/src/milc remote add origin https://github.com/milc-qcd/milc_qcd.git \
    && git -C /opt/src/milc fetch -q --depth 1 origin "${MILC_COMMIT}" \
    && git -C /opt/src/milc checkout -q --detach "${MILC_COMMIT}" \
    && test "$(git -C /opt/src/milc rev-parse HEAD)" = "${MILC_COMMIT}" \
    && git init -q /opt/src/quda \
    && git -C /opt/src/quda remote add origin https://github.com/lattice/quda.git \
    && git -C /opt/src/quda fetch -q --depth 1 origin "${QUDA_COMMIT}" \
    && git -C /opt/src/quda checkout -q --detach "${QUDA_COMMIT}" \
    && test "$(git -C /opt/src/quda rev-parse HEAD)" = "${QUDA_COMMIT}"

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
    --device cuda \
    --model "${LOCAL_MODEL}" \
    --pretrained "${PRETRAINED_MODEL}" \
    --arch "${TARGETARCH}" \
    --seed "${PRETRAIN_SEED}" \
    --exclude "${EXCLUDE}" \
    --exclude-percent "${PRETRAIN_EXCLUDE_PERCENT:-0}" \
    --exclude-seed "${PRETRAIN_EXCLUDE_SEED:-0}" \
    --data milc/results \
    --output /opt/sampler

# The devel image includes nvcc, ptxas, and CUDA headers/libraries required by Clang CUDA builds.
# CUDA 12.8: the toolkit of the x86 campaign builds (1080 Ti, 2080 Ti, 5060 Ti).
FROM docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/cmake/bin:/usr/lib/llvm-22/bin:/usr/local/bin:/usr/local/cuda/bin:$PATH \
    CUDA_HOME=/usr/local/cuda \
    CUDAToolkit_ROOT=/usr/local/cuda \
    PYTHONUNBUFFERED=1 \
    GP_WARNINGS_LOG=/tmp/gp-warnings.log \
    ACTIVE_SAMPLING_APP=milc \
    ACTIVE_SAMPLING_DEVICE=cuda \
    MILC_SRC=/opt/src/milc \
    QUDA_SRC=/opt/src/quda \
    MILC_DATA=/opt/milc-data \
    LLVM_BIN=/usr/lib/llvm-22/bin \
    CPM_SOURCE_CACHE=/opt/cpm-cache \
    SAMPLER_DIR=/opt/sampler \
    OUTPUT_DIR=/data

# clang 22 for C, C++ and CUDA (as the GPU campaigns); lld for -flto and -fuse-ld=lld, llvm for
# llvm-ar/llvm-objdump/llvm-readelf/llvm-objcopy, libomp for OMP=ON / QUDA_OPENMP, ninja, lscpu.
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
COPY --from=sources /opt/src /opt/src
COPY --from=generator /opt/sampler /opt/sampler
# Thermalized lattice of the GPU campaigns (same file as every MILC GPU run in milc/results)
COPY milc/data/lattice.l16161616 milc/data/lattice.l16161616.info /opt/milc-data/

RUN git config --system --add safe.directory '*'

# Fill QUDA's CPM cache (CPM.cmake, Eigen, CCCL) once: configure QUDA as ml/live_milc.py does (QUDA_FIXED),
# then check that a second configure works without network, as every build inside a session must.
RUN set -e; \
    configure() { \
        cmake -G Ninja -S "${QUDA_SRC}" -B "$1" \
            -DCMAKE_BUILD_TYPE=RELEASE -DQUDA_TARGET_TYPE=CUDA -DQUDA_GPU_ARCH=sm_75 \
            -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_STAGGERED=ON -DQUDA_INTERFACE_MILC=ON -DQUDA_INTERFACE_QDP=OFF \
            -DQUDA_BUILD_ALL_TESTS=OFF -DQUDA_MPI=OFF -DQUDA_QMP=OFF -DQUDA_BUILD_SHAREDLIB=ON \
            -DQUDA_DOWNLOAD_CCCL=ON -DQUDA_DOWNLOAD_EIGEN=ON -DQUDA_VECTORIZE_SINGLE=OFF \
            -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CUDA_COMPILER="$(command -v clang++)" \
            -DCUDAToolkit_ROOT="${CUDA_HOME}" \
            "-DCMAKE_CUDA_FLAGS=--cuda-gpu-arch=sm_75 --cuda-path=${CUDA_HOME} --no-offload-new-driver -Wno-unknown-cuda-version" \
            -DCMAKE_CUDA_FLAGS_RELEASE=-O3 -DCPM_SOURCE_CACHE="${CPM_SOURCE_CACHE}" > "$1.log" 2>&1 \
            || { tail -50 "$1.log"; exit 1; }; \
    }; \
    configure /tmp/quda-fetch; \
    rm -rf /tmp/quda-fetch /tmp/quda-fetch.log; \
    ls "${CPM_SOURCE_CACHE}"
RUN --network=none set -e; \
    cmake -G Ninja -S "${QUDA_SRC}" -B /tmp/quda-offline \
        -DCMAKE_BUILD_TYPE=RELEASE -DQUDA_TARGET_TYPE=CUDA -DQUDA_GPU_ARCH=sm_75 \
        -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_STAGGERED=ON -DQUDA_INTERFACE_MILC=ON -DQUDA_INTERFACE_QDP=OFF \
        -DQUDA_BUILD_ALL_TESTS=OFF -DQUDA_MPI=OFF -DQUDA_QMP=OFF -DQUDA_BUILD_SHAREDLIB=ON \
        -DQUDA_DOWNLOAD_CCCL=ON -DQUDA_DOWNLOAD_EIGEN=ON -DQUDA_VECTORIZE_SINGLE=OFF \
        -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CUDA_COMPILER="$(command -v clang++)" \
        -DCUDAToolkit_ROOT="${CUDA_HOME}" \
        "-DCMAKE_CUDA_FLAGS=--cuda-gpu-arch=sm_75 --cuda-path=${CUDA_HOME} --no-offload-new-driver -Wno-unknown-cuda-version" \
        -DCMAKE_CUDA_FLAGS_RELEASE=-O3 -DCPM_SOURCE_CACHE="${CPM_SOURCE_CACHE}" > /tmp/quda-offline.log 2>&1 \
        || { tail -50 /tmp/quda-offline.log; exit 1; }; \
    rm -rf /tmp/quda-offline /tmp/quda-offline.log

WORKDIR /workspace
COPY ml/ ml/
COPY milc/flags.json milc/active-sampling-space.json milc/inputs_bench.template milc/
COPY --chmod=755 docker/sample.py /usr/local/bin/sample

RUN mkdir -p /data /var/tmp/dphpc-work \
    && echo "5a262b00ec5cedd09f755e174f121f4ca6b62be06a666b1d789772f3632fc15c  /opt/milc-data/lattice.l16161616" | sha256sum -c - \
    && git -C "${MILC_SRC}" rev-parse HEAD && git -C "${QUDA_SRC}" rev-parse HEAD \
    && test -f "${MILC_SRC}/ks_imp_rhmc/test/rationals.sample.su3_rhmc_hisq" \
    && python -c "import catboost, joblib, numpy, pandas, sklearn" \
    && clang --version && clang++ --version && ld.lld --version && cmake --version && ninja --version && nvcc --version \
    && test -f "${SAMPLER_DIR}/config.json" \
    && test -f "${SAMPLER_DIR}/space.json" \
    && /usr/local/bin/sample --help

ENTRYPOINT ["/usr/local/bin/sample"]
CMD []
