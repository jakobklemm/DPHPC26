# syntax=docker/dockerfile:1
# Self-contained GROMACS CUDA active-sampling image (water_0096.tpr, 96k atoms, 50000 steps, GPU-resident, as the
# clang GPU campaigns). Clang 22 compiles the CPU *and* the CUDA code, so build flags reach the GPU kernels
# (ml/live_gromacs.py). Pretrained ML weights and the flag space are generated during the build from
# gromacs/results/; the training data is not shipped in the final image. Runs need no network: GROMACS source,
# FFTW tarball, CCCL headers, benchmark input, toolchain and Python packages are all inside.
#   docker build -f docker/gromacs.cuda.Dockerfile -t dphpc26:gromacs-cuda .
#   docker run --rm --gpus all -v ./out:/data dphpc26:gromacs-cuda --steps 25

ARG GROMACS_VERSION=2026.4
ARG GROMACS_SHA256=58eda60979b124fcf9dff8b1b63cedfbc72fdb36d99e921dc1bdc310571098b6
ARG FFTW_MD5=8ccbf6a5ea78a16dbc3e1306e234cc5c
# CUDA's own cub does not compile with clang 22: the campaigns used this CCCL release instead
ARG CCCL_VERSION=3.4.3
ARG CMAKE_VERSION=3.31.6
ARG LOCAL_MODEL=gaussian-process
ARG PRETRAINED_MODEL=hardware
ARG PRETRAIN_SEED=0
ARG EXCLUDE=
ARG PRETRAIN_EXCLUDE_PERCENT=0
ARG PRETRAIN_EXCLUDE_SEED=0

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

# GROMACS release tarball and FFTW tarball of the campaigns (same checksums as every run in gromacs/results),
# plus the benchmark inputs: a plain gmx builds them with gromacs/prepare_input.sh, and the build fails unless
# they are byte-identical to the campaign inputs (tpr_sha256 in each run's build.json).
FROM docker.io/library/ubuntu:24.04 AS sources
ARG GROMACS_VERSION
ARG GROMACS_SHA256
ARG FFTW_MD5
ARG CCCL_VERSION
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=cmake-bin /opt/cmake /opt/cmake
ENV PATH=/opt/cmake/bin:$PATH
RUN mkdir -p /opt/src/gromacs /opt/gromacs/inputs \
    && curl -fsSL -o /tmp/gromacs.tar.gz "https://ftp.gromacs.org/gromacs/gromacs-${GROMACS_VERSION}.tar.gz" \
    && echo "${GROMACS_SHA256}  /tmp/gromacs.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/gromacs.tar.gz --strip-components=1 -C /opt/src/gromacs \
    && rm /tmp/gromacs.tar.gz \
    && curl -fsSL -o /opt/gromacs/fftw-3.3.10.tar.gz https://www.fftw.org/fftw-3.3.10.tar.gz \
    && echo "${FFTW_MD5}  /opt/gromacs/fftw-3.3.10.tar.gz" | md5sum -c -
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* \
    && git clone -q --depth 1 --branch "v${CCCL_VERSION}" https://github.com/NVIDIA/cccl.git "/opt/cccl-${CCCL_VERSION}" \
    && rm -rf "/opt/cccl-${CCCL_VERSION}/.git" \
    && test -d "/opt/cccl-${CCCL_VERSION}/cub/cub"
RUN cmake -S /opt/src/gromacs -B /tmp/gmx-tools -DCMAKE_BUILD_TYPE=Release -DGMX_FFT_LIBRARY=fftpack \
        -DGMX_GPU=OFF -DGMX_MPI=OFF -DGMX_OPENMP=OFF -DGMX_HWLOC=OFF -DGMX_SIMD=None -DGMX_USE_HDF5=OFF \
        -DGMX_BUILD_UNITTESTS=OFF -DBUILD_TESTING=OFF -DGMXAPI=OFF -DGMX_INSTALL_NBLIB_API=OFF -DBUILD_SHARED_LIBS=OFF \
        > /tmp/gmx-tools.log \
    && cmake --build /tmp/gmx-tools --target gmx -j "$(nproc)" >> /tmp/gmx-tools.log \
    && mv /tmp/gmx-tools/bin/gmx /usr/local/bin/gmx && rm -rf /tmp/gmx-tools /tmp/gmx-tools.log
COPY gromacs/prepare_input.sh gromacs/bench.mdp /opt/gromacs/
RUN cd /opt/gromacs \
    && export GMXLIB=/opt/src/gromacs/share/top \
    && GROMACS_DOWNLOAD_DIR=/tmp/water ./prepare_input.sh /usr/local/bin/gmx 0048 inputs/water_0048.tpr \
    && GROMACS_DOWNLOAD_DIR=/tmp/water ./prepare_input.sh /usr/local/bin/gmx 0096 inputs/water_0096.tpr \
    && echo "2da18113ce528b848aaa024e8d316fd0b2fd18a96a248cafe3f50353a0d440c4  inputs/water_0048.tpr" | sha256sum -c - \
    && echo "ffaeb36ad0f1772b5a3ec3610639705724e3f4dbd5d05fbd22dd3f05bbda2203  inputs/water_0096.tpr" | sha256sum -c - \
    && rm -rf /tmp/water prepare_input.sh bench.mdp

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
COPY gromacs/flags.json gromacs/
# .dockerignore passes only the four files per run the loader reads (source.yml, system.json, build.json, benchmark.json)
COPY gromacs/results/ gromacs/results/
COPY docker/sample.py /usr/local/bin/sample
RUN python /usr/local/bin/sample prepare \
    --app gromacs \
    --device cuda \
    --model "${LOCAL_MODEL}" \
    --pretrained "${PRETRAINED_MODEL}" \
    --arch "${TARGETARCH}" \
    --seed "${PRETRAIN_SEED}" \
    --exclude "${EXCLUDE}" \
    --exclude-percent "${PRETRAIN_EXCLUDE_PERCENT:-0}" \
    --exclude-seed "${PRETRAIN_EXCLUDE_SEED:-0}" \
    --data gromacs/results \
    --output /opt/sampler

# The devel image includes nvcc, ptxas, and CUDA headers/libraries required by Clang CUDA builds.
# CUDA 12.8: the toolkit of the x86 GROMACS clang campaigns (2080 Ti, 5060 Ti).
FROM docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04
ARG CCCL_VERSION

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/cmake/bin:/usr/lib/llvm-22/bin:/usr/local/bin:/usr/local/cuda/bin:$PATH \
    CUDA_HOME=/usr/local/cuda \
    CUDAToolkit_ROOT=/usr/local/cuda \
    CCCL_DIR=/opt/cccl \
    PYTHONUNBUFFERED=1 \
    GP_WARNINGS_LOG=/tmp/gp-warnings.log \
    ACTIVE_SAMPLING_APP=gromacs \
    ACTIVE_SAMPLING_DEVICE=cuda \
    GROMACS_SRC=/opt/src/gromacs \
    GROMACS_FFTW=/opt/gromacs/fftw-3.3.10.tar.gz \
    GROMACS_INPUTS=/opt/gromacs/inputs \
    SAMPLER_DIR=/opt/sampler \
    OUTPUT_DIR=/data

# clang 22 for C, C++ and CUDA (as the GPU campaigns); lld and llvm for -flto, libomp for GMX_OPENMP,
# make for GROMACS' Unix Makefiles build, lscpu for the thread count.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    gnupg \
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
COPY --from=sources /opt/src/gromacs /opt/src/gromacs
COPY --from=sources /opt/gromacs /opt/gromacs
COPY --from=sources /opt/cccl-${CCCL_VERSION} /opt/cccl
COPY --from=generator /opt/sampler /opt/sampler

WORKDIR /workspace
COPY ml/ ml/
COPY gromacs/flags.json gromacs/
COPY --chmod=755 docker/sample.py /usr/local/bin/sample
# Baseline mode (baselines/gromacs_local.py): the documented build or an LLM config, same toolchain and benchmark
#   docker run --rm -v ./out:/data --entrypoint gromacs_baseline <image> --baseline
COPY baselines/gromacs_slurm.py baselines/llama_slurm.py baselines/llama_common.py baselines/
COPY baselines/llm_fixed/GPT_6.2_Medium-fixed/gromacs/ baselines/llm_fixed/GPT_6.2_Medium-fixed/gromacs/
COPY llm_baseline/GPT_6.2_Medium/gromacs/ llm_baseline/GPT_6.2_Medium/gromacs/
COPY --chmod=755 baselines/gromacs_local.py /usr/local/bin/gromacs_baseline

# writable for any user, so the image also runs with --user $(id -u):$(id -g)
RUN mkdir -p /data /var/tmp/dphpc-work && chmod 1777 /data /var/tmp/dphpc-work \
    && test -f "${GROMACS_SRC}/CMakeLists.txt" \
    && echo "ffaeb36ad0f1772b5a3ec3610639705724e3f4dbd5d05fbd22dd3f05bbda2203  ${GROMACS_INPUTS}/water_0096.tpr" | sha256sum -c - \
    && test -d "${CCCL_DIR}/cub/cub" \
    && test -f "$(clang++ -print-file-name=libomp.so)" \
    && python -c "import catboost, joblib, numpy, pandas, sklearn" \
    && clang --version && clang++ --version && ld.lld --version && cmake --version && nvcc --version \
    && test -f "${SAMPLER_DIR}/config.json" \
    && test -f "${SAMPLER_DIR}/space.json" \
    && /usr/local/bin/sample --help \
    && /usr/local/bin/gromacs_baseline --baseline --dry-run --cuda-arch 75 \
    && /usr/local/bin/gromacs_baseline --custom --config llm_baseline/GPT_6.2_Medium/gromacs/nvidia-rtx-2080-ti.json --dry-run --cuda-arch 75

ENTRYPOINT ["/usr/local/bin/sample"]
CMD []
