# Active-sampling Docker images

One image = one application, one backend and one pretrained model. Started on a machine, it measures a sequence of
builds of the application on that machine and learns which build options make it fast (active sampling,
`ml/active_sampling.py`). Every image runs offline: sources, inputs, toolchain, Python packages and the pretrained model
are inside; the training data is not.

| Dockerfile | Application | Backend | Workload |
|---|---|---|---|
| `llama.cpp.cpu.Dockerfile` | llama.cpp | CPU | Qwen2.5-3B Q4_K_M, pp512 + tg128 |
| `llama.cpp.cuda.Dockerfile` | llama.cpp | CUDA (clang 22) | same, all layers on the GPU |
| `milc.cpu.Dockerfile` | MILC `su3_rhmd_hisq` | CPU | 8^4 lattice, 1 trajectory of 10 MD steps, 5 measured runs |
| `milc.cuda.Dockerfile` | MILC + QUDA | CUDA (clang 22) | 16^4 lattice, 1 trajectory of 10 MD steps, 1 warmup + 3 measured runs |
| `gromacs.cpu.Dockerfile` | GROMACS 2026.4 | CPU | `water_0048.tpr` (48k atoms), 2000 steps, 1 warmup + 3 measured runs |
| `gromacs.cuda.Dockerfile` | GROMACS 2026.4 | CUDA (clang 22) | `water_0096.tpr` (96k atoms), 50000 steps GPU-resident, 1 warmup + 3 measured runs |

All six use the same entry point, `sample.py`, which the student-cluster jobs call as well
(`active-sampling/student-cluster/`), so a container session and a cluster session run identical code.
CI publishes them to `ghcr.io/jakobklemm/dphpc26` (`.github/workflows/publish-image.yml`,
`publish-milc-active-image.yml`, `publish-gromacs-active-image.yml`).

## MILC images

### Run

```bash
# CUDA (x86-64 host, NVIDIA driver >= 570 for CUDA 12.8, NVIDIA Container Toolkit)
docker run --rm --gpus all -v "$PWD/milc-out:/data" \
  ghcr.io/jakobklemm/dphpc26:milc-cuda-1660ti-none-gaussian-process --steps 25 --seed 0

# CPU only (x86-64 host)
docker run --rm -v "$PWD/milc-out:/data" \
  ghcr.io/jakobklemm/dphpc26:milc-cpu-davide-none-gaussian-process --steps 25 --seed 0

# options of an image (model, pretrained model, defaults)
docker run --rm ghcr.io/jakobklemm/dphpc26:milc-cpu-davide-none-gaussian-process --help
```

Options: `--steps N` (builds to measure, default 25), `--seed N` (default 0; repeat a session with another seed),
`--initial N` (start builds before the model takes over, default 2), `--model NAME` (local model, default from the image),
`--output DIR` (default `/data`). Environment: `MILC_THREADS` (OpenMP threads, default: physical cores),
`MILC_WORKERS` (parallel compile jobs, default: all CPUs).

Published tags (Active Sampling Runs sheet):

| Tag | Variant | Pretrained model | Local model | Trained without |
|---|---|---|---|---|
| `milc-cpu-davide-none-gaussian-process` | CPU | none | gaussian-process | – |
| `milc-cpu-davide-no-hardware-random-forest-smac-forest` | CPU | no-hardware-random-forest | smac-forest | – |
| `milc-cuda-1660ti-none-gaussian-process` | CUDA | none | gaussian-process | `1660ti` runs |
| `milc-cuda-1660ti-no-hardware-random-forest-smac-forest` | CUDA | no-hardware-random-forest | smac-forest | `1660ti` runs |

### Output

`/data/active-<UTC time>/` per session:

- `session.json`: settings, machine (platform), workload, flag space
- `0001/`, `0002/`, …: one folder per step = one build + benchmark, in the layout of `milc/results/`
  (`build.json` with all options and the exact configure/compile commands, `benchmark.json`, `system.json`,
  `source.yml`, `build.log`, `benchmark.log`; CUDA: QUDA `tunecache.tsv`). Copy them to `milc/results/` to use
  them as training data.
- `<step>-prediction/`: re-measurement of the model's current best prediction (`evaluation-only`; `reused.json` when
  that build had already been measured)
- `evaluation/`: per-step tables (attempted build, best so far, prediction quality, timings)
- `best.json`: best build of the session and its performance (trajectories/s)

### What is inside

| | CPU image | CUDA image |
|---|---|---|
| Base | `ubuntu:24.04` | `nvidia/cuda:12.8.1-devel-ubuntu24.04` |
| Compilers | clang 22 + lld + libomp (apt.llvm.org), CMake 3.31.6, Ninja | same; clang also compiles QUDA's CUDA code |
| MILC | `551dc479` (git checkout in `/opt/src/milc`) | same |
| QUDA | – | `af7e1508` (develop, `/opt/src/quda`) + its CMake downloads (CPM.cmake, Eigen, CCCL) in `/opt/cpm-cache` |
| Lattice | `/opt/milc-data/lattice.l8888` (sha256 `c708abef…`) | `/opt/milc-data/lattice.l16161616` (sha256 `5a262b00…`) |
| Sampler | `/opt/sampler`: `config.json`, `space.json` (flag space), `pretrained-*.joblib` | same |

The lattices are the files of the measurement campaigns (`milc/data/`), so the solver does the same work as in the
training data. The image build checks their sha256, configures QUDA once more with networking disabled
(`RUN --network=none`) and fails if anything would need a download at run time.

Each step builds QUDA (CUDA image) and MILC from source with the proposed options and checks that every flag reached
the compile commands (`ml/live_milc.py`). Time per step on an x86 machine: CPU image ~1–2 min; CUDA image ~10–30 min
(the QUDA build dominates; it scales with the number of cores).

### Build locally

```bash
docker build -f docker/milc.cuda.Dockerfile -t milc-cuda \
  --build-arg PRETRAINED_MODEL=no-hardware-random-forest --build-arg LOCAL_MODEL=smac-forest \
  --build-arg EXCLUDE=1660ti .
docker build -f docker/milc.cpu.Dockerfile -t milc-cpu \
  --build-arg PRETRAINED_MODEL=none --build-arg LOCAL_MODEL=gaussian-process .
```

Build arguments: `PRETRAINED_MODEL` (`none` or any `ml.models.MODEL_TYPES` except `random`), `LOCAL_MODEL`,
`EXCLUDE` (case-insensitive regex of runs left out of the training data, normally the target machine; check that it
matches only that machine: the build prints the excluded platforms), `PRETRAIN_SEED`, `MILC_COMMIT`, `QUDA_COMMIT`.
The build trains on `milc/results/` (only `source.yml`, `system.json`, `build.json` and `benchmark.json` of each run
enter the build context, see `.dockerignore`) and writes the flag space for the target architecture, minus the session
rules in `milc/active-sampling-space.json`.

The Dockerfiles also build for `linux/arm64` (`TARGETARCH`), but only x86-64 images are published: the GB10 (ARM)
runs use the student-cluster scripts with CUDA 13.1.

## GROMACS images

x86-64 only, like the MILC images.

### Run

```bash
# CUDA (x86-64 host, NVIDIA driver >= 570 for CUDA 12.8, NVIDIA Container Toolkit)
docker run --rm --gpus all -v "$PWD/gromacs-out:/data" \
  ghcr.io/jakobklemm/dphpc26:gromacs-cuda-1660ti-none-gaussian-process --steps 25 --seed 0

# CPU only (x86-64 host)
docker run --rm -v "$PWD/gromacs-out:/data" \
  ghcr.io/jakobklemm/dphpc26:gromacs-cpu-davide-none-gaussian-process --steps 25 --seed 0
```

Published tags (`.github/workflows/publish-gromacs-active-image.yml`):

| Tag | Variant | Pretrained model | Local model | Trained without |
|---|---|---|---|---|
| `gromacs-cpu-none-gaussian-process` | CPU | none | gaussian-process | – |
| `gromacs-cpu-no-hardware-random-forest-smac-forest` | CPU | no-hardware-random-forest | smac-forest | – |
| `gromacs-cpu-davide-none-gaussian-process` | CPU | none | gaussian-process | – |
| `gromacs-cpu-davide-no-hardware-random-forest-smac-forest` | CPU | no-hardware-random-forest | smac-forest | – |
| `gromacs-cuda-none-gaussian-process` | CUDA | none | gaussian-process | – |
| `gromacs-cuda-no-hardware-random-forest-smac-forest` | CUDA | no-hardware-random-forest | smac-forest | – |
| `gromacs-cuda-1660ti-none-gaussian-process` | CUDA | none | gaussian-process | `1660ti` runs |
| `gromacs-cuda-1660ti-no-hardware-random-forest-smac-forest` | CUDA | no-hardware-random-forest | smac-forest | `1660ti` runs |

Use the tags without a machine name only on hardware with no campaign runs: the training data has runs from the
GTX 1660 Ti (`threadripper-1660ti-*`). The i5-1038NG7 sessions in `active-sampling/results/gromacs/` were run with
locally built images plus Docker-on-Mac workarounds (see `active-sampling/results/README.md`).

Same options and output as the MILC images (`--steps`, `--seed`, `--initial`, `--model`, `--output`;
`/data/active-<UTC time>/` with `session.json`, one folder per step in the layout of `gromacs/results/`,
`<step>-prediction/`, `evaluation/`, `best.json`; performance in ns/day). Environment: `GROMACS_THREADS` (mdrun
OpenMP threads, default: physical cores, as the campaigns), `GROMACS_WORKERS` (parallel compile jobs, default: all
CPUs).

### Baselines in the image

`gromacs_baseline` (`baselines/gromacs_local.py`) builds and benchmarks one baseline with the image's toolchain,
GROMACS source, FFTW tarball, CCCL headers and benchmark input, so it runs in exactly the setup of the image's
sessions. Same builds as `baselines/gromacs_slurm.py`: `--baseline` is the documented build (`baselines/README.md`,
"GROMACS 2026.4"), `--custom --config <json>` an LLM config with its options unchanged (CUDA image: plus only the
switches clang needs to compile CUDA). Same benchmark as the image's sessions (CPU `water_0048.tpr`, 2000 steps;
CUDA `water_0096.tpr`, 50000 steps GPU-resident; 1 warmup + 3 measured runs, ns/day), same `GROMACS_THREADS` and
`GROMACS_WORKERS` defaults.

```bash
# CPU image: official build (clang; --toolchain gcc for the system gcc) and the GPT-6.2 config
docker run --rm -v "$PWD/gromacs-out:/data" --entrypoint gromacs_baseline <cpu image> \
  --baseline --device i5-1038ng7
docker run --rm -v "$PWD/gromacs-out:/data" --entrypoint gromacs_baseline <cpu image> \
  --custom --config llm_baseline/GPT_6.2_Medium/gromacs/intel-i5-1038ng7.json --device i5-1038ng7 --name gpt-6-2-medium

# CUDA image: official clang and nvcc builds, GPT-6.2 config; the CUDA architecture is read from GPU 0
docker run --rm --gpus all -v "$PWD/gromacs-out:/data" --entrypoint gromacs_baseline <cuda image> \
  --baseline --toolchain nvcc --device 1660ti
docker run --rm --gpus all -v "$PWD/gromacs-out:/data" --entrypoint gromacs_baseline <cuda image> \
  --custom --config llm_baseline/GPT_6.2_Medium/gromacs/nvidia-gtx-1660-ti.json --device 1660ti --name gpt-6-2-medium
```

The configs in the image are in `/workspace/llm_baseline/GPT_6.2_Medium/gromacs/` and
`/workspace/baselines/llm_fixed/GPT_6.2_Medium-fixed/gromacs/`; `--config` also takes any other file in a mounted
folder, or inline JSON. Output: `/data/gromacs-<name>-<device>-<UTC time>/` with `build.json` (CMake options, exact
configure, build and mdrun commands, `gmx --version`), `benchmark.json`, `system.json`, `build.log` and
`benchmark/<run>/md.log`, the layout of `baselines/results/gromacs/`. Without the `rdtscp` instruction (e.g. Docker
Desktop on macOS) mdrun aborts on a default x86 build, so the script then adds `GMX_USE_RDTSCP=OFF` where the build
does not set it and records it in `build.json` `forced_options`. Other options: `--name`, `--threads`, `--workers`,
`--cuda-arch`, `--environment` (text for `system.json`), `--output`, `--keep-build`, `--dry-run` (print the commands).

### What is inside

| | CPU image | CUDA image |
|---|---|---|
| Base | `ubuntu:24.04` | `nvidia/cuda:12.8.1-devel-ubuntu24.04` |
| Compilers | clang 22 + lld + libomp (apt.llvm.org), CMake 3.31.6, make | same; clang also compiles the CUDA code, with CCCL 3.4.3 headers in `/opt/cccl` (CUDA's own cub does not compile with clang 22) |
| GROMACS | 2026.4 release tarball (sha256 `58eda609…`) in `/opt/src/gromacs` | same |
| FFTW | `fftw-3.3.10.tar.gz` (md5 `8ccbf6a5…`), built by GROMACS for `GMX_FFT_LIBRARY=fftw3` | same |
| Input | `/opt/gromacs/inputs/water_0048.tpr` (sha256 `2da18113…`) | `water_0096.tpr` (sha256 `ffaeb36a…`) |
| Sampler | `/opt/sampler`: `config.json`, `space.json`, `pretrained.joblib` | same |

The image build makes the inputs with `gromacs/prepare_input.sh` and a plain `gmx`, and fails unless they are
byte-identical to the campaign inputs, so every session runs the same simulation as the training data. Each step builds
GROMACS from source with the proposed CMake options and compiler flags (`ml/live_gromacs.py`, the same configure,
mdrun command and `benchmark.json` as `gromacs/gromacs_gpu_bench-profile.py --no-profile`) and checks with
`gmx --version` that it built the requested SIMD level, precision and GPU support.

Time per step, from the campaigns: CPU ~5 min median on a Ryzen 7 5800X (16 CPUs); CUDA ~9 min on a 2080 Ti job
(4 CPUs), ~14 min on a 5060 Ti job (3 CPUs). Builds with `-flto=full` take 30–100 min: they caused every build over
30 min in the CPU and GB10 campaigns.

### Build locally

```bash
docker build -f docker/gromacs.cpu.Dockerfile -t gromacs-cpu \
  --build-arg PRETRAINED_MODEL=none --build-arg LOCAL_MODEL=gaussian-process --build-arg EXCLUDE=ryzen5800x .
docker build -f docker/gromacs.cuda.Dockerfile -t gromacs-cuda \
  --build-arg PRETRAINED_MODEL=no-hardware-random-forest --build-arg LOCAL_MODEL=smac-forest --build-arg EXCLUDE=2080ti .
```

Build arguments: `PRETRAINED_MODEL`, `LOCAL_MODEL`, `EXCLUDE`, `PRETRAIN_SEED` as for MILC; `GROMACS_VERSION`,
`GROMACS_SHA256`, `FFTW_MD5`, `CCCL_VERSION` (CUDA). Needs BuildKit (`COPY --chmod`).
