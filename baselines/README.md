# Documented baseline builds: MILC (+QUDA) and GROMACS, GPU

The **recommended baseline** of each application: the build its own documentation tells a user to make, for the
same program, input and GPU as our campaigns. Written down from the official docs (read 2026-12-01). Each one
comes in two toolchain variants:

- **nvcc**: exactly as documented (gcc host compiler, nvcc for CUDA). What a normal user gets.
- **clang**: the same documented options and flags, built with our campaign toolchain (clang 22.1.8 for C, C++ and
  CUDA). Same toolchain as every campaign run, as required by the team's `hpc-baseline` skill
  (`origin/baselines`: "Both configurations must target the same application revision, device, toolchain and
  workload"). Only the switches clang needs to compile CUDA at all are added; nothing is tuned.

Measured so far (2026-12-11):

- **MILC, clang variant only**, with `milc_baseline.py` (student cluster: `milc_slurm.sbatch`; other machines: the
  MILC Docker images), next to the GPT-6.2 LLM configs, each also as `@single` (the same build with `PRECISION=1`,
  the precision of the fastest tuned builds). Results in `results/milc/` (2080 Ti, GB10, GTX 1660 Ti). The nvcc
  variant was not measured: every MILC campaign and active-sampling build compiles CUDA with clang, and the tuned
  flags only reach GPU code with clang. Runs of `COMPILER=gnu` + `OMP=true` builds made before f238a0049 are not
  valid (gcc's and clang's OpenMP libraries both loaded, every OpenMP thread on one core).
- **GROMACS**: no results in `results/` yet.

Machine-readable versions: `milc.json`, `gromacs.json` (commands per toolchain, per-GPU values, sources).
GROMACS baselines in the GROMACS Docker images, with the images' toolchain and inputs: `gromacs_local.py`
(`gromacs_baseline` in the image, see `docker/README.md`, "Baselines in the image").
Versions as in the campaigns: MILC `551dc479` (develop), QUDA `af7e150` (develop), GROMACS 2026.4; CUDA 12.8 on the
x86 nodes (1080 Ti, 2080 Ti, 5060 Ti; 12.8 is the newest CUDA with Pascal), CUDA 13.1.1 on GB10.

## MILC `su3_rhmd_hisq` with QUDA

### Sources

| What | Where | Says |
|---|---|---|
| QUDA build for MILC | QUDA wiki, [MILC with QUDA](https://github.com/lattice/quda/wiki/MILC-with-QUDA) | `cmake ../quda -DCMAKE_BUILD_TYPE=RELEASE -DQUDA_GPU_ARCH=sm_80 -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_STAGGERED=ON -DQUDA_QMP=ON -DQUDA_QIO=ON -DQUDA_DOWNLOAD_USQCD=ON`, then `make -j N` and `make install`; develop branch of QUDA and MILC recommended |
| MILC build for exactly this program | [`ks_imp_rhmc/compile_su3_rhmd_hisq_quda.sh`](https://github.com/milc-qcd/milc_qcd/blob/develop/ks_imp_rhmc/compile_su3_rhmd_hisq_quda.sh), linked from the wiki page | `cp ../Makefile .` then `make su3_rhmd_hisq` with `MY_CC=mpicc MY_CXX=mpicxx WANTQUDA=true WANT_FN_CG_GPU=true WANT_FL_GPU=true WANT_GF_GPU=true WANT_FF_GPU=true WANT_GA_GPU=true WANT_MIXED_PRECISION_GPU=2 PRECISION=2 MPP=true OMP=true WANTQIO=true WANTQMP=true` (`OPT="-O3 -Ofast"` only as a comment) |
| MILC Makefile defaults | `Makefile` (same commit) | `COMPILER ?= gnu`, `OPT ?= -O3 -g`, no `ARCH`; with `MPP=false`: `MY_CC ?= gcc`, `MY_CXX ?= g++` |
| QUDA Release flags | QUDA `CMakeLists.txt`, `lib/targets/cuda/target_cuda.cmake` | C++ `-O3 -mtune=native` on x86_64 (`-O3` on aarch64); CUDA `-O3 -Xcompiler "-mtune=native"`; `QUDA_DOWNLOAD_CCCL` ON, `QUDA_BUILD_ALL_TESTS` ON, `QUDA_INTERFACE_MILC` ON by default |
| Alternative CMake route | MILC [`README_CMAKE.md`](https://github.com/milc-qcd/milc_qcd/blob/develop/README_CMAKE.md) | `cmake .. -DMPP=ON -DOMP=ON -DSUBDIR=ks_imp_rhmc -DPRECISION=1 -DWANTQUDA=ON -DGPU_FN_CG=ON -DGPU_FL=ON -DGPU_GF=ON -DGPU_FF=ON -DGPU_GA=ON`. Not used: this example is single precision (the program-specific script uses `PRECISION=2`) and MILC's CMake sets no build type, so it compiles without `-O` |

Runtime (wiki, [QUDA environment variables](https://github.com/lattice/quda/wiki/QUDA-Environment-Variables)):
`QUDA_RESOURCE_PATH` for the autotuning cache, "a tuning run should precede a benchmarking run" (our 1 warmup),
`OMP_NUM_THREADS` = cores per GPU, `QUDA_MILC_HISQ_RECONSTRUCT(_SLOPPY)` default 18 (left at default).

### Baseline (one GPU, one rank)

The docs build for multi-node runs (MPI + QMP + QIO). Our benchmark is one GPU = one rank, so the
single-GPU form drops MPI: `MPP=false` (then the Makefile picks `gcc`/`g++`), no `QUDA_QMP`/`QUDA_QIO`/`QUDA_DOWNLOAD_USQCD`,
no `WANTQIO`/`WANTQMP`. QIO only changes lattice file formats; we load the lattice with `reload_serial`.

**nvcc (as documented):**
```bash
# QUDA (host compiler = system gcc/g++, CUDA compiler = nvcc from $CUDA_HOME)
cmake <quda> -DCMAKE_BUILD_TYPE=RELEASE -DQUDA_GPU_ARCH=sm_XX \
    -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_STAGGERED=ON -DCMAKE_INSTALL_PREFIX=<quda-install>
make -j N && make install
# MILC
cd <milc>/ks_imp_rhmc && cp ../Makefile .
make su3_rhmd_hisq CUDA_HOME=$CUDA_HOME QUDA_HOME=<quda-install> WANTQUDA=true \
    WANT_FN_CG_GPU=true WANT_FL_GPU=true WANT_GF_GPU=true WANT_FF_GPU=true WANT_GA_GPU=true \
    WANT_MIXED_PRECISION_GPU=2 PRECISION=2 MPP=false OMP=true
```
Effective flags: MILC `gcc -O3 -g -fopenmp` (+ Makefile's `-DC_GLOBAL_INLINE`), QUDA host `-O3 -mtune=native`
(x86) / `-O3` (GB10), QUDA CUDA `nvcc -O3 -Xcompiler -mtune=native`. All other QUDA options at QUDA's
defaults, which QUDA picks from the GPU and the CUDA version (e.g. `QUDA_FPMP_FLOATFLOAT` ON on sm_75/120/121,
dslash double store + BULK prefetch on sm_120/121, `LDG256` ON only with CUDA >= 12.9).

**clang (same build, our toolchain):** as above, plus only what clang needs for CUDA:
```bash
cmake <quda> ... (same options) -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CUDA_COMPILER=clang++ \
    -DCMAKE_CUDA_FLAGS="--cuda-gpu-arch=sm_XX --cuda-path=$CUDA_HOME --no-offload-new-driver -Wno-unknown-cuda-version" \
    -DCMAKE_CUDA_FLAGS_RELEASE="-O3 -mtune=native"      # x86; "-O3" on GB10 (QUDA's nvcc default, without -Xcompiler)
    -DQUDA_VECTORIZE_SINGLE=OFF -DLDG256=<OFF with CUDA 12.8, ON with CUDA 13.1.1>
make su3_rhmd_hisq ... (same variables) COMPILER=gnu MY_CC=clang MY_CXX=clang++
```
Why the two pins: QUDA compares `CMAKE_CUDA_COMPILER_VERSION` with CUDA releases; with clang that is 22, so it
would switch on `QUDA_VECTORIZE_SINGLE` (CUDA >= 13.2, does not compile with clang) and `LDG256` (CUDA >= 12.9)
although the toolkit is older. The pins give the values QUDA picks with nvcc and the same CUDA.

### Differences to the campaign baseline (sweep entry 1)

| | Documented baseline | Campaign baseline |
|---|---|---|
| MILC build | Makefile, `-O3 -g` | MILC CMake, `-O3` + clang's default flags spelled out (`-march=x86-64 -fvectorize ... -fno-lto`) |
| QUDA host flags | `-O3 -mtune=native` (x86) | `-O3` |
| QUDA CUDA flags | `-O3` (+ `-mtune=native` for host code) | `-O3 -finline-functions -funroll-loops -ffp-contract=fast` (= clang's CUDA defaults) |
| QUDA options | QUDA defaults | the same defaults, listed explicitly; `QUDA_BUILD_ALL_TESTS=OFF` |
| Toolchain | gcc + nvcc (nvcc variant) / clang (clang variant) | clang |

## GROMACS 2026.4

### Sources

All from the [GROMACS 2026.4 installation guide](https://manual.gromacs.org/2026.4/install-guide/index.html):

- Quick and dirty installation: `cmake .. -DGMX_BUILD_OWN_FFTW=ON -DREGRESSIONTEST_DOWNLOAD=ON`, then `make`.
- "CUDA is the recommended backend for NVIDIA GPUs": `cmake .. -DGMX_GPU=CUDA -DCUDAToolkit_ROOT=/usr/local/cuda`.
- "By default, code will be generated for the most common CUDA architectures" (`CMAKE_CUDA_ARCHITECTURES` to change).
- "We recommend gcc, because it is free, widely available and frequently provides the best performance."
- GMX_SIMD: "By default, the GROMACS build system will detect the SIMD instruction set supported by the CPU".
- FFT: "We recommend FFTW"; `GMX_BUILD_OWN_FFTW` "does not work ... when using `ninja`" -> Unix Makefiles.
- Flags: "`CFLAGS`/`CXXFLAGS` ... will be appended to those set by GROMACS" (none given -> GROMACS's own).
- Clang: "Experimental support is available for compiling CUDA code, both for host and device, using clang",
  enabled with `-DGMX_CLANG_CUDA=ON` ("mainly a developer-oriented feature").
- Build type: Release when none is given (GROMACS `CMakeLists.txt`: `if(NOT CMAKE_BUILD_TYPE) ... "Release"`).

### Baseline

**nvcc (as documented):**
```bash
cmake <gromacs-2026.4> -DGMX_BUILD_OWN_FFTW=ON -DGMX_GPU=CUDA -DCUDAToolkit_ROOT=$CUDA_HOME
make -j N gmx
```
gcc/g++ host compiler (system default), nvcc, Release, SIMD auto-detected (AVX2_256 on the 5060 Ti node, AVX_512 on
the 2080 Ti node, ARM SVE/NEON on GB10), mixed precision, GROMACS-built FFTW, CUDA code for the most common
architectures. Offline nodes: the FFTW download is replaced by the same tarball
(`-DGMX_BUILD_OWN_FFTW_URL=<fftw-3.3.10.tar.gz> -DGMX_BUILD_OWN_FFTW_MD5=8ccbf6a5ea78a16dbc3e1306e234cc5c`).
`-DREGRESSIONTEST_DOWNLOAD=ON` only fetches tests (not needed for the benchmark).

**clang (documented clang-CUDA switch, our toolchain):**
```bash
cmake <gromacs-2026.4> -DGMX_BUILD_OWN_FFTW=ON -DGMX_GPU=CUDA -DCUDAToolkit_ROOT=$CUDA_HOME \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DGMX_CLANG_CUDA=ON -DCMAKE_CUDA_COMPILER=clang++ \
    -DCMAKE_CUDA_ARCHITECTURES=XX \
    -DCMAKE_CUDA_FLAGS="--cuda-path=$CUDA_HOME --cuda-gpu-arch=sm_XX --no-offload-new-driver -Wno-unknown-cuda-version \
        -I<cccl-3.4.3>/cub -I<cccl-3.4.3>/thrust -I<cccl-3.4.3>/libcudacxx/include \
        -DCCCL_DISABLE_NVFP4_SUPPORT -DCCCL_DISABLE_NVFP6_SUPPORT -DCCCL_DISABLE_NVFP8_SUPPORT" \
    -DOpenMP_CUDA_FLAGS=-fopenmp=libomp -DOpenMP_CUDA_LIB_NAMES=omp -DOpenMP_omp_LIBRARY=<libomp.so>
make -j N gmx
```
Only compiler-enabling switches are added (one GPU arch: clang needs it explicitly; CCCL 3.4.3 because CUDA
12.8/13.1's own cub does not compile with clang 22; OpenMP for CUDA sources). These are the same switches every
clang campaign build uses.

### Differences to the campaign baseline (sweep entry 1)

| | Documented baseline | Campaign baseline |
|---|---|---|
| Host flags | GROMACS's Release flags only | GROMACS's + `-g -DNDEBUG -O3 -march=x86-64 -fvectorize ... -fno-lto` (clang defaults spelled out) |
| CUDA flags | nvcc: GROMACS's; clang: `-O3` from CMake Release | `-DNDEBUG -O3 -finline-functions -funroll-loops -ffp-contract=fast` |
| CUDA architectures | nvcc: most common; clang: the GPU's | the GPU's |
| Fixed options | defaults (e.g. hwloc if found, unit tests configured) | `GMX_HWLOC=OFF`, `GMX_BUILD_UNITTESTS=OFF`, ... (`FIXED_CMAKE` in `gromacs_gpu_bench-profile.py`) |
| Toolchain | gcc + nvcc / clang | clang |

## Benchmark (unchanged, so results compare with the campaigns)

- MILC: thermalized 16^4 lattice, 1 trajectory of 10 MD steps, 1 warmup (QUDA autotuning) + 3 measured runs,
  OpenMP threads = physical cores of the job (`milc/milc_gpu_bench-profile.py`).
- GROMACS: `water_0096.tpr`, 50000 steps, GPU-resident (`-nb gpu -pme gpu -bonded cpu -update gpu`),
  `-resethway -notunepme`, 1 warmup + 3 measured runs (`gromacs/gromacs_gpu_bench-profile.py`).
- MILC results: `results/milc/milc_<variant>_<gpu>/<time>/` (one build per variant and GPU, `milc_baseline.py`;
  `build.json` records the toolchain, e.g. `quda.CMAKE_CUDA_COMPILER`).
