# Build performance models

- **Goal:** find fast build flags for llama.cpp, GROMACS, MILC and WarpX on a new machine with as few benchmarks as possible.
- **Approach:** active sampling (benchmark → refit → pick the next build by predicted performance + uncertainty), optionally warm-started from other machines (transfer learning).
- **Inputs:** benchmark results + hardware metadata (`system.json`).
- **Offline comparison:** `active-sampling/simulate_approaches.py` replays sampling sessions on measured builds (vs. random, with/without pretraining), for each transfer approach.


## 1. Run active sampling

**Active sampling** finds a fast build for this machine with few benchmarks. Each step takes the next build (high predicted performance + high uncertainty), obtains its benchmark result and refits the model on the results sampled so far. The first `--initial` builds (default 2, the minimum a model needs) are random, since there is no model yet. The model learns from this machine's builds only.

**Transfer learning** (`--pretrained`) is active sampling with a head start from the other machines' benchmarks:

- A pretrained model is fitted once on the other machines and then kept fixed.
- It picks the first `--initial` builds (its top predictions) instead of random ones.
- The local model (`--model`) learns only the pretrained model's error on this machine
- Option values the other machines never had (e.g. AVX-512 flags on the i5, CUDA options for a CPU-only history) get no effect from the pretrained model. Only the local model can learn their effect. The evaluation CSVs count them per session in `unseen_values` (empty without pretraining); options that are constant on the machine do not count.

### llama.cpp

The llama.cpp container mounts the host work folder `~/dphpc-data` as `/data`. This folder keeps the source, model weights, builds and results between runs.

```bash
# Once: build the image (from the repository root); one of:
docker build -f docker/llama.cpp.cuda.Dockerfile -t dphpc26:cuda .
docker build -f docker/llama.cpp.cpu.Dockerfile -t dphpc26:cpu .

# Or simply use the pre-built images on Github
# docker pull ghcr.io/jakobklemm/dphpc26:cuda (or tagged cpu or vulkan)

# Once: create the work folder
# Separate folder such that we dont mount a folder from the repository
mkdir -p ~/dphpc-data/llama # you may choose a different location in the commands

# Once: copy the llama flag catalog and historical benchmarks
cp -r llama/flags.json llama/results ~/dphpc-data/llama/

# Start a shell in the container; one of:
docker run --rm -it --gpus all --entrypoint bash -v ~/dphpc-data:/data dphpc26:cuda   # NVIDIA GPU, omit --gpus all if only a CPU is available
docker run --rm -it --entrypoint bash -v ~/dphpc-data:/data dphpc26:cpu               # CPU only

# Inside the container: prepare the work folder (once per work folder / machine)
runner setup --skip-train

# Inside the container: run a CPU session
runner active-sampling --steps 10 --device cpu
runner active-sampling --steps 10 --device cpu --pretrained hardware
```

- `runner setup` detects the hardware (`system.json`), clones llama.cpp and downloads the GGUF weights; a repeated run reuses them.
- `/data/llama/results/` must hold the historical benchmarks (flag values, pretraining).
- After code changes: rebuild the image; cached layers mean only `ml/` and `runner.sh` are copied again.
- Live builds use Clang for host code and Clang for GPU code on CUDA. For CUDA, use the [campaign toolchain](../clang-cuda/README.md#toolchain-what-is-needed-and-why) with the NVIDIA toolkit and a llama.cpp checkout prepared with `llama/clang-cuda.patch`. Pass that checkout with `--source` or set `LLAMA_CLANG_SRC`. Set `CUDA_HOME` or put the toolkit's `nvcc` on `PATH` so the sampler can locate the toolkit.

| Option | Meaning |
| --- | --- |
| `--steps N` | Sampling attempts (required, maximum 25), including startup and failed sampling builds. Prediction checks use a separate budget |
| `--model` | Local model, refitted after every build; default `gaussian-process`; also `smac-forest`, `bayes-pairs`, `sparse-bayes`, `random` |
| `--pretrained` | Transfer learning: this model is fitted on the **other** machines in the results; `--model` then learns its error here. Default: none (cold start) |
| `--pretrain-on WORD…` | Pretrain only on platforms whose name contains one of these words |
| `--initial N` | Start builds before the local model takes over (default 2, minimum 2; counted in `--steps`): the pretrained model's top picks, or random without `--pretrained` |
| `--seed` | Start builds and candidate search (default 0) |
| `--device` | `cpu` or `cuda`; default: `cuda` if an NVIDIA GPU and the CUDA toolkit are found |
| `--source` | llama.cpp source tree; defaults to `$LLAMA_CLANG_SRC` on CUDA when set, otherwise `<workdir>/llama.cpp` |
| `--output` | Results folder; default `/data/llama/results` |
| `--space` | JSON flag → allowed values, may include values never benchmarked; default: values in the results (see "One name per build") |

- Output: `<output>/active-<time>/` with one folder per build (loadable as training data), `session.json` and `best.json`.
- Each post-startup round checks the model's recommendation, including after the final sampling attempt. New recommendations are benchmarked in a fresh build tree. Sampling attempts and prediction checks both reuse matches from the current session, preferring a sampling result when available. A prediction result enters the fit only when its build is selected for sampling. Reused rows have status `reused` or `reused-failed`, and `reused.json` names the source folder. With `--model random` all builds are random.
- `best.json` reports the faster of the best sampled build and the recommendation measured after the last sampling attempt, with `output_source` set to `active_sampling` or `prediction`.
- Builds excluded by `flags.json` or invalid for the hardware are never proposed.

**One name per build** (`load.canonical`, llama.cpp and GROMACS). `default` in the data means "not passed", which hides two different things, so every build is written in one form when it is loaded and when the search proposes it:
- An option the build did not pass gets the value CMake, the harness or the compiler used, from `CMAKE_DEFAULTS` / `omitted_values` in `load_<app>.py`: a build without `-DGGML_CUDA_GRAPHS` *is* the build with `GGML_CUDA_GRAPHS=ON`. Hardware-dependent defaults included (`GGML_BLAS`/`GGML_METAL`: ON only on macOS; no `-mcpu` on ARM Linux = `-mcpu=generic`). The CMake values are those of the pinned llama.cpp commits (922f53e, 62df1815b); check them when the source changes.
- An option without effect in the build is `default` (not passed), whatever was recorded: CUDA options of a CPU build, clang GPU flags of an nvcc build, Vulkan switches without Vulkan, the x86 instruction switches (`GGML_AVX2`, …) on ARM or with `GGML_NATIVE=ON` (ggml then uses `-march=native`), `GGML_ACCELERATE` off macOS (`inert` / `unavailable` in `load_<app>.py`).
- Not "without effect": `-march`/`-mcpu` under `GGML_NATIVE=ON`. ggml adds `-march=native` only to its CPU backend; the harness flag still compiles llama, ggml-base and the rest.
- So `default` (not passed) remains only where no explicit value gives the same build: options without effect, `-march`/`-mprefer-vector-width` on ARM, unset Vulkan switches, `gpu_compiler` of nvcc builds.
- Consequences: the same build measured under two names is one row; models see one category per real state; the live search never proposes a build it already measured under another name, and its local edits skip options without effect.
- Live flag space (`load.sampling_values`, `live.flag_space`): each option takes the values of the builds where it had an effect, so `default` stays a choice only where leaving the option out mattered (e.g. `-mcpu` on ARM: the compiler's own target). Architecture-specific options (`-march`, `-mcpu`, `-mprefer-vector-width`, x86 switches, KleidiAI, `GMX_SIMD`) take their values from machines of the same CPU family; a family without data (e.g. RISC-V) gets none, so they are not passed. Options without effect on this machine with this backend are left out. A live session takes the CPU architecture of the machine it runs on when discovery does not report one.
- Limits: `system.json` has no OS, so a native macOS run on an Intel Mac uses the Linux defaults for BLAS, Metal and Accelerate.

### GROMACS

`--app gromacs` runs one warmup and three measured runs per build and reports simulated ns/day.
Use `--device cpu` or `--device cuda` to choose the workload explicitly. The live commands auto-detect the device by default.

| Device | Input | MD steps |
| --- | --- | --- |
| CPU | `water_0048.tpr` (48,000 atoms) | 2,000 |
| CUDA | `water_0096.tpr` (96,000 atoms) | 50,000 |

```bash
python -m ml.main active-sampling --app gromacs --device cpu --steps 10 --workdir /data
python -m ml.main active-sampling --app gromacs --device cuda --steps 10 --workdir /data
```

CPU builds run all tasks on the CPU. CUDA builds use Clang and offload nonbonded interactions,
PME, and updates. The same workload selection applies to `evaluate --mode live`.

Work folder (`--workdir`, default `$DATA_DIR` or `/data`); the paths can be overridden:

| Path | Option | What |
| --- | --- | --- |
| `gromacs/gromacs-src/` | `--source` | GROMACS source tree (the campaigns used 2026.4) |
| `gromacs/fftw-3.3.10.tar.gz` | `--fftw` | FFTW tarball, built by GROMACS for `GMX_FFT_LIBRARY=fftw3` |
| `gromacs/cccl-3.4.3/` | `--cccl` | CCCL headers used by Clang CUDA. The `CCCL_DIR` environment variable also sets the path |
| `gromacs/inputs/water_0048.tpr` or `gromacs/inputs/water_0096.tpr` | `--tpr` | input for the selected device. Generate it with `gromacs/prepare_input.sh <gmx> 0048 <output.tpr>` or use `0096` for CUDA |
| `gromacs/flags.json` | — | flag catalog (read from `$DATA_DIR` if set) |
| `active-sampling/gromacs/` | `--output` | session results (default; kept apart from the training data in `gromacs/results/`) |

- For GROMACS, `--threads` sets both the OpenMP thread count and the build job count. It defaults to all available cores.
- The Clang CUDA toolchain also needs `libomp.so`, which must be discoverable by `clang++`.
- `GMX_BUILD_OWN_FFTW` and `GMX_SIMD_ARM_SVE_LENGTH` are not tuning options: as in the harness, they follow from
  `GMX_FFT_LIBRARY` and from the CPU's SVE length. The loader leaves them out of the build configuration, so
  `predict`/`suggest` do not print them either. `CMAKE_CUDA_ARCHITECTURES` follows from the GPU, like for llama.cpp.
- A build that silently differs from the configuration (e.g. other SIMD reported by `gmx --version`) counts as failed.

### MILC and WarpX

Run from the repository root with the [ML requirements](requirements.txt), Clang, CMake, and Ninja installed.
Both apps support CPU and CUDA. CUDA also needs an NVIDIA GPU and toolkit.

```bash
python -m ml.main active-sampling --app milc --device cpu --steps 10 --workdir /data
python -m ml.main active-sampling --app warpx --device cuda --steps 10 --workdir /data
```

Paths below are relative to `--workdir`.

- **MILC** runs 10 steps on an 8⁴ lattice (CPU) or 16⁴ lattice (CUDA) and selects matching benchmark history.
  Put the source in `milc/milc-src` and the lattice file (`lattice.l8888` or `lattice.l16161616`) in `milc/`.
  To generate a lattice, set `MILC_SRC` and `MILC_DATA` and run the lattice script with `--size 8` or `--size 16`.
  CUDA also needs QUDA in `milc/quda-src`. [MILC source](../milc/Dockerfile.cpu) · [Lattice script](../milc/make_lattice.py) · [CUDA setup](../milc/student-cluster/README.md)
- **WarpX** runs the same 20-step benchmark on CPU and CUDA. Put the sources in `warpx/warpx-src`,
  `warpx/amrex`, and `warpx/picsar`. Install vir-simd and apply the WarpX patch.
  [Source and dependency setup](../warpx/Dockerfile.cpu) · [WarpX patch](../warpx/patch_warpx.py)

The same setup works with `evaluate --mode live`. Results go to `<workdir>/active-sampling/<app>/active-*/` by default, not to the results folder the history is read from: a session would otherwise be training data of the next session on that machine.

### Transfer across applications (`--transfer application`)

Approach 2 keeps the machine fixed and tunes a new application. The pretrained model (`--pretrained`) fits on **other applications measured on this machine**. For example, it can learn from llama.cpp, GROMACS and MILC and then guide active sampling of WarpX on the same GPU. Live sampling uses the target application's existing benchmark records only for their flag values. See [transfer.py](transfer.py).

Live, e.g. MILC on Jakob's Threadripper 1950X + GTX 1660 Ti, trained on the other applications measured there. `--pretrain-apps` as in the simulation (`active-sampling/simulations/run.sh`: llama.cpp, GROMACS and MILC without the target, never WarpX), otherwise every other application is used:

```bash
.venv/bin/python -m ml.main evaluate --mode live --app milc --transfer application --pretrain-apps llama.cpp gromacs \
    --pretrained hardware --model gaussian-process --workdir "$HOME/dphpc-data"
```

- **What transfers:** what means the same in every application.
  - The compiler flags: the catalog group `compiler` of each `flags.json` (`-O`, `-march`, `-fvectorize`, …) and the clang GPU flags (`cuda:<group>`).
  - Shared concepts of the application's own options (`ml/concepts.py`): generic rules read them from option names and values, never from the application's name, so an application that is not known yet gets them as well. `GMX_DOUBLE`, `PRECISION` and `WarpX_PRECISION` become `concept:precision`; `GGML_LTO`, `-flto` and `WarpX_IPO` become `concept:lto`; likewise `openmp`, `simd`, `shared_libs`, `fast_math`, `math_errno` and `gpu_opt_level`. A new option is covered when it follows the usual naming (`<PREFIX>_[ENABLE_|USE_|WITH_]LTO`, `…_PRECISION`, `…_OPENMP`, `BUILD_SHARED_LIBS`, …); check with `python -c "from ml.concepts import concepts; print(concepts({'FOO_ENABLE_LTO': 'ON'}))"`.
  - Only the shared concepts the target application can vary are used (`target_concepts` in `ml/transfer.py`: the abstract flags of its file with two or more values, the rule concepts of its `flags.json` options). A concept only the training applications have would be "not passed" in every target build, and the model would read the target's builds like those training builds that lack it: e.g. llama.cpp's GPU-only flags are "not passed" in its CPU builds, so GROMACS' CUDA builds were predicted like llama.cpp CPU builds.
  - Abstract flags (LLM classification, opt-in): `--abstract-flags properties/abstract_flags/<model>` (evaluate, active-sampling, `active-sampling/simulate_approaches.py`) reads `<folder>/<app>.json`, which maps an application's own options onto the abstract flags of `properties/abstract_flags/abstract_flags_schema.json`, e.g. `GGML_CUDA_FA=ON` → `concept:fused_kernels = on`. One prompt per application generates it (`properties/abstract_flags/ABSTRACT_FLAGS_PROMPT.md`, branch `sampling-docker`).
    - Format (`read_abstract_flags`/`abstract_values` in `ml/concepts.py`): per abstract flag `{"values": {value: settings}}`, the first value whose settings hold wins; settings `{option: value or [values]}` (lists: any of them), `"default"` = not passed, optional `requires`/`unless`, and the pseudo-option `cpu_arch` (`x86`/`arm`, from the machine's hardware). `"unmapped": {option: reason}` lists options left out on purpose.
    - The options a file decides (mapped or unmapped) are read only from it; the rules read all others, and an application without a file keeps the rules only (with a warning). `simulate_approaches.py` records the folder and a hash of its files in the replay metadata.
    - Why opt-in: replay ablation of 2026-12-04 (all 4 applications as targets, 20 targets, 5 pretrained × 3 local models, 3 seeds × 3 fits, 25 steps; mean AUC = best-so-far in % of the pool best, steps 3-25):

      | shared concepts of the own options | AUC | best@5 |
      |---|---|---|
      | none (compiler flags only) | 93.44 | 86.0 |
      | rules | 94.31 | 88.0 |
      | **rules, target concepts only (default)** | **94.41** | **89.2** |
      | LLM files (schema 2.0, 45 flags) | 93.18 | 87.1 |
      | LLM files (schema 2.0), target concepts only | 93.71 | 86.5 |
      | LLM files (schema 2.0), rules override, target concepts only | 94.09 | 87.9 |
      | LLM files (schema 3.0, 12 flags), target concepts only | 93.67 | 86.2 |

      The LLM files help llama.cpp (97.2 vs 96.7 with rules) but cost MILC, GROMACS and WarpX; paired over the 690 sessions, LLM (target only) vs rules (target only) is -0.70 AUC (worse in 400, better in 230). With three training applications most abstract flags exist in one or two applications only and add dimensions without a shared effect; where both decide a flag, the rules' coarser values transferred better. Requiring a concept to vary in a training application as well did not help (rules: -0.45 AUC). A smaller schema (3.0: only the 12 flags that at least three applications set or the rules fill, coarser values; files regenerated with one prompt each) did not help either: 93.67 AUC, the same as 2.0 (helps WarpX 95.4 vs 94.6, costs GROMACS, llama.cpp and MILC), -0.74 AUC vs the rules (worse in 311, better in 300 sessions).
  - Options without a shared concept get no effect from the pretrained model; only the local model learns them (`unseen_values` counts them).
  - Small replay (2026-12-03, 20 targets, 3 seeds × 3 fits): the concepts raise the pretrained models' rank correlation with the target's builds from 0.33 to 0.40 on average (all models and applications) and the quality of the first pick, for example WarpX 70 → 82 % of the best build. AUC is unchanged on average, with the clearest gain on MILC (best pair 89 → 94).
- **Application context:** the application properties `properties/GPT_6.2_Medium/<app>.json` (memory access pattern, synchronization, …; `--app-properties` for another folder) become context columns next to the hardware features. Models with hardware inputs (`hardware`, `gaussian-process`, …) learn flag effects per property; the `no-hardware-*` models ignore the context and learn the average flag effect over the applications.
- **Scale:** performance relative to the best build of each application on the machine, so all applications count alike.
- **Which machine:** the history must contain other applications on a platform with the same name as this machine (`platform_name` of `system.json`). Every NVIDIA GPU is named `CUDA device` there, in the measurements and live (live discovery records the GPU model, e.g. `NVIDIA GeForce GTX 1660 Ti`, but the name ignores it), so a live machine matches its own measurements; with `--transfer platform` the same rule keeps them out of the history. If the name still differs, choose the machines with `--pretrain-on WORD…`; the error message lists the platforms that have other applications.
- **Options** (`active-sampling`, `evaluate --mode live`; `active-sampling/simulate_approaches.py --approach fixed-hardware` instead of `--transfer application`): `--transfer application`, `--pretrain-data` (result folders of the other applications; default: their results folders), `--pretrain-apps` (only these applications), `--app-properties`. The simulation skips targets without another application on their platform.
- **Output:** the evaluation CSVs get the columns `transfer` (`application`) and `trained_on` (e.g. `llama.cpp+milc`); `session.json` records the options.
- **Live targets:** llama.cpp, GROMACS, MILC and WarpX.

```bash
# Simulation (all pairs; resumable)
.venv/bin/python active-sampling/simulate_approaches.py --approach fixed-hardware --app warpx --steps 25 --seeds 3 \
  --output evaluation/results/cross-application/warpx/fixed-hardware
# Model selection replay (resumable): active-sampling/replay-2026-12-03-cross-application/run.sh
# Live evaluation in the container (llama.cpp on this machine, pretrained on its GROMACS and MILC runs);
# copy gromacs/ and milc/ flags.json + results into the work folder first
python -m ml.main evaluate --mode live --app llama.cpp --transfer application \
  --model gaussian-process --pretrained no-hardware --data /data/llama/results \
  --pretrain-data /data/gromacs/results /data/milc/results --workdir /data --steps 25 --output /data/live-evaluation
# Active sampling (deliverable), inside the container:
runner active-sampling --steps 25 --transfer application --pretrained no-hardware \
  --pretrain-data /data/gromacs/results /data/milc/results
```

Results in the notebook: `TRAIN_ON = "application"` reads `evaluation/results/cross-application/<app>/` (own folder: the pair names are the same as for the transfer across machines).

### New application on new hardware (`--transfer nothing-fixed`)

Train on other applications running on other platforms. The CPU-only and the CUDA runs of one machine are two platforms (as in approach 1), so a CUDA target keeps the CPU-only runs of its machine in the history. The model uses shared build flags,
application properties, and hardware features. Choose the pretrained and local models with
`--pretrained` and `--model`.

```bash
.venv/bin/python active-sampling/simulate_approaches.py --approach neither-fixed --app llama.cpp \
  --pretrained hardware --model sparse-bayes
```

For live runs without target benchmarks, pass the allowed flag values with `--space`.

## 2. Run other commands (outside the container)

### Setup

```bash
python3 -m venv .venv                    # Once
source .venv/bin/activate               # Each terminal
python -m pip install -r ml/requirements.txt
python -m pip install -r evaluation/requirements-notebook.txt   # Optional for the evaluation/*.ipynb notebooks (then select the .venv kernel)
```

### Available Commands

```bash
python -m ml.load                                                    # Inspect data
python -m ml.main train --model random-forest --app llama.cpp          # Fit + save
python -m ml.system --output system.json                            # Detect this machine's hardware (for --system; --device cpu|cuda, default: auto)
python -m ml.main predict --model random-forest --app llama.cpp --system system.json
python -m ml.main suggest --model random-forest --app llama.cpp --system system.json -n 5
python -m ml.main evaluate --mode platform --app llama.cpp --random-trials 1000 --seed 42
python -m ml.main active-sampling --steps 10 --pretrained hardware --workdir ~/dphpc-data   # Live active sampling (section 1)
python active-sampling/simulate_approaches.py --approach fixed-application --app llama.cpp   # Active sampling replayed on measured builds
```

| Command | Description | Required flags | Optional flags |
| --- | --- | --- | --- |
| `ml.load` | Print the loaded benchmark data | — | — |
| `train` | Fit one model per application and save it to `models/` | — | `--model`, `--app` (`llama.cpp` or `gromacs`; default both), `--data` (folders or ZIPs; default `llama/results/`, `gromacs/results/`) |
| `predict` | Load the saved model and output the best flags for a machine | `--system` (target machine's `system.json`) | `--model` (same as `train`), `--app`, `--search` (see below), `--space`, `--seed` |
| `suggest` | Fit fresh; list unmeasured builds worth benchmarking next (performance + uncertainty) | `--system` | `--model`, `--app`, `--data`, `-n` (count, default 5), `--search`, `--space`, `--seed` |
| `evaluate --mode platform` | Compare all models, holding out one machine at a time; needs **≥ 2 platforms** per application | — | `--app`, `--data`, `--random-trials` (random baseline repeats), `--seed` |
| `active-sampling` | Live active sampling on this machine (section 1) | `--steps` | see section 1 |

- Options/help: `python -m ml.main train --help` (likewise for other commands).

### Search space (`suggest`, `predict`)

| Flag | `suggest` | `predict` |
| --- | --- | --- |
| `--search bounded` (default) | Random unmeasured combinations + flag edits around promising builds · benchmark flag values · up to 2,000 by default | Previous winners + random combinations + flag edits around winners and top predictions · saved model’s flag values · up to 10,000 total |
| `--search preset` | every combination of flag values seen in loaded benchmarks · invalid builds and builds already measured on the target excluded · no random sampling | — |
| `--search local` | — | one- or two-flag edits around the current best build · saved model’s flag values · variable count |
| `--search exhaustive` | — | All valid measured and unmeasured combinations · saved model’s flag values |
| `--space PATH` (bounded) | Random unmeasured combinations + flag edits around promising builds · JSON flag values · same budget | Eligible previous winners + random combinations + flag edits around winners and top predictions · JSON flag values · same budget |

## 3. Choose a model

`--model` picks the model for train, predict and suggest (default hardware) and active-sampling (default gaussian-process); predict needs the same one train saved. `active-sampling/simulate_approaches.py` can take several (--model a b …) and defaults to all historical/local pairs, except that hardware local models with a `no-hardware-*` twin are skipped: the local model only sees one machine, so its hardware inputs are constant and these models give the same builds and predictions as their twin (`SINGLE_MACHINE_TWINS` in `ml/models/__init__.py`; `hardware-three-way` differs and is kept). As pretrained models they are all used. Use --model and --pretrained to restrict (or explicitly re-add) them.


| `--model` | What / why |
| --- | --- |
| `hardware` | Bayesian ridge; regularized option × hardware effects |
| `hardware-interactions` | Ridge + option pairs; interacting flags |
| `hardware-three-way` | Ridge + option-pair × hardware; machine-dependent pair effects. Uses a kernel over benchmark rows to fit without expanding three-way features |
| `random-forest` | Nonlinear trees; automatic conditional interactions |
| `catboost` | Boosted trees; native categorical settings |
| `gaussian-process` | Kernel + native uncertainty; benchmark selection |
| `kernel-ridge` | Regularized nonlinear RBF regression |
| `support-vector` | Regularized RBF regression with error tolerance |
| `small-mlp` | Small neural network; nonlinear comparison |
| `smac-forest` | Random forest with tree spread as uncertainty; active sampling |
| `bayes-pairs` | Bayesian ridge on options + all option pairs; active sampling |
| `sparse-bayes` | Sparse Bayesian regression (ARD), prunes irrelevant options; active sampling |
| `no-hardware` | Option-only ridge; test hardware features' contribution |
| `no-hardware-interactions` | Option-pair ridge without hardware inputs |
| `no-hardware-random-forest` | Option-only random forest |
| `no-hardware-catboost` | Option-only CatBoost |
| `no-hardware-gaussian-process` | Option-only Gaussian process |
| `no-hardware-kernel-ridge` | Option-only kernel ridge |
| `no-hardware-support-vector` | Option-only support vector regression |
| `no-hardware-small-mlp` | Option-only small MLP |
| `random` | Uniform valid choice; baseline, no `suggest` |

- Uncertainty (the ± and the exploration in active sampling): Bayesian predictive spread for the ridge models, `gaussian-process`, `bayes-pairs`, `sparse-bayes`; spread between trees for `smac-forest`; spread of 8 bootstrap fits for `random-forest`, `catboost`, `kernel-ridge`, `support-vector`, `small-mlp`. Tree and bootstrap spreads are rough, uncalibrated heuristics.
- Ridge models and `bayes-pairs` fit in the training row space and retain prior
  uncertainty outside it. `hardware-three-way` computes feature dot products
  directly and uses a square matrix indexed by training builds. Other ridge
  variants use a reduced SVD of their feature matrices, which can still require
  substantial memory and computation for wide interaction matrices.
- `baseline` in evaluation: best-on-average measured configuration; no CLI model.
- `no-hardware-*` baseline uses the corresponding model's estimator defaults,
  constructor overrides, and uncertainty method, learning from build options only
  (hardware is still required for build validity and hardware-determined settings)

## 4. Read results

| Command | Output | How to read it |
| --- | --- | --- |
| `active-sampling` | tokens/s (llama.cpp) or ns/day (GROMACS), with evaluation CSVs and `best.json` in the session folder | The final result is the faster of the best sampled build and the prediction measured after sampling ends |
| `evaluate --mode live`, `active-sampling/simulate_approaches.py` | Evaluation CSV files in `--output` | One row per session, round or attempt; see section 6 for the file and column definitions |
| `evaluate --mode platform` | Per held-out machine: selection score per model, `error*` | Selection score: measured performance of the picked build / that machine's best (**1.0 best**). `error*`: mean absolute prediction error (**0 best**). All models choose from the same measured builds |
| `train` | Fit quality, then option costs per machine | Fit quality is on the training data only: ridge models (`hardware`, `no-hardware`, …) print "explains X% … estimated noise ±Y%", the others "training log-space R²" plus their uncertainty method. Costs (e.g. `-12% ±3%`): predicted change from switching the best build to another value, with `(with X=Y)` when another option must change too; exact for `hardware`/`no-hardware`, approximate for the others. `random` fits no model and prints no costs |

## 5. Evaluation: Active sampling with benchmarking

### Benchmark workload selection

A llama.cpp benchmark measures two phases: reading a prompt of N tokens (**pp**N, prompt processing) and generating N tokens (**tg**N, text generation). Tokens/s depends on these sizes, so runs with different sizes are not comparable.

- **Default:** every data-loading command uses only llama.cpp **pp512/tg128** runs. This also applies to its live pretraining data. Live MILC benchmarks the lattice size and step count of its device, but pretrains on the runs of all workloads (each normalized per platform and workload), as the simulation does.
- **Live sampling** (`active-sampling`, `evaluate --mode live`) always uses pp512/tg128 and rejects other values, so the historical data matches what is benchmarked live.

```bash
.venv/bin/python active-sampling/simulate_approaches.py --approach fixed-application --app llama.cpp --prompt 512 --generate 128 \
  --model hardware random --pretrained none --steps 25 --output evaluation-pp512-tg128
```

**Filter:** a run is kept only if it has exactly one prompt-only and one generation-only phase of the requested sizes. Filtering happens before averaging and normalization, and the loader prints the included/excluded run counts per platform.

**Current data:** all data is used except the Intel i5 sweep (pp32/tg32) and the CPU-only Threadripper runs (`threadripper_cpu_*`, pp128/tg1024).

### Metrics

Whole sampling sessions are evaluated after every round: how good is the model's choice? A session is one sampling run of one policy on one target platform.

| Command | What it does |
|---|---|
| `active-sampling/simulate_approaches.py` | Replays sessions offline on the already measured builds of each platform (the *pool*), as live would run them, for one transfer approach. No building or benchmarking |
| `evaluate --mode live` | Runs one real active sampling session on this machine: build + benchmark each attempt, as in section 1. Requires exactly one `--model` and one `--pretrained` (`none` for no pretraining); `random` cannot correct a historical model |
| `evaluate --mode platform` | The former evaluation: holds out one machine at a time and compares models (section 4) |

```bash
.venv/bin/python active-sampling/simulate_approaches.py --approach fixed-application --app llama.cpp   # all policies, simulated (resumable)
```

**Options of the simulation** (`--help` for all)
- `--approach`: `fixed-application` (pretrained on the same application on the other platforms), `fixed-hardware` (other applications on the same platform), `neither-fixed` (other applications on other platforms).
- `--model`: local models (default: all except the hardware models with an identical `no-hardware-*` twin, see section 3). `--pretrained`: pretrained models (default: all plus `none`).
- `--steps`: budget of sampling attempts, at most 25 (default 25). `--initial`: startup builds (default 2).
- `--seeds`: cold-start sessions per local model (default 3). `--historical-fits N`: fits of every pretrained model per target (default 1, the live fit); fit `i` is written with seed `i`. `--jobs`: parallel sessions.
- `--output`: run folder; rerunning the same command resumes it.
- `--prompt` / `--generate` (llama.cpp), `--data`, `--app`, `--exclude-platform`. Live only (`evaluate --mode live`): `--system`, `--device`, `--workdir`, `--space`, `--pretrain-on`; GROMACS live only: `--source`, `--fftw`, `--tpr`, `--threads`.

**Policies, budget and rounds**
- **Cold start** (`pretrained = none`): the local model starts from scratch. Runs `--seeds` times, because the start builds are random.
- **Historical** (`pretrained = X`, local model shown as `corrected-<model>`): model X is fitted on the history of the approach (the target is held out), and the local model learns its error on the target. Runs once per fit (`--historical-fits`).
- **Budget:** up to 25 sampling attempts, counting startup builds and failed sampling builds. Recommendation checks run after each post-startup attempt, including the last one. A fitted model also gets a terminal check when the sampling budget ends at startup. Simulation uses the recorded pool value to score each recommendation.
- **Rounds:** `step` counts sampling attempts and indexes their prediction checks. The standalone `active-sampling` trace includes startup and numbers its first recommendation round 0.
- Malformed JSON runs are skipped with a warning.

**Evaluation CSV files.** Each row includes `application`, `platform`, `pretrained`, `model`, `seed` and `workload`.

| File | One row per | Answers | Key columns |
|---|---|---|---|
| `evaluation.final.csv` | session | What was predicted and what did the session return? | `final_build` and `final_actual_performance` describe the prediction. `final_output_build`, `final_output_measured_performance` and `final_output_source` describe the result. `benchmark_attempts` counts sampling attempts and `prediction_benchmark_attempts` counts separate live benchmarks or replay lookups |
| `evaluation.quality.csv` | round | Did the recommendation improve the output? | `recommended_build`, `recommended_predicted_performance`, `recommended_measured_performance`, `best_before_prediction_build`, `best_before_prediction_performance`, `output_build`, `output_measured_performance`, `output_source` and timing columns |
| `evaluation.sampling.csv` | sampling attempt | What happened on every sampling attempt, including startup and failures? | `attempted_build`, `attempted_measured_performance`, `attempt_status`, `best_observed_performance` and timing columns |
| `evaluation.timings.csv` | attempt reported for analysis | How did the best sampled build improve during the evaluation rounds? | Same columns as `evaluation.sampling.csv`; the evaluation command generally starts this file after startup |
| `evaluation.convergence.csv` | round | Does the recommendation still change? | `changed_from_previous`, `is_pool_best`, `same_as_final` |
| `evaluation.improvement.csv` | round | How far does the recommendation move from the first pick, and does it pay off? | `flags_changed_from_first`, `flags_changed_from_final`, `prediction_gain`, `actual_gain_from_first`, `actual_fraction_of_best` |

**Reading the columns**
- **Output:** `recommended_*` describes the predicted build and `attempted_*` describes the sampling attempt. `output_source` identifies whether the current prediction improved on the best sampled build. `best_observed_performance` in `timings.csv` tracks sampling measurements for the AUC comparison.
- **Performance:** in simulation, `*_percent_of_pool_best` compares with the best build in the pool (100 = found it). In live mode there is no pool, and `recommended_predicted_performance` is a predicted tokens/s, not a measurement.
- **Time (seconds):** `prediction_seconds` measures recommendation generation. The live benchmark totals (`attempt_total_seconds` and `prediction_measurement_seconds`) and the configure, compile and execution columns are measured on a fresh run or copied from an earlier prediction check. On reuse from a sampling attempt, the total is the lookup time and the phase columns are zero. In replay, `prediction_measurement_seconds` measures the pool lookup. `session_elapsed_seconds` tracks actual wall time through the current step.
