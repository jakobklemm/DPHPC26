# DPHPC

```sh
docker pull ghcr.io/jakobklemm/dphpc26:cpu

# optional?
docker tag ghcr.io/jakobklemm/dphpc26:cpu dphpc26:cpu

mkdir -p ~/dphpc-data
docker run --rm -v ~/dphpc-data:/data dphpc26:cpu setup --skip-train

docker run --rm -v ~/dphpc-data:/data dphpc26:cpu sweep \
  --workers 4 --prompt 32 --generate 32 --repetitions 1

docker run --rm -v ~/dphpc-data:/data dphpc26:cpu random \
  --count 50
```

## Train & active sampling

```sh
mkdir -p ~/dphpc-data/llama ~/dphpc-data/gromacs
cp llama/flags.json ~/dphpc-data/llama/
docker run --rm -v ~/dphpc-data:/data dphpc26:cpu train --model hardware
docker run --rm -v ~/dphpc-data:/data dphpc26:cpu active-sampling --steps 10
```

## Evaluate active sampling

1. **Setup** (repository root)

   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r ml/requirements.txt
   .venv/bin/python -m pip install -r evaluation/requirements-notebook.txt   # optional: analysis notebook
   ```

2. **Simulation** (all model pairs, cold starts, random baseline) on the measured builds, one transfer
   approach per run: `fixed-application` (new hardware), `fixed-hardware` (new application) or
   `neither-fixed` (both new)

   ```bash
   .venv/bin/python active-sampling/simulate_approaches.py --approach fixed-application --app llama.cpp \
     --steps 25 --initial 2 --seeds 3 --jobs 2 --output evaluation/results/llama/fixed-application
   ```

   The loader selects pp512/tg128 before averaging or normalization and prints
   included/excluded raw-run counts for each target. This excludes the Intel pp32/tg32
   runs and the CPU Threadripper pp128/tg1024 runs. Use matching workloads and model
   weights for comparisons; other workloads require separate evaluation runs.

   Rerunning the same command resumes an interrupted run; other settings need a fresh `--output`
   folder. Options and approaches: `--help` and the top of
   [simulate_approaches.py](active-sampling/simulate_approaches.py).

3. **Results**

   - `evaluation.sampling.csv` — every sampling attempt, including startup and failures.
   - `evaluation.timings.csv` — `best_observed_percent_of_pool_best` vs. random per target after startup.
   - `evaluation.quality.csv` — each prediction check and the build that would be returned at that step.
   - Cross-hardware comparisons — match model weights and workloads. [CSV definitions](ml/README.md#metrics).

   Evaluation notebooks in `evaluation/` (shared code: `evaluation/evaluation_lib.py`):
   [0-data-analysis](evaluation/0-data-analysis.ipynb) (the measured builds only: how much the build
   matters per hardware), and one per transfer approach,
   [1-fixed-application](evaluation/1-fixed-application.ipynb),
   [2-fixed-hardware](evaluation/2-fixed-hardware.ipynb) and
   [3-neither-fixed](evaluation/3-neither-fixed.ipynb). Each ranks all historical → local pairs by AUC
   (best build so far over steps 3–25), main metric the average AUC over the applications, and shows the
   top pairs, the pair grid, the spread over the targets and, for approach 1, tuning time vs. gain.
   They read `active-sampling/simulations/<approach>/<app>` (`active-sampling/simulations/run.sh`; a run in
   progress is fine). Install `evaluation/requirements-notebook.txt` (step 1), open a notebook
   and select the `.venv` kernel (VS Code: **Select Kernel** →
   **Python Environments** → `.venv`); set `DEFAULT_BUILD` once the default build is fixed.
   The previous notebooks and the 3-seed ZIP are in `archive/evaluation-2026-11-17/`.

4. **Live evaluation** (optional, inside the [prepared container](ml/README.md#1-run-active-sampling-llamacpp-and-gromacs))

   ```bash
   python -m ml.main evaluate --mode live --model gaussian-process --pretrained none \
     --data /data/llama/results --workdir /data --steps 25 --output /data/live-evaluation
   ```

   Warm start — replace `none` with a historical model. Results — `active-*` subdirectory.
   GROMACS — add `--app gromacs --data /data/gromacs/results` ([work folder](ml/README.md#gromacs)).
   New application on this machine — add `--transfer application --pretrain-data /data/<other app>/results …`: the
   pretrained model is fitted on the other applications measured here ([transfer across applications](ml/README.md#transfer-across-applications---transfer-application)).
