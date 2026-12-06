# Active Sampling on the ETH Student Cluster (`llama.cpp` CUDA)

This folder replaces the Docker-based CUDA active-sampling workflow (`docker/llama.cpp.cuda.Dockerfile` + `docker/sample.py`) with Slurm batch jobs for the D-INFK Student Cluster (`ssh cluster`).

The Slurm job installs **no external dependencies** at runtime:
- Python ML dependencies live in prebuilt user virtual environments created once on the login node (`setup_cluster.sh`, 0 GPU hours).
- Clang 22.1.8, CMake 3.31.6, and Ninja 1.13.2 are reused from `/scratch/users/tlemagnan/`, paired with the cluster `cuda/12.8` (x86_64) or `cuda/13.1` (aarch64/GB10) modules.
- The Slurm job downloads the pretrained weights bundle and GGUF model from your public no-auth S3 share via `curl`, clones `llama.cpp` at the pinned commit (`922f53ed33365630999867c218fefef9a3d9fd22`), applies `llama/clang-cuda.patch`, and runs 25 active-sampling steps on node-local `/tmp`.

## Supported CUDA Devices

| `--device` | GPU | Arch | CUDA module | CPUs / GPU | Recommended `--exclude` |
|---|---|---|---|---|---|
| `1080ti` | GTX 1080 Ti (`sm_61`) | `x86_64` | `cuda/12.8` | 2 | `1080ti` |
| `2080ti` | RTX 2080 Ti (`sm_75`) | `x86_64` | `cuda/12.8` | 4 | `2080ti` |
| `5060ti` | RTX 5060 Ti (`sm_120`) | `x86_64` | `cuda/12.8` | 3 | `5060ti` |
| `gb10` | NVIDIA GB10 (`sm_121`) | `aarch64` | `cuda/13.1` | 20 | `gb10` |

## 1. Train Locally With One Hardware Excluded

Run `train_local.py` on your local machine to fit the pretrained model on `llama/results/` excluding one target hardware, and package `config.json`, `space.json`, and `pretrained.joblib` into a single `.tar.gz` archive:

```bash
# Example: exclude 5060ti runs and target amd64
python3 active-sampling/student-cluster/train_local.py --device 5060ti

# Example: exclude gb10 runs and target arm64
python3 active-sampling/student-cluster/train_local.py --device gb10

# Or specify an explicit regex / output path
python3 active-sampling/student-cluster/train_local.py \
  --exclude "5060ti" --arch amd64 --output dist/llama-weights-5060ti.tar.gz
```

The script prints which platforms were included vs. excluded, the package versions used during training (`numpy`, `pandas`, `scikit-learn`, `joblib`), and the output archive's SHA-256.

## 2. Upload Weights Bundle and GGUF to S3 (No-Auth Public Download)

Upload both files to your public S3 bucket so `curl` can download them directly without credentials:
1. The single `.tar.gz` weights bundle produced by `train_local.py` (e.g. `llama-weights-5060ti.tar.gz`)
2. `qwen2.5-3b-instruct-q4_k_m.gguf` (from Hugging Face `Qwen/Qwen2.5-3B-Instruct-GGUF`)

## 3. One-Time Cluster Environment Setup (Login Node, 0 GPU Hours)

Clone this repository onto `/scratch/users/$USER/dphpc26` on the cluster and create the Python virtual environments once on the login node:

```bash
ssh cluster
cd /scratch/users/$USER
git clone <your-repo-url> dphpc26
cd dphpc26

# Recommended: download the weights bundle first and pin matching Python package versions
curl -fsSL -o /tmp/weights.tar.gz "https://<s3-bucket>/llama-weights-5060ti.tar.gz"
./active-sampling/student-cluster/setup_cluster.sh --versions-from /tmp/weights.tar.gz
```

`setup_cluster.sh` prepares both `/scratch/users/$USER/active-sampling/venv-x86_64` and `/scratch/users/$USER/active-sampling/venv-aarch64` (by cross-downloading `manylinux_*_aarch64` wheels on the login node, so GB10 setup uses 0 GPU hours).

## 4. Submit the 25-Step Slurm Job

Use `submit.sh` (or `sbatch` directly) with the target CUDA device parameter. Pass `--model <name>` to override the local online active-sampling model from `config.json` (default: `gaussian-process`; `catboost` / `no-hardware-catboost` require `setup_cluster.sh --with-catboost`):

```bash
# Preview the sbatch command without submitting:
./active-sampling/student-cluster/submit.sh \
  --device 5060ti \
  --model sparse-bayes \
  --weights-url "https://dphpc.cdn.jeykey.net/llama-weights-5060ti.tar.gz" \
  --gguf-url "https://dphpc.cdn.jeykey.net/qwen2.5-3b-instruct-q4_k_m.gguf" \
  --dry-run

# Submit the job:
./active-sampling/student-cluster/submit.sh \
  --device 5060ti \
  --model sparse-bayes \
  --weights-url "https://dphpc.cdn.jeykey.net/llama-weights-5060ti.tar.gz" \
  --gguf-url "https://dphpc.cdn.jeykey.net/qwen2.5-3b-instruct-q4_k_m.gguf"
```

Equivalent direct `sbatch` invocation (optional 4th argument or `MODEL=...` env var overrides the local online model):

```bash
sbatch --account=dphpc --gpus=5060ti:1 --time=24:00:00 \
  --output=/scratch/users/$USER/active-sampling/logs/active-sampling-5060ti-%j.out \
  active-sampling/student-cluster/active_sampling.sbatch \
  5060ti \
  "https://<s3-bucket>/llama-weights-5060ti.tar.gz" \
  "https://<s3-bucket>/qwen2.5-3b-instruct-q4_k_m.gguf" \
  sparse-bayes
```

Monitor and inspect outputs:
- Queue status: `squeue -u $USER`
- Live log: `tail -f /scratch/users/$USER/active-sampling/logs/active-sampling-<device>-<jobid>.out`
- Results: `/scratch/users/$USER/active-sampling/results/<device>/active-*/` (plus `gp-warnings-<jobid>.log`)

## Notes & Pitfalls

- **Version matching (`--versions-from`)**: `joblib.load` on `pretrained.joblib` expects compatible `scikit-learn` / `numpy` / `pandas` versions between the local training machine and the cluster venv. Passing `--versions-from` to `setup_cluster.sh` pins the exact versions recorded in `config.json`.
- **Shared-node thread count (`LLAMA_THREADS`)**: Shared GPU nodes (`1080ti`, `2080ti`, `5060ti`) allocate 2–4 CPU cores out of 20–36 on the host. `active_sampling.sbatch` exports `LLAMA_THREADS=$(nproc)` so `ml/live_llama.py` passes `-t $(nproc)` to `llama-bench` and avoids `GGML_OPENMP=OFF` busy-wait contention.
- **GB10 memory cache**: On `gb10`, `active_sampling.sbatch` runs `/usr/bin/drop-caches` before building/benchmarking so buffer cache does not restrict unified VRAM.
- **Account override**: Use `--account dphpc_4gpu` (for `submit.sh`) or `ACCOUNT=dphpc_4gpu` if needed (e.g. when using the `dphpc_4gpu` allocation).
