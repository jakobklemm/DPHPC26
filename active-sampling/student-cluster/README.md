# Active Sampling on the ETH Student Cluster (`llama.cpp` CUDA)

This folder runs `llama.cpp` CUDA active sampling via Slurm batch jobs on the D-INFK Student Cluster (`ssh cluster`).

The workflow has two commands:
1. **One-time setup** (`setup_cluster.sh` on the headnode, 0 GPU hours): creates `venv-x86_64` and `venv-aarch64`, and trains the pretrained models on `llama/results/` for each target GPU and architecture into `/scratch/users/$USER/active-sampling/weights/<device>/<pretrained>/pretrained-<pretrained>.joblib`.
2. **Submit** (`submit.sh`): submits the Slurm job with explicit `--device`, `--pretrained`, and `--model` (no defaults), using the trained weights on `/scratch` and the shared GGUF model at `/scratch/users/jklemm/qwen2.5-3b-instruct-q4_k_m.gguf`.

Clang 22.1.8, CMake 3.31.6, and Ninja 1.13.2 are reused from `/scratch/users/tlemagnan/`, paired with the cluster `cuda/12.8` (`x86_64`) or `cuda/13.1` (`aarch64`/GB10) modules. Slurm jobs install **no external dependencies** at runtime.

## Supported CUDA Devices

| `--device` | GPU | Arch | CUDA module | CPUs / GPU | Excluded from pretraining |
|---|---|---|---|---|---|
| `1080ti` | GTX 1080 Ti (`sm_61`) | `x86_64` | `cuda/12.8` | 2 | `1080ti` |
| `2080ti` | RTX 2080 Ti (`sm_75`) | `x86_64` | `cuda/12.8` | 4 | `2080ti` |
| `5060ti` | RTX 5060 Ti (`sm_120`) | `x86_64` | `cuda/12.8` | 3 | `5060ti` |
| `gb10` | NVIDIA GB10 (`sm_121`) | `aarch64` | `cuda/13.1` | 20 | `gb10` |

## 1. One-Time Setup (Headnode, 0 GPU Hours)

Clone this repository onto `/scratch/users/$USER/dphpc26` on the cluster and run `setup_cluster.sh`:

```bash
ssh cluster
cd /scratch/users/$USER
git clone <your-repo-url> dphpc26
cd dphpc26

./active-sampling/student-cluster/setup_cluster.sh --pretrained hardware
```

`setup_cluster.sh` prepares:
- `/scratch/users/$USER/active-sampling/venv-x86_64` and `/scratch/users/$USER/active-sampling/venv-aarch64` (with matching pinned package versions)
- `/scratch/users/$USER/active-sampling/weights/<device>/<pretrained>/` (`config.json`, `space.json`, `pretrained-<pretrained>.joblib`)

Slurm jobs reference the shared GGUF at `/scratch/users/jklemm/qwen2.5-3b-instruct-q4_k_m.gguf` directly.

Pass `--with-catboost` if you plan to run `catboost` or `no-hardware-catboost`.

## 2. Submit a Slurm Job

All three arguments (`--device`, `--pretrained`, `--model`) are required with no defaults:

```bash
# Submit a 25-step job:
./active-sampling/student-cluster/submit.sh \
  --device 5060ti \
  --pretrained hardware \
  --model sparse-bayes

# Preview the sbatch command without submitting:
./active-sampling/student-cluster/submit.sh \
  --device 5060ti \
  --pretrained hardware \
  --model sparse-bayes \
  --dry-run
```

Monitor and inspect outputs:
- Queue status: `squeue -u $USER`
- Live log: `tail -f /scratch/users/$USER/active-sampling/logs/active-sampling-<device>-<pretrained>-<model>-<jobid>.out`
- Results: `/scratch/users/$USER/active-sampling/results/<device>/<pretrained>__<model>/active-*/` (plus `gp-warnings-<jobid>.log`)

## Notes & Pitfalls

- **Shared-node thread count (`LLAMA_THREADS`)**: Shared GPU nodes (`1080ti`, `2080ti`, `5060ti`) allocate 2–4 CPU cores out of 20–36 on the host. `active_sampling.sbatch` exports `LLAMA_THREADS=$(nproc)` so `ml/live_llama.py` passes `-t $(nproc)` to `llama-bench` and avoids `GGML_OPENMP=OFF` busy-wait contention.
- **GB10 memory cache**: On `gb10`, `active_sampling.sbatch` runs `/usr/bin/drop-caches` before building/benchmarking so buffer cache does not restrict unified VRAM.
- **Account override**: Use `--account dphpc_4gpu` (for `submit.sh`) or `ACCOUNT=dphpc_4gpu` if needed (e.g. when using the `dphpc_4gpu` allocation).
