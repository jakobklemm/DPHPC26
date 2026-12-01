# GROMACS GPU campaign: instructions for an agent running it for a teammate

You are helping a DPHPC team member run **one GROMACS clang-CUDA GPU campaign on the student cluster's RTX 2080 Ti
from their own account**. The code and toolchain belong to tlemagnan (Théotime), who also collects and analyses the
results. Your job: submit, keep it running until done, report. Not: change the benchmark. Background: `README.md`.

## Facts

- Cluster: D-INFK student cluster, login `student-cluster.inf.ethz.ch` (the user's own ETH login; never use
  anyone else's credentials). SLURM, max 24 h per job, 1 running job per user per account.
- Account `dphpc` (200 GPU-h per student). GPU type: `2080ti`.
- Everything shared is read-only in `/scratch/users/tlemagnan/` (scripts in `gromacs-shared/`). Everything the
  campaign writes is in `/scratch/users/$USER/gromacs-gpu/{logs,results}`.
- One campaign ≈ 116 measurements: sweep (~34: baseline + each option alone), random 80, 2 baseline repeats.
  Each configuration builds GROMACS from scratch (~6.5 min on the job's 4 CPUs) and runs mdrun 4 times.
- Expected (smoke test 2026-12-01: build 380 s, baseline 206.6 ns/day, 9 min in total): **~9-10 min per
  configuration, ~20 h in total, ~25 GPU-h** (2 jobs of 24 h queued; the second one only runs what is left or ends
  at once). A few configurations take longer (e.g. `cuda:-fno-inline-functions`).

## Do

1. Check budget: `limits` -> `dphpc` hours left must be above ~30. If not, stop and tell the user.
2. Submit (once): `bash /scratch/users/tlemagnan/gromacs-shared/student-cluster/submit_gromacs.sh 2080ti`
   (queues 2 chained 24 h jobs; the second resumes where the first stopped).
3. Check: `bash /scratch/users/tlemagnan/gromacs-shared/student-cluster/status_gromacs.sh`
   (jobs, progress per step, failed configurations with their error, newest log lines, budget).
4. If no job is queued or running and the newest log has no final `done` line, resume with one more job:
   `bash .../submit_gromacs.sh 2080ti 80 1`. Resuming is always safe: finished configurations are skipped.
5. Done = newest log ends with `done`, `2080ti-clang-baseline` has 2 runs. Tell the user to send tlemagnan their
   username; tlemagnan copies `/scratch/users/$USER/gromacs-gpu/results/` (the folder is readable for others).

## Normal

- Some configurations may fail (status `failed`): option combinations that do not build or run. They are recorded
  and not retried; that is a result, not a problem.
- First minutes of a job: node boots (`CONFIGURING`). Build output lines (`[ 42%] Building ...`) are not in the log
  on purpose; one `Execution N/M` line per configuration.
- Speed around 150-250 ns/day for most configurations (baseline ~205) (much lower for e.g. `GMX_SIMD=None` or `-O1`).

## Stop and ask tlemagnan (via the user) instead of fixing

- The first configuration (sweep entry 1 = baseline) fails, or more than ~25% fail, or the same error repeats.
- `Permission denied` / `No such file` under `/scratch/users/tlemagnan`, `module` errors, `this node has no RTX 2080 Ti`.
- `Run settings changed` or `Execution N differs`: the shared scripts changed under a running campaign.
- Budget would run out before the campaign ends.

## Never

- Edit, copy-and-modify or "fix" the shared scripts, catalogs (`flags-*.json`), seed or arguments: results must stay
  comparable with the 5060 Ti and GB10 runs. Do not run the scripts from a private copy.
- Delete or move `/scratch/users/$USER/gromacs-gpu` (scratch is wiped when cluster access ends; tlemagnan copies first).
- Use another person's login, SSH key or account, or submit to an account other than `dphpc`.
- Push to the team repository (github.com/jakobklemm/DPHPC26): results go in through tlemagnan.

## Report to the user

GPU, job ids, state, `N recorded / M completed / K failed` per step, GPU-h left, anything from "Stop and ask".
