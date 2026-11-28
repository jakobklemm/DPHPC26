# MILC GPU campaign: instructions for an agent running it for a teammate

You are helping a DPHPC team member run **one MILC + QUDA GPU campaign on the student cluster from their own
account**. The code and toolchain belong to tlemagnan (Théotime), who also collects and analyses the results.
Your job: submit, keep it running until done, report. Not: change the benchmark. Background: `README.md` next to this file.

## Facts

- Cluster: D-INFK student cluster, login `student-cluster.inf.ethz.ch` (the user's own ETH login; never use
  anyone else's credentials). SLURM, max 24 h per job, 1 running job per user per account.
- Account `dphpc` (200 GPU-h per student). GPU type = the one the user was assigned: `2080ti`, `5060ti` or `gb10`.
- Everything shared is read-only in `/scratch/users/tlemagnan/milc-campaign/` (scripts in `milc/`, these docs in
  `milc/student-cluster/`). Everything the campaign writes is in `/scratch/users/$USER/milc-gpu/{logs,results}`.
- One campaign = 120 measurements: sweep (~40: baseline + each option alone), then random (~80), then 2 baseline
  repeats. Each configuration builds QUDA + MILC from scratch and runs the benchmark (1 warmup + 3 runs).

| GPU | per configuration (measured) | whole campaign | jobs of 24 h | GPU-h needed |
|---|---|---|---|---|
| 2080ti | ~15 min (QUDA build 12 min on 4 CPUs) | ~32 h | 2 | ~40 |
| 5060ti | ~26 min (QUDA build 23 min on 3 CPUs) | ~55 h | 3 | ~60 |
| gb10 | ~5 min (QUDA build 2 min on 20 CPUs) | ~11 h | 1 | ~15 |

A few configurations take much longer (e.g. `cuda:-fno-inline-functions`: ~1 h builds); the totals include that.

## Do

1. Check budget: `limits` -> `dphpc` hours left must be above "GPU-h needed". If not, stop and tell the user.
2. Submit (once): `bash /scratch/users/tlemagnan/milc-campaign/milc/student-cluster/submit_milc.sh <gpu>`
   (queues the chained 24 h jobs from the table; each resumes where the previous stopped).
3. Check: `bash /scratch/users/tlemagnan/milc-campaign/milc/student-cluster/status_milc.sh`
   (jobs, progress per step, failed configurations with their error, newest log lines, budget).
4. If no job is queued or running and the log has no final `done` line, resume with one more job:
   `bash .../submit_milc.sh <gpu> 120 1`. Resuming is always safe: finished configurations are skipped.
5. Done = newest log ends with `done`, `<gpu>-gpu-baseline` has 2 runs. Tell the user to send tlemagnan their
   username; tlemagnan copies `/scratch/users/$USER/milc-gpu/results/` with the tlemagnan account (the folder is readable for others).

## Normal

- Some configurations fail (status `failed`, error in `status_milc.sh`): option combinations that do not build or
  crash in QUDA. They are recorded and skipped; that is a result, not a problem.
- First minutes of a job: node boots (`CONFIGURING`), a 500 MB source cache is copied to `/tmp`.
- Times per trajectory around 9-50 s; plaquette about 1.99; CG iterations about 2400-2700.

## Stop and ask tlemagnan (via the user) instead of fixing

- The first configuration (sweep entry 1 = baseline) fails, or more than ~25% fail, or the same error repeats.
- `Permission denied` / `No such file` under `/scratch/users/tlemagnan`, `module` errors, `this node has no <GPU>`.
- `Run settings changed` or `Execution N differs`: the shared scripts changed under a running campaign.
- Budget would run out before the campaign ends.

## Never

- Edit, copy-and-modify or "fix" the shared scripts, catalogs (`flags-*.json`), seed or arguments: results must stay
  comparable across GPUs and accounts. Do not run the scripts from a private copy.
- Delete or move `/scratch/users/$USER/milc-gpu` (scratch is wiped when cluster access ends; tlemagnan copies first).
- Use another person's login, SSH key or account, or submit to an account other than `dphpc`.
- Push to the team repository (github.com/jakobklemm/DPHPC26): results go in through tlemagnan.

## Report to the user

GPU, job ids, state, `N recorded / M completed / K failed` per step, GPU-h left, anything from "Stop and ask".
