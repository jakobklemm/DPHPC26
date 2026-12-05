# Fixed-hardware live sampling

For Jakob’s Threadripper 1950X and GTX 1660 Ti. Choose the target with
`--app llama.cpp`, `gromacs`, `milc`, or `warpx`. The sampler trains on
the other apps measured on Jakob’s GPU. Target records supply flag values only.

## Prepare and run

From the repo root, install [ML requirements](../requirements.txt) in `.venv`.
Preparation can run on any machine. Run on Jakob’s machine with the same checkout
and Python dependencies, plus the [CUDA toolchain and app inputs](../README.md#1-run-active-sampling).

```bash
WORK="$HOME/dphpc-data"
SAMPLER="$WORK/samplers/fixed-hardware-milc"

.venv/bin/python -m ml.fixed_hardware.live_jakob_gpu prepare --app milc --output "$SAMPLER"
.venv/bin/python -m ml.fixed_hardware.live_jakob_gpu run --sampler "$SAMPLER" --workdir "$WORK"
```

Copy the sampler directory to Jakob’s machine if you prepared it elsewhere.

- **Training** defaults to `--pretrained hardware --model gaussian-process`. Use `--pretrain-apps` to restrict the training apps or `--pretrained none` for a cold start.
- **Flag space** comes from the target’s benchmark records by default. Use `prepare --space path/to/space.json` to supply it directly.
- **Results** land in `$WORK/fixed-hardware/<app>/active-*/` with `best.json` and evaluation CSVs. The default budget is 25 sampling attempts. See `run --help` for overrides.
