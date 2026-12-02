# Excluded: Vulkan runs (AMD Ryzen 7 5800X + Vulkan device)

These runs are not in `llama/results/`, so the loader (`ml.load`, default data folder) does not read
them. They are left out of training, replays and live sessions on purpose: the project uses CPU
and CUDA builds only.

To use them anyway, pass the folders with `--data`.
