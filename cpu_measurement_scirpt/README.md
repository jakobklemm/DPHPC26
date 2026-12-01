```sh
cd /path/to/DPHPC26
APP=milc                           # or APP=gromacs

# Start a sweep only
sh cpu_measurement_scirpt/run.sh --app "$APP" --mode sweep

# Start random measurements only (default: 50 samples)
sh cpu_measurement_scirpt/run.sh --app "$APP" --mode random

# Start random measurements only with 150 samples
sh cpu_measurement_scirpt/run.sh --app "$APP" --mode random --count 150

# Start both sweep and random (default: 50 random samples)
sh cpu_measurement_scirpt/run.sh --app "$APP" --mode both

# Start both sweep and random with 150 random samples
sh cpu_measurement_scirpt/run.sh --app "$APP" --mode both --count 150

# Stop after the active configuration finishes (run in another terminal)
sh cpu_measurement_scirpt/run.sh --app milc --stop  # or --app gromacs

# Resume by repeating the start command with --resume
sh cpu_measurement_scirpt/run.sh --app "$APP" --mode both --count 150 --resume
```
