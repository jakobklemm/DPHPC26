#!/bin/bash
#SBATCH --job-name=milc-gb10-test
#SBATCH --account=dphpc
#SBATCH --gpus=gb10:1
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/tlemagnan/milc-campaign/jobs/logs/%x-%j.out
# MILC + QUDA on one GB10 (sm_121, 20 ARM cores): does the clang 22 + CUDA 13.1 build work, do GPU flags
# change the GPU code, and how long does one configuration take? Builds (each from scratch):
#   A baseline (QUDA arch defaults for sm_121: FPMP_FLOATFLOAT ON, DSLASH_DOUBLE_STORE ON)   16^4
#   A again on 24^4 (reuses A's QUDA, sizing only)
#   B cuda:-fno-inline-functions                                                                16^4
#   C QUDA_FPMP_FLOATFLOAT=OFF (IEEE double on a low-FP64 GPU)                                  16^4
# Benchmark as on the 1080 Ti: su3_rhmd_hisq, 1 trajectory of 10 MD steps, 1 warmup (QUDA tuning) + 3 runs.
set -o pipefail
M=/scratch/users/tlemagnan/milc-campaign
source $M/env-milc-gb10.sh
R=$M/results/gb10-gpu-test; mkdir -p $R
BUILD=/tmp/tlemagnan-milcgb10-test/build; mkdir -p $BUILD; trap "rm -rf $(dirname $BUILD)" EXIT
echo "node $(hostname), $(nproc) CPUs, start $(date)"; lscpu | grep -E "Model name|^CPU\(s\)"
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader
clang++ --version | head -1; cmake --version | head -1; ninja --version; nvcc --version | tail -1
cd $M/milc
SYS=$R/host-system-cuda-121.json
python3 - $SYS <<'PY'
import json, subprocess, sys
lscpu = subprocess.check_output(["lscpu"], text=True)
get = lambda k: next((l.partition(":")[2].strip() for l in lscpu.splitlines() if l.startswith(k)), "")
flags = sorted(open("/proc/cpuinfo").read().split("Features")[1].split("\n")[0].partition(":")[2].split())
name, cap, driver, mem = [x.strip() for x in subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"],
    text=True).splitlines()[0].split(",")]
json.dump({"CPU Info": {"Architecture": "aarch64", "Model Name": get("Model name"), "Flags": flags},
           "Compilers": {"c": {"clang": "installed"}, "cxx": {"clang++": "installed"}},
           "GPU Backends": {"Cuda": {"version": "enabled"}},
           "Accelerators": {"Accelerators": {"nvidia": [{"gpu": "CUDA device", "compute_cap": float(cap)}]}},
           "GPU": {"name": name, "driver": driver, "memory": mem}}, open(sys.argv[1], "w"), indent=2)
PY
# Baseline = first catalog values, with ARM changes: no x86 -march (compiler default), sm_121, QUDA's sm_121 defaults.
CFG=$(python3 - <<'PY'
import json
c = json.load(open("flags-1080ti-clang.json"))
cmake = {n: v[0] for n, v in {**c["device"]["CUDA"], **c["cpu"]}.items()}
flags = {n: v[0] for n, v in c["compiler"].items() if n != "-march"}
# QUDA_VECTORIZE_SINGLE (default ON for sm_100+) uses __ffma2_rn & co., declared only in CUDA's
# crt/sm_100_rt.h, which clang's CUDA wrapper does not include -> "use of undeclared identifier" (job 6571).
quda = {n: v[0] for n, v in c["quda"].items()} | {"QUDA_GPU_ARCH": "sm_121", "QUDA_FPMP_FLOATFLOAT": "ON",
                                                  "QUDA_DSLASH_DOUBLE_STORE": "ON", "QUDA_VECTORIZE_SINGLE": "OFF"}
cuda = {n: v[0] for n, v in c["cuda_compiler"].items()}
A = {"device": "cuda", "compiler": "clang++", "cmake": cmake, "compiler_flags": flags, "quda": quda, "cuda_flags": cuda}
B = json.loads(json.dumps(A)); B["cuda_flags"]["cuda:-finline-functions"] = "-fno-inline-functions"
C = json.loads(json.dumps(A)); C["quda"]["QUDA_FPMP_FLOATFLOAT"] = "OFF"
print(json.dumps([A, B, C]))
PY
)
cfg() { python3 -c "import json,sys; print(json.dumps(json.loads(sys.argv[1])[$1]))" "$CFG"; }
run() {  # <label> <config index> <lattice>
    echo "=== $1 $(date)"
    python3 milc_gpu_bench-profile.py --build-dir $BUILD --results-dir $R --system-info $SYS --config "$(cfg $2)" \
        --arch sm_121 --lattice $3 --workers 20 --threads 10 --steps 10 --warmup 1 --repetitions 3 2>&1 | tail -3
}
run A 0 16
if ! grep -q completed $(ls -d $R/2026*/ | tail -1)build.json; then
    # CUDA 13.1 headers vs clang 22 (seen with GROMACS): disable CCCL's FP4/6/8 support, then retry.
    grep -m5 -E "error:" $(ls -d $R/2026*/ | tail -1)build.log
    export QUDA_CUDA_EXTRA="-DCCCL_DISABLE_NVFP4_SUPPORT -DCCCL_DISABLE_NVFP6_SUPPORT -DCCCL_DISABLE_NVFP8_SUPPORT"
    echo "retry with QUDA_CUDA_EXTRA=$QUDA_CUDA_EXTRA"; run A-retry 0 16
fi
QUDA_REUSE=1 run A-24 0 24
run B 1 16
run C 2 16
echo "=== summary $(date)"
python3 - $R <<'PY'
import json, subprocess, sys
from pathlib import Path
fat = {}
for d in sorted(Path(sys.argv[1]).glob("2026*")):
    b = json.loads((d / "build.json").read_text())
    q = b.get("quda", {})
    line = (f"{d.name} {b.get('status')} quda_build={q.get('build_time_seconds')}s reused={q.get('reused')} "
            f"milc_build={b.get('build_time_seconds')}s {b.get('lattice')} cuda={' '.join(b.get('cuda_flags', []))} "
            f"FPMP={b.get('quda_options', {}).get('QUDA_FPMP_FLOATFLOAT')}")
    if (d / "benchmark.json").exists():
        r = json.loads((d / "benchmark.json").read_text())[0]
        line += (f" traj={r['avg_trajectory_seconds']:.3f}s sd={r['stddev_trajectory_seconds']:.4f} "
                 f"warmup={r['warmup_trajectory_seconds']} cg={r['cg_iterations'][0]} plaq={r['plaquettes'][0]}")
    print(line)
    lib = Path(q.get("install", "/none")) / "lib" / "libquda.so"
    if lib.exists() and not q.get("reused"):
        out = Path("/tmp/tlemagnan-milcgb10-test/fat")
        subprocess.run(["llvm-objcopy", "--dump-section", f".nv_fatbin={out}", str(lib), "/dev/null"], check=False)
        if out.exists():
            fat[d.name] = subprocess.check_output(["md5sum", str(out)], text=True).split()[0]
            print(f"   GPU code (.nv_fatbin) {out.stat().st_size} bytes md5 {fat[d.name][:12]}")
print("distinct GPU code:", len(set(fat.values())), "of", len(fat), "fresh QUDA builds")
PY
echo "done $(date)"
