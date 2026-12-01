"""Image build: create the one thermalized lattice that every benchmarked binary starts from."""
import os, subprocess
from pathlib import Path
# Docker image paths by default; outside the image set MILC_SRC / MILC_DATA.
src, build, data = os.environ.get("MILC_SRC", "/opt/src/milc"), "/tmp/ref", Path(os.environ.get("MILC_DATA", "/opt/data"))
data.mkdir(parents=True, exist_ok=True)
subprocess.run(["cmake", "-G", "Ninja", "-S", src, "-B", build, "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++",
                "-DCMAKE_C_FLAGS=-O2 -march=x86-64", "-DSUBDIR=ks_imp_rhmc", "-DOMP=OFF"], check=True)
subprocess.run(["cmake", "--build", build, "--target", "su3_rhmd_hisq"], check=True)
text = (Path(__file__).resolve().parent / "inputs_bench.template").read_text().replace("/opt/src/milc", src)
for a, b in {"@WARMS@": "3", "@STEPS@": "8", "@LOAD@": "fresh", "@SAVE@": f"save_serial {data}/lattice.l8888"}.items():
    text = text.replace(a, b)
Path("/tmp/gen.in").write_text(text)
out = subprocess.run([f"{build}/ks_imp_rhmc/su3_rhmd_hisq", "/tmp/gen.in"], capture_output=True, text=True, check=True).stdout
assert "RUNNING COMPLETED" in out and (data / "lattice.l8888").stat().st_size > 1_000_000, out[-2000:]
