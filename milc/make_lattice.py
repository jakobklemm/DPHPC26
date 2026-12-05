"""Create the one thermalized lattice that every benchmarked binary starts from."""
import argparse
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--size", type=int, choices=(8, 16), default=8, help="length of each lattice dimension")
size = parser.parse_args().size

# Docker image paths by default; outside the image set MILC_SRC / MILC_DATA.
src = Path(os.environ.get("MILC_SRC", "/opt/src/milc")).resolve()
data = Path(os.environ.get("MILC_DATA", "/opt/data")).resolve()
data.mkdir(parents=True, exist_ok=True)
flags = "-O2 -march=x86-64" if platform.machine().lower() in {"x86_64", "amd64"} else "-O2"
with tempfile.TemporaryDirectory(prefix=".lattice-", dir=data) as temporary:
    work = Path(temporary)
    build = work / "build"
    subprocess.run(["cmake", "-G", "Ninja", "-S", src, "-B", build, "-DCMAKE_C_COMPILER=clang",
                    "-DCMAKE_CXX_COMPILER=clang++", f"-DCMAKE_C_FLAGS={flags}",
                    "-DSUBDIR=ks_imp_rhmc", "-DOMP=OFF"], check=True)
    subprocess.run(["cmake", "--build", build, "--target", "su3_rhmd_hisq"], check=True)
    text = (Path(__file__).resolve().parent / "inputs_bench.template").read_text().replace("/opt/src/milc", str(src))
    text = re.sub(r"^(n[xyzt]) 8$", rf"\g<1> {size}", text, flags=re.M)
    lattice = work / ("lattice.l" + str(size) * 4)
    for key, value in {"@WARMS@": "3", "@STEPS@": "8", "@LOAD@": "fresh",
                       "@SAVE@": f"save_serial {lattice.name}"}.items():
        text = text.replace(key, value)
    (work / "gen.in").write_text(text)
    run = subprocess.run([build / "ks_imp_rhmc/su3_rhmd_hisq", "gen.in"], cwd=work,
                         capture_output=True, text=True)
    if (run.returncode or "RUNNING COMPLETED" not in run.stdout
            or not lattice.is_file() or lattice.stat().st_size <= 1_000_000):
        raise RuntimeError(run.stdout[-2000:] + run.stderr[-2000:])
    lattice.replace(data / lattice.name)
