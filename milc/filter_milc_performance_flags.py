"""Filter the MILC flag catalog for this CPU. The FIRST value of each option is its baseline."""

import platform
import shutil
import subprocess

AVX512 = {"avx512f", "avx512cd", "avx512vl", "avx512dq", "avx512bw"}
V2 = {"pni", "ssse3", "sse4_1", "sse4_2", "popcnt", "cx16", "lahf_lm"}
V3 = V2 | {"avx", "avx2", "fma", "f16c", "bmi1", "bmi2", "movbe", "xsave"}
NEEDS = {"-march=x86-64-v2": V2, "-march=x86-64-v3": V3, "-march=x86-64-v4": V3 | AVX512,
         "-mprefer-vector-width=256": {"avx"}, "-mprefer-vector-width=512": {"avx512f"}}

# -mcpu values that make clang emit instructions not every ARM CPU has (SVE on Neoverse V2 /
# Cortex-X925, RCpc loads on Neoverse N1): only offered when the host has them, else SIGILL
# (e.g. Apple M1 has no SVE). Same gating as the GROMACS and llama.cpp ARM runs.
MCPU_NEEDS = {"-mcpu=neoverse-n1": {"asimddp", "asimdhp", "lrcpc"},
              "-mcpu=neoverse-v2": {"sve", "sve2", "i8mm", "bf16"},
              "-mcpu=cortex-x925": {"sve", "sve2", "i8mm", "bf16"}}
X86 = {"x86_64", "amd64"}
ARM = {"arm64", "aarch64"}
# Compiler groups for one architecture only: x86 has -march/-mprefer-vector-width, ARM has -mcpu.
GROUP_ARCH = {"-march": X86, "-mprefer-vector-width": X86, "-mcpu": ARM}
# x86 SSE assembly (sse/, sse2/ inline_sse.h): only on x86; elsewhere the option stays at OFF.
X86_ONLY_CMAKE = {"INLINE_SSE": {"ON"}, "INLINE_SSE_GLOBAL": {"ON"}}
# macOS reports CPU features through sysctl hw.optional.*; map them to the Linux /proc/cpuinfo
# names that lscpu prints on ARM Linux hosts (GB10).
DARWIN_FEATURES = {
    "neon": ("fp", "asimd"), "arm.FEAT_FP16": ("fphp", "asimdhp"), "arm.FEAT_DotProd": ("asimddp",),
    "arm.FEAT_I8MM": ("i8mm",), "arm.FEAT_BF16": ("bf16",), "arm.FEAT_FHM": ("asimdfhm",),
    "arm.FEAT_RDM": ("asimdrdm",), "arm.FEAT_LSE": ("atomics",), "arm.FEAT_LRCPC": ("lrcpc",),
    "arm.FEAT_CRC32": ("crc32",), "arm.FEAT_AES": ("aes",), "arm.FEAT_SHA256": ("sha2",),
    "arm.FEAT_SHA3": ("sha3",), "arm.FEAT_SME": ("sme",), "arm.FEAT_SME2": ("sme2",),
}

# Combinations in which one setting cannot reach the binary, so two labels would mean one build.
INERT = [
    # Without AVX every vector is 128-bit already (verified: identical object code).
    *({"-mprefer-vector-width": f"-mprefer-vector-width={w}", "-march": m}
      for w in (128, 256) for m in ("-march=x86-64", "-march=x86-64-v2")),
    # 256 bits is already the AVX2 default (verified: identical object code).
    {"-mprefer-vector-width": "-mprefer-vector-width=256", "-march": "-march=x86-64-v3"},
]
# The same holds for -march=native on a CPU without AVX-512.
INERT_NO_AVX512 = [{"-mprefer-vector-width": "-mprefer-vector-width=256", "-march": "-march=native"}]
# Values that cannot change the code at the pinned commit (verified: identical object code).
NO_EFFECT = {
    # ks_multicg_field() has no case for these: they run the HYBRID code.
    "KS_MULTICG": {"OFFSET", "REVERSE", "REVHYB"},
    # Only declare macros; no source of su3_rhmd_hisq uses them unless *_GLOBAL is set too.
    "INLINE_C": {"ON"},
    "INLINE_SSE": {"ON"},
}


def cpu_info():
    architecture = platform.machine().lower()
    if platform.system() == "Darwin":  # no lscpu on macOS
        if architecture in X86:
            output = subprocess.run(["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"],
                                    capture_output=True, text=True).stdout
            aliases = {"sse3": "pni", "avx1_0": "avx"}
            features = {aliases.get(flag, flag) for flag in output.lower().replace(".", "_").split()}
            if not features:
                raise RuntimeError("sysctl machdep.cpu did not report CPU features")
            return architecture, features
        features = set()
        for line in subprocess.check_output(["sysctl", "hw.optional"], text=True).splitlines():
            key, _, value = line.partition(":")
            names = DARWIN_FEATURES.get(key.strip().removeprefix("hw.optional."))
            if names and value.strip() == "1":
                features.update(names)
        if not features:
            raise RuntimeError("sysctl hw.optional did not report CPU features")
        return architecture, features
    features = set()
    for line in subprocess.check_output(["lscpu"], text=True).splitlines():
        key, _, value = line.partition(":")
        if key.strip().lower() in {"flags", "features"}:
            features.update(value.lower().split())
    if not features:
        raise RuntimeError("lscpu did not report CPU flags")
    return architecture, features


def cpu_model_name():
    """CPU model string for the host snapshot (lscpu does not exist on macOS)."""
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return next((l.partition(":")[2].strip() for l in subprocess.check_output(["lscpu"], text=True).splitlines()
                 if l.lower().startswith("model name")), "")


def compiles(flag):
    return subprocess.run(["clang++", "-Werror", "-x", "c++", "-c", "-", flag, "-o", "/dev/null"],
                          input="int main() { return 0; }", text=True,
                          capture_output=True).returncode == 0


def filter_catalog(catalog, architecture, features):
    if architecture not in X86 | ARM or not shutil.which("clang++"):
        raise ValueError("an x86-64 or ARM64 host with clang++ is required")
    x86 = architecture in X86
    compiler = {}
    for name, values in catalog["compiler"].items():
        if architecture not in GROUP_ARCH.get(name, X86 | ARM):
            continue
        kept = [v for v in values if v == "default" or (NEEDS.get(v, set()) <= features
                                                        and MCPU_NEEDS.get(v, set()) <= features and compiles(v))]
        if not kept or kept[0] != values[0]:
            raise ValueError(f"baseline of {name} is not supported here")
        compiler[name] = kept
    cmake = {**catalog["device"]["CPU"], **catalog["cpu"]}
    # Keep the option, so it stays recorded, but without the values that do nothing.
    cmake = {n: [x for x in v if x not in NO_EFFECT.get(n, ()) and (x86 or x not in X86_ONLY_CMAKE.get(n, ()))]
             for n, v in cmake.items()}
    names = cmake.keys() | compiler.keys()
    rules = [r for r in catalog.get("invalid_combinations", []) if r.keys() <= names]
    inert = (INERT + ([] if "avx512f" in features else INERT_NO_AVX512)) if x86 else []
    return {"cmake": cmake, "compiler": compiler, "invalid_combinations": rules + inert}
