"""Clang toolchain settings shared by the live benchmark backends."""

import os
import shlex
import shutil
from pathlib import Path


MANAGED_COMPILER_OPTIONS = frozenset({
    "CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_CUDA_COMPILER",
    "CMAKE_CUDA_HOST_COMPILER", "CMAKE_CUDA_FLAGS", "CMAKE_CUDA_FLAGS_RELEASE",
    "gpu_compiler",
})


def cuda_toolchain():
    """Find Clang and the NVIDIA toolkit for Clang CUDA builds."""
    clang = shutil.which("clang++")
    if not clang:
        raise ValueError("Clang CUDA builds require clang++ on PATH")
    for variable in ("CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"):
        if root := os.environ.get(variable):
            root = Path(root).expanduser().resolve()
            if (root / "bin" / "nvcc").is_file():
                return clang, root
    # The toolkit supplies headers, libraries and assembler tools. Its nvcc
    # path also identifies the toolkit on hosts that only configure PATH.
    nvcc = shutil.which("nvcc")
    if not nvcc:
        configured = shlex.split(os.environ.get("CUDACXX", ""))
        if configured and Path(configured[0]).name == "nvcc":
            nvcc = shutil.which(configured[0])
    if not nvcc:
        raise ValueError("Clang CUDA builds require the NVIDIA toolkit; set CUDA_HOME or put nvcc on PATH")
    return clang, Path(nvcc).resolve().parent.parent


def cuda_configure_args(toolchain, arch, cuda_flags, *, extra_flags=()):
    """Set the CUDA compiler and pass the target arch to CMake's compiler check."""
    clang, root = toolchain
    base = [f"--cuda-path={root}", f"--cuda-gpu-arch=sm_{arch}", "--no-offload-new-driver",
            "-Wno-unknown-cuda-version", *extra_flags]
    optimization = [] if any(flag.startswith("-O") for flag in cuda_flags) else ["-O3"]
    return [f"-DCMAKE_CUDA_COMPILER={clang}", f"-DCUDAToolkit_ROOT={root}",
            "-DCMAKE_CUDA_FLAGS=" + shlex.join(base),
            "-DCMAKE_CUDA_FLAGS_RELEASE=" + shlex.join(["-DNDEBUG", *optimization, *cuda_flags])]
