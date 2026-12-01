# MILC CPU runs on the student cluster: the team setup (milc/Dockerfile.cpu) without Docker.
# Same compiler as the image: Ubuntu 24.04 clang 18.1.3 (debs unpacked with dpkg -x, no root needed).
M=/scratch/users/tlemagnan/milc-campaign
L=$M/toolchain/clang18/usr/lib
export PATH=$L/llvm-18/bin:$M/bin:$PATH              # clang, clang++, ld.lld, llvm-ar, llvm-objdump; ninja
export LD_LIBRARY_PATH=$L/x86_64-linux-gnu:$L/llvm-18/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}   # libLLVM, libomp
export MILC_SRC=$M/src/milc_qcd MILC_DATA=$M/data LLVM_BIN=$L/llvm-18/bin
