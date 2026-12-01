# MILC + QUDA GPU runs on any student-cluster GPU node, for any user: clang 22.1.8 compiles CPU *and* CUDA code.
# Toolchain, sources, scripts and lattices are read (only) from tlemagnan's scratch; everything written goes to
# the job's /tmp and to /scratch/users/$USER/milc-gpu.
#   x86_64 (1080 Ti, 2080 Ti, 5060 Ti nodes): LLVM 22.1.8 X64, CUDA 12.8 (newest with Pascal; runs on driver 580)
#   aarch64 (GB10 nodes): LLVM 22.1.8 ARM64, CUDA 13.1.1
S=/scratch/users/tlemagnan/milc-campaign
T=/scratch/users/tlemagnan/clang-cuda-test
. /etc/profile.d/modules.sh
if [ "$(uname -m)" = aarch64 ]; then
    module load cuda/13.1
    export CUDA_HOME=/cluster/data/cuda/aarch64/13.1.1
    L=$T/LLVM-22.1.8-Linux-ARM64; TOOLS=$S/arm-bin; LIBOMP=$L/lib/aarch64-unknown-linux-gnu
else
    module load cuda/12.8
    export CUDA_HOME=/cluster/data/cuda/x86_64/12.8
    L=$T/LLVM-22.1.8-Linux-X64; TOOLS=$S/bin; LIBOMP=$L/lib/x86_64-unknown-linux-gnu
fi
export PATH=$L/bin:$TOOLS:$PATH                        # clang 22.1.8 (+lld cfg), CMake 3.31.6, ninja
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LIBOMP${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}   # cudart, libomp
export MILC_SRC=$S/src/milc_qcd MILC_DATA=$S/data LLVM_BIN=$L/bin QUDA_SRC=$S/src/quda
# git refuses repositories owned by another user unless they are marked safe (scripts record source commits).
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
