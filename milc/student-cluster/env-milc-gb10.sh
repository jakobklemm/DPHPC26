# MILC + QUDA GPU runs on the GB10 nodes (ARM aarch64 host, GPU sm_121): clang 22.1.8 compiles CPU *and*
# CUDA code. CUDA 13.1.1 = toolkit of the earlier GB10 llama.cpp/GROMACS clang runs.
M=/scratch/users/tlemagnan/milc-campaign
T=/scratch/users/tlemagnan/clang-cuda-test
. /etc/profile.d/modules.sh
module load cuda/13.1
export CUDA_HOME=/cluster/data/cuda/aarch64/13.1.1
L=$T/LLVM-22.1.8-Linux-ARM64
export PATH=$L/bin:$M/arm-bin:$PATH                    # clang 22.1.8 (+lld cfg), CMake 3.31.6, ninja 1.13.2 (aarch64)
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$L/lib/aarch64-unknown-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}  # cudart, libomp
export MILC_SRC=$M/src/milc_qcd MILC_DATA=$M/data LLVM_BIN=$L/bin QUDA_SRC=$M/src/quda
export CPM_SOURCE_CACHE=$M/cpm-cache                   # Eigen, CCCL v3.6.0-rc0 (same sources as the 1080 Ti builds)
export QUDA_CACHE=$M/quda-cache-gb10
