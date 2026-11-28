# MILC + QUDA GPU runs on the GTX 1080 Ti nodes (sm_61): clang 22.1.8 compiles CPU *and* CUDA code.
# CUDA 12.8 = newest toolkit that still supports Pascal and runs on the nodes driver (580, CUDA 13.0).
M=/scratch/users/tlemagnan/milc-campaign
T=/scratch/users/tlemagnan/clang-cuda-test
. /etc/profile.d/modules.sh
module load cuda/12.8
export CUDA_HOME=/cluster/data/cuda/x86_64/12.8
L=$T/LLVM-22.1.8-Linux-X64
export PATH=$L/bin:$M/bin:$PATH                        # clang 22.1.8 (+lld cfg), CMake 3.31.6, ninja
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$L/lib/x86_64-unknown-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}  # cudart, libomp
export MILC_SRC=$M/src/milc_qcd MILC_DATA=$M/data LLVM_BIN=$L/bin QUDA_SRC=$M/src/quda
export CPM_SOURCE_CACHE=$M/cpm-cache                   # Eigen, CCCL downloaded once on the login node
