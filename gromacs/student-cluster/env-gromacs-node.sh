# GROMACS clang-CUDA runs on a student-cluster x86 GPU node (2080 Ti), for any user: clang 22.1.8 compiles
# CPU *and* CUDA code. Toolchain, sources, inputs and scripts are read (only) from tlemagnan's scratch;
# everything written goes to the job's /tmp and to /scratch/users/$USER/gromacs-gpu.
S=/scratch/users/tlemagnan/gromacs-shared              # scripts + catalogs (this repo's gromacs/)
G=/scratch/users/tlemagnan/gromacs-campaign/gromacs    # gromacs-src (2026.4), fftw-3.3.10.tar.gz, inputs/
T=/scratch/users/tlemagnan/clang-cuda-test
. /etc/profile.d/modules.sh
module load cuda/12.8                                  # same CUDA as the 5060 Ti GROMACS clang runs
export CUDA_HOME=/cluster/data/cuda/x86_64/12.8
L=$T/LLVM-22.1.8-Linux-X64
# cuda/12.8 module prepends a non-existent $CUDA_HOME/lib; libcudart.so.12 lives in lib64
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$L/lib/x86_64-unknown-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}  # + libomp
export PATH=$L/bin:/scratch/users/tlemagnan/clang-campaign/bin-x86:$PATH   # clang 22.1.8 (+lld cfg), CMake 3.31.6
export CUDACXX=$(command -v nvcc)                      # the scripts use it to find the CUDA root
export CCCL_DIR=$T/cccl-3.4.3                          # CUDA's own cub does not compile with clang 22
