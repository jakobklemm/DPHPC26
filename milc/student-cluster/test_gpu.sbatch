#!/bin/bash
#SBATCH --job-name=milc-gpu-test
#SBATCH --account=dphpc_4gpu
#SBATCH --gpus=1080ti:1
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/tlemagnan/milc-campaign/jobs/logs/%x-%j.out
# MILC + QUDA test on one GTX 1080 Ti (sm_61): clang 22.1.8 compiles MILC, QUDA host code and QUDA CUDA
# kernels (CUDA 12.8). Questions: does it build, how long does QUDA take on the 2 CPUs a 1080 Ti job gets, how long is one
# trajectory for 16^4 / 24^4, is the result correct (plaquette, CG converges), run-to-run noise.
# QUDA: staggered operators only + MILC interface (what su3_rhmd_hisq needs), otherwise defaults.
set -o pipefail
M=/scratch/users/tlemagnan/milc-campaign
source $M/env-milc-gpu.sh
echo "node $(hostname), $(nproc) CPUs, start $(date)"; lscpu | grep "Model name"
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader
clang++ --version | head -1; cmake --version | head -1
B=/tmp/tlemagnan-milcgpu-$SLURM_JOB_ID; mkdir -p $B; trap "rm -rf $B" EXIT
OUT=$M/results/test-gpu-$SLURM_JOB_ID; mkdir -p $OUT
N=$(nproc)
t0=$(date +%s)
cmake -G Ninja -S $QUDA_SRC -B $B/quda -DCMAKE_BUILD_TYPE=RELEASE \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CUDA_COMPILER=clang++ -DCUDAToolkit_ROOT=$CUDA_HOME \
  "-DCMAKE_CUDA_FLAGS=--cuda-gpu-arch=sm_61 --cuda-path=$CUDA_HOME --no-offload-new-driver -Wno-unknown-cuda-version" \
  -DCMAKE_CUDA_FLAGS_RELEASE=-O3 -DCMAKE_CXX_FLAGS_RELEASE=-O3 -DCMAKE_C_FLAGS_RELEASE=-O3 \
  -DQUDA_TARGET_TYPE=CUDA -DQUDA_GPU_ARCH=sm_61 \
  -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_STAGGERED=ON -DQUDA_INTERFACE_MILC=ON -DQUDA_INTERFACE_QDP=OFF \
  -DQUDA_BUILD_ALL_TESTS=OFF -DQUDA_MPI=OFF -DQUDA_QMP=OFF -DQUDA_BUILD_SHAREDLIB=ON \
  -DCPM_SOURCE_CACHE=$CPM_SOURCE_CACHE -DCMAKE_INSTALL_PREFIX=$B/quda-install > $OUT/quda-build.log 2>&1 &&
cmake --build $B/quda -j $N >> $OUT/quda-build.log 2>&1 && cmake --install $B/quda >> $OUT/quda-build.log 2>&1 \
  || { echo "QUDA build failed"; grep -m5 -B2 -A10 "error" $OUT/quda-build.log; tail -30 $OUT/quda-build.log; exit 1; }
t1=$(date +%s); echo "QUDA build+install: $((t1 - t0)) s"; du -sh $B/quda-install; cp $B/quda/.ninja_log $OUT/quda-ninja_log
QDIR=$(dirname $(find $B/quda-install -name QUDAConfig.cmake | head -1)); echo "QUDA_DIR $QDIR"
cmake -G Ninja -S $MILC_SRC -B $B/milc -DCMAKE_BUILD_TYPE=Release -DSUBDIR=ks_imp_rhmc -DMPP=OFF -DOMP=ON -DPRECISION=2 \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_FLAGS_RELEASE="-DNDEBUG -O3 -march=x86-64" \
  -DCMAKE_CXX_FLAGS_RELEASE="-DNDEBUG -O3 -march=x86-64" -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld \
  -DWANTQUDA=ON -DGPU_FN_CG=ON -DGPU_FL=ON -DGPU_GF=ON -DGPU_FF=ON -DGPU_GA=ON -DMIXED_PRECISION_GPU=2 \
  -DQUDA_DIR=$QDIR -DCUDAToolkit_ROOT=$CUDA_HOME > $OUT/milc-build.log 2>&1 &&
cmake --build $B/milc --target su3_rhmd_hisq -j $N >> $OUT/milc-build.log 2>&1 \
  || { echo "MILC build failed"; grep -m5 -B2 -A10 "error" $OUT/milc-build.log; tail -30 $OUT/milc-build.log; exit 1; }
t2=$(date +%s); echo "MILC build: $((t2 - t1)) s"
X=$B/milc/ks_imp_rhmc/su3_rhmd_hisq; ldd $X | grep -E "quda|omp|cuda"
export OMP_NUM_THREADS=2 OMP_PLACES=cores OMP_PROC_BIND=close QUDA_RESOURCE_PATH=$B/tune; mkdir -p $B/tune
input() {  # input <L> <warms> <steps> <load> <save>
  sed -e "s/^nx 8/nx $1/; s/^ny 8/ny $1/; s/^nz 8/nz $1/; s/^nt 8/nt $1/" -e "s|/opt/src/milc|$MILC_SRC|" \
      -e "s|@WARMS@|$2|; s|@STEPS@|$3|; s|@LOAD@|$4|; s|@SAVE@|$5|" $M/milc/inputs_bench.template
}
mkdir -p $B/run; cd $B/run
for L in 16 24; do
  LAT=$MILC_DATA/lattice.l$L$L$L$L
  if [ ! -f $LAT ]; then   # thermalized start, as make_lattice.py does for 8^4 (3 warmups + 1 trajectory, 8 steps)
    input $L 3 8 fresh "save_serial $LAT" > gen$L.in
    s=$(date +%s); timeout 3600 $X gen$L.in > $OUT/gen$L.out 2>&1; echo "gen $L^4 exit $? in $(( $(date +%s) - s )) s"
    grep -E "^PLAQ|RUNNING COMPLETED|NOT converged" $OUT/gen$L.out | tail -3
  fi
  input $L 0 10 "reload_serial $LAT" forget > bench$L.in
  for r in 0 1 2 3; do   # run 0 = QUDA autotuning (warmup), 1-3 measured
    s=$(date +%s); timeout 2400 $X bench$L.in > $OUT/bench$L-$r.out 2>&1; rc=$?
    echo "$L^4 run $r exit $rc wall $(( $(date +%s) - s )) s: $(grep -E '^Aggregate time to do one trajectory' $OUT/bench$L-$r.out) | $(grep -E '^total_iters' $OUT/bench$L-$r.out) | $(grep -E '^PLAQ' $OUT/bench$L-$r.out | tail -1) $(grep -c 'NOT converged' $OUT/bench$L-$r.out) not-converged"
  done
done
nvidia-smi --query-gpu=name,clocks.sm,temperature.gpu --format=csv,noheader
echo "done $(date)"
