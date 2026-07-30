#!/bin/bash
# Driver: corre las 6 mediciones SECUENCIALMENTE (una a la vez) para no
# auto-contaminar la energia de CPU (RAPL es package-level; cpu/L40/RTXPRO son
# el mismo nodo fisico nodeGPU02). Cada corrida escribe a su propio res_*.csv.
set +e   # que un fallo en un metodo no aborte los demas
cd "$(dirname "$0")"
REPS=${1:-10}
PYTORCH_IMG='pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime'
PIP='pip install --quiet scikit-fem gmsh meshio nvidia-ml-py psutil matplotlib pandas 2>/dev/null'
MNT="--container-mounts=/home/jmaureira:/home/jmaureira"
WD="--container-workdir=${PWD}"

echo "###### 1/6  FEM scikit-fem (CPU) ######"; date
srun -p cpu --mpi=none --ntasks=1 --cpus-per-task=8 --time=00:20:00 \
  --container-image="$PYTORCH_IMG" --container-name=bench_torch $MNT $WD \
  bash -c "$PIP; python benchmark.py --method fem-skfem --device cpu --gpu-label CPU --reps $REPS --csv res_fem_skfem.csv"

echo "###### 2/6  FEM FEniCSx (CPU) ######"; date
srun -p cpu --mpi=none --ntasks=1 --cpus-per-task=8 --time=00:20:00 \
  --container-image='dolfinx/dolfinx:stable' --container-name=fenicsx $MNT $WD \
  bash -c "pip install --quiet --no-input psutil 2>/dev/null; \
           for r in \$(seq 1 $REPS); do CSV_OUT=res_fem_fenicsx.csv REP=\$r python3 fenics_subduccion.py; done"

echo "###### 3/6  PINN (CPU) ######"; date
srun -p cpu --mpi=none --ntasks=1 --cpus-per-task=8 --time=01:00:00 \
  --container-image="$PYTORCH_IMG" --container-name=bench_torch $MNT $WD \
  bash -c "$PIP; python benchmark.py --method pinn --device cpu --gpu-label CPU --reps $REPS --csv res_pinn_CPU.csv"

echo "###### 4/6  PINN (GPU L40) ######"; date
srun -p L40 --gpus=1 --mpi=none --ntasks=1 --cpus-per-task=8 --time=00:40:00 \
  --container-image="$PYTORCH_IMG" --container-name=bench_torch $MNT $WD \
  bash -c "$PIP; python benchmark.py --method pinn --device cuda --gpu-label L40 --reps $REPS --csv res_pinn_L40.csv"

echo "###### 5/6  PINN (GPU RTXPRO) ######"; date
# RTX PRO 6000 Blackwell (sm_120) requiere CUDA >=12.8 (PyTorch 2.7+).
srun -p RTXPRO --gpus=1 --mpi=none --ntasks=1 --cpus-per-task=8 --time=00:40:00 \
  --container-image='pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime' --container-name=bench_torch28 $MNT $WD \
  bash -c "$PIP; python benchmark.py --method pinn --device cuda --gpu-label RTXPRO --reps $REPS --csv res_pinn_RTXPRO.csv"

echo "###### 6/6  PINN (GPU A100) ######"; date
srun -p AI --gpus=1 --mpi=none --ntasks=1 --cpus-per-task=8 --time=00:40:00 \
  --container-image="$PYTORCH_IMG" --container-name=bench_torch_ai $MNT $WD \
  bash -c "$PIP; python benchmark.py --method pinn --device cuda --gpu-label A100 --reps $REPS --csv res_pinn_A100.csv"

echo "###### TODO LISTO ######"; date
