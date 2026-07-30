#!/bin/bash
# Mide SOLO el tiempo de inferencia del PINN (forward en los nodos) en CPU y en
# las 3 GPUs, para compararlo contra el "solve" de los FEM. Todos los dispositivos
# usan EL MISMO modelo entrenado (pinn_trained.pt): el primer paso (L40) lo entrena
# y lo guarda; el resto lo cargan -> pesos identicos, comparacion justa.
#
# Uso (desde la carpeta del benchmark):  bash patagon_slurm/run_inference.sh
set +e
cd "$(dirname "$0")/.."
REPS=${1:-30}
INNER=${2:-500}
IMG='pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime'
IMG28='pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime'
PIP='pip install --quiet scikit-fem gmsh meshio nvidia-ml-py psutil matplotlib pandas 2>/dev/null'
MNT="--container-mounts=/home/jmaureira:/home/jmaureira"
WD="--container-workdir=${PWD}"

echo "###### 1/4  PINN inferencia (CPU) — entrena y guarda el modelo ######"; date
srun -p cpu --mpi=none --ntasks=1 --cpus-per-task=8 --time=00:20:00 \
  --container-image="$IMG" --container-name=bench_torch $MNT $WD \
  bash -c "$PIP; python benchmark.py --method pinn-infer --device cpu --gpu-label CPU \
           --reps $REPS --inner $INNER --model-path pinn_trained.pt --csv res_infer_CPU.csv"

echo "###### 2/4  PINN inferencia (GPU L40) ######"; date
srun -p L40 --gpus=1 --mpi=none --ntasks=1 --cpus-per-task=8 --time=00:15:00 \
  --container-image="$IMG" --container-name=bench_torch $MNT $WD \
  bash -c "$PIP; python benchmark.py --method pinn-infer --device cuda --gpu-label L40 \
           --reps $REPS --inner $INNER --model-path pinn_trained.pt --csv res_infer_L40.csv"

echo "###### 3/4  PINN inferencia (GPU A100) ######"; date
srun -p AI --gpus=1 --mpi=none --ntasks=1 --cpus-per-task=8 --time=00:15:00 \
  --container-image="$IMG" --container-name=bench_torch_ai $MNT $WD \
  bash -c "$PIP; python benchmark.py --method pinn-infer --device cuda --gpu-label A100 \
           --reps $REPS --inner $INNER --model-path pinn_trained.pt --csv res_infer_A100.csv"

echo "###### 4/4  PINN inferencia (GPU RTXPRO, imagen cu12.8) ######"; date
srun -p RTXPRO --gpus=1 --mpi=none --ntasks=1 --cpus-per-task=8 --time=00:15:00 \
  --container-image="$IMG28" --container-name=bench_torch28 $MNT $WD \
  bash -c "$PIP; python benchmark.py --method pinn-infer --device cuda --gpu-label RTXPRO \
           --reps $REPS --inner $INNER --model-path pinn_trained.pt --csv res_infer_RTXPRO.csv"

echo "###### LISTO ######"; date
