#!/bin/bash
#SBATCH -J efic_infer
#SBATCH -o efic_infer-%j.out
#SBATCH -e efic_infer-%j.err
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
# Inferencia del PINN en 1 GPU. Carga el modelo entrenado (pinn_trained.pt) y
# cronometra SOLO el forward. Corre bajo Slurm -> sobrevive al cierre de sesion.
# Enviar desde la carpeta del benchmark:
#   sbatch -p L40    patagon_slurm/run_pinn_infer_gpu.sbatch L40    30 500
#   sbatch -p AI     patagon_slurm/run_pinn_infer_gpu.sbatch A100   30 500
#   sbatch -p RTXPRO patagon_slurm/run_pinn_infer_gpu.sbatch RTXPRO 30 500
set -x
pwd; date
LABEL=${1:-GPU}
REPS=${2:-30}
INNER=${3:-500}

# La RTX PRO 6000 Blackwell (sm_120) necesita CUDA >=12.8 (PyTorch 2.7+).
IMG='pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime'; CNAME=bench_torch
if [ "$LABEL" = "RTXPRO" ]; then
    IMG='pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime'; CNAME=bench_torch28
elif [ "$LABEL" = "A100" ]; then
    CNAME=bench_torch_ai
fi

srun --mpi=none \
    --container-image="$IMG" --container-name=$CNAME \
    --container-mounts=/home/jmaureira:/home/jmaureira \
    --container-workdir=${PWD} \
    bash -c "pip install --quiet scikit-fem gmsh meshio nvidia-ml-py psutil matplotlib pandas 2>/dev/null; \
             python benchmark.py --method pinn-infer --device cuda --gpu-label ${LABEL} \
             --reps ${REPS} --inner ${INNER} --model-path pinn_trained.pt \
             --csv res_infer_${LABEL}.csv"
date
