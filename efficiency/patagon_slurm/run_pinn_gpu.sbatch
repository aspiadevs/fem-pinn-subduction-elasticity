#!/bin/bash
#SBATCH -J efic_pinn_gpu
#SBATCH -o efic_pinn_gpu-%j.out
#SBATCH -e efic_pinn_gpu-%j.err
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
# PINN en GPU (1 sola GPU). La particion/GPU se elige al enviar:
#   sbatch -p L40    run_pinn_gpu.sbatch L40    10
#   sbatch -p AI     run_pinn_gpu.sbatch A100   10   # nodeGPU01
#   sbatch -p RTXPRO run_pinn_gpu.sbatch RTXPRO 10
set -x
pwd; date
LABEL=${1:-GPU}
REPS=${2:-10}

# La RTX PRO 6000 Blackwell (sm_120) necesita CUDA >=12.8 (PyTorch 2.7+).
IMG='pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime'; CNAME=bench_torch
if [ "$LABEL" = "RTXPRO" ]; then
    IMG='pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime'; CNAME=bench_torch28
fi

srun --mpi=none \
    --container-image="$IMG" \
    --container-name=$CNAME \
    --container-mounts=/home/jmaureira:/home/jmaureira \
    --container-workdir=${PWD} \
    bash -c "pip install --quiet scikit-fem gmsh meshio nvidia-ml-py psutil matplotlib pandas 2>/dev/null; \
             python benchmark.py --method pinn --device cuda --gpu-label ${LABEL} --reps ${REPS} --csv res_pinn_${LABEL}.csv"
date
