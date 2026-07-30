#!/bin/bash
#SBATCH -p cpu
#SBATCH -J efic_pinn_cpu
#SBATCH -o efic_pinn_cpu-%j.out
#SBATCH -e efic_pinn_cpu-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
# PINN en CPU (partición cpu = nodeGPU02). Baseline para el speedup GPU vs CPU.
set -x
pwd; date
REPS=${1:-10}

srun --mpi=none \
    --container-image='pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime' \
    --container-name=bench_torch \
    --container-mounts=/home/jmaureira:/home/jmaureira \
    --container-workdir=${PWD} \
    bash -c "pip install --quiet scikit-fem gmsh meshio nvidia-ml-py psutil matplotlib pandas 2>/dev/null; \
             python benchmark.py --method pinn --device cpu --gpu-label CPU --reps ${REPS} --csv res_pinn_CPU.csv"
date
