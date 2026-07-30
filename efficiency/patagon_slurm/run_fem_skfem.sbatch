#!/bin/bash
#SBATCH -p cpu
#SBATCH -J efic_skfem
#SBATCH -o efic_skfem-%j.out
#SBATCH -e efic_skfem-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
# FEM scikit-fem en CPU (partición cpu = nodeGPU02). scikit-fem se instala con pip.
set -x
pwd; date
REPS=${1:-10}

srun --mpi=none \
    --container-image='pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime' \
    --container-name=bench_torch \
    --container-mounts=/home/jmaureira:/home/jmaureira \
    --container-workdir=${PWD} \
    bash -c "pip install --quiet scikit-fem gmsh meshio nvidia-ml-py psutil matplotlib pandas 2>/dev/null; \
             python benchmark.py --method fem-skfem --device cpu --gpu-label CPU --reps ${REPS} --csv res_fem_skfem.csv"
date
