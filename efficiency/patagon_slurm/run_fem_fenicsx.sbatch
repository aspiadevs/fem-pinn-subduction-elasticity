#!/bin/bash
#SBATCH -p cpu
#SBATCH -J efic_fenicsx
#SBATCH -o efic_fenicsx-%j.out
#SBATCH -e efic_fenicsx-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
# FEM-FEniCSx (dolfinx) en CPU. Imagen dolfinx cacheada. Mide tiempo + energia
# CPU (RAPL) e integra su fila a resultados_eficiencia.csv. --mpi=none evita PMIx.
set -x
pwd; date
REPS=${1:-10}

srun --mpi=none \
    --container-image='dolfinx/dolfinx:stable' \
    --container-name=fenicsx \
    --container-mounts=/home/jmaureira:/home/jmaureira \
    --container-workdir=${PWD} \
    bash -c "pip install --quiet --no-input psutil 2>/dev/null; \
             for r in \$(seq 1 ${REPS}); do CSV_OUT=res_fem_fenicsx.csv REP=\$r python3 fenics_subduccion.py; done"
date
