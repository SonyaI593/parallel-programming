#!/bin/bash
#SBATCH --job-name=cem_thr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=02:00:00
#SBATCH --output=thr_%j.out
#SBATCH --error=thr_%j.err
# #SBATCH --partition=<имя_раздела>

module purge
module load compiler/gcc/11
module load python/3.9
module load mpi/openmpi/4.1.5/intel/2021
export OMP_PROC_BIND=close
export OMP_PLACES=cores
cd ~/cem_parallel
bash sweep.sh threads