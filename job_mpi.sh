#!/bin/bash
#SBATCH --job-name=cem_mpi
#SBATCH --ntasks=112
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=mpi_%j.out
#SBATCH --error=mpi_%j.err
# #SBATCH --partition=<имя_раздела>

module purge
module load compiler/gcc/11
module load python/3.9
module load mpi/openmpi/4.1.5/intel/2021
cd ~/cem_parallel
bash sweep.sh mpi