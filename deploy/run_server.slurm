#!/bin/bash
#SBATCH --job-name=feddrl_rsma
#SBATCH --output=results/logs/slurm_%j.out
#SBATCH --error=results/logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=04:00:00

# For clusters using SLURM (the provided school server runs bare shell, see run_server.sh).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
mkdir -p results/logs
python3 main.py --config config.yaml --out results --workers "${SLURM_CPUS_PER_TASK:-64}"
