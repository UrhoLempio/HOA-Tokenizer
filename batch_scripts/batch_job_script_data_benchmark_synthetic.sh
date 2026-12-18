#!/bin/bash
#SBATCH --job-name=foa_bench_synthetic
#SBATCH --account=project_2013256
#SBATCH --partition=gpumedium
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:4
#SBATCH --mem=868344
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

module purge
module load python-pytorch/2.10
source /projappl/project_2013256/lempio/hoa_env1/bin/activate

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 4))
export OMP_PLACES=cores
export OMP_PROC_BIND=spread

export DATA_BENCHMARK=synthetic
export DATA_BENCHMARK_STEPS=100
export DATA_BENCHMARK_WARMUP_STEPS=20
export DEBUG_TIMING=0

echo "Benchmark mode: ${DATA_BENCHMARK}"
echo "Running on $(hostname)"
nvidia-smi

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    torchrun --standalone --nnodes=1 --nproc_per_node=4 \
    train.py configs/train_cluster_foa_ddp_multinode.yaml
