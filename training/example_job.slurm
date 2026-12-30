#!/bin/bash -l
# Example: fine-tune Whisper-Small on the English medical data with one GPU.
# Submit from the repository root and adjust partition, modules and paths to your cluster:
#   sbatch training/example_job.slurm
#SBATCH --job-name=whisper-small-en
#SBATCH --output=%x_%j.log
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00

set -euo pipefail
source .venv/bin/activate

# Data, checkpoints and logs are written here. Use large storage for real runs.
export ASR_BASE_DIR="${ASR_BASE_DIR:-$PWD/workspace}"
export KAGGLE_MEDICAL_DATA_ROOT="${KAGGLE_MEDICAL_DATA_ROOT:?set this to the extracted Kaggle dataset}"
export WHISPER_BASE_MODEL_ID="openai/whisper-small"

# The paper trained Large-v3 in BF16 and the smaller models in FP16.
export WHISPER_USE_BF16=0

python -u -m training.whisper_finetune
