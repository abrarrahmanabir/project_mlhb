#!/bin/bash
# Run all Trust Game conditions for one model on one GPU.
# Usage: sbatch [--export=MODEL=<tag>,CONDITIONS=<list>] slurm_run_model.sh
#   or as an array over MODELS_LIST (index = SLURM_ARRAY_TASK_ID).
#SBATCH --job-name=trustllm
#SBATCH --partition=yss
#SBATCH --qos=preemptive_high
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/users/xiangz/trustLLM/logs/%x_%A_%a.out

set -euo pipefail
MODELS_LIST=(qwen2.5-3b llama3.2-3b gemma3-4b phi4-mini qwen3-4b qwen2.5-1.5b llama3.2-1b r1-distill-qwen-1.5b)
if [[ -z "${MODEL:-}" ]]; then
  MODEL=${MODELS_LIST[$SLURM_ARRAY_TASK_ID]}
fi
CONDITIONS=${CONDITIONS:-main,no_feedback,loaded_congruent,loaded_incongruent,window5,no_persona,paraphrase,cot,think}

export HF_HOME=/scratch/users/xiangz/huggingface-cache
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export VLLM_USE_FLASHINFER_SAMPLER=0  # flashinfer sampler JIT needs nvcc, absent on GPU nodes
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=42
ENV=/accounts/projects/yss/xiangz/envs/trustllm
cd /scratch/users/xiangz/trustLLM/project_mlhb/llm_experiments

echo "host=$(hostname) job=${SLURM_JOB_ID} model=${MODEL} conditions=${CONDITIONS} start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
"$ENV/bin/python" run_experiment.py --model "$MODEL" --conditions "$CONDITIONS" ${EXTRA_ARGS:-}
echo "end=$(date -Is)"
