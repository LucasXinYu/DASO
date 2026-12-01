#!/bin/bash
#SBATCH --job-name=daso-41ed5ec
#SBATCH --account=gpu-l40s-cse
#SBATCH --partition=gpu-l40s
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --gpus=l40s:2
#SBATCH --time=1-00:00:00
#SBATCH --time-min=06:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --requeue
#SBATCH --output=/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130/logs/slurm-%j.log
set -euo pipefail
TASK_ROOT=/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130
TASK_SOURCE=/mmfs1/gscratch/krishna/xunmei/daso_41ed5ec_20261130
export HF_HOME="$TASK_ROOT/cache/huggingface"
export XDG_CACHE_HOME="$TASK_ROOT/cache"
export TMPDIR="$TASK_ROOT/tmp"
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR" "$HF_HOME"
cd "$TASK_SOURCE"
test "$(git rev-parse HEAD)" = 41ed5ec4ba9f0669b9257db89687351b424271b4
test -f "$TASK_ROOT/preflight-passed.json"
git diff --exit-code -- .
TASK_PID=''
checkpoint_requeue() {
    echo 'Wall-time warning: stopping controller; saved checkpoints retained for resume.'
    if [[ -n "$TASK_PID" ]]; then
        kill -TERM "$TASK_PID" 2>/dev/null || true
        wait "$TASK_PID" || true
    fi
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
}
trap checkpoint_requeue USR1
trap 'if [[ -n "$TASK_PID" ]]; then kill -TERM "$TASK_PID" 2>/dev/null || true; fi' TERM INT
nvidia-smi
.venv/bin/python "$TASK_ROOT/supervise.py" &
TASK_PID=$!
wait "$TASK_PID"
