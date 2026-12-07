#!/bin/bash
#SBATCH --job-name=daso-cpu-preflight
#SBATCH --account=gpu-l40s-krishna
#SBATCH --partition=gpu-l40s
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130/logs/preflight-%j.log
set -euo pipefail
TASK_ROOT=/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130
TASK_SOURCE=/mmfs1/gscratch/krishna/xunmei/daso_41ed5ec_20261130
export DASO_PYTHON=/mmfs1/gscratch/krishna/xunmei/miniconda/envs/value_action_gap/bin/python3.11
export PIP_NO_COMPILE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PIP_CACHE_DIR="$TASK_ROOT/cache/pip" TMPDIR="$TASK_ROOT/tmp"
export HF_HOME="$TASK_ROOT/cache/huggingface" XDG_CACHE_HOME="$TASK_ROOT/cache"
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
on_error() {
    TASK_EXIT=$?
    /mmfs1/gscratch/krishna/xunmei/miniconda/envs/diagram/bin/python - "$TASK_EXIT" <<'PY'
import json,pathlib,sys,os
p=pathlib.Path('/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130/status.json')
p.write_text(json.dumps({'status':'cpu_preflight_failed','returncode':int(sys.argv[1]),
                        'job_id':os.environ['SLURM_JOB_ID'],'gpu_acceptance':'not_started'},indent=2)+'\n')
PY
    exit "$TASK_EXIT"
}
trap on_error ERR
cd "$TASK_SOURCE"
test "$(git rev-parse HEAD)" = 41ed5ec4ba9f0669b9257db89687351b424271b4
bash revision/bootstrap.sh
.venv/bin/python -m revision.workflow audit > "$TASK_ROOT/logs/data-audit.log"
.venv/bin/python -m revision.smoke > "$TASK_ROOT/logs/cpu-smoke.log" 2>&1
.venv/bin/python -m revision.workflow plan --work-dir "$TASK_ROOT/plan"
.venv/bin/python -m pip freeze > "$TASK_ROOT/environment-lock.txt"
.venv/bin/python "$TASK_ROOT/prefetch.py"
.venv/bin/python - <<'PY'
import json, os, pathlib, platform
root=pathlib.Path('/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130')
receipt={'status':'passed','source_commit':'41ed5ec4ba9f0669b9257db89687351b424271b4',
         'job_id':os.environ['SLURM_JOB_ID'],'python':platform.python_version(),
         'checks':['pip check','upstream unit tests','public data audit','five tiny-Qwen objectives',
                   '50-beam evaluation smoke','bitwise optimizer/RNG checkpoint resume','153-run inventory'],
         'gpu_acceptance':'separate dependent job; not yet certified'}
(root/'preflight-passed.json').write_text(json.dumps(receipt,indent=2)+'\n')
(root/'status.json').write_text(json.dumps({'status':'cpu_preflight_passed_gpu_job_queued',**{'preflight':receipt}},indent=2)+'\n')
PY
/mmfs1/gscratch/krishna/xunmei/miniconda/envs/diagram/bin/python "$TASK_ROOT/publish_report.py" || echo 'Report upload deferred to final reporting job.'
