#!/bin/bash
#SBATCH --job-name=daso-report
#SBATCH --account=gpu-l40s-krishna
#SBATCH --partition=gpu-l40s
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0
#SBATCH --output=/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130/logs/report-%j.log
set -euo pipefail
TASK_ROOT=/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130
TASK_PY=/mmfs1/gscratch/krishna/xunmei/miniconda/envs/diagram/bin/python
"$TASK_PY" "$TASK_ROOT/publish_report.py"
TASK_UPLOAD_EXIT=0
"$TASK_PY" "$TASK_ROOT/upload_checkpoints.py" || TASK_UPLOAD_EXIT=$?
"$TASK_PY" - "$TASK_UPLOAD_EXIT" <<'PY'
import json,pathlib,sys
p=pathlib.Path('/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130/upload-status.json')
p.write_text(json.dumps({'uploader_exit_code':int(sys.argv[1]),'uploaded_models_are_in':'checkpoint-publication.json'},indent=2)+'\n')
PY
"$TASK_PY" "$TASK_ROOT/publish_report.py"
exit "$TASK_UPLOAD_EXIT"
