"""Run upstream unchanged; stop on capacity/errors instead of silently changing experiments."""
import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path('/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130')
SOURCE = Path('/mmfs1/gscratch/krishna/xunmei/daso_41ed5ec_20261130')
FLOOR = 120 * 1024**3
child = None

def record(status, **details):
    payload = dict(status=status, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   job_id=os.environ.get('SLURM_JOB_ID'), node=os.uname().nodename, **details)
    tmp = ROOT / 'status.tmp'
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    tmp.replace(ROOT / 'status.json')
    print(json.dumps(payload), flush=True)

def stop(signum, frame):
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    record('interrupted_resume_same_command', signal=signum)
    raise SystemExit(128 + signum)

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)

def stage(name, args):
    global child
    log = ROOT / 'logs' / (name + '.log')
    cmd = [sys.executable, '-m', 'revision.workflow', *map(str, args)]
    if shutil.disk_usage(ROOT).free < FLOOR:
        record('blocked_storage', stage=name, free_bytes=shutil.disk_usage(ROOT).free,
               minimum_free_bytes=FLOOR)
        raise SystemExit(75)
    record('running', stage=name, command=cmd)
    with log.open('ab', buffering=0) as output:
        child = subprocess.Popen(cmd, cwd=SOURCE, stdout=output, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        while child.poll() is None:
            time.sleep(30)
            if child.poll() is not None:
                break
            free = shutil.disk_usage(ROOT).free
            stalled = time.time() - log.stat().st_mtime > 3 * 3600
            if free < FLOOR or stalled:
                reason = 'blocked_storage' if free < FLOOR else 'stopped_no_log_progress_3h'
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                record(reason, stage=name, free_bytes=free, log=str(log))
                raise SystemExit(75)
        if child.returncode:
            record('failed', stage=name, returncode=child.returncode, log=str(log))
            raise SystemExit(child.returncode)
    record('stage_complete', stage=name)

stage('acceptance', ['acceptance', '--work-dir', ROOT/'acceptance', '--gpus', '2'])
stage('scientific', ['run', '--work-dir', ROOT/'scientific', '--gpus', '2',
                     '--acceptance', ROOT/'acceptance'])
record('implemented_public_suite_complete_awaiting_report_review',
       checkpoint_root=str(ROOT), report_directory=str(SOURCE/'reports'))
