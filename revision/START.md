# Public DASO revision: start and hand back

The canonical entrypoint is the root README. This guide requires no chat context or Overleaf access.

## Prerequisites

Linux, Python3.11, bf16 NVIDIA GPU allocation, model-download network, persistent storage and authorized GitHub clone/push. No HF upload, W&B or paid model API. Start with one node; use1/2/4/8 GPUs according to memory and allocation. DDP does not pool GPU memory. All comparisons must share hardware/count.

```bash
bash revision/bootstrap.sh
.venv/bin/python -m revision.workflow audit
.venv/bin/python -m revision.smoke
.venv/bin/python -m revision.workflow plan --work-dir /PERSISTENT/daso-plan
.venv/bin/python -m revision.workflow acceptance --work-dir /PERSISTENT/daso-acceptance --gpus 8
.venv/bin/python -m revision.workflow run --work-dir /PERSISTENT/daso-scientific --gpus 8 --acceptance /PERSISTENT/daso-acceptance
```

Replace /PERSISTENT with an existing persistent filesystem. Run from repository root in a GPU allocation; one controller launches DDP workers. For Slurm, request a single node and the chosen GPU count, activate the environment, then run the same command. Do not launch one controller per GPU. Runtime cannot be estimated honestly before measured acceptance/pilot throughput and disk usage.

Acceptance is not just two updates if no SFT is supplied: it first trains4 shared full-parameter SFT checkpoints (up to10 epochs with validation early stopping), then tests2 updates of4 representative objectives per setting and50-beam evaluation. The full queue reuses those SFT checkpoints automatically. To use existing SFTs, provide JSON mapping keys `Office_Products-1.5B`, `Office_Products-3B`, `Industrial_and_Scientific-1.5B`, `Industrial_and_Scientific-3B` to absolute checkpoint directories via `--sft-map FILE` on both acceptance and run. Missing keys are built. These must be full models with the frozen SID tokenizer; hashes are retained. Historical provenance must still be documented.

The engineering run uses longest-history training rows with the same512-token cap, real model/dtype, G16 and losses. It does not prove convergence or reviewer claims. A capacity failure stops the queue; record it, do not shrink scientific settings silently.

## Recovery

Repeat the identical run command. HF Trainer restores the last saved model/optimizer/scheduler/RNG state; incomplete updates after that checkpoint are replayed. Training journals and timings are rolled back to the saved step. Completed tasks have retained-file hashes and are verified before reuse. Prediction journals resume by example ID. Work directories are locked against concurrent controllers. Source/protocol/data/GPU-count changes are rejected.

## Output map

| Output | Location relative to scientific WORK | Return |
|---|---|---|
| Frozen identity, protocol/data/source hashes | identity.json | GitHub report |
| Per-run scientific config | configs/ | Server; scientific identity in report |
| Model/optimizer checkpoints | runs/NAME/checkpoint-STEP/ and final/ | Server only |
| Training groups and sampled SIDs | runs/NAME/groups-rank*.jsonl | Server only |
| Pilot and cost evidence | pilots/ and runs/NAME/cost.json | Lightweight summaries to GitHub |
| Validation/test predictions | predictions/*.jsonl | Server only |
| Scores | predictions/*.score.json | GitHub report |
| E5 diagnostics / E6 selected step | diagnostics/, budget-selection/ | Summaries to GitHub |
| Whole retained artifact hashes | retained-files.json | Server; report includes artifact index |
| Report, per-seed CSV, paired uncertainty | repository reports/SESSION/ | GitHub |

The full run automatically exports a report after all implemented tasks complete. For a separate export retry:

```bash
.venv/bin/python -m revision.workflow export --work-dir /PERSISTENT/daso-scientific
```

Existing reports are never overwritten. If report creation was interrupted, preserve the partial directory separately before retrying; never edit experiment evidence to make a hash check pass.

Fill `reports/SESSION/RESULTS.md` with findings, failures, actual GPU/software versions, original-data limitations and **server name/storage identifier, absolute paths, retention owner/deadline, backup status, and authorized retrieval instructions**. Keep the server files until the author confirms retrieval/retention. Local hashes are not a backup.

```bash
.venv/bin/python -m revision.report --seal reports/SESSION
git status --short
git add reports/SESSION
git diff --cached --stat
git commit -m "Add DASO public revision results"
git push origin main
```

Use the repository's PR flow if direct main push is not authorized or branch protection requires it. Do not force-push or change repository visibility. Send the author the commit/PR link. The author can `git pull --ff-only` to obtain the report; large artifacts are retrieved separately from the server using the recorded paths and hashes.
