# DASO public revision on Hyak: 41ed5ec

**Status: preparing_environment.** Completed scientific training runs: 0/153.
This is a progress record unless the implemented-public-suite completion file is present.
No scientific accuracy is claimed before GPU acceptance and complete evaluation.

## Protocol and execution

- Source: `41ed5ec4ba9f0669b9257db89687351b424271b4`; training source is unchanged.
- Canonical README `revision.workflow`: four shared SFT models, four training-only pilots,
  153 scientific trainings, and the implemented evaluations and diagnostics.
- Every training uses one node and two NVIDIA L40S GPUs; effective batches, models,
  data, losses, seeds, and evaluation rules are unchanged.
- One upstream controller runs tasks sequentially, reusing the four acceptance SFTs.
- Slurm job 43663403: gpu-l40s-cse, normal QOS, two L40S, four CPUs, 128 GiB RAM.
- Requested wall time: 24 hours (the CSE account maximum), with a six-hour
  minimum allowing scheduler backfill to shorten the allocation. Krishna was first
  tested at its unlimited maximum, but all 42 account GPUs were in use; CSE had
  capacity within its quota. Saved checkpoints
  are resumed after a wall-time warning/requeue; capacity or code failures stop.
- Queue snapshot: `43663403 PENDING (JobHeldAdmin) 1-00:00:00`.
- CPU preflight: `not_yet_passed`. GPU acceptance: `not_yet_passed`.
- Free-space floor: 120 GiB; three hours without workflow log progress also stops
  execution. Neither condition silently reduces the scientific protocol.

## Capacity and scope

At setup, cached quota reports showed about 727 GB free in Krishna and 511 GB in CSE.
Retaining six optimizer/model checkpoints per scientific run requires multiple TB.
The available space cannot accommodate the full suite without additional persistent
storage. Existing checkpoints are retained; no previous user files are deleted.

The public data retain their released SID collisions and repeated examples.
Metrics measure SID retrieval, with the unambiguous subset reported separately.
Faithful LUFFY/BREAD/Prefix-RFT/full V-STAR adapters, private data, and E8 are outside
the implemented queue; this run does not claim to complete the entire review program.

## Server retention and retrieval

- Server: UW Hyak Klone, GPFS Krishna fileset.
- Owner: Xunmei Liu (`xunmel`).
- Source: `/mmfs1/gscratch/krishna/xunmei/daso_41ed5ec_20261130`.
- Experiment/checkpoint/prediction root: `/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130`.
- Acceptance: `/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130/acceptance`; scientific outputs: `/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130/scientific`.
- All saved intermediate model/optimizer/RNG checkpoints and raw predictions stay
  on the server. Upstream SFT checkpoint rotation remains as in 41ed5ec; no extra
  checkpoint deletion is added by this launcher.
- Retention: no automatic deletion; retain until the owner confirms retrieval.
- Backup: no independent backup is confirmed. Local hashes are not a backup.
- Authorized collaborators can retrieve files through their permitted Hyak access
  or ask the owner to transfer them. No credentials are included in this report.
- After suite completion, final SFT and scientific model checkpoints are exported
  to GitHub Releases in sub-2-GiB parts; optimizer states and raw results remain
  server-side. Release receipts distinguish completed uploads from plans.

