# Experiment inventory and claims

One canonical implementation in this repository. Supports staged ACL revision suites (`--suite acl_phase1`, `--suite acl_core` [default], `--suite e8`) plus the original `--suite legacy153`, with `--storage-mode compact` (default) and per-node sharding (`--categories`, `--sizes`, `--variants`, `--seeds`).

- **`acl_phase1` (26 training runs, 2 SFTs, 2 pilots):** Fast go/no-go check on `Office_Products` and `Industrial_and_Scientific` × `Qwen2.5-1.5B` × seed `11` across 13 variants (5 core isolation + 5 prior-paper SID adaptations + 3 anti-confound controls). All 26 runs are **reused unchanged** when upgrading the same `--work-dir` to `acl_core`.
- **`acl_core` (162 training runs, 4 shared SFTs, 4 120-step pilots):** Replaces redundant 3B factorial cells from `legacy153` with four new prior-paper guided/off-policy RL baselines and three reviewer anti-confound controls, split cleanly across 2 nodes (`Office_Products` = 90 runs; `Industrial_and_Scientific` = 72 runs).
- **`e8` (plug-in generalization):** Runs the 8 main-table methods (+ 3 E3 depth controls on `1.5B`) on any prepared larger catalog (e.g., `Beauty`), controlled 4-level SID map, or `Qwen2.5-7B-Instruct` passed via `--categories` and `--sizes`.
- **`legacy153` (153 training runs):** Preserves the exact original queue definition for reproducibility.

| Experiment | Variants | Coverage in `acl_core` (3 seeds: `11, 22, 33`) | Intended question |
|---|---|---|---|
| E1 Prior-paper SID adaptations | `opsd_sid`, `luffy_sid`, `prefix_rft_sid`, `bread_sid`, `g2rpo_a_sid` | All 4 settings × 5 × 3 = 60 runs | Compare DASO against contextual self-distillation (OPSD), off-policy policy shaping (LUFFY), cosine-decayed prefix sampling (Prefix-RFT), Episode Anchor Search (BREAD), and reward-adaptive guidance (G²RPO-A, ACL 2026) under one protocol |
| E2 Core & component isolation | `g0p0a0`, `g0p1a1`, `g1p1a1` (+ `g0p1a0`, `g0p0a1` on both 1.5B; remaining 3 cells `g1p0a0`, `g1p1a0`, `g1p0a1` on Office 1.5B) | 36 + 12 + 9 = 57 runs | Isolate target-path guidance (`G`), prefix reward (`P`), and SFT anchor (`A`) and their full-factorial interactions |
| E3 Depth & budget controls | `uniform_depth`, `first_depth`, `fixed_budget` | Office 1.5B & Industrial 1.5B × 3 × 3 = 18 runs | Separate bottleneck depth selection and adaptive budget sizing from fixed/uniform guidance |
| E4 Terminal & normalization controls | `drop_terminal`, `reallocate_terminal`, `active_only` (Office 1.5B); `raw_stats` (both 1.5B) | 9 + 6 = 15 runs | Test $j=M$ terminal degeneration and mixed-group vs. raw-only advantage normalization |
| Anti-confound controls | `grpo_g25`, `sft_continue` (both 1.5B) | 6 + 6 = 12 runs | Match DASO's max rollout count ($16+9=25$) with pure on-policy GRPO, and isolate pure extra SFT updates |
| E5 Sampler & training diagnostics | `g0p0a0`, `g0p1a1`, `g1p1a1` at steps `0/100/300/600` + frozen beam vs. stochastic | Zero extra training | Verify training-time zero-variance groups and beam-vs-stochastic mismatch |
| E6 Cost & compute budget | All 8 main-table methods (`g0p0a0`, `g0p1a1`, `g1p1a1` + 5 E1 baselines) | Reuse logs & retained 100-step weights | Synchronized step wall-time, tokens, peak VRAM, and last 100-step checkpoint within `2×` pilot GPU-hours |
| E7 Paired seeds & stratified eval | All evaluated checkpoints (`lv0..lv{M-1}` recall `@5/@10/@20`, history/popularity/collision/branching) | Zero extra GPU cost | 3-seed paired t-intervals (DASO vs. every baseline), per-level recall attribution, and tree/tail stratification |

E6 records actual consumed budget and unused budget; checkpoint granularity is 100 updates, and the 600-step cap can leave budget unused. Do not describe cap-limited outcomes as exact equal-consumed-compute. Timed cost includes raw/guided/retry/ref/anchor/teacher passes, excludes checkpoint IO and standalone evaluation; report this scope. SFT cost is common and reported separately. Pilot cost is not hidden.

**Compact checkpoint storage (`--storage-mode compact`, default):** During training, full optimizer/scheduler/RNG state is kept **only on the newest saved checkpoint** (preserving bitwise crash recovery), while older steps keep weights-only strictly for E5/E6 variants (`100..500`, reusing `final/` for step `600`). Once per-run evaluations, E6 equal-compute evaluation, and E5 diagnostics finish, intermediate `checkpoint-*` directories are deleted and their SHA-256 hashes are recorded in `pruned-checkpoints.json` before sealing `retained-files.json`, cutting disk usage from ~25 TB to a few hundred GB. Duplicate SFT root weights and `checkpoint-*` are similarly cleared once `final_checkpoint/` is saved. Pass `--storage-mode full` to disable pruning.

Full `V-STAR` (value-model training + tree search), proprietary internal-task replication, and external raw `E8` dataset construction remain explicit items in `UNCONFIRMED.md`.

## Resource allocation and 2-node sharding

One Linux CUDA node per controller; 1/2/4/8 GPUs supported as counts dividing batch 32 and 128. DDP replicates policy, gradients, optimizer, and (for GRPO/LUFFY) a frozen reference on each GPU (`sft_continue` and `opsd_sid` skip the reference copy). More GPUs improve throughput, **not per-GPU model capacity**. To use **two independent GPU nodes** safely with zero lock contention, shard by category into separate work directories (e.g., Node 1: `--categories Office_Products --work-dir /PERSISTENT/daso-office`, Node 2: `--categories Industrial_and_Scientific --work-dir /PERSISTENT/daso-industrial`) on identical GPU hardware and count. Never point two controllers at the same `--work-dir`.

## Per-task invocation

`workflow plan` writes the task manifest. During a run, each task's complete fixed configuration is in `WORK/configs/NAME.json`:

```bash
.venv/bin/python -m revision.train --config /PERSISTENT/daso-scientific/configs/NAME.json
# Multi-GPU form (same count as original run):
.venv/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 --module revision.train --config /PERSISTENT/daso-scientific/configs/NAME.json
```

Prefer resuming the original workflow command; it validates completed artifacts and avoids retraining shared tasks. Never edit a frozen config or source code while jobs are running.
