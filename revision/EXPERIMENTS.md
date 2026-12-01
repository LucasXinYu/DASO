# Experiment inventory and claims

One canonical implementation in this repository. Public queue: **153 training runs** (600 updates each), **4 shared SFT initializations**, **4 separate120-step training-only pilots**. Acceptance adds16 two-step engineering runs. SFT is built during acceptance and reused in the scientific queue. Old manuscript results are not new seeds.

| Experiment | Setup / task | Intended question | Execution |
|---|---|---|---|
| E2 eight G/P/A combinations | All4 dataset/backbone settings ×8 controls ×3 seeds =96 runs | Does target-path guidance help beyond prefix reward and SFT anchoring? Interactions? | `g0p0a0`…`g1p1a1` |
| E3 uniform depth / first depth | Same adaptive budget, change only depth distribution;4×2×3 =24 | Is bottleneck depth selection useful? | `uniform_depth`, `first_depth` |
| E3 fixed budget | Same bottleneck allocation, freeze rounded mean requested budget from independent training-only pilot;4×3=12 | Does adaptive budget size help? | `fixed_budget` |
| E4 terminal sensitivity | Office1.5B ×3 controls ×3seeds=9 | Does full-target guidance mainly affect group statistics? | `drop_terminal`, `reallocate_terminal`, `active_only` |
| E1 OPSD-SID | Same4 SFT/data/settings ×3seeds=12 | Compare with contextual online self-distillation adapted to SIDs | `opsd_sid`; not a full official recipe claim |
| E5 sampler mismatch | Same seeded128 held-out prompts and frozen SFT, first16 of50 beams versus16 unique stochastic samples | Does frozen beam diagnostic represent sampled groups? |4 paired diagnostics, no retraining |
| E5 training diagnostics | GRPO,GRPO+both,DASO ×4settings ×3seeds at0/100/300/600; fixed128 training-only prompts | Which actual sampled groups become informative? |144 diagnostic passes; no extra training |
| E6 cost | Per-step synchronized time, retries/raw/guided tokens, peak memory for every run | What is the actual overhead? | Reuse training logs; compare same hardware/count |
| E6 compute budget | GRPO,GRPO+both,DASO,OPSD-SID; budget=2×independent120-step DASO pilot training GPU-hours | Are gains retained within a frozen compute allowance? | Last saved100-step checkpoint within budget; no score-based stopping |
| E7 paired seeds | All public controls already use11/22/33; shared SFT per setting | Training variability conditional on fixed SFT | Reuse the same runs; sample std and paired t intervals |

E6 records actual consumed budget and unused budget; checkpoint granularity is100 updates, and the600-step cap can leave budget unused. Do not describe cap-limited outcomes as exact equal-consumed-compute. Timed cost includes raw/guided/retry/ref/anchor/teacher passes, excludes checkpoint IO and standalone evaluation; report this scope. SFT cost is common and reported separately. Pilot cost is not hidden. This queue does not supply a token-matched secondary comparison or a deployment-latency claim.

E1 LUFFY/BREAD/Prefix-RFT/full V-STAR, internal extensions, E8 and token-matched E6 remain explicit gaps in UNCONFIRMED.md. The whole review program is larger than this executable public queue.

## Resource allocation

One Linux CUDA node per workflow;1/2/4/8 GPUs supported as counts dividing batch32. DDP replicates policy, gradients, optimizer, and a frozen reference on each GPU. More GPUs improve throughput, **not per-GPU model capacity**. No claim that24GB/48GB is enough for3B; inspect actual peak memory. No automatic model/length/batch reduction. Two colleagues must not launch the same work directory or duplicate all153 runs without coordination. This version runs one controller sequentially, not a multi-node scheduler.

## Per-task invocation

`workflow plan` writes the task manifest. During a run, each task's complete fixed configuration is in `WORK/configs/NAME.json`:

```bash
.venv/bin/python -m revision.train --config /PERSISTENT/daso-scientific/configs/NAME.json
# Multi-GPU form (same count as original run):
.venv/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 --module revision.train --config /PERSISTENT/daso-scientific/configs/NAME.json
```

Prefer resuming the original workflow command; it validates completed artifacts and avoids retraining shared tasks. Never edit a frozen config or source code while jobs are running.
