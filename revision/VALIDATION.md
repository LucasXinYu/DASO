# Engineering validation — 2026-12-01

Source baseline: b1551dff6932207677dff2fed28cd1e2e0b6daff. No new benchmark performance is included.

- 18 unit/integration tests: allocation/rounding, exact-hit gate, terminal controls, rank reward gate, active-only normalization, metric bounds, intervention isolation,153-run uniqueness, frozen identities, prompt regression, concurrent controller rejection, retained-file corruption, report export/reseal/paired coverage, forced-token zero gradients, clipping and tiny-Qwen sampling/scoring/50-beam decoding.
- Real tiny Qwen2 CPU training: GRPO, full DASO, drop-terminal, active-only and OPSD-SID; two optimizer steps each; checkpoint save/load and actual50-beam evaluation with score JSON export.
- Interrupted optimizer/scheduler/RNG resume from step1 of a2-step schedule produces bitwise-identical final weights to uninterrupted training.
- Two-rank CPU/gloo run of the same tiny DASO training completed. This validates process orchestration, not CUDA/NCCL capacity or performance.
- Released public data audited: fixed hashes, no exact cross-split examples, collision and within-train duplicate counts recorded in data_audit.json. Existing data are not silently changed.
- Pinned dependency resolution succeeded against the package registry; SFT imports with its optional unused bitsandbytes import removed. Local tests use Python3.12; collaborator environment is pinned for Python3.11 and must pass bootstrap/pip check on Linux.
- Shell syntax and Python compilation checked. No HF uploading or W&B login is part of the revision entrypoint.

NOT verified here: real Qwen2.5 1.5B/3B SFT training, CUDA/NCCL, longest-prompt GPU memory, throughput, model downloads on the collaborator network, real153-run outcomes, or original-paper numerical reproduction. The acceptance command tests the actual allocated GPU setup before the scientific queue.

This is an executable public core experiment handoff with explicitly listed scientific gaps, not evidence that every reviewer request is implemented or resolved. See UNCONFIRMED.md.
