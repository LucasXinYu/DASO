# DASO collaborator agent

Use README's revision workflow, not the legacy `run_daso_*.sh` / `rl.py --daso` alias. Read revision/UNCONFIRMED.md and revision/EXPERIMENTS.md first. Only one canonical implementation in this repository; no W2/V2 copy.

1. Inspect allocated GPU type/count, driver, disk, scheduler and network. Use your own GitHub authentication. No HF write token or W&B account is required. Models download from HF; weights/predictions stay on persistent server storage.
2. Install revision/requirements.txt in isolation. Run unit tests, CPU smoke/recovery checks, and actual GPU acceptance. No CPU fallback for scientific runs. No silent changes to model, lengths, prompt batch, seeds, data, sampling or metrics to fit hardware.
3. Paper-declared fields override old launcher defaults. Prospective choices and released data collisions are explicit. These are controlled reruns, not proven reproduction of the original paper. Keep all controls on the same data/SID map/SFT/evaluation and GPU count.
4. Run all153 implemented public trainings and associated pilots, evaluations and diagnostics using README. Reuse the4 SFT checkpoints created during acceptance. Do not run the old scripts in parallel. Do not infer permission to purchase resources or use proprietary data.
5. Resume the same command/code/path/GPU count after interruption. Do not delete checkpoint evidence or bypass hash checks. If a fix is needed, preserve old evidence, record the patch and rerun acceptance; do not mix incompatible runs.
6. Distinguish implemented public completion from the full reviewer program. No faithful LUFFY/BREAD/Prefix-RFT/full V-STAR, internal-task or E8 result is produced by this queue. Do not fill those table cells or relabel existing controls as those algorithms.
7. Review reports/SESSION/RESULTS.md, fill hardware, dependency versions, scientific findings/failures and server retention/retrieval details; reseal the report. Submit only lightweight reports and reviewed code fixes to this same repository with your authorized account; never commit weights, raw predictions, tokens or proprietary logs. Return the commit/PR link. Do not submit the paper or contact reviewers.
