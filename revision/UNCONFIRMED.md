# What is known, implemented, or still missing

This is a prospective controlled rerun, not a recovered original experiment. The upstream source is b1551dff6932207677dff2fed28cd1e2e0b6daff; manuscript source is the 2026-11-14 revised DASO draft.

## Public-code differences found before implementation

- `rl.py --daso` aliases Sibling-GRPO advantage blending. It does not implement the paper's budget/profile allocator, suffix-only updates or SFT anchor. The revision entrypoint does implement those mechanisms; it never calls that alias.
- Original launchers use beam rollout, synchronized reference policy, epoch-based training and SFT batch1024. The paper requires stochastic raw groups, fixed SFT reference, 600 updates, and SFT batch128. Revision enforces the paper choices.
- The legacy objective does not implement clipped old-policy ratios. Revision records detached rollout-policy log probabilities and applies the clipped token objective, identical across GRPO controls. There is one update per sampled batch: clipping may be inactive before the update and must not be overstated as evidence.
- Public `rl.py` mixes next-item and auxiliary alignment prompts. The paper does not define the RL mixture. Revision uses next-item training rows only for every method, explicitly prospective. SFT retains the three original public data builders (next-item, item features and fused sequence recommendation).
- Training and evaluation have different upstream prompt templates. Revision preserves each exactly; no target-prefix guidance is used for evaluation.
- No original SFT weights, run manifests, model revisions, historical seed logs, original rollout temperature or original duplicate-retry convention are provided. Four shared SFT checkpoints are rebuilt once (or supplied using `--sft-map`). New initialization cannot establish exact reproduction of old paper values.

## Frozen prospective conventions

See protocol.json. RL effective batch32 **prompts** (each prompt has16 candidates), per-device microbatch1; single-node DDP; AdamW, cosine schedule, warmup.03, gradient clip.3; temperature1; clip.2; population reward std plus1e-4; seeds11/22/33. Sampling draws valid SIDs, rejects duplicate full SIDs, and fails if16 distinct raw candidates cannot be obtained after128 retry draws. Guided collisions retry up to128; impossible guided slots retain their original raw candidate. Full-depth guidance can yield only one distinct target, so realized budgets can be below requested budgets. Both requested and realized budgets/retries are logged. These choices address omissions, not facts recovered from the original run.

All forced SID tokens, including every token at j=M, are excluded from policy-gradient and reference-KL terms. Their rewards remain in full-group statistics unless the active-only control is selected. The separate SFT anchor supervises the full target SID. Only the three SID tokens are action tokens; no EOS/newline action is added. Scores are renormalized over the same valid-next-token trie support as generation. Deduplication/replacement still makes this a conditional surrogate, not an unbiased on-policy estimator.

OPSD is a declared **SID adaptation**: unguided student paths, detached current-model teacher with the training target in context, full valid-support forward KL, no EMA, no separate teacher training. It is not called a faithful replication of every upstream OPSD setting.

## Released data issues (do not silently repair or resplit)

Office: 3459 items /3444 unique SIDs, 15 ambiguous SIDs. Industrial:3686 items /3670 unique SIDs,15 ambiguous SIDs. All collisions are retained for common-protocol comparisons. Primary scores reproduce **SID retrieval** semantics; they are not exact-item accuracy on colliding targets. An unambiguous-target subset is exported separately. Fixing collisions requires a new SID map and shared SFT for every method, not changing one ablation.

Training CSVs contain1 exact repeated example in Office and3 in Industrial; retain them consistently. No exact (user,history,target) overlap across the released train/valid/test CSVs was found. Original timestamp/preprocessing provenance cannot be reconstructed from these CSVs. Audit hashes and counts are in data_audit.json.

The manuscript's old Office3B MiniOneRec Hard NDCG@5=.0289 exceeds HR@5=.0252. Do not copy these numbers into new tables. New evaluator enforces NDCG@5 <= HR@5 <= HR@10.

## Not implemented / not silently claimed complete

- E1 faithful LUFFY, BREAD, Prefix-RFT, full V-STAR: absent from DASO source; the SID adaptations and (for V-STAR) value-training/search pipeline are not supplied. Do not relabel uniform/first-depth controls as those algorithms. They require separate implementations and validation in this same repository.
- Internal-task replication: raw data, SFT and SID map are proprietary and absent; only the original environment can run it.
- E8 Beauty/larger catalog,7B,controlled four-level SID construction: not covered by the public four-setting queue. A larger catalog must actually be verified; mapping/SFT must be rebuilt and all controls paired.
- E7 strongest new *faithful* competitor: the current queue repeats OPSD-SID, but cannot select among unimplemented competitors.
- GPU execution, wall-time, memory and numerical accuracy have not been verified on the author's Mac. The cluster agent must complete acceptance; CPU tests cannot certify scientific readiness.

The exported completion field says `implemented_public_suite_complete`, never “all reviewer experiments complete.”
