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

## Declared SID adaptations of prior baselines (not claimed as upstream reasoning-CoT replications)

All five external baselines share the exact same SFT checkpoint, data stream, valid-SID trie decoding, batch size (32 prompts), group size ($G=16$), learning rate, and 600-step budget, with no DASO prefix reward or separate SFT anchor:

- **`opsd_sid` (OPSD):** Unguided student paths, detached current-model teacher with the training target in context, full valid-support forward KL, no EMA, no separate teacher training.
- **`luffy_sid` (LUFFY, Yan et al., arXiv:2504.14945):** Mixed-policy GRPO with $N_{\text{off}}=1$ ground-truth target SID replacing the weakest raw slot whenever the target is absent (preserving 16 unique SIDs). On-policy rows use standard clipped GRPO + ref-KL; the off-policy trace uses unclipped policy shaping $f(p) = p / (p + \gamma)$ with $\gamma = 0.1$ (assuming behavior $\pi_\phi = 1$ for the ground-truth demonstration) and no ref-KL, averaged across all $G \cdot M$ tokens.
- **`prefix_rft_sid` (Prefix-RFT, Huang et al., arXiv:2507.01679):** Unconditional step-scheduled cosine-decay prefix sampling: $\rho(s) = \frac{1}{2}(1 + \cos(\pi s / (S-1)))$, replacing up to $G/2 = 8$ weakest raw slots with rollouts conditioned on `target[:j]` where $j = \min(M-1, \lfloor u \cdot \rho(s) \cdot M \rfloor)$, $u \sim U(0,1)$, applying a prefix loss mask so GRPO updates act on generated suffixes ($t \ge j$).
- **`bread_sid` (BREAD, Zhang et al., arXiv:2506.17211):** Episode Anchor Search (EAS) triggered only when all 16 raw rollouts miss the target. Binary-searches $j \in \{1, \dots, M-1\}$ for the shortest anchor prefix producing a mixed hit/miss branched rollout group (capping branched samples at the prefix subtree size and backfilling remaining unique slots from `raw` so narrow SID subtrees never fail); updates act on generated suffixes ($t \ge j$).
- **`g2rpo_a_sid` (G²RPO-A, Guo et al., ACL 2026, `2026.acl-long.206`, arXiv:2508.13023):** Splits each group using guidance ratio $\alpha = 0.5$ (8 guided + 8 unguided rollouts) at a shared rounded depth $j = \text{round}(\ell_k) \in \{0, \dots, M-1\}$ initialized at $\ell_0 = M - 1$. At each step end, the DDP-synchronized mean raw hit reward $r_k$ is compared against the moving average $\bar{r}$ over window $T=2$, updating $\ell_{k+1} = \text{clip}_{[0, M-1]}(\ell_k \cdot \text{clip}_{[0.5, 2.0]}((\bar{r} + \epsilon)/(r_k + \epsilon)))$ with $\epsilon = 10^{-3}$ (shortening guidance when reward improves and lengthening it when reward drops; state persisted in `g2rpo_state.json`). Note: this discrete-SID controller uses the clamped inverse ratio to ensure bounded monotone adaptation on 3–4 token SIDs.

## Released data issues (do not silently repair or resplit)

Office: 3459 items /3444 unique SIDs, 15 ambiguous SIDs. Industrial:3686 items /3670 unique SIDs,15 ambiguous SIDs. All collisions are retained for common-protocol comparisons. Primary scores reproduce **SID retrieval** semantics; they are not exact-item accuracy on colliding targets. An unambiguous-target subset is exported separately, along with exact per-level prefix recall (`lv0..lv{M-1}` at `@5/@10/@20`) and stratified breakdowns (history length, train popularity, SID collision, root branching). Fixing collisions requires a new SID map and shared SFT for every method, not changing one ablation.

Training CSVs contain1 exact repeated example in Office and3 in Industrial; retain them consistently. No exact (user,history,target) overlap across the released train/valid/test CSVs was found. Original timestamp/preprocessing provenance cannot be reconstructed from these CSVs. Audit hashes and counts are in data_audit.json.

The manuscript's old Office3B MiniOneRec Hard NDCG@5=.0289 exceeds HR@5=.0252. Do not copy these numbers into new tables. New evaluator enforces NDCG@5 <= HR@5 <= HR@10 and level-recall monotonicity.

## Still not included / external prerequisites

- **Full `V-STAR`:** Requires a separate value-model training and tree-search pipeline not implemented here; if needed, add as a separate implementation rather than relabeling an existing control.
- **Internal-task replication:** Raw data, SFT and SID map are proprietary and absent; only the original environment can run it.
- **External `E8` raw datasets & 4-level SID artifacts:** The workflow, evaluator, SFT loader, and reporter now support arbitrary SID depth $M$, `Qwen2.5-7B-Instruct`, and custom categories via `--suite e8 --categories ... --sizes ...`, but raw larger catalogs (e.g., `Beauty`) and 4-level RQ-VAE indices are not bundled in Git and must be prepared first using `data/` and `rq/`.
- **GPU execution & numerical accuracy:** CPU unit tests do not certify real `Qwen2.5-1.5B/3B/7B` CUDA/NCCL memory, throughput, or scientific results. Run `workflow acceptance` on the target GPU setup before launching scientific runs.

The exported completion field reports `implemented_public_suite_complete` (unfiltered `acl_core` / `legacy153`) or `staged_suite_complete` (sharded or `acl_phase1` / `e8`), with `scientific_coverage: declared_sid_adaptations_excluding_vstar_and_internal`.
