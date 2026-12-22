# [RFC]: Weight Transfer Roadmap Q1 2027

Published RFC: [vllm-project/vllm-ascend#27712](https://github.com/vllm-project/vllm-ascend/issues/27712) (author: Liccol).

## Motivation

An RL job updates its rollout engine throughout training. A successful synchronization must deliver the intended policy version, rebuild the runtime state consumed by NPU kernels, and make the next rollout use that version. Transfer completion alone does not establish correctness.

The Q1 work addresses three parts: support more update workflows, reduce synchronization overhead through suitable transports and planned loading, and make model coverage easier to maintain. Each of the nine workstreams has its own deliverable and acceptance criteria. Transaction consistency, failure handling, graph safety, and performance measurement are requirements within these workstreams.

There is already a merged foundation: [HCCL inheritance #18944](https://github.com/vllm-project/vllm-ascend/pull/18944), [BF16 Qwen Direct Reload #22493](https://github.com/vllm-project/vllm-ascend/pull/22493), and [draft IPC ACLGraph tests #24745](https://github.com/vllm-project/vllm-ascend/pull/24745). Their merge status does not establish every model, packing mode, topology, or paired-version combination. Q1 extends and validates this foundation rather than restarting it.

## Principles and scope

- **Reuse upstream orchestration.** Keep portable planning, loading, and lifecycle behavior upstream; retain Ascend code for NPU formats, streams, IPC mappings, and communication. Compare the current main and supported release pairings before choosing an interface.
- **Separate lifecycle responsibilities.** Transfer owns payload delivery and buffer lifetime; reload owns checkpoint-to-runtime conversion; sleep/wake owns memory reclamation. Recovery must establish that old writers have stopped before starting a repair update.
- **Declare support precisely.** Record model, precision, reload mode, transport, packing, parallelism, hardware, and software revisions. A reduced model or skipped combination is not full-model acceptance.
- **Require observable updates.** Use distinguishable payloads and independent references. Preserve graph-visible storage where original-graph replay is part of the declared contract.
- **Measure the affected path.** Report update latency, inference pause, and memory costs. Do not infer a benefit from fewer loader calls, shared handles, or a new transport name.

This roadmap covers full-weight updates and the adapter-synchronization part of RL LoRA. General sleep-mode optimization, routing replay, batch invariance, and serving-only LoRA kernels remain with their own roadmaps. Cross-lifecycle integration tests are in scope. Arbitrary structural model changes, concurrent inference on partially written weights, automatic rollback, and resuming from a failed bucket are not Q1 promises.

## Proposed change

### 1. Support Direct Weight Reload

Tracking: [#22836 — Support Direct Weight Reload](https://github.com/vllm-project/vllm-ascend/issues/22836).

- Reuse upstream Direct Reload's checkpoint layout recording, writable views, and start/finish lifecycle. Adapt Ascend physical formats and post-load processing while preserving graph-visible storage and loader metadata.
- Complete the BF16 target-model path, starting with full Qwen3 dense/MoE on A3 and then the Qwen3.5 text backbone. Validate fused MC2/MegaMoE and other model-specific derived state incrementally.
- Cover the declared HCCL/IPC, packed/unpacked, eager/graph combinations. Add sleep integration after the corresponding no-sleep path works. Keep Layerwise regression coverage; quantized adaptations follow their own acceptance scope.

Accepted Direct Reload configurations with independent cold-load comparisons, repeated changed-weight updates, and retained-storage/original-graph evidence where required.

### 2. Support draft-model weight updates

Tracking: [#25794 — Draft Model Weight Update Support](https://github.com/vllm-project/vllm-ascend/issues/25794).

- Complete HCCL/IPC target-versus-draft session selection, update lifecycle, and cleanup for selected MTP/EAGLE3/DFlash/DSpark configurations.
- Handle shared embeddings/LM heads, multi-batch completeness, derived draft state, and target-only updates across level-2 sleep. Validate paired disk reload separately where supported.
- Cover target-only, draft-only, and alternating updates. For a fixed target, exercise `D0 -> D1 -> D0` and inspect draft tensors/proposals, per-rank state, and retained graph storage.

**Q1 deliverable:** a declared draft-model/transport/packing matrix with real inference evidence. Final target tokens alone do not prove the draft updated. Weight Checker integration is tracked independently in workstream 8.

### 3. Support sharded RDT with HIXL

Tracking: [#26950 — Sharded Ray Direct Transport on Ascend](https://github.com/vllm-project/vllm-ascend/issues/26950).

- Enable the upstream `sharded_rdt` workflow through Ascend HIXL: publish training weights, expose registered source memory, and let inference workers pull the required slices.
- Reuse upstream ownership, bucket scheduling, destination planning, and reload behavior. Coordinate the publish, pull/reload, and validation series [#24879](https://github.com/vllm-project/vllm-ascend/pull/24879), [#24880](https://github.com/vllm-project/vllm-ascend/pull/24880), and [#24881](https://github.com/vllm-project/vllm-ascend/pull/24881).
- Validate registration lifetime, descriptor bounds, read acknowledgements, and local receive-slot reuse. Release source memory only when remote reads are confirmed complete; protect destination-copy completion separately.

Add a declared trainer/rollout topology with repeated changed-weight verification and a reproducible benchmark against packed HCCL. Report initialization and steady-state costs separately, including gathering, packing, transfer, reload, and memory use.

### 4. Support HCCL M2N weight transfer

Tracking: [#25611 — HCCL M2N sharding-aware backend](https://github.com/vllm-project/vllm-ascend/issues/25611).

- Provide the `hccl_m2n` path for redistributing weights between M training ranks and N rollout ranks with different shard layouts.
- Reuse the upstream M2N control plane and loading contracts, adapting the payload transport to HCCL. Coordinate the low-level P2P binding, engine integration, and optional packed-batching work.
- Validate source/destination agreement, rank-local slices, collective/P2P ordering, supported dtypes and physical formats, direct/staged/fallback destinations, and asynchronous buffer lifetime.

Add correctness and performance evidence for a selected M-to-N topology, followed by additional layouts as validated. Define unsupported PP/EPLB/other combinations explicitly. Sharded RDT and M2N are independent workstreams; neither requires the other to land.

### 5. Integrate shared LoadPlan

Tracking: **no dedicated Ascend issue yet**. Upstream references include [shared LoadPlan #65235](https://github.com/vllm-project/vllm/pull/65235), [pieces-based exploration #68065](https://github.com/vllm-project/vllm/pull/68065), and [M2N integration #71384](https://github.com/vllm-project/vllm/pull/71384).

- Reuse the common planner to resolve checkpoint tensors into runtime destinations, slices, casts, and loader fallback rather than reproducing model loading logic per backend.
- Integrate ordinary HCCL first; investigate NPU IPC's API and ownership requirements; connect M2N and sharded RDT to the shared plan as their backends become available.
- Scope plans to the relevant model/session, reset invalid assumptions on reinitialization, and validate direct writes, casts, fallback, metadata changes, and repeated updates. For IPC and packed paths, preserve stream ordering and source-buffer ownership.

Add a per-backend integration matrix, model correctness results, and measured update/pause latency, peak memory, and direct/fallback volume. Keep API-dependent IPC work explicit. LoadPlan reduces loading work where demonstrated; broadcast bytes do not automatically decrease.

### 6. Support multi-source HCCL broadcast

Tracking: **no dedicated Ascend issue yet**. Existing implementation reference: [PR #20419](https://github.com/vllm-project/vllm-ascend/pull/20419).

- Let different training ranks broadcast the parameters they own, including nonzero source ranks and partitioned trainer stages.
- Reuse upstream ownership planning and source-rank mapping. Preserve the default rank-0 behavior when ownership is not specified.
- Validate sparse/nonzero source ranks, multiple owners, gather participation by non-sending ranks, consistent collective ordering, and packed/unpacked execution.

Add a multi-trainer model test with distinguishable payloads, correct post-update inference, and a single-source regression. This extends ordinary broadcast; M2N shard redistribution remains workstream 4.

### 7. Refactor E2E tests for stronger reuse

Tracking: [#27539 — Reusable model coverage](https://github.com/vllm-project/vllm-ascend/issues/27539).

- Separate model descriptions, ordered metadata, synthetic payload generation, checkpoint preparation, and scenario selection. Reuse the common behavior while retaining model-specific layouts, buffers, and device placement.
- Share reference-generation and update-verification steps where their semantics match. Preserve transport-specific sleep/wake, rank coordination, timeout, and teardown requirements.
- Make changed-update detection, restoration, repeatability, draft isolation, and graph checks explicit. Preserve coverage during refactoring; review sequence changes and CI expansion separately.

Continue the existing [#26932](https://github.com/vllm-project/vllm-ascend/pull/26932) and [#27263](https://github.com/vllm-project/vllm-ascend/pull/27263) series.

Adding a model should primarily require a model/weight-source description and scenario selection. Demonstrate unchanged collection and payload behavior, with representative NPU regressions for refactored paths.

### 8. Extend Weight Checker coverage

Baseline: [Ascend NPU support #18500](https://github.com/vllm-project/vllm-ascend/pull/18500) is merged. Follow-up references: upstream [target/draft/both selection #68642](https://github.com/vllm-project/vllm/pull/68642) and [multi-worker reset coordination #69514](https://github.com/vllm-project/vllm/pull/69514).

- Reuse upstream checker APIs and checksum utilities; adapt target/draft/both selection when available in the supported pairings.
- Verify worker/rank identity, per-round state reset, multi-worker coordination, and checksum baselines tied to the intended payload version.
- Exercise checksum/reset/update/compare on real NPU paths. Confirm wrong, omitted, or stale weights are detected for the selected model scope, and a previous round's result cannot satisfy the next round.

Add named target and draft checker cases across their declared worker/transport configurations. Document destructive reset and recovery requirements. Parameter checksums supplement derived-state, graph, and inference checks; they do not establish those properties or imply LoRA coverage.

### 9. Support LoRA weight updates

Tracking: [#25798 — LoRA for RL Post-Training](https://github.com/vllm-project/vllm-ascend/issues/25798); upstream [#70525](https://github.com/vllm-project/vllm/issues/70525).

- Adapt the upstream in-memory adapter-update workflow, starting with one selected HTTP or IPC route and expanding to other supported transports through separate validation.
- Define repeated same-name adapter replacement, adapter version/identity, prefix-cache behavior, and failure handling so subsequent inference uses the new adapter.
- Validate base-weight reload with LoRA enabled as a separate scenario. Reuse existing adapter loading and model mappings; keep serving-only kernel/model extensions in their own scope.

Add a runnable RL recipe and model E2E coverage with distinguishable adapter versions and correct cache behavior. Record supported update routes and remaining gaps explicitly.

## Summary matrix

| No. | task                      | Tracking | Main deliverable |
| --- |---------------------------| --- | --- |
| 1 | Direct Reload             | [#22836](https://github.com/vllm-project/vllm-ascend/issues/22836) | Accepted model/runtime/transport configurations |
| 2 | Draft-model updates       | [#25794](https://github.com/vllm-project/vllm-ascend/issues/25794) | Independent target/draft synchronization and model validation |
| 3 | sharded RDT / HIXL        | [#26950](https://github.com/vllm-project/vllm-ascend/issues/26950) | Receiver-driven sharded updates and measured comparison |
| 4 | HCCL M2N                  | [#25611](https://github.com/vllm-project/vllm-ascend/issues/25611) | Sharding-aware M-to-N redistribution |
| 5 | LoadPlan                  | No dedicated Ascend issue yet | Shared planned loading across the applicable backends |
| 6 | Multi-source broadcast    | No dedicated Ascend issue yet; [PR #20419](https://github.com/vllm-project/vllm-ascend/pull/20419) is an implementation reference | Ownership-based broadcast from multiple training ranks |
| 7 | E2E refactoring and reuse | [#27539](https://github.com/vllm-project/vllm-ascend/issues/27539) | Reusable model metadata, payload preparation, and verification |
| 8 | Weight Checker            | Merged baseline [#18500](https://github.com/vllm-project/vllm-ascend/pull/18500); upstream follow-ups above | Scope selection, round reset, and distributed verification |
| 9 | LoRA updates              | [#25798](https://github.com/vllm-project/vllm-ascend/issues/25798) | In-memory adapter updates and cache-correct inference |

## Dependencies and Q1 planning

- Direct Reload and E2E reuse provide common foundations. Incremental test refactoring must preserve existing assertions and supported combinations.
- Sharded RDT and M2N can proceed independently. Their shared-LoadPlan integration follows the relevant backend and paired upstream interfaces; ordinary HCCL LoadPlan need not wait for either backend.
- Multi-source broadcast is a separate ordinary-HCCL feature. Its ownership routing can be validated independently of M2N.
- Draft synchronization and Weight Checker have separate deliverables. Their combined tests follow the availability of target/draft scope selection. LoRA update integration depends on the selected upstream adapter API.
- Assign owners, exact models/topologies, and monthly milestones during RFC discussion. At the Q1 close, publish accepted configurations, unresolved dependencies, and explicit Q2 carryover. The numbering above does not assign priority or a serial implementation order.

## Common acceptance criteria

Each feature PR must report local model validation on its latest commit, including both repository revisions, hardware, model, topology, commands, and results. Cover the supported IPC/HCCL and packed/unpacked combinations; M2N and RDT require their own backend validation. Compare distinct updates against independent cold-load references. Document unsupported combinations and their reasons; untested cases remain gaps. Incomplete updates must keep inference paused until a verified full repair or restart. Rerun affected validation after relevant production changes.

## Feedback and tracking

CC: maintainers and contributors for Weight Transfer, RL, model loading, NPU runtime, ACLGraph, quantization, speculative decoding, LoRA, and CI. Specific owners are to be confirmed during discussion.

## Source-status and revision notes

Status checked: **2026-12-22**.

- The source inventory found two directly relevant Weight Transfer RFCs authored by Liccol in `vllm-project/vllm-ascend`: #22836 and #27539. Related RFCs above retain their original authors and scopes.
- At the snapshot date, #26932 is open and ready for review; #27263 is open draft. The wording in #27539 describing both as drafts predates that status change. #20419, #23467, and upstream #68065 remain open drafts; upstream #65235 and #71384 are merged. These are source-status checks, not fresh model validation.
- The HIXL workstream follows #26950 and its #24879 -> #24880 -> #24881 series, rather than treating the earlier #21013 draft as the sole implementation plan.

| Revision | Date | Change |
| --- | --- | --- |
| Initial draft | 2026-12-22 | Consolidated #22836 and #27539 into a Q1 roadmap; mapped T1–T9, refreshed key source statuses, and added proposed milestones and acceptance gates. No upstream issue has been published by this task. |
| Scope correction | 2026-12-22 | Reorganized the draft into the nine user-specified workstreams, in the requested order. Split sharded RDT/M2N and draft updates/Weight Checker; made LoadPlan and multi-source broadcast independent items without inventing issue numbers. Moved recovery into shared acceptance requirements and removed unconfirmed priorities/monthly schedules. |
| Review follow-up | 2026-12-22 | Added concise common acceptance criteria, aligned summary rows 2/7 with the reordered sections, corrected the E2E wording, and made the status snapshot date explicit. Synchronized the Chinese translation with the revised English draft. |
| Publication | 2026-12-22 | Published as [vllm-ascend#27712](https://github.com/vllm-project/vllm-ascend/issues/27712) under Liccol using the repository RFC template. The nine workstreams and common acceptance criteria are preserved; template headings and source links were adapted for the issue. |
