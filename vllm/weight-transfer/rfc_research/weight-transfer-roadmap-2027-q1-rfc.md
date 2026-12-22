# [RFC]: Weight Transfer Roadmap Q1 2027

> **Draft for discussion.** Planning window: January–March 2027. Source status checked on December 22, 2026. This document proposes quarterly priorities; it does not announce support or assign unconfirmed owners.
>
> Following the tracking structure of the [Q4 2026 RL roadmap #19613](https://github.com/vllm-project/vllm-ascend/issues/19613), this RFC brings together Liccol's [Direct Weight Reload #22836](https://github.com/vllm-project/vllm-ascend/issues/22836) and [reusable Weight Transfer E2E coverage #27539](https://github.com/vllm-project/vllm-ascend/issues/27539), with the related transport, draft, recovery, and LoRA proposals. Detailed designs remain in their existing RFCs.

## Motivation

An RL job updates its rollout engine throughout training. A successful synchronization must deliver the intended policy version, rebuild the runtime state consumed by NPU kernels, and make the next rollout use that version. Transfer completion alone does not establish correctness.

Q1 should turn the existing implementations and proposals into a small, explicit set of accepted configurations. The priorities are reliable updates, reusable validation, and measured improvements to synchronization cost. New transport paths should use the same model-loading contract rather than introduce another reload lifecycle.

There is already a merged foundation: [HCCL inheritance #18944](https://github.com/vllm-project/vllm-ascend/pull/18944), [BF16 Qwen Direct Reload #22493](https://github.com/vllm-project/vllm-ascend/pull/22493), and [draft IPC ACLGraph tests #24745](https://github.com/vllm-project/vllm-ascend/pull/24745). Their merge status does not establish every model, packing mode, topology, or paired-version combination. Q1 extends and validates this foundation rather than restarting it.

## Principles and scope

- **Reuse upstream orchestration.** Keep portable planning, loading, and lifecycle behavior upstream; retain Ascend code for NPU formats, streams, IPC mappings, and communication. Compare the current main and supported release pairings before choosing an interface.
- **Separate lifecycle responsibilities.** Transfer owns payload delivery and buffer lifetime; reload owns checkpoint-to-runtime conversion; sleep/wake owns memory reclamation. Recovery must establish that old writers have stopped before starting a repair update.
- **Declare support precisely.** Record model, precision, reload mode, transport, packing, parallelism, hardware, and software revisions. A reduced model or skipped combination is not full-model acceptance.
- **Require observable updates.** Use distinguishable payloads and independent references. Preserve graph-visible storage where original-graph replay is part of the declared contract.
- **Measure the affected path.** Report update latency, inference pause, and memory costs. Do not infer a benefit from fewer loader calls, shared handles, or a new transport name.

This roadmap covers full-weight updates and the adapter-synchronization part of RL LoRA. General sleep-mode optimization, routing replay, batch invariance, and serving-only LoRA kernels remain with their own roadmaps. Cross-lifecycle integration tests are in scope. Arbitrary structural model changes, concurrent inference on partially written weights, automatic rollback, and resuming from a failed bucket are not Q1 promises.

## Proposed change

### 1. Reliable update completion and recovery — P0

References: [transactional and graph-safe updates #16322](https://github.com/vllm-project/vllm-ascend/issues/16322), [failure tracker #22140](https://github.com/vllm-project/vllm-ascend/issues/22140), upstream [recovery #64374](https://github.com/vllm-project/vllm/issues/64374) and [status contract #69590](https://github.com/vllm-project/vllm/issues/69590).

- Align HCCL and NPU IPC behavior from update start through finalization and cleanup. Missing parameters, failed copies, failed finalization, and rank loss must prevent an incomplete model from returning to service.
- Report completion only after every required worker finishes the intended version. A successful rank-local return is insufficient.
- Distinguish a failed payload transfer from a lost control-plane response. Adopt compatible upstream version/status/idempotency interfaces when available; do not create an independent Ascend protocol.
- Establish a bounded recovery procedure: stop scheduling, quiesce or restart affected writers, discard the failed session, reinitialize, retransmit a complete checkpoint, and verify completion before resuming.
- Validate manifest, layout, ownership, and capacity constraints before writes wherever possible. Errors after mutation must remain visible and require repair.

**Q1 exit:** a named HCCL case and a named IPC case reproduce partial failure, keep inference blocked, and recover through a complete distinct update or an explicit process restart. Lost-response handling is tested separately. Timeouts and restart boundaries are documented; returning from a Python method is not proof that a native communicator has stopped.

### 2. Direct Reload and runtime representation correctness — P0, with gated extensions

Reference: [Liccol's Direct Weight Reload RFC #22836](https://github.com/vllm-project/vllm-ascend/issues/22836).

The first acceptance target remains full BF16 Qwen3 dense/MoE on A3, followed by the Qwen3.5 text backbone. Cover eager execution and the selected `FULL_DECODE_ONLY` configuration across HCCL/IPC and packed/unpacked modes. Keep Layerwise coverage as a compatibility check.

Q1 work includes preserving checkpoint loader metadata, completing fused MC2/MegaMoE NZ handling, and refreshing derived weights and retained aliases without replacing allocations used by a captured graph. Extend to existing GLM, DeepSeek, Kimi, MiniMax, and Step cases according to their actual representations and available hardware. List full-model and reduced-model results separately.

Quantization remains a P2 extension, following the priority in #22836: select schemes with owners, retain weights/scales and repeatable post-load processing, and compare against references using the same quantized kernels. BF16 passes do not establish low-precision support. Sleep integration follows a working no-sleep case; it must not repair an otherwise incorrect reload.

**Q1 exit:** publish the accepted configuration matrix with current-revision model evidence, original-graph replay checks where required, and explicit remaining limitations. Do not broaden default enablement on untested configurations.

### 3. Planned loading and scalable data movement — P1

#### 3.1 Shared LoadPlan for HCCL and NPU IPC

Reuse upstream [LoadPlan #65235](https://github.com/vllm-project/vllm/pull/65235) for supported destinations, casts, and loader fallback. Start with ordinary HCCL, measuring the cost of repeated destination resolution and loading. For IPC, validate importer lifetime, asynchronous copy completion, and producer-buffer reuse; follow the public API boundary rather than copying an experimental pieces implementation from [#68065](https://github.com/vllm-project/vllm/pull/68065).

Plans must be scoped to the relevant model/session and invalidated when their assumptions change. Direct Reload support alone does not enable LoadPlan or multiple broadcast sources. Keep these opt-in extensions separately tested. LoadPlan for broadcast can reduce loading work without reducing bytes on the wire.

#### 3.2 Multiple training sources over ordinary HCCL

Continue the existing [multi-source proposal #20419](https://github.com/vllm-project/vllm-ascend/pull/20419). Route parameters by ownership, support nonzero source ranks, and preserve default rank-0 behavior. Validate trainer participation and consistent collective order even for ranks that do not own a parameter.

This supports partitioned training sources; it is not a substitute for sharding-aware redistribution.

#### 3.3 HCCL M2N and HIXL sharded RDT

Coordinate with [HCCL M2N #25611](https://github.com/vllm-project/vllm-ascend/issues/25611) and [HIXL sharded RDT #26950](https://github.com/vllm-project/vllm-ascend/issues/26950). They are alternative data paths with independent prerequisites. Integrate shared destination planning after each backend's basic ownership and completion contract is established.

For M2N, validate source/destination shard agreement, peer ordering, direct/staged/fallback placement, and packed-session consistency. For HIXL, validate descriptor bounds, registration lifetime, read acknowledgements, and receive-slot reuse. A completed remote read and a completed local destination copy are different events. An unconfirmed read must not release its source.

**Q1 exit:** HCCL planned loading and multi-source broadcast have model-level evidence and measured baselines. IPC planning delivers a validated prototype or supported integration, depending on upstream API availability. Each M2N/RDT backend either completes one declared topology with correctness and performance evidence, or records the blocking dependency, owner, and next milestone. Neither transport is accepted through broadcast-only tests.

### 4. Draft-model updates and verification — P1

Reference: [Draft Model Weight Update Support #25794](https://github.com/vllm-project/vllm-ascend/issues/25794).

- Complete target/draft session selection and cleanup across the supported HCCL and IPC paths. Validate shared embeddings/LM heads, multi-batch completeness, and target-only updates across level-2 sleep.
- Use fixed-target `D0 -> D1 -> D0` tests that observe draft tensors and proposals. Final target tokens alone can hide a stale draft. Retain per-rank and original-graph checks.
- Follow upstream target/draft/both Weight Checker work ([#68642](https://github.com/vllm-project/vllm/pull/68642), [#69514](https://github.com/vllm-project/vllm/pull/69514)). Verify scope selection and per-round reset; inject a wrong or missing draft payload. Checker results supplement inference and lifecycle assertions.

**Q1 exit:** a selected speculative configuration has current-head HCCL/IPC evidence for its supported packing modes, target isolation, and relevant sleep/graph behavior. Other drafters remain individually tracked. Unsupported modes carry reasons, not passing marks.

### 5. LoRA synchronization for RL — P1, gated by upstream interfaces

Reference: [RL LoRA #25798](https://github.com/vllm-project/vllm-ascend/issues/25798) and upstream [#70525](https://github.com/vllm-project/vllm/issues/70525).

Select one supported in-memory adapter-update entry point first. Validate repeated replacement of the same adapter, adapter identity/version handling, prefix-cache correctness, update failure, and inference with the new adapter. Test base-weight reload with LoRA enabled separately, because it changes a different set of tensors and cache dependencies.

**Q1 exit:** one runnable RL integration recipe and a model E2E case with distinguishable adapter payloads and correct cache behavior. Additional HTTP/IPC/HCCL entry points are explicit follow-ups; a single successful route does not establish all routes.

### 6. Reusable E2E coverage and evidence — P0, delivered incrementally

Reference: [Liccol's E2E refactoring RFC #27539](https://github.com/vllm-project/vllm-ascend/issues/27539).

Share case descriptions, ordered `ParamMeta`, deterministic tensor generation, and checkpoint preparation. Keep IPC and HCCL runners separate where memory ownership and peer coordination differ. Start with the existing [#26932](https://github.com/vllm-project/vllm-ascend/pull/26932) and [#27263](https://github.com/vllm-project/vllm-ascend/pull/27263) series.

Make each test's purpose explicit: changed-payload detection, restoration, repeatability, draft isolation, or recovery. Verify references differ before using them to detect stale updates. Change default sequences and CI coverage in separate, reviewed steps; preserve meaningful node IDs, marks, and skip reasons.

**Q1 exit:** adding a model usually requires a layout/weight-source description and scenario selection. Special model builders and buffers stay explicit. Collect-only comparisons, payload equivalence, and representative NPU runs demonstrate that refactoring preserved coverage.

## Summary matrix

| Workstream | Priority | Main tracking | Earlier task mapping |
| --- | --- | --- | --- |
| Completion, failure isolation, full-update recovery | P0 | [#16322](https://github.com/vllm-project/vllm-ascend/issues/16322), [#22140](https://github.com/vllm-project/vllm-ascend/issues/22140) | T9 |
| Direct Reload and runtime representations | P0; quantization P2 | [#22836](https://github.com/vllm-project/vllm-ascend/issues/22836) | Shared prerequisite |
| HCCL/IPC planned loading | P1 | Upstream [#65235](https://github.com/vllm-project/vllm/pull/65235), [#68065](https://github.com/vllm-project/vllm/pull/68065) | T1, T2 |
| Multi-source broadcast | P1 | [#20419](https://github.com/vllm-project/vllm-ascend/pull/20419) | T5 |
| M2N / HIXL sharded RDT | P1, backend-dependent | [#25611](https://github.com/vllm-project/vllm-ascend/issues/25611), [#26950](https://github.com/vllm-project/vllm-ascend/issues/26950) | T3, T4 |
| Draft updates and Weight Checker | P1 | [#25794](https://github.com/vllm-project/vllm-ascend/issues/25794); upstream [#68642](https://github.com/vllm-project/vllm/pull/68642), [#69514](https://github.com/vllm-project/vllm/pull/69514) | T6, T7 |
| RL LoRA synchronization | P1, API-dependent | [#25798](https://github.com/vllm-project/vllm-ascend/issues/25798) | T8 |
| Reusable E2E infrastructure | P0 | [#27539](https://github.com/vllm-project/vllm-ascend/issues/27539) | Enables all tasks |

The T1–T9 identifiers refer to the [existing short-term task list](vLLM-Ascend权重更新短期任务清单-20261205.md). They identify scope, not completed implementation.

## Proposed delivery sequence

| Period | Integration focus | Review outcome |
| --- | --- | --- |
| January | Reconcile current main/release behavior; land bounded E2E refactors; establish BF16/Direct and failure-recovery baselines | Owners, exact acceptance configurations, and named gaps agreed; existing production regressions prioritized |
| February | Integrate HCCL planned loading and multi-source work; expand draft validation; prototype IPC planning and one LoRA route | Current-head evidence for independent features; M2N/HIXL integration prerequisites reviewed |
| March | Complete available sharded-backend integrations; selected quantized/model extensions; cumulative regression and performance comparison | Publish accepted configurations, unresolved blockers, and explicit Q2 carryover |

Correctness fixes and independent prototypes can proceed concurrently. Shared-path integration follows their prerequisites. These are proposed review milestones, not individual delivery commitments.

## Validation and acceptance

For every changed capability, publish the tested Ascend commit, paired vLLM commit/tag, hardware, model/checkpoint provenance, precision, topology, reload/graph settings, command, and results. Distinguish local NPU measurements, CPU/mock tests, author reports, and CI.

- **Correctness:** independent cold references for changed payloads; inspect relevant runtime tensors and subsequent inference, including cache invalidation/version behavior after updates. Use `A -> B` for stale-update detection and `A -> B -> A` for restoration; retain repeated A when testing repeatability. Define numerical tolerances for the selected kernels.
- **Graph and sleep:** prove original-graph reuse where promised, inspect retained runtime addresses, and report sleep levels separately. Disk reload diagnoses model conversion but does not replace transport acceptance.
- **Failure and timing:** cover partial transfer, failed finalization, rank departure, response loss, and buffer reuse where applicable. Verify old writers cannot race a repair update. Document bounded cleanup or required restart.
- **Performance and resources:** compare identical hardware, software, model, topology, and load. Report initialization/first-update costs separately from steady state, end-to-end update and pause latency, peak device/host or registered memory, and direct/staged/fallback volume. Record repeats and variation; select thresholds from measurements before default changes.
- **CI cost:** maintain a small diagnostic PR subset and broader scheduled model coverage. Reuse proven fixtures only when payload, model, execution settings, and software match. Track disabled combinations with an owner and issue; lift skips through evidence and a separate coverage decision.

Before merging a Weight Transfer behavior change, its PR description or comments must include local model tests of the latest branch for IPC/HCCL and packed/unpacked combinations supported by that capability. State genuine capability restrictions and their reasons; untested combinations remain gaps. Rerun affected evidence after relevant production changes. M2N/RDT additionally require their own backend acceptance.

## Decisions requested

1. Confirm the initial BF16 model/topology matrix and which configurations require full-model acceptance in Q1.
2. Confirm upstream interface dependencies for IPC planning, recovery/status semantics, and adapter updates before enabling downstream paths.
3. Agree on the first M2N topology and HIXL deployment, with separate owners and acceptance records.
4. Assign workstream owners and hardware capacity; agree on the PR-gating versus scheduled-test budget and performance criteria.

We propose upstream reuse with narrow device adapters. A parallel Ascend orchestration layer would increase compatibility and recovery burden. A single universal E2E runner would obscure transport-specific ordering. Deferring all work until every upstream API settles would block independently testable correctness fixes. Keep those trade-offs explicit in the corresponding implementation RFCs.

## Feedback and tracking

Proposed feedback period: two weeks from issue publication, not from this draft's preparation date. Use the first week to agree on scope and dependencies, and the second to confirm owners, validation capacity, and milestones.

Review progress monthly. A workstream is complete only when its implementation and acceptance evidence are linked. Update the existing sub-RFCs rather than duplicate their detailed designs or stale PR inventories. Carry unfinished work into Q2 with a reason and next action.

CC: maintainers and contributors for Weight Transfer, RL, model loading, NPU runtime, ACLGraph, quantization, speculative decoding, LoRA, and CI. Specific owners are to be confirmed during discussion.

## Source-status and revision notes

- The source inventory found two directly relevant Weight Transfer RFCs authored by Liccol in `vllm-project/vllm-ascend`: #22836 and #27539. Related RFCs above retain their original authors and scopes.
- At the snapshot date, #26932 is open and ready for review; #27263 is open draft. The wording in #27539 describing both as drafts predates that status change. #20419, #23467, and upstream #68065 remain open drafts; upstream #65235 and #71384 are merged. These are source-status checks, not fresh model validation.
- The HIXL workstream follows #26950 and its #24879 -> #24880 -> #24881 series, rather than treating the earlier #21013 draft as the sole implementation plan.

| Revision | Date | Change |
| --- | --- | --- |
| Initial draft | 2026-12-22 | Consolidated #22836 and #27539 into a Q1 roadmap; mapped T1–T9, refreshed key source statuses, and added proposed milestones and acceptance gates. No upstream issue has been published by this task. |
