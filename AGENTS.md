# AGENTS.md

## Scope

This is the active clean-rebuild workspace for TRENCH-IDS. Read [METHODOLOGY.md](METHODOLOGY.md) and [FLOW.md](FLOW.md) completely before changing anything. Historical research is preserved in `archive/`; the original Step 1 layout is frozen at `step1-frozen` and Phase 2 at `phase2-frozen`.

Phases 0–6 are formally researcher-approved and closed. Step 6.5 and methodology v1.7 were approved on 2026-12-16; verdict `PASS_RESEARCHER_APPROVED`, status `CLOSED_RESEARCHER_APPROVED`. The final commit, push and annotated `phase6-frozen` tag are authorized and require separate verification. Phase 7 remains unauthorized. Professor approval remains separate.

## Human-guided workflow

- The researcher owns methodological and operational choices. Obtain explicit approval for every new operation; approval of a design or closure package does not authorize later implementation.
- Implement only the approved operation. Do not add speculative features, experiments, scripts, reports, packages or future-phase code.
- Before implementation, explain purpose, inputs, assumptions, mathematics, alternatives, expected output, a small example, verification and failure handling.
- After implementation, show exact changes, outputs and tests, then stop for researcher review.
- Do not commit, stage, push, create or modify tags without explicit authorization.
- Preserve raw datasets, publisher metadata, `archive/`, Phase 1–3 evidence, frozen tags and approved local data artifacts.

## Frozen Phase 2 artifacts

- The prepared `data/processed/NF-UNSW-NB15-v3/F0-v1/train/` directory and `temporal_exclusions.json` are immutable.
- The Phase 2 root manifest is a closure snapshot. A separately authorized held-out operation may update only the root index and must leave the train arrays, train manifest and exclusions unchanged.
- The separately authorized `data/processed/NF-UNSW-NB15-v3/F0-v1-validation/` root is a protected Phase 5 evaluation artifact. It must not update or replace the frozen training root. Test preparation remains unauthorized.
- Preprocessing is single-process. Never delete, overwrite or regenerate F0-v1 to satisfy a check; verification is read-only.

## Protected Phase 3 artifacts

- The reviewed [task constructor](src/task_construct.py) and [77-test suite](tests/test_task_construct.py) are approved identities and must not be changed without a new authorized implementation operation.
- The only prepared task configuration is `data/tasks/NF-UNSW-NB15-v3/F0-v1/task-v1/train/w10000/unique-benign-v1/`. Its 18 files, five child canonical identities, configuration canonical identity and `sequences.json` are protected from overwrite, regeneration, relocation or deletion.
- The task-specification fingerprint is `78e6edcd85dd195a90978e3ebba170109258f4804e0f4a45d78de160614da361`; the configuration canonical fingerprint is `e09d2f8d7063b1787b4484c008d24beac4ba2c492e6f8a840fe0c2a2f126e8a4`.
- Do not materialize the 5-second unique, 30-second unique or 10-second repeated-benign sensitivities without separate approval. Repeated-benign 5/30-second production is unsupported by the current acceptance register.
- Do not prepare validation/test tasks. The strict train-only constructor currently rejects processed roots containing held-out partition directories; any future compatibility change requires explicit independent review.
- Preserve [phase3_results.json](evidence/phase-3/phase3_results.json) and [verification_bundle.zip](evidence/phase-3/verification_bundle.zip). The closure record includes formal researcher approval; the bundle preserves original execution evidence.
- Task construction and preprocessing are single-controlled-process operations. Do not run concurrent preparation or mutation.

## Protected Phase 4 artifacts

- The reviewed [graph constructor](src/graph_construct.py) and [12-test graph suite](tests/test_graph_construct.py) are approved identities and must not be changed without a new authorized implementation operation.
- One graph is constructed lazily per authorized task window. Do not persist or cache a graph dataset, truncate graphs, drop records or introduce new relations without approval.
- Preserve the six-node, seven-relation and fourteen-edge representation; frozen F0-v1 Flow features; constant auxiliary features; directed HostPair identities; protocol-qualified ports; and exact valid L7 byte identities.
- Trusted loading must remain bound to the verified task configuration, authoritative preprocessing manifest and consumed file identities. Learner-facing graph objects must not expose unrestricted arrays or raw structural identities.
- Preserve [phase4_results.json](evidence/phase-4/phase4_results.json) and [verification_bundle.zip](evidence/phase-4/verification_bundle.zip). The closure record includes final researcher approval; the bundle preserves the original audit evidence.

## Protected Phase 5 implementation and evidence

- Preserve [models.py](src/models.py), [train.py](src/train.py), [validation.py](src/validation.py) and [test_models.py](tests/test_models.py) at their approved identities. Do not change architectures, initialization, metrics, threshold logic, lazy traversal or validation binding without a separately authorized implementation operation.
- The architecture roles are fixed for closure review: Flat MLP conventional baseline, Host-aware GNN restricted graph baseline, Heterogeneous GNN primary research architecture, and Flat-plus-structural MLP strongest static baseline/proposed transfer comparator.
- Preserve the common recipe: 38-dimensional F0-v1 input, 32-dimensional hidden/relation representations, ReLU, Adam `0.001`, zero weight decay, unweighted mean-per-graph BCE-with-logits, Float32, one graph per chronological cyclic update, 2,297 updates, seeds 11/23/37/53/71, checkpoints 0/23/230/575/1149/2297 and CPU with four PyTorch intra-operation threads.
- Preserve `data/experiments/phase5/step53/` and `step54/` checkpoints, learning curves and results as ignored local evidence. Do not overwrite, resume or reinterpret a run as a new seed.
- Preserve [phase5_results.json](evidence/phase-5/phase5_results.json) and [verification_bundle.zip](evidence/phase-5/verification_bundle.zip). Published driver copies are documented portability derivatives because the private originals contained personal absolute paths; original identities remain recorded.
- Static validation-development artifacts remain frozen. Phase 6 transfer used only the separately authorized matrix and does not authorize continual learning, natural-traffic evaluation or test access.

## Protected Phase 6 implementation and evidence

- Preserve [transfer.py](src/transfer.py) and [test_transfer.py](tests/test_transfer.py) at their closure-candidate identities. They reuse the frozen Phase 5 architectures and implement provenance-bound reference loading, the five approved arms, trainable-only frozen optimizers, zero-shot ordering and matched transfer metrics.
- Preserve `data/experiments/phase6/step63/` and `step64/` as ignored original evidence. Do not overwrite completed checkpoints or curves, resume a completed fit, discard partial-attempt evidence or reinterpret reused fits as independent runs.
- Preserve the 175 logical configurations, 155 unique fits, 321,580 completed new-fit updates and 1,050 logical checkpoint measurements. Discarded host-interruption computation is separate and must not be added to scientific exposure totals.
- Preserve [phase6_results.json](evidence/phase-6/phase6_results.json), [phase6_final_report.md](evidence/phase-6/phase6_final_report.md) and [verification_bundle.zip](evidence/phase-6/verification_bundle.zip) at their final approved identities. The original Step 6.4 results remain private and byte-identical; the bundled derivative changes only one personal executable path and is explicitly distinguished by fingerprint.
- The ±0.001 final-transfer classification margin is descriptive, not an equivalence test. Retain negative, negligible and contradictory results. Do not select seeds, tune the frozen recipe or replace the primary final-budget endpoint.
- Phase 6 findings concern supervised controlled validation-development populations. They do not establish relation-specific transfer, continual retention, natural-traffic generalization, reserved-test performance or Heterogeneous superiority over Structural.

## Information-access and learner rules

- Keep researcher orchestration, learner access and evaluator access logically separate.
- No future-task features, labels, membership, fitted statistics, representations or graph structure may reach the learner before task introduction.
- Do not expose all-class researcher statistics, the global ownership inventory, global supervision or unrestricted processed-array handles to learner code.
- Use only a trusted, task-scoped reader after researcher-level verification. Logical API isolation is not an operating-system sandbox.
- Filter task membership before graph-local statistics, vocabularies, aggregates or edges are computed. Never construct all-task/all-split graphs and rely only on label masking.
- Fit no global preprocessing state. Validation/test data cannot define normalization, imputation, vocabularies, masks or model selection.
- Endpoint IDs, absolute timestamps, record IDs, labels and attack codes are metadata, not predictive inputs.
- Do not derive graph features or aggregates from ground truth. Do not publish raw IP addresses, packed endpoints, endpoint hashes or endpoint frequency keys.
- Preserve exact valid L7 identities outside F0. Do not fit a service vocabulary from unauthorized populations or fabricate a shared unknown identity.
- Never silently truncate graphs, drop records or reassign task membership. Fail closed and report oversized-graph or support problems.

## Engineering rules

- Prefer readable direct functions, minimal dependencies and bounded-memory processing suitable for the approved 16 GB machine.
- Do not install packages without approval.
- Fail closed on checksum, schema, count, validity, authorization, temporal, conservation or publication errors. Never silently repair, clip, wrap, impute or reassign records.
- Preserve stable dataset-qualified record IDs, exact physical-window membership and deterministic ordering.
- Distinguish measured results from expectations. Report negative results, unavailable evidence and limitations; hashes establish consistency, not authentication.
- No additional model or transfer training, validation/test preparation, sensitivity construction, relation masking, continual-learning implementation or ToN-IoT processing is authorized by the Phase 6 closure preparation.

## Current gate

Only the authorized nine-path Phase 6 closure commit, push and annotated `phase6-frozen` tag operation is permitted. Verify the tag against the exact closure commit and preserve every frozen/local experiment artifact. Do not begin Phase 7, run more transfer experiments or access test data without separate researcher authorization.
