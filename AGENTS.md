# AGENTS.md

## Scope

This is the active clean-rebuild workspace for TRENCH-IDS. Read [METHODOLOGY.md](METHODOLOGY.md) and [FLOW.md](FLOW.md) completely before changing anything. Historical research is preserved in `archive/`; the original Step 1 layout is frozen at `step1-frozen` and Phase 2 at `phase2-frozen`.

Phases 0–3 are formally researcher-approved and closed. Steps 4.1–4.4 are researcher-approved. Step 4.5 has prepared methodology v1.5 and the Phase 4 closure package with status `READY_FOR_RESEARCHER_APPROVAL`; Phase 4 is not yet formally closed or frozen. Professor approval is separate. Phase 5 is not authorized.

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
- Validation and test preparation remain unauthorized. Do not create, inspect or transform their feature arrays.
- Preprocessing is single-process. Never delete, overwrite or regenerate F0-v1 to satisfy a check; verification is read-only.

## Protected Phase 3 artifacts

- The reviewed [task constructor](src/task_construct.py) and [77-test suite](tests/test_task_construct.py) are approved identities and must not be changed without a new authorized implementation operation.
- The only prepared task configuration is `data/tasks/NF-UNSW-NB15-v3/F0-v1/task-v1/train/w10000/unique-benign-v1/`. Its 18 files, five child canonical identities, configuration canonical identity and `sequences.json` are protected from overwrite, regeneration, relocation or deletion.
- The task-specification fingerprint is `78e6edcd85dd195a90978e3ebba170109258f4804e0f4a45d78de160614da361`; the configuration canonical fingerprint is `e09d2f8d7063b1787b4484c008d24beac4ba2c492e6f8a840fe0c2a2f126e8a4`.
- Do not materialize the 5-second unique, 30-second unique or 10-second repeated-benign sensitivities without separate approval. Repeated-benign 5/30-second production is unsupported by the current acceptance register.
- Do not prepare validation/test tasks. The strict train-only constructor currently rejects processed roots containing held-out partition directories; any future compatibility change requires explicit independent review.
- Preserve [phase3_results.json](evidence/phase-3/phase3_results.json) and [verification_bundle.zip](evidence/phase-3/verification_bundle.zip). The closure record includes formal researcher approval; the bundle preserves original execution evidence.
- Task construction and preprocessing are single-controlled-process operations. Do not run concurrent preparation or mutation.

## Phase 4 closure-candidate artifacts

- The reviewed [graph constructor](src/graph_construct.py) and [12-test graph suite](tests/test_graph_construct.py) are approved identities and must not be changed without a new authorized implementation operation.
- One graph is constructed lazily per authorized task window. Do not persist or cache a graph dataset, truncate graphs, drop records or introduce new relations without approval.
- Preserve the six-node, seven-relation and fourteen-edge representation; frozen F0-v1 Flow features; constant auxiliary features; directed HostPair identities; protocol-qualified ports; and exact valid L7 byte identities.
- Trusted loading must remain bound to the verified task configuration, authoritative preprocessing manifest and consumed file identities. Learner-facing graph objects must not expose unrestricted arrays or raw structural identities.
- Preserve [phase4_results.json](evidence/phase-4/phase4_results.json) and [verification_bundle.zip](evidence/phase-4/verification_bundle.zip). They are closure-preparation evidence until final researcher approval.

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
- No model training, validation/test preparation, sensitivity construction or ToN-IoT processing is authorized by the Phase 4 closure candidate.

## Current gate

The current permitted action is final researcher review of Step 4.5. Preserve all frozen and closure-candidate artifacts. Do not commit, push, create a `phase4-frozen` tag or begin Phase 5 without separate researcher approval.
