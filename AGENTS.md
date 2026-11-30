# AGENTS.md

## Scope

This is the active clean-rebuild workspace for TRENCH-IDS. Read [METHODOLOGY.md](METHODOLOGY.md) and [FLOW.md](FLOW.md) completely before changing anything. Historical research is preserved in `archive/`; the original Step 1 layout is frozen at tag `step1-frozen`.

Phase 0 and Phase 1 are closed. Phase 2 technical work and the verified UNSW F0-v1 training execution are approved; Step 2.11 closure preparation awaits final researcher review. Professor approval is separate. Phase 3 implementation is not authorized.

## Human-guided workflow

- The researcher owns methodological and operational choices. Obtain explicit approval for each new operation; approval of a phase design does not authorize later implementation.
- Implement only the approved operation. Do not add speculative features, experiments, scripts, reports, packages or future-phase code.
- Before implementation, explain purpose, inputs, assumptions, mathematics, alternatives, expected output, a small example, verification and failure handling.
- After implementation, show the exact diff, outputs and tests, then stop for researcher review.
- Do not commit, push, create or modify tags without explicit authorization.
- Preserve raw datasets, publisher metadata, `archive/`, Phase 1 evidence, frozen tags and the approved processed training artifacts.

## Frozen Phase 2 artifacts

- The prepared training directory `data/processed/NF-UNSW-NB15-v3/F0-v1/train/` and `temporal_exclusions.json` are immutable after approval.
- The current root manifest is the Phase 2 closure snapshot. A later explicitly authorized validation/test operation may update the root index but must not modify the frozen train arrays, train manifest or exclusions.
- Validation and test preparation remain unauthorized. Do not create, inspect or transform their feature arrays.
- Preprocessing is single-process. Do not run concurrent preparation or modification of the source dataset.
- Do not delete, overwrite or regenerate the existing F0-v1 output to satisfy a check. Verification is read-only.

## Information-access and model-input rules

- Keep researcher orchestration, learner access and evaluator access logically separate.
- No future-task features, labels, fitted statistics, representations or graph structure may reach the learner before authorization and task introduction.
- Do not construct all-task or all-split graphs and rely merely on label masking; filter membership before graph-local statistics, vocabularies and edges are computed.
- Fit no global preprocessing state. F0-v1 uses only fixed domain transformations; validation/test data cannot define normalization, imputation, vocabularies or masks.
- Endpoint IDs, absolute timestamps, record IDs, Label and Attack are metadata, not predictive inputs.
- Preserve exact valid raw L7 identities outside F0. Do not fit a service vocabulary from unauthorized populations or fabricate a shared unknown-service identity.
- Do not publish raw IP addresses, reversible packed endpoints, deterministic endpoint hashes or endpoint frequency keys. Documentation-range synthetic examples are permitted when identified.
- Keep raw and processed datasets, caches, checkpoints and large generated artifacts out of Git.

## Engineering rules

- Prefer readable direct functions, minimal dependencies and bounded-memory processing suitable for the approved 16 GB machine.
- Do not install packages without approval.
- Fail closed on checksum, schema, count, validity, authorization or publication errors. Never silently drop, repair, clip, wrap, impute or reassign records.
- Preserve stable dataset-qualified record IDs and deterministic ordering.
- Report negative results, limitations and unavailable evidence; do not invent claims or treat hashes as cryptographic authentication.

## Current gate

The only permitted action is researcher review and possible final acceptance of Step 2.11. No Phase 3 task construction, graph construction, benign allocation, validation preparation or model training is authorized.
