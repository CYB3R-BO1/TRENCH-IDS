# TRENCH-IDS — Operational flow

**Status:** Phase 0 and Phase 1 were formally closed by researcher approval on 2026-11-30. Step 1.8 and methodology v1.2 are accepted. This roadmap does not authorize Phase 2 implementation.

The authoritative research design is [METHODOLOGY.md](METHODOLOGY.md). Historical research is [archived](archive/). Do not duplicate the methodology here; expand one phase at a time only after researcher discussion.

| Phase | Purpose | Status |
|---|---|---|
| 00 | Research design and information-access protocol | Closed — researcher approved 2026-11-30 |
| 01 | Dataset acquisition and understanding | Closed — researcher approved 2026-11-30 |
| 02 | Data validation and preprocessing | Not started in rebuild |
| 03 | Attack-class analysis and task construction | Archived evidence available; review pending |
| 04 | Heterogeneous graph construction | Not started |
| 05 | Static IDS and relation representations | Not started |
| 06 | Knowledge transfer | Not started |
| 07 | Relation-specific transfer analysis | Not started |
| 08 | Transfer estimation and prototypes | Not started |
| 09 | Continual learning baselines | Not started |
| 10 | Relation-guided mechanism design | Conditional on evidence |
| 11 | Prototype memory lifecycle | Conditional on chosen mechanism |
| 12 | Final evaluation | Not started |

## Operation approval template

For each operation, discuss and record only what is needed:

- ID and objective
- Inputs and assumptions
- Algorithm or mathematical procedure, alternatives and rationale
- Expected output and manually worked example
- Verification, failure handling and resource implications
- Approval status and, after implementation, verification evidence / commit

## Phase 0 approval record

| Step | Decision | Status |
|---|---|---|
| 0.1 | Objective, scope, binary classification and permission to retain historical training traffic within method-specific budgets | Approved |
| 0.2 | Domain-incremental learning, controlled tasks, temporal benign ownership, shared binary head, separate transfer and CL experiments | Approved |
| 0.3 | Researcher/learner/evaluator isolation, preprocessing and graph leakage rules, validation/test separation | Approved |
| 0.4 | Archived protocol retained as reference; static/transfer/relation/estimator/CL/natural comparisons, paired budgets/seeds and fair tuning | Approved |
| 0.5 | AP, transfer advantage, relation contribution, held-out Spearman, final average AP, retention, resources and success criteria | Approved |
| 0.6 | Corrected solo GPU-first execution strategy; lightweight pilot first, measured budgets, no fixed deadline | Revised version approved |
| 0.7 | Consolidated protocol, consistency resolutions, A01–A12 amendments and distinction between fixed/provisional/experimental decisions | Approved 2026-11-30 |

**Closure:** Researcher approved the complete Phase 0 protocol on 2026-11-30. The approved amendments are in [METHODOLOGY.md](METHODOLOGY.md#phase-0-approved-protocol-2026-11-30). Historical archive and tag are preserved. Professor approval, hardware benchmarks, final numerical configurations and empirical hypotheses remain pending. No implementation or experimental result is implied by closure.

## Phase 1 — Dataset acquisition and understanding

The researcher approved Steps 1.1–1.7 individually. Step 1.8 prepared the compact reproducibility evidence below without changing raw or archived data.

| Step | Operation | Status |
|---|---|---|
| 1.1 | Understand NetFlow, flow records and dataset collection methodology | Approved — exporter and collection context reviewed |
| 1.2 | Verify acquisition, version, provenance and local file checksum | Approved — UQ v3 CSV identity verified |
| 1.3 | Inspect raw CSV structure and reconcile row/column counts | Approved — 2,365,424 × 55 reconciled |
| 1.4 | Understand each feature, units, timing and semantics | Approved — publisher definitions audited; unresolved semantics retained |
| 1.5 | Understand raw attack categories and benign traffic | Approved — benign plus nine attack categories reviewed |
| 1.6 | Review distributions and data quality under information-access rules | Approved — conservative training-only feature inspection; temporal/full-label integrity separated |
| 1.7 | Establish preliminary feature configuration and shortcut controls | Approved — F0/F1 roles and environmental risks recorded |
| 1.8 | Review evidence and prepare Phase 1 closure | Approved — Phase 1 formally closed 2026-11-30 |

### Phase 1 evidence and findings

- [step16_inspect.py](evidence/phase-1/step16_inspect.py) reproduces the memory-bounded Step 1.6 inspection with checksum gates, conservative `start <= end < t70` access, deterministic seed-11 reservoirs and the narrow follow-up incorporated.
- [step16_results.json](evidence/phase-1/step16_results.json) records the verified dataset profile, split membership, Q01–Q12 aggregates and endpoint shortcut evidence. Publication review replaced raw endpoint frequency keys and truncated IP hashes with independent within-table ranks, preserving counts, ordering and label associations but intentionally omitting cross-table identity linkage. This is a reporting-only correction; historical commits are retained.
- [feature_dictionary.csv](evidence/phase-1/feature_dictionary.csv) preserves all 55 raw columns and the approved preliminary roles: 24 core, 10 conditional, 11 excluded, 6 structural, 2 temporal and 2 supervisory. F0 has 38 candidate dimensions (22 numerical plus two eight-bit flag encodings).
- Important findings include 23 graph-training and 13 graph-validation boundary-crossing flows; 227 historical-screening train records in graph validation and 480 screening-validation records in graph test; 342,250 packet-histogram mismatches; exact maximum-packet and TCP-flag-OR agreement; empirical throughput-formula agreement; and four source-host groups associated with all conservative malicious flows.
- Step 1.8 independently reconciled the original and reproduced machine evidence. One auxiliary original Q03 counter was fourfold overcounted; per-candidate Q03 results were unaffected. The original consolidated script also omitted the narrow follow-up, now incorporated in the preserved program.

### Outstanding Phase 2 issues

- Complete the unresolved A10 historical information-exposure audit and define clean confirmatory handling if required.
- Decide retention/masking rules for boundary-crossing flows, invalid or undefined values and protocol-conditional fields.
- Validate final applicability, transformations, encoded order, TCP-window scaling, codebooks and stable row identifiers using permitted data only.
- Control endpoint, TTL, port, protocol and L7 capture-environment shortcuts; keep labels and raw attack categories out of learner inputs.
- Verify physical-window isolation and graph-local computation before constructing any task or graph.

**Closure:** The researcher accepted Step 1.8 and methodology v1.2 on 2026-11-30, formally closing Phase 1. No preprocessing, graph construction or model-training operation follows automatically; Phase 2 requires separate discussion and approval.
