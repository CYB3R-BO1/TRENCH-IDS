# TRENCH-IDS — Operational flow

**Status:** Methodology v1.1; Phase 0 formally closed by researcher approval on 2026-11-30. Phase 1 discussion begins. This is a roadmap, not approval to implement any operation.

The authoritative research design is [METHODOLOGY.md](METHODOLOGY.md). Historical research is [archived](archive/). Do not duplicate the methodology here; expand one phase at a time only after researcher discussion.

| Phase | Purpose | Status |
|---|---|---|
| 00 | Research design and information-access protocol | Closed — researcher approved 2026-11-30 |
| 01 | Dataset acquisition and understanding | In discussion; Step 1.1 next |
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

Proposed operations for sequential discussion, not preapproved implementations:

| Step | Operation | Status |
|---|---|---|
| 1.1 | Understand NetFlow, flow records and dataset collection methodology | Next discussion |
| 1.2 | Verify acquisition, version, provenance and local file checksum | Pending |
| 1.3 | Inspect raw CSV structure and reconcile row/column counts | Pending |
| 1.4 | Understand each feature, units, timing and semantics | Pending |
| 1.5 | Understand raw attack categories and benign traffic | Pending |
| 1.6 | Review distributions and data quality under information-access rules | Pending |
| 1.7 | Establish preliminary feature dictionary | Pending |
| 1.8 | Review evidence and close Phase 1 | Pending |

Start with NF-UNSW-NB15-v3 only. Read-only inspection and understanding precede preprocessing, graph construction and model training. No code operation is authorized until explicitly discussed and approved.
