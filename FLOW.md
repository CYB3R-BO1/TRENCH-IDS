# TRENCH-IDS — Operational flow

**Status:** Phases 0, 1 and 2 are formally closed. Step 2.11, methodology v1.3 and the verified F0-v1 training artifacts were researcher-approved on 2026-11-30. Phase 3 planning is authorized; implementation is not authorized.

The authoritative design is [METHODOLOGY.md](METHODOLOGY.md). Compact Phase 2 results are in [phase2_results.json](evidence/phase-2/phase2_results.json); reproducibility artifacts are in [verification_bundle.zip](evidence/phase-2/verification_bundle.zip). Historical research remains in [archive/](archive/).

| Phase | Purpose | Status |
|---|---|---|
| 00 | Research design and information-access protocol | Closed — researcher approved 2026-11-30 |
| 01 | Dataset acquisition and understanding | Closed — researcher approved 2026-11-30 |
| 02 | Data validation and preprocessing | Closed (researcher approved 2026-11-30) |
| 03 | Attack analysis and task construction | Planning authorized; implementation not authorized |
| 04 | Heterogeneous graph construction | Not authorized |
| 05–12 | Models, transfer, continual learning and evaluation | Not authorized |

## Human approval gate

Every operation requires a separate researcher-approved purpose, input, algorithm, information-access boundary, output, example, verification and failure policy. Passing tests or completing a previous operation never authorizes the next one. Professor review remains separate.

## Phase 0 closure

Steps 0.1–0.7 fixed the research questions, domain-incremental binary setting, researcher/learner/evaluator isolation, matched experimental families, metrics, resource strategy and amendments A01–A12. Closure was researcher-approved on 2026-11-30. It did not establish empirical hypotheses, a winning method or professor approval.

## Phase 1 closure

| Step | Result |
|---|---|
| 1.1–1.5 | NetFlow collection, publisher provenance, 55-column structure, feature references and all raw categories reviewed |
| 1.6 | Bounded training-only feature inspection completed; full-population access restricted to integrity/temporal/supervision metadata |
| 1.7 | Preliminary 55-column roles, F0/F1 candidates and shortcut controls approved |
| 1.8 | Reproducibility program, machine results and feature dictionary preserved; methodology v1.2 approved |

Phase 1 was formally closed on 2026-11-30 at commit `166fcf9cfa49976dcd1e7f9bb34b263acb09f3be`. Commit `5ee466fb57cfe154eeeb256a1e0ab3b6136de680` subsequently corrected endpoint publication in the Phase 1 evidence and is the Phase 2 starting reference. Its evidence remains unchanged in [evidence/phase-1/](evidence/phase-1/). The detailed Phase 0/1 operational record remains pinned in [FLOW.md at the Phase 1 closure commit](https://github.com/CYB3R-BO1/TRENCH-IDS/blob/166fcf9cfa49976dcd1e7f9bb34b263acb09f3be/FLOW.md).

## Phase 2 operation record

### Step 2.1 — Historical information-exposure audit

- **Purpose:** Determine what UNSW and ToN-IoT validation/test information historical research accessed and distinguish researcher exposure from learner/evaluation leakage.
- **Approved decision:** A17 qualifies both datasets as historically researcher-exposed development evidence. Corrected preprocessing does not erase exposure; future learner access and model selection must be isolated.
- **Evidence/result:** Historical all-split descriptive/screening paths were confirmed. UNSW historical screening train included 227 canonical validation rows and screening validation included 480 canonical test rows. ToN exposure remains traceable through the archived full/global-chronological outputs, split manifests, preprocessing/sweep scripts and reports listed in the consolidated evidence. Available repository evidence did not establish historical learner leakage or test-driven model selection; absence of that evidence is not proof that leakage never occurred.
- **Limitations:** External or unavailable historical work cannot be excluded. No standalone audit program or machine-readable Step 2.1 result was created; the approved narrative is preserved in methodology and consolidated results.
- **Reference:** [phase2_results.json](evidence/phase-2/phase2_results.json), A17, [archived Step 1 report](archive/step-1/STEP1_FINAL_REPORT.md), [ToN full split manifest](archive/step-1/outputs/ton_full/split_manifest.json) and [ToN global-chronological provenance](archive/step-1/outputs/ton_global_chrono/provenance.json).

### Step 2.2 — Record-validation policy

- **Purpose:** Freeze record, identity, information-access and validation semantics before implementation.
- **Approved decision:** RV01–RV10 define checksum/schema gates, exact timestamps, mandatory structure, canonical supervision, optional L7 availability, separated content/supervised readiness and fail-closed behavior.
- **Evidence/result:** Policies were exercised by Steps 2.5, 2.7, the implementation and 67 tests.
- **Limitations:** The original identifier mapping was recovered from the researcher-approved conversation. The closure evidence summarizes it non-verbatim and expands each identifier with the approved executable behavior and later refinements.
- **Reference:** Policy register in [phase2_results.json](evidence/phase-2/phase2_results.json).

### Step 2.3 — Duplicate records and stable identifiers

- **Purpose:** Verify stable IDs, exact duplicates and supervision conflicts without deleting records.
- **Approved decision:** ID01–ID05 and DP01–DP07 use `(dataset SHA-256, logical CSV record number)`, preserve IDs and retain every exact duplicate.
- **Evidence/result:** Strict train contains 1,647,704 distinct H55 groups, 7,775 two-record duplicate groups, 15,550 records in those groups and 7,775 excess copies. No H53 supervision conflict was found. All candidates were exactly rechecked.
- **Limitations:** Equality is over parsed raw strings, not physical CSV line bytes. Near-duplicates and repeated five-tuples/F0 vectors were not treated as duplicates.
- **Reference:** Step 2.3 script/results in [verification_bundle.zip](evidence/phase-2/verification_bundle.zip).

### Step 2.4 — Chronological splitting and boundary isolation

- **Purpose:** Verify strict completed-flow partitions against frozen cutoffs.
- **Approved decision:** SP01–SP12 retain `t70=1424238120000` and `t85=1424250480000`, exclude crossing flows without truncation/reassignment and retain ordinary internal-window crossings.
- **Evidence/result:** Historical counts 1,655,502/354,595/355,327 became strict counts 1,655,479/354,582/355,327. C70=23, C85=13, intersection=0 and union=36. Epoch windows of 5/10/30/60 seconds align exactly. The five historically eligible primary categories remain unchanged by flow support.
- **Limitations:** This establishes temporal flow eligibility, not task or graph eligibility; completed-flow data are retrospective.
- **Reference:** Step 2.4 script/results and all 36 exclusions in the Phase 2 evidence.

### Step 2.5 — Feature validity and applicability

- **Purpose:** Validate the proposed F0 domains and semantic warnings on strict train only.
- **Approved decision:** FV01–FV10 require valid applicable core domains, neutral non-TCP TCP fields, optional L7 metadata and non-repairing semantic warnings.
- **Evidence/result:** All 1,655,479 records are structurally and F0 ready; all 24 raw core fields are domain-valid. TCP/non-TCP counts are 1,270,205/385,274. No feature-unready record exists. The minimum-length exporter convention affects 32,594 rows; directional IAT ordering warnings affect 116/181 rows.
- **Limitations:** Exporter meanings remain empirical where publisher documentation is incomplete. Semantic warnings do not prove corruption.
- **Reference:** Step 2.5 script/results in the verification bundle.

### Step 2.6 — Exact feature encoding specification

- **Purpose:** Freeze the parameter-free F0 representation before implementation.
- **Approved decision:** FE01–FE10 map 24 raw core fields to 38 dimensions: 22 Float64-`log1p`→Float32 numerical values plus eight directional bits per TCP mask. No fitted scaler, clipping, imputation, vocabulary or predictive masks.
- **Evidence/result:** Exact ordering, non-TCP neutral positions, invariances and four reference-vector hashes were approved.
- **Limitations:** Structural graph representations and service-node handling remain later-phase decisions.
- **Reference:** Encoding contract in [METHODOLOGY.md](METHODOLOGY.md) and [phase2_results.json](evidence/phase-2/phase2_results.json).

### Step 2.7 — Manual preprocessing examples

- **Purpose:** Verify real strict-training records and bounded synthetic failure cases.
- **Approved decision:** Four stable fixtures plus deterministic condition examples validate identity, routing, domains, F0 encoding and invariances.
- **Evidence/result:** Records 2337, 2392, 2366 and 2407 match their exact 38-Float32 SHA-256 fixtures.
- **Correction history:** The original fixture program incorrectly marked missing L7 as structurally ineligible, contradicting RV06/FV08. The preserved correction makes L7 availability independent of structural/F0 readiness and leaves all four vectors unchanged.
- **Limitations:** Examples are bounded fixtures, not an exhaustive production pass.
- **Reference:** Original and corrected Step 2.7 artifacts in the verification bundle.

### Step 2.8 — Production design

- **Purpose:** Freeze storage, streaming, publication, verification and CLI behavior.
- **Approved decision:** PD01–PD16 define checksum-gated explicit-partition preparation, bounded memory maps, packed little-endian schemas, exact L7 storage, deterministic sorting, fail-closed manifests, non-overwriting atomic publication and single-process execution.
- **Evidence/result:** Design was implemented and tested in Step 2.9.
- **Limitations:** Root-state compatibility is checked before the operation lock is acquired. The researcher therefore accepted a strict single-process/no-concurrent-preparation workflow; this is not OS-level isolation.
- **Reference:** Policy register and approved implementation.

### Step 2.9 — Pipeline implementation

- **Purpose:** Implement the approved UNSW F0-v1 contract without running production preprocessing.
- **History:** Original implementation commit `620d28bb00ff6dfaa6e139219f30f4111e948f3a`; independently reviewed/corrected commit `7daea8f34112be6a1e06951f5161834017cd5b1d`.
- **Corrections:** Semantic bit 13 originally omitted retransmitted-byte comparisons and was corrected to independently test four byte/packet totals. IR01 independently evaluates IAT comparisons when excluded MIN is invalid. IR02–IR06 strengthened scientific output verification, root-index consistency, prepublication source rechecking, canonical labels and test adequacy.
- **Evidence/result:** 67 tests pass. Source SHA-256 is `8b129321…1e37f6`; test SHA-256 is `172b3bbd…e4107a`; specification fingerprint is `13d7e059…260f4`.
- **Limitations:** Logical workflow isolation is not a security sandbox. Single-process execution remains mandatory.
- **Reference:** [src/preprocess.py](src/preprocess.py), [tests/test_preprocess.py](tests/test_preprocess.py).

### Step 2.10 — Production execution and verification

- **Purpose:** Prepare only the actual strict UNSW training partition and independently verify it.
- **Approved decision:** Retain all 38 dimensions and freeze the verified train partition; keep validation/test deferred.
- **Evidence/result:** One preparation process produced 1,655,479 rows and passed built-in and separate production verification. Exhaustive independent reconciliation found zero missing, unexpected or duplicate IDs and zero timestamp/supervision mismatches. Four fixtures and 32 additional deterministic samples independently reconstructed exactly. All sixteen semantic counts matched. Complete output is 393,452,153 bytes.
- **Resources:** Preparation wall time 569.443 s; peak working set 824,299,520 bytes; peak observed logical staging/output 780,809,922 bytes.
- **Limitations:** Independent numerical reconstruction covers 36 distinct examples, not every F0 value. Duplicate content fingerprints were not recomputed. Hashes establish consistency, not authentication.
- **Reference:** Step 2.10 verifier/results in the verification bundle and local ignored F0-v1 output.

### Step 2.11 — Phase review and closure

- **Purpose:** Consolidate approved decisions, preserve publication-safe evidence, update methodology v1.3 and define the freeze/handoff.
- **Result:** Closure package prepared, verified and pushed at commit `30f605a67e8f8bf308abb55dcbd43e377861ef93`; policy-ID reconciliation at `9be4a52c287407708040c17ab0c70830e5ca361f` preserved measured results. The train directory and exclusion evidence are immutable Phase 2 artifacts. The current root manifest is a closure snapshot that may later be updated only by an explicitly authorized validation/test operation that leaves train artifacts unchanged.
- **Status:** Researcher approved Step 2.11, the reconciled package and methodology v1.3 on 2026-11-30. Phase 2 is formally closed. The final status-only commit/push and annotated `phase2-frozen` tag were authorized. No later implementation is authorized.

## Phase 3 handoff — planning only

Phase 3 may consume only the verified training features and aligned metadata. It must separately establish final attack eligibility, window support, deterministic task membership, benign allocation, task ordering/manifests, stable references, validation authorization and learner-facing restrictions. It must not assume archived graph/task counts remain identical under strict completed-flow isolation or silently change historically motivated contrasts when new permitted evidence differs.
