# TRENCH-IDS — Operational flow

**Status:** Phases 0–6 are formally researcher-approved and closed. Step 6.5 and methodology v1.7 were approved on 2026-12-16; verdict `PASS_RESEARCHER_APPROVED`, status `CLOSED_RESEARCHER_APPROVED`. The authorized closure commit, push and annotated `phase6-frozen` tag require separate verification. Phase 7 remains unauthorized.

The authoritative design is [METHODOLOGY.md](METHODOLOGY.md). Compact Phase 2 results are in [phase2_results.json](evidence/phase-2/phase2_results.json); reproducibility artifacts are in [verification_bundle.zip](evidence/phase-2/verification_bundle.zip). Historical research remains in [archive/](archive/).

| Phase | Purpose | Status |
|---|---|---|
| 00 | Research design and information-access protocol | Closed — researcher approved 2026-11-30 |
| 01 | Dataset acquisition and understanding | Closed — researcher approved 2026-11-30 |
| 02 | Data validation and preprocessing | Closed (researcher approved 2026-11-30) |
| 03 | Attack analysis and task construction | Closed — researcher approved 2026-12-04 |
| 04 | Heterogeneous graph construction | Closed — researcher approved 2026-12-08 |
| 05 | Static detection and representation learning | Closed — researcher approved 2026-12-11 |
| 06 | Directional knowledge transfer | Closed — researcher approved 2026-12-16 |
| 07–12 | Relation analysis, continual learning and final evaluation | Not authorized |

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

## Phase 3 operation record

Phase 3 used only the verified strict-training metadata and approved F0-v1 references. Its consolidated evidence is [phase3_results.json](evidence/phase-3/phase3_results.json); publication-reviewed temporary programs and results are in [verification_bundle.zip](evidence/phase-3/verification_bundle.zip).

### Step 3.1 — Task-construction protocol review

- **Purpose:** Freeze the controlled domain-incremental binary task definition and information boundaries.
- **Approved outcome:** TC01–TC16 define one designated attack category plus allocated benign traffic, stable IDs, five provisional primary categories, retained sparse populations, matched membership and separated researcher/learner/evaluator access.
- **Evidence:** Researcher-approved protocol and the policy register in the Phase 3 consolidated results.
- **Limitations:** Training support did not finalize held-out or graph eligibility.

### Step 3.2 — Attack-class support analysis

- **Purpose:** Measure strict-training temporal and physical-window support without allocating benign traffic.
- **Approved outcome:** DoS, Exploits, Fuzzers, Generic and Reconnaissance were retained provisionally under the archived 1,000-malicious-flows-per-split rule. Strict train has 1,655,479 records, including 59,763 primary and 5,389 nonprimary malicious flows.
- **Evidence:** `results/step32_results.json` in the Phase 3 verification bundle.
- **Limitations:** No new held-out scan was performed; final graph support remains unknown.

### Step 3.3 — Physical-window specification

- **Purpose:** Define exact start-time window semantics before task implementation.
- **Approved outcome:** PW01–PW16 fix 10-second primary, 5-second sensitivity and 30-second exploratory epoch-aligned half-open windows; strict partitioning precedes windowing and internal flow crossings are retained.
- **Evidence:** Policy register and Step 3.2 physical-window measurements.
- **Limitations:** Secondary resolutions are expectations only and remain unmaterialized.

### Step 3.4 — Training-isolated similarity review

- **Purpose:** Recompute descriptive attack-class contrasts within strict train only.
- **Approved outcome:** SR01–SR12 preserve numerical, categorical, relation-associated and TCP-flag evidence while retaining all three historical contrasts and both directions. Numerical cosine is 0.9665 for DoS–Fuzzers, 0.0989 for Generic–Exploits and 0.8543 for Exploits–Fuzzers.
- **Evidence:** `scripts/step34_similarity_review.py` and `results/step34_results.json` in the verification bundle.
- **Limitations:** Metrics differ from historical definitions; host rank shares are not topology and descriptive similarity is not learned transfer.

### Step 3.5 — Benign allocation specification

- **Purpose:** Define deterministic benign ownership without duplicated primary observations.
- **Approved outcome:** BA01–BA18 use complete-set chronological allocation by exact awarded-window fraction, smaller denominator, larger current attack count and raw-label tie-break. Repeated benign is a separate sensitivity.
- **Evidence:** Step 3.6 synthetic and real-data replay evidence.
- **Limitations:** Both labels are required across a complete task, not every window; controlled populations remain label-conditioned.

### Step 3.6 — Manual task-construction examples

- **Purpose:** Verify the protocol with bounded synthetic and real strict-training fixtures.
- **Approved outcome:** Synthetic priority, failure and repeated-benign cases passed; two allocation methods agreed. Ten actual windows cover 1,995 physical record IDs, 25 task-window memberships and 11 selection reasons. Window 142422727 preserves the exact `1/7` tie; record 2392 retains its internal crossing.
- **Evidence:** Step 3.6 program/results in the verification bundle.
- **Limitations:** Fixtures are reference examples, not a production membership dataset.

### Step 3.7 — Sequences and transfer contrasts

- **Purpose:** Freeze reproducible pairwise directions and full task orders.
- **Approved outcome:** TS01–TS20 retain P01–P06, training seeds 11/23/37/53/71, order seeds 101/227/307/401/503, the Exploits→Fuzzers seed-11 pilot and a provisional 2,297-update schedule.
- **Evidence:** The published `sequences.json` and Phase 3 consolidated results.
- **Limitations:** Sequence generation does not authorize training; the budget remains subject to graph/model feasibility.

### Step 3.8 — Task artifact design

- **Purpose:** Specify immutable, reconstructible and learner-isolated task references.
- **Approved outcome:** TD01–TD22 define packed NumPy references, physical/window inventories, canonical manifests, deterministic ordering, staged verification and atomic non-overwriting publication.
- **Evidence:** Reviewed implementation and 77 task-construction tests.
- **Limitations:** Logical API isolation is not an OS sandbox; task-scoped reader integration remains a Phase 4 obligation.

### Step 3.9 — Implementation, execution and verification

- **Purpose:** Implement the approved protocol, correct independent-review findings, prepare one authorized configuration and assess deferred sensitivities.
- **Result:** Step 3.9 is formally closed. Exactly one configuration exists: strict train, 10 seconds, `unique-benign-v1`. It contains 675,406 controlled records across 8,889 task windows and passed built-in plus independent reconstruction.
- **Evidence:** [src/task_construct.py](src/task_construct.py), [tests/test_task_construct.py](tests/test_task_construct.py), production manifests and Step 3.9b evidence.
- **Limitations:** No held-out, 5-second, 30-second or repeated-benign task artifact exists; no graph or model was created.

#### Step 3.9a — Implementation and IR01–IR09 review

- The initial 58-test implementation was independently reviewed. IR01–IR09 strengthened semantic manifest validation, destination/root safety, fail-closed publication, independent acceptance reconciliation, transitive corruption testing, omission fixtures, task-reader isolation and supported production combinations.
- The corrected 77-test task suite and unchanged 67-test preprocessing suite pass. Independent synthetic review additionally covered 48 full-pipeline configurations and 240 category-level comparisons.

#### Step 3.9b — Primary production construction and verification

- One 10-second unique-benign training configuration was prepared once and verified once. Configuration canonical fingerprint: `e09d2f8d7063b1787b4484c008d24beac4ba2c492e6f8a840fe0c2a2f126e8a4`.
- Production contains 6,197 physical windows, 59,763 malicious and 615,643 unique benign memberships, 2,317 mixed and 6,572 attack-only task windows. All conservation, identity, temporal, ordering and selected-fixture checks passed.
- Preparation took 15.142 s with 278,315,008-byte observed peak working set; standalone verification took 12.955 s with 178,532,352 bytes. The configuration is 8,662,926 bytes across 18 files.
- **Correction:** The written Step 3.9b narrative reported a 9,478,144-byte free-space decrease. The preserved before/after values establish 9,449,472 bytes, subsequently researcher-approved. Original evidence remains unchanged. An external fixture checker also initially treated a zero-benign attack window as having ownership candidates; only the external checker was corrected, without repeating production preparation or standalone verification.

#### Step 3.9c — Sensitivity readiness

- **Approved outcome:** SS01–SS08 preserve the primary configuration and defer 5-second unique, 30-second unique and 10-second repeated-benign production artifacts. Their counts are acceptance expectations, not measured artifacts. Repeated 5/30-second production remains unsupported by the current register.
- **Limitations:** Each future configuration requires separate authorization and independent verification; outcome-driven selection is prohibited.

### Step 3.10 — Phase review and closure

- **Purpose:** Consolidate all 112 policies, scientific results, implementation history, artifact identities and unresolved obligations.
- **Result:** Preparation checkpoint `7a8003d75b3031ae07822be701ae4324e3b9d02d` preserved the closure candidate. Independent review passed after CR01–CR03 reconciliation. Methodology v1.4 and Phase 3 were formally researcher-approved on 2026-12-04; closure verdict `PASS_RESEARCHER_APPROVED`.
- **Evidence:** [phase3_results.json](evidence/phase-3/phase3_results.json) and [verification_bundle.zip](evidence/phase-3/verification_bundle.zip).
- **Status:** Steps 3.10a–3.10c complete. Step 3.10d authorizes final closure-status updates, commit, push and the annotated `phase3-frozen` tag. The actual remote tag object and peeled commit must be verified separately; Phase 4 is not authorized.

## Phase 4 operation record

### Steps 4.1–4.2 — Graph schema and construction specification

- **Purpose:** Freeze a simple heterogeneous representation and a leakage-controlled task-scoped loading boundary before implementation.
- **Approved result:** Six node types (Flow, Host, directed HostPair, protocol-qualified Port, Protocol and exact valid Service), seven semantic relations and fourteen forward/reverse computational edge types. Flow nodes retain F0-v1; auxiliary nodes use `[1.0]`. Identities are graph-local grouping keys, not predictive magnitudes or global vocabularies.
- **Boundary:** One independent graph per authorized controlled task window; canonical first-occurrence indexing; duplicates retained; unavailable services omit their edge; no cross-window, future-task or held-out graph state.

### Step 4.3 — Implementation and synthetic verification

- **Purpose:** Implement deterministic lazy graph conversion and verify it against the approved six-flow fixture.
- **Result:** [graph_construct.py](src/graph_construct.py) and [test_graph_construct.py](tests/test_graph_construct.py) preserve the 26-node, 76-directed-edge reference exactly. An independent correction binds each loading session to the verified task configuration, authoritative preprocessing manifest and consumed file identities and rejects substituted or redirected inputs.
- **Verification:** 12 focused graph tests and 156 complete repository tests passed. No production graph was accessed during implementation verification.
- **Limitations:** Logical task-scoped loading is not an operating-system sandbox; graph benefit and model feasibility remain untested.

### Step 4.4 — Production graph audit and feasibility

- **Purpose:** Construct and independently inspect every approved primary training graph lazily without persisting a graph dataset.
- **Result:** PASS. All 8,889 graphs and 675,406 Flow nodes reconciled exactly, comprising 1,787,491 graph-local nodes and 9,449,008 directed edges. There were 1,214 singleton-flow graphs and no missing, duplicated, isolated or truncated flows.
- **Measured evidence:** Median graph size was 7 flows, P95 311 and maximum 1,061; the largest graph had 2,147 nodes and 14,854 directed edges. Source-port sharing was 22.66%, substantially below the other relation groups. Lazy loading/construction took 22.580 seconds and the complete audit 119.246 seconds. Maximum learner array payload was calculated as 404,341 bytes.
- **Evidence:** Original audit program and exact results are preserved in the Phase 4 [verification bundle](evidence/phase-4/verification_bundle.zip); consolidated results are in [phase4_results.json](evidence/phase-4/phase4_results.json).
- **Limitations:** Peak process RAM was unavailable and is researcher-approved for deferral to Phase 5. Calculated array payload is not measured process, framework or GPU memory. Structural sharing does not establish learned transfer.

### Step 4.5 — Phase review and closure

- **Purpose:** Preserve the approved implementation and evidence, advance the methodology to v1.5 and record remaining model-stage obligations without adding experiments.
- **Result:** Exactly two graph files, two Phase 4 evidence files and four root documents form the closure candidate. Frozen preprocessing and task artifacts remain unchanged.
- **Status:** `PASS_RESEARCHER_APPROVED`. Preparation checkpoint `af5b2fa8d9b275def72572291c426b4f641b0b92` passed final review; methodology v1.5 and Phase 4 were formally approved on 2026-12-08. Final status-only commit, push and annotated `phase4-frozen` tag are authorized; verify the actual tag separately. Phase 5 remains unauthorized.

## Phase 5 operation record

Phase 5 uses the frozen task-scoped graph representation and a separately authorized validation-only F0-v1 root. Its consolidated closure candidate is [phase5_results.json](evidence/phase-5/phase5_results.json); original numerical results, plots and publication-safe driver derivatives are in [verification_bundle.zip](evidence/phase-5/verification_bundle.zip).

### Step 5.1 — Model and development protocol

- **Purpose:** Freeze lightweight static architectures, learner/evaluator boundaries, common optimization, metrics and the validation-development procedure before implementation.
- **Approved result:** Four models share the 38→32 flow encoder and one-logit classifier: Flat MLP, Host-aware GNN, seven-relation Heterogeneous GNN and Flat-plus-structural MLP. Graph branches use graph-local means and `log1p(degree)`; the structural baseline computes fixed statistics from original F0 rather than learned embeddings.
- **Boundary:** One lazy graph per update, no validation access by the optimizer, raw-logit ranking metrics and no test preparation.

### Step 5.2 — Implementation and synthetic verification

- **Purpose:** Implement the four architectures, deterministic training/evaluation utilities and bound validation adapter without production training.
- **Result:** [models.py](src/models.py), [train.py](src/train.py), [validation.py](src/validation.py) and [test_models.py](tests/test_models.py) preserve exact parameter counts of 2,337/6,561/17,121/18,465. Corrections use raw logits for AP/AUROC, an O(N log N) tied-score threshold selector, lazy continuous-optimizer training and exact validation ordering/conservation.
- **Verification:** Focused synthetic tests cover aggregation, missing relations, learning, checkpoint continuity, ranking saturation, threshold equivalence and validation authorization. The complete closure regression contains 173 passing tests.
- **Limitations:** Logical access boundaries are not an OS sandbox; no production model was trained in Step 5.2.

### Step 5.3 — Engineering pilot and resource feasibility

- **Purpose:** Prepare only strict validation, verify split-local membership, benchmark execution and run the seed-11 Exploits pilot.
- **Result:** The separate validation root contains 354,582 records and remains independent of frozen training. Exploits validation contains 1,164 graphs, 89,780 flows, 10,518 malicious and 79,262 benign observations. All four models completed 2,297 updates and six full-validation checkpoints.
- **Execution:** Python 3.13.5, NumPy 2.2.4, PyTorch 2.14.0+cu130 and scikit-learn 1.7.2. CPU with four PyTorch intra-operation threads was selected from resource measurements; CUDA feasibility was bounded to the benchmark workload.
- **Evidence:** Original driver/results remain local and are publication-preserved in the Phase 5 bundle; checkpoints and full curves remain ignored with recorded identities.

### Step 5.4 — Static detection experiments

- **Purpose:** Complete seeds 23, 37, 53 and 71 for every architecture and combine them with the compatible seed-11 pilot.
- **Result:** Twenty runs completed 45,940 optimizer updates and 120 checkpoint evaluations under identical exposure. Final AP mean ± sample SD was 0.986294±0.007596 Flat, 0.993376±0.000811 Host, 0.997615±0.001218 Heterogeneous and 0.998081±0.000793 Structural.
- **Interpretation:** Context-aware models learned faster. Heterogeneous and Structural exceeded Flat on every seed. Heterogeneous exceeded Host on every seed, while Heterogeneous-versus-Structural outcomes were mixed near the ceiling. These are controlled Exploits validation-development results, not natural-traffic, test, transfer or continual-learning evidence.

### Step 5.5 — Model selection and closure preparation

- **Purpose:** Freeze the research roles and common recipe, preserve exact experiment evidence, advance methodology to v1.6 and prepare Phase 5 for final review.
- **Approved selection:** Flat is the conventional baseline; Host is the restricted graph baseline; Heterogeneous is the primary research architecture; Structural is the strongest observed static baseline and proposed transfer comparator. Heterogeneous is selected for identifiable learned relation representations, not superior static AP over Structural.
- **Frozen recipe:** F0-v1, 32-dimensional hidden/relation representations, ReLU, Adam `0.001`, zero weight decay, unweighted mean-per-graph BCE-with-logits, Float32, chronological cyclic one-graph updates, 2,297 updates, five seeds, six checkpoints, CPU/four threads and continuous optimizer state.
- **Status:** `PASS_RESEARCHER_APPROVED`. Steps 5.1–5.5, methodology v1.6, model selection, frozen recipe and closure package were formally approved on 2026-12-11; closure status `CLOSED_RESEARCHER_APPROVED`. Final commit, push and the annotated `phase5-frozen` tag are authorized, with separate verification required. The exact Phase 6 transfer matrix, natural-traffic/test evaluation and professor approval remain pending.

## Phase 6 operation record

Phase 6 uses the frozen Phase 5 architectures, training recipe and controlled task/validation populations. Consolidated results are in [phase6_results.json](evidence/phase-6/phase6_results.json); the scientific report is [phase6_final_report.md](evidence/phase-6/phase6_final_report.md), and reproducibility material is in [verification_bundle.zip](evidence/phase-6/verification_bundle.zip).

### Step 6.1 — Directional-transfer protocol

- **Purpose:** Prespecify matched source-to-target comparisons before production transfer training.
- **Approved result:** Five arms—scratch, full warm-start, encoder-only, frozen-source and frozen-random—use the frozen recipe, target exposure, five seeds and six checkpoints. Final-budget AP advantage at 2,297 updates is primary; zero-shot advantage, encoder/head decomposition, frozen-representation advantage and AUTC are secondary.
- **Interpretation:** The ±0.001 AP label is descriptive, not statistical equivalence. Target validation is evaluation-only and update zero has no target-derived threshold calibration.

### Step 6.2 — Implementation and synthetic verification

- **Purpose:** Implement checkpoint-provenance binding, transfer initialization, frozen-encoder training, matched traversal and transfer metrics without production data access.
- **Result:** [transfer.py](src/transfer.py) and [test_transfer.py](tests/test_transfer.py) preserve the frozen Phase 5 architectures and provide the approved five-arm orchestration. Synthetic checks cover exact parameter ownership, independent storage, immutable source state, trainable-only optimizers, zero-shot ordering, provenance rejection and nonuniform AUTC.
- **Verification:** Ten focused transfer tests passed; the then-current complete suite contained 183 passing tests.

### Step 6.3 — Exploits→Fuzzers engineering pilot

- **Purpose:** Verify real checkpoint provenance, zero-shot ordering, Fuzzers adaptation and practical feasibility for the Heterogeneous and Structural architectures.
- **Result:** Ten seed-11 full-budget fits completed. Both architectures preserved matched exposure and frozen encoders. The pilot established reproducible positive zero-shot, frozen-representation and early-learning advantages without requiring positive final transfer.
- **Boundary:** Only Exploits source references and Fuzzers target graphs were accessed; debugging states were discarded and no protocol tuning followed pilot outcomes.

### Step 6.4 — Full directional-transfer matrix

- **Purpose:** Complete the six heterogeneous directions and prespecified Structural Exploits→Fuzzers comparison across five seeds.
- **Result:** 175 logical configurations reconciled to 155 unique completed fits: 140 new, 10 Step 6.3 reuses and 5 compatible Phase 5 scratch reuses. Newly completed fits performed 321,580 optimizer updates; 1,050 logical arm-checkpoint measurements support 35 direction-seed comparisons.
- **Findings:** Final transfer labels were 14 positive, 19 negligible and 2 negative. All comparisons had positive zero-shot, frozen-representation and AUTC advantages. Generic→Exploits and Fuzzers→Exploits had mean final transfer above the positive margin; Exploits→Generic had negative classifier reuse in every seed. Heterogeneous superiority over Structural was not established.
- **Interruptions:** Two host interruptions produced nine preserved partial files. Their completed retries are included once; discarded-attempt work is bounded separately and excluded from the 321,580 completed-fit updates. Resume changes affected only execution and bookkeeping.

### Step 6.5 — Results verification and closure preparation

- **Purpose:** Independently recalculate the complete matrix, preserve original evidence, generate publication figures, document anomalies and prepare methodology v1.7 without new training.
- **Verification:** Exact logical coverage, source states, artifact hashes, exposures, confusion metrics, zero-logit decisions, no update-zero calibration, FPR caps, transfer identities, AUTC and frozen encoders all passed. The complete regression suite ran 183 tests in 80.710 seconds with no failures, errors or skips.
- **Evidence:** Original Step 6.3/6.4 evidence remains unchanged. The final manifest binds the unchanged results after publication finalization; the documented pre-finalization manifest hash is not presented as the final identity. A publication-safe Step 6.4-results derivative removes one personal executable path while retaining the original private fingerprint.
- **Independent review:** Step 6.5 passed numerical, artifact, implementation and publication-readiness review. The review verified all five supplied artifact identities and statically reviewed the transfer implementation and post-interruption driver revisions. It did not rerun production training, independently execute the complete regression suite or directly inspect binary checkpoint contents.
- **Non-blocking observation:** The final resume driver accepts only recognized host-interruption reasons but does not explicitly enforce a maximum retry count. The actual execution manifest records exactly two interruptions. No scientific implementation change or retraining was required.
- **Status:** `PASS_RESEARCHER_APPROVED`; closure status `CLOSED_RESEARCHER_APPROVED` as of 2026-12-16. Final commit, push and annotated `phase6-frozen` tag are authorized with separate verification. Phase 7, additional transfer runs and test access remain unauthorized.
