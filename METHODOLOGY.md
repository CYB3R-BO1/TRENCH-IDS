# TRENCH-IDS
## Transferable Representation Learning for Continual Heterogeneous Graph-Based Network Intrusion Detection

**Version:** 1.7 — Phase 6 closure (researcher-approved 2026-12-16)
**Date:** 2026-12-11
**Status:** Phases 0–6 are formally researcher-approved and closed. Step 6.5 and methodology v1.7 were approved on 2026-12-16; closure verdict `PASS_RESEARCHER_APPROVED` and status `CLOSED_RESEARCHER_APPROVED`. The final commit, push and annotated `phase6-frozen` tag are authorized and require separate verification. Phase 7 remains unauthorized. Professor approval remains separate and pending.

This document defines the research direction and validation plan, not a predetermined winning algorithm. The [initial proposal](archive/INITIAL_METHODOLOGY.md) and [frozen Step 1 research](archive/step-1/STEP1_FINAL_REPORT.md) are historical evidence. The original reproducible layout is available at the [step1-frozen tag](https://github.com/CYB3R-BO1/TRENCH-IDS/tree/step1-frozen). The active protocol amendments approved in Phase 0 are recorded below; the historical no-replay specification remains unchanged. Further changes to frozen decisions require explicit approval and renewed verification where applicable.

## 1. Motivation and research objective

Network intrusion detectors trained on known attack categories must adapt to evolving attack behavior. Sequential learning may cause catastrophic forgetting, negative transfer, or costly repeated training. Network flows also expose different relational contexts: host communication, ports, protocols and services. These may contain different amounts of reusable knowledge across attack categories.

**Objective:** To investigate, quantify and exploit relation-specific knowledge transfer between sequentially introduced network attack categories using heterogeneous graph representations, with the aim of improving adaptation to new attacks while retaining previously learned intrusion detection capabilities.

### Research questions and hypotheses

| ID | Research question | Hypothesis |
|---|---|---|
| RQ1 / H1 | Does graph context add useful detection information beyond independent flow features? | Heterogeneous graph context contains useful complementary information. |
| RQ2 / H2 | Does previous attack learning improve detection and subsequent learning of a withheld attack? | Previous representations can improve target learning. |
| RQ3 / H3 | Which relations contribute to positive or negative transfer? | Transfer varies by attack pair, direction and relation group. |
| RQ4 / H4 | Can learned relation representations estimate transfer before full target training? | Relation measurements can predict measured transfer effects. |
| RQ5 / H5 | Can validated estimates improve continual learning? | Relation guidance can improve the stability–plasticity trade-off under resource constraints. |

All hypotheses may fail. Negative and inconclusive results are valid and must be reported. H5 is conditional on a defensible estimator, not a promise of an improvement.

## 2. Scope and terminology

| Component | Scope |
|---|---|
| Project | Solo academic research under professor supervision, started August 2026; no formal deadline, efficient completion prioritized |
| Domain | Network intrusion detection from NetFlow records |
| Primary dataset | NF-UNSW-NB15-v3 |
| Secondary dataset | NF-ToN-IoT-v3 |
| Learning | Supervised, domain-incremental binary classification with sequential attack-category introduction |
| Training task boundary | Known |
| Inference task identity | Not required or provided |
| Prediction unit | Flow |
| Graph unit | Temporal traffic window |
| Detection setting | Retrospective completed-flow records |
| Primary detection metric | Average Precision (AP) |

The output label space is fixed: benign = 0, attack = 1. Raw attack categories define tasks and evaluation slices, not classifier outputs. A new attack is a category absent from earlier model training; this is not a claim of real-world zero-day detection. Zero-shot detection occurs before target-dependent fitting. Forward-transfer advantage compares target learning with and without prior source learning. Forgetting is deterioration on previous tasks. Relation contribution is conditional on controlled architectural comparisons. A transferability estimate is a candidate predictor, not actual transfer itself.

Out of scope initially: task-free learning, automatic attack discovery, multiclass attack attribution, live packet inspection and cross-organization learning.

---

## Phase 0 — Research design and experimental protocol

**Objective:** Establish information access, evaluation, reproducibility and development rules.

1. Approve the research questions, hypotheses, scope and success criteria.
2. Review archived Step 1 evidence and its limitations; preserve the frozen tag and archive.
3. Specify dataset-specific splits, task membership, model inputs and experiment families.
4. Define information access, development versus confirmatory evaluation, paired seeds, metrics and resource constraints.
5. Measure engineering feasibility before committing to a large experiment matrix; freeze exact budgets, selection criteria and configurations before confirmatory runs.
6. Document protocol amendments and obtain approval before implementing changes to frozen decisions.

The researcher may use dataset metadata and training-only screening statistics to design tasks. The learner may access current-task training data and labels, previously learned parameters, and only the historical memory permitted by its method. Validation access must follow the declared protocol. Future-task training features, labels, fitted statistics and representations must not enter the learner before task introduction. Offline all-class analysis must not become model input. Reserve test results from architecture, hyperparameter, estimator and adaptive-mechanism selection. Development uses synthetic data, training subsets and permitted validation only. Any inspection of held-out data for integrity or support must be predefined and must not use test performance.

## Phase 0 approved protocol (2026-11-30)

The researcher approved Steps 0.1–0.7. The approvals fix the research design and information constraints, not unmeasured hardware feasibility, final hyperparameters, or a winning algorithm. See [FLOW.md](FLOW.md#phase-0-approval-record) for the operational closure record. Professor approval is separate.

### Active amendments to archived Step 1

| ID | Approved amendment |
|---|---|
| A01 | Add static flat/host/heterogeneous comparisons; strongly recommend flat + structural statistics. |
| A02 | Add frozen source encoder and matched frozen random encoder controls, relation probes and explicit edge-only versus information-group masks. |
| A03 | Validate attack and discriminative prototypes and frozen probe gain against measured transfer. |
| A04 | Permit bounded historical graph replay in sequential CL arms. Keep initial pairwise representation-transfer arms replay-free; retain offline joint training as an explicitly unrestricted reference. |
| A05 | Use common architecture/base recipe and comparable, prespecified validation-only method-specific tuning budgets for CL. No per-arm tuning or early stopping in matched representation-transfer comparisons. |
| A06 | Require separate label-independent natural traffic evaluation on UNSW; ToN natural evaluation needs a valid physical-window holdout first. |
| A07 | Validate estimators on held-out transfer conditions, preferably grouped by target; restrict claims if independent support is insufficient. |
| A08 | Account for actual persistent bytes, exposure, elapsed time, peak RAM/VRAM and additional method overhead; compare the adaptive candidate with its parent under matched relevant budgets. |
| A09 | Stage execution from synthetic checks to one-task and two-task pilots before scaling. Reduce breadth rather than remove necessary controls. |
| A10 | Audit archived screening versus graph split boundaries and flow-duration overlap. If prior screening saw observations in the proposed test population, disclose exposure and define a clean confirmatory evaluation or restrict claims; recomputation alone does not undo exposure. |
| A11 | Compare source/target prototypes in compatible encoder spaces. Resolve sequential memory lifecycle before full adaptive runs. |
| A12 | Use CUDA-enabled PyTorch/PyG on the primary GPU; benchmark batching against the archived one-graph recipe, amending update budgets and loss reduction if adopted. |
| A13 | Preserve all 55 raw fields and use the evidence-based preliminary feature policy in the Phase 1 dictionary. F0 is 22 fixed-log1p numerical scalars plus eight bits each for client/server TCP flags (38 dimensions); conditional validity, masks, TCP-window scaling and encoded order remain Phase 2 decisions. TTL is reserved for F1 sensitivity. |
| A14 | Treat endpoint, TTL, port, protocol and L7 associations as possible capture-environment shortcuts. Use anonymized diagnostics, avoid causal/leakage claims from association alone, and require controlled sensitivity or masking before relying on them. |
| A15 | For strong message-passing claims require a matched flat-plus-structural-information baseline in addition to flat, host-aware and heterogeneous models. Match accessible information and account for parameters so topology is not credited for metadata exposure alone. |
| A16 | Preserve a checksum-gated, read-only, bounded-memory dataset-inspection program, machine-readable aggregate results and ordered feature dictionary. Reproduction must retain access boundaries, sampling seed and formulas; portability changes must be distinguished from algorithmic changes. |
| A17 | Treat UNSW and ToN-IoT evaluation populations as historically researcher-exposed development evidence. Historical work included all-split descriptive inspection/screening; UNSW screening cutoffs overlapped canonical graph validation/test membership, and ToN-IoT had historical preprocessing exposure followed by corrections. Available audited repository evidence did not establish learner-level leakage or test-driven model selection, but external or unavailable work cannot be excluded. Existing held-out evidence is retrospective and qualified, not pristine. Corrected preprocessing does not erase exposure; future learner access and model selection must be strictly isolated. |
| A18 | Preserve frozen canonical cutoffs while enforcing strict completed-flow chronological isolation: exclude boundary-crossing flows without truncation or reassignment, retain flows crossing ordinary internal graph windows inside one partition, and interpret completed-flow features retrospectively rather than as real-time detection. ToN-IoT requires separately verified physical-window isolation rules rather than copying UNSW policy. |

### Information isolation

Researcher, learner and evaluator are logically distinct. Researcher access to the whole raw dataset is for declared preparation and integrity checks, with distribution-based decisions restricted to allowed training/validation data. Graph membership is filtered before graph-local statistics and edges are computed. No hidden historical disk access is permitted. In the initial protocol reset optimizer state at task boundaries; fine-tuning and EWC retain only their permitted model/consolidation state, ordinary replay retains bounded historical training graphs, and adaptive memory must be declared. Previous validation data are evaluation-only, not replay or prototype data or gradient sources. During development use declared current/seen validation access; freeze configurations before confirmatory tests. Test measurements may be evaluated retrospectively or sealed during training. No target-dependent fitting or calibration before zero-shot evaluation. Natural-traffic thresholds must use only permitted validation populations without future-attack graph context; disclose validation/test distribution mismatch.

Offline researcher inspection may summarize all raw attack categories only within the declared permitted inspection population. Those all-class summaries are evidence for dataset understanding, not learner features, fitted preprocessing statistics, task-time representations or permission to inspect validation/test feature distributions. The A10 audit is completed through A17: historical researcher-level exposure is confirmed and retained as a qualification, while available repository evidence did not establish learner-level leakage or test-driven model selection. Reproduction or correction does not undo prior exposure.

### Computational strategy

This is solo research, not the separate team project. Primary hardware: Intel Core i5, 16 GB RAM, NVIDIA GeForce RTX 3050 with 4 GB VRAM, 512 GB SSD. Optional secondary machine: Ryzen laptop with 8 GB RAM; no dependency on it. CUDA-enabled PyTorch and PyTorch Geometric are the preferred training stack, with CPU compatibility for verification and preprocessing. Begin in FP32; 32-dimensional embeddings and lightweight message passing are provisional. Benchmark representative small/median/large graphs, CPU and CUDA, throughput, peak RAM/VRAM and free storage; consider mini-batching, caching and AMP only after correctness checks. Keep Fisher/prototype accumulation in FP32 initially. Use memory-efficient ingestion and lazy graph loading, preserve complete windows across input chunks, avoid storing all embeddings, and never silently drop oversized graphs. No paid compute initially. Reuse immutable source/scratch checkpoints only when dataset, membership, feature policy, architecture, initialization, seed and training recipe match; distinguish research execution savings from algorithmic cost. One independent experiment at a time on the primary GPU initially.

### Scaling and confirmatory freeze

First complete an end-to-end UNSW pilot (Exploits → Fuzzers, seed 11) using permitted development data; then expand to the six archived directed contrasts and full five-class sequences. Target seeds 11, 23, 37, 53, 71 and order seeds 101, 227, 307, 401, 503 remain the reference. A predetermined reduced candidate (training seeds 11, 23, 37; order seeds 101, 227, 307) is NOT yet a replacement; decide from measured workload before final testing, never from favorable outcomes. Keep all five eligible UNSW categories and seven semantic groups if making the corresponding full-scope claims. Begin all seven masks on Exploits ↔ Fuzzers; obtain additional independent relation-transfer conditions to support estimator generalization or report exploratory results. Prefer a defensible UNSW study before scaling ToN. The original 2,214,535-update workload excludes additional arms and is not a measured runtime. Freeze architecture, transforms, exact budgets, schedules, tuning ranges, seeds/orders, endpoints, practical effect margins and statistical procedures before confirmatory testing. Report negative and inconclusive outcomes.

**Output/gate:** Phase 0 research design approved and documented. Empirical feasibility and configuration freeze remain downstream gates.

## Phase 1 — Dataset acquisition and understanding

**Objective:** Understand every raw field and collection limitation.

1. Acquire the original UNSW v3 dataset from the publisher; record version, filename, source, SHA-256, row/column counts and feature definitions.
2. Understand the flow record, collection environment and measurement availability, including timestamps, direction and completed-flow semantics.
3. For every column document meaning, units, type, valid domain, missing-value semantics, structural role, predictive role, transformation and leakage risk.
4. Examine all raw attack categories and benign traffic, class support, temporal coverage and collection-specific shortcuts.
5. Separate schema/integrity inspection from distribution-based choices; make the latter with training/allowed validation data.
6. Repeat dataset-specific understanding for ToN before secondary experiments.

Keep raw data immutable and gitignored. Recorded historical counts are 2,365,424 UNSW flows and 27,520,260 ToN flows, each with 55 columns; verify against the actual local files rather than assuming these counts.

**Output/gate:** Verified dataset profile and complete feature dictionary understood by the researcher.

### Phase 1 verified UNSW profile

NF-UNSW-NB15-v3 is publisher-sourced from the University of Queensland ([DOI 10.48610/6e0eda1](https://doi.org/10.48610/6e0eda1)). The verified CSV is 577,360,958 bytes with SHA-256 `4ebb97bd74412d566137d95a6fc3ffd8f374f1cf8cfe204d007848e7a668f9b5`, 2,365,424 records and 55 columns: 2,237,731 benign and 127,693 malicious flows across nine raw attack categories. The authoritative graph split has 1,655,502/354,595/355,327 train/validation/test records; the conservative feature-inspection population has 1,655,479 records (`start <= end < t70`). Full evidence is in [the inspection program](evidence/phase-1/step16_inspect.py), [machine-readable results](evidence/phase-1/step16_results.json) and [ordered feature dictionary](evidence/phase-1/feature_dictionary.csv).

The preliminary roles are 24 core, 10 conditional, 11 excluded, 6 structural, 2 temporal and 2 supervisory. This is not an executable preprocessing policy. Units, missingness, protocol applicability, masks, TCP-window scaling and final encoding order require Phase 2 approval. Environmental host/TTL/service associations are non-causal shortcut warnings. The archived graph cutoffs, task allocations, window sizes and final evaluation rules are unchanged. The researcher accepted Step 1.8 and this methodology version on 2026-11-30, formally closing Phase 1.

## Phase 2 — Data validation and preprocessing

**Objective:** Produce checksum-gated, traceable, leakage-controlled flow records using a fixed parameter-free UNSW contract. Steps 2.1–2.11 are researcher-approved; Phase 2 was formally closed on 2026-11-30.

The complete 70-policy register (RV01–RV10, ID01–ID05, DP01–DP07, SP01–SP12, FV01–FV10, FE01–FE10 and PD01–PD16), rationales and evidence provenance are preserved in [phase2_results.json](evidence/phase-2/phase2_results.json). The original identifier mapping was recovered from the researcher-approved conversation; the entries are substantive, non-verbatim closure synopses expanded with the approved executable behavior and later refinements, not quotations.

### Dataset and identity contract

- Input is exactly NF-UNSW-NB15-v3: 577,360,958 bytes, 2,365,424 logical records, 55 ordered columns and SHA-256 `4ebb97bd74412d566137d95a6fc3ffd8f374f1cf8cfe204d007848e7a668f9b5`.
- Strict UTF-8 CSV parsing, exact header/width checks and checksum gating are mandatory; no production bypass exists.
- The stable identity is `(dataset SHA-256, one-based logical CSV record number excluding header)`. IDs are assigned before filtering, remain unchanged after sorting/splitting and never enter predictive features.
- Exact duplicates are retained. Strict-train H55 auditing found 7,775 two-record groups and 7,775 excess observations; H53 found no supervision conflicts. Content fingerprints are audit metadata, not model inputs.

### Strict chronological isolation

The frozen UNSW cutoffs remain `t70=1424238120000` and `t85=1424250480000`:

| Partition | Strict completed-flow rule | Verified records |
|---|---|---:|
| Train | `0 <= start <= end < t70` | 1,655,479 |
| Validation | `t70 <= start <= end < t85` | 354,582 |
| Test | `t85 <= start <= end` | 355,327 |

The 23 flows crossing `t70` and 13 crossing `t85` form 36 unique exclusions. They are not truncated, modified or reassigned. Flows crossing an ordinary graph-window boundary remain eligible when fully contained in one chronological partition. Both cutoffs align exactly to 5-, 10-, 30- and 60-second epoch start windows. This is retrospective completed-flow analysis, not real-time detection. ToN-IoT requires a separate verified physical-window policy.

### Record, structural and supervision validity

- Parse timestamps and all integral domains exactly; accept mathematically integral decimal/exponent notation for measurements, never truncate fractional values, wrap unsigned values or convert arbitrary strings through Float32/Float64 for validation.
- Both endpoints must be valid IPv4 identities; protocol must be integral in `0..255`. Ports must be integral in `0..65535`; both are mandatory for TCP/UDP and retain availability/status metadata for other protocols.
- Preserve exact valid raw L7 strings, including fractional and numerical-zero codes. Missing, parse-invalid, nonfinite or negative L7 is unavailable metadata, not automatic structural/F0 ineligibility. Do not invent a shared unknown service or fit a vocabulary.
- Accept raw labels only as exact `"0"` or `"1"` with the exact approved Attack string. Supervision is separate from content readiness; label-free preparation must not access ground truth.
- Preserve status codes `VALID`, `MISSING`, `PARSE_INVALID`, `NONFINITE`, `NEGATIVE`, `NONINTEGRAL` and `OUT_OF_DOMAIN`. Valid zero is never missing.

### F0-v1 executable feature contract

The raw core positions are `9,10,11,12,14,15,16,17,18,22,23,24,27,28,29,30,38,39,47,48,49,51,52,53`. The 22 numerical measurements must be finite, nonnegative and mathematically integral. Applicable client/server masks must be integral in `0..255`.

The exact encoded order is:

1. `IN_BYTES`, `IN_PKTS`, `OUT_BYTES`, `OUT_PKTS`
2. Client `FIN,SYN,RST,PSH,ACK,URG,ECE,CWR`
3. Server `FIN,SYN,RST,PSH,ACK,URG,ECE,CWR`
4. `FLOW_DURATION_MILLISECONDS`, `DURATION_IN`, `DURATION_OUT`
5. `SHORTEST_FLOW_PKT`, `MIN_IP_PKT_LEN`, `MAX_IP_PKT_LEN`
6. `RETRANSMITTED_IN_BYTES`, `RETRANSMITTED_IN_PKTS`, `RETRANSMITTED_OUT_BYTES`, `RETRANSMITTED_OUT_PKTS`
7. `TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT`
8. `SRC_TO_DST_IAT_MAX`, `SRC_TO_DST_IAT_AVG`, `SRC_TO_DST_IAT_STDDEV`, `DST_TO_SRC_IAT_MAX`, `DST_TO_SRC_IAT_AVG`, `DST_TO_SRC_IAT_STDDEV`

Each numerical value is computed with Float64 `math.log1p(validated_integer)` then converted to little-endian Float32. Each flag is `(mask >> bit_index) & 1`. On non-TCP flows, the 16 flag dimensions, four retransmission dimensions and two TCP-window dimensions are neutral zero while raw validity/applicability remains metadata. No fitted scaler, normalization, imputation, clipping, predictive mask or service vocabulary is permitted. All 38 dimensions are retained, including the six training-always-zero flag dimensions: client/server URG, ECE and CWR.

Endpoint identities, absolute timestamps, record IDs, Label and Attack never enter F0. Structural, temporal, quality and supervision arrays remain separate. Values beyond observed training maxima are not clipped.

### Semantic conditions

Semantic flags are UInt32 observations; they preserve raw values and do not repair records. Bits 0–1 are accepted exporter conventions; bits 2–15 are warnings. Each comparison runs whenever its own operands are valid, so an invalid excluded operand cannot suppress an independently evaluable warning.

| Bit | Definition |
|---:|---|
| 0 | Reported duration minus timestamp-derived duration equals −1 ms; accepted |
| 1 | `MIN_IP_PKT_LEN=0`, `OUT_PKTS=0`, `OUT_BYTES=0`, `SHORTEST_FLOW_PKT>0`; accepted |
| 2 | Duration discrepancy is neither 0 nor −1 ms |
| 3 | Either directional duration exceeds overall duration |
| 4 | Exactly one of `IN_BYTES` and `IN_PKTS` is zero |
| 5 | Exactly one of `OUT_BYTES` and `OUT_PKTS` is zero |
| 6 | Both packet totals are zero |
| 7 | Shortest/longest or minimum/maximum packet ordering violation |
| 8 | Minimum-length mismatch not covered by bit 1 |
| 9 | Any independently evaluable forward `MIN>AVG`, `AVG>MAX` or `MIN>MAX` |
| 10 | Any independently evaluable reverse `MIN>AVG`, `AVG>MAX` or `MIN>MAX` |
| 11 | Valid nonzero TCP-specific measurement on non-TCP |
| 12 | Aggregate TCP mask differs from client/server bitwise OR |
| 13 | Any retransmitted directional byte or packet value exceeds its corresponding total |
| 14 | Either TCP-window value exceeds 65,535 |
| 15 | Directional retransmitted byte/packet zero-status inconsistency |

### Storage, access and publication contract

Each prepared partition contains `features.npy` `(N,38)` little-endian Float32, packed 52-byte metadata, packed 2-byte supervision, packed 28-byte quality, `l7_codes.bin` and an authoritative manifest. Valid L7 raw bytes use checked offsets/lengths; unavailable L7 has no usable identity. Fixed storage is 234 bytes per record plus L7 bytes and file headers.

Preparation is explicit for exactly one authorized partition. The full CSV may be read for row structure and permitted routing metadata, but feature parsing/validation/encoding runs only for the requested eligible partition. Arrays are staged in bounded memory maps, checked against expected capacity, deterministically sorted by `(start_ms, record_number)`, independently verified, closed and atomically published without overwriting. Source size, SHA-256 and modification timestamp are rechecked before publication. Root-index interruption is detectable. Preparation is single-process; concurrent preparation is prohibited.

The approved implementation is [src/preprocess.py](src/preprocess.py), verified by [67 tests](tests/test_preprocess.py). Production prepared only train. Validation/test remain absent and unauthorized.

### Verified production result and freeze

The F0-v1 train partition contains 1,655,479 records and the complete output is 393,452,153 bytes. Specification fingerprint is `13d7e0590957ce4b5586f5ad514d645c16172e4ee26cbe3f465092b2366260f4`; canonical train-manifest fingerprint is `8e1cc4cb0b4098d3ffb53932b42cff794530675d831d7ccd5c0da6e4ef6ecd75`; physical train manifest SHA-256 is `16f583cfb5915f0dc55dfb82ba036029684f7c335abe148c99b8c17b0dfd1c80`.

The complete train directory and exclusion evidence are immutable after researcher approval. The root manifest is the Phase 2 closure snapshot, not permanently frozen: a later explicitly authorized validation/test preparation may update the root index but must not modify the train arrays, train manifest or existing exclusions. Hashes establish reproducibility and integrity consistency, not authentication.

**Output/gate:** Verified train-only UNSW F0-v1 artifacts, traceable IDs, approved strict split/feature/storage policy and reproducibility evidence. Phase 2 is formally closed; no task construction, graph construction or model training is implied.

## Phase 3 — Attack-class analysis and continual learning task construction

**Objective:** Define and verify reproducible, information-isolated task populations and deterministic transfer sequences before graph construction.

### Eligibility and training-isolated evidence

The strict UNSW training partition contains 1,655,479 records: 1,590,327 benign and 65,152 malicious. All nine malicious categories remain preserved. DoS, Exploits, Fuzzers, Generic and Reconnaissance supply 59,763 malicious records and remain the five provisional primary candidates under the archived requirement of at least 1,000 malicious flows in every split. Their primary training populations are verified; overall eligibility remains provisional until held-out and graph support are established.

Researcher-only strict-training similarity review uses standardized numerical F0 mean profiles, exact empirical Wasserstein distances, exact categorical identities, seven relation-associated summaries and directional TCP-flag prevalence. Numerical cosine is 0.9665 for DoS–Fuzzers (highest of ten primary pairs), 0.0989 for Generic–Exploits (lowest) and 0.8543 for Exploits–Fuzzers. These findings retain the three contrasts and both directions; they neither establish learned transfer nor authorize adaptive relation weights. Historical researcher exposure remains qualified by A17, historical/current metric definitions differ, and host rank-share concentration is not graph topology.

### Physical windows and controlled membership

Apply strict completed-flow partition eligibility before assigning an epoch-aligned half-open physical window:

```text
window_id = start_ms // window_ms
window_start = window_id * window_ms
window_end = window_start + window_ms
```

The primary width is 10,000 ms; 5,000 ms is a sensitivity and 30,000 ms is exploratory. Internal window crossings are retained. Empty temporal gaps are not materialized; sparse, attack-only and single-flow windows remain valid. Window IDs and timestamps are nonpredictive metadata.

Each controlled task contains one designated attack category and allocated same-window benign traffic. Nondesignated malicious records are excluded before any future graph-local computation. Under the primary unique policy, let `N_c` be category `c`'s fixed attack-present-window count and `M_c` its awarded-window counter. Traverse physical windows chronologically and choose among present eligible categories by the ordered tuple:

```text
(exact M_c / N_c, smaller N_c, larger current designated-attack count, ascending raw label)
```

Award all benign records in the chosen window and increment its counter once. Make no award without benign traffic or an eligible attack. Ownership is recomputed independently for each dataset, partition and resolution. Repeated benign inclusion is a distinct sensitivity, never the primary policy. Both labels are required across each complete task split, not in every task window.

The verified primary population contains 6,197 nonempty physical windows, 2,327 primary attack-present windows, 2,317 ownership awards, 59,763 designated malicious records and 615,643 uniquely allocated benign records. Its 675,406 controlled records form 8,889 task-window references: 2,317 mixed-label and 6,572 attack-only. The remaining 980,073 strict-training records have no primary controlled membership. Task windows are reference-based populations, not materialized graphs.

### Immutable references, storage and publication

Task identity is bound to the dataset, F0-v1 train manifest, partition, resolution, allocation policy and `task-v1` schema. The approved task-specification fingerprint is `78e6edcd85dd195a90978e3ebba170109258f4804e0f4a45d78de160614da361`; the primary configuration canonical fingerprint is `e09d2f8d7063b1787b4484c008d24beac4ba2c492e6f8a840fe0c2a2f126e8a4`.

The 18-file configuration stores a packed 53-byte physical-window inventory, five category-specific packed 12-byte member-reference arrays, five packed 24-byte window-offset arrays, canonical child manifests, a deterministic sequence catalog and a canonical configuration manifest. Members retain processed row positions and stable record numbers; F0 is never duplicated. Arrays are little-endian, non-object NumPy data with pickle disabled. File inventories and canonical identities are independently reconstructible.

Preparation is explicit, single-configuration, non-overwriting and fail-closed. It validates the original processed root, forbids redirected paths, verifies staging before publication, rechecks source identity and destination safety, then atomically publishes. The standalone verifier reconstructs scientific membership and production acceptance rather than trusting hashes alone. Hashes establish consistency, not authentication; logical API isolation is not an OS sandbox.

### Sequences, access and deferred sensitivities

Preserve P01–P06: DoS↔Fuzzers, Generic↔Exploits and Exploits↔Fuzzers. Training seeds are 11, 23, 37, 53 and 71; full-order seeds are 101, 227, 307, 401 and 503. Orders use SHA-256 of UTF-8 `seed:raw_label` with a lexical tie-break. The engineering pilot is Exploits→Fuzzers, seed 11. The provisional budget is 2,297 updates with checkpoints 0, 23, 230, 575, 1,149 and 2,297. Sequence generation does not authorize training.

Researcher orchestration performs global verification. A learner receives only a task-scoped membership view after trusted verification and never receives unrestricted upstream arrays, future-task membership, global ownership, all-class researcher statistics or supervision beyond the introduced task. Phase 4 implements this boundary through trusted task-scoped lazy graph loading; logical isolation is not an operating-system sandbox.

The 5-second unique, 30-second unique and 10-second repeated-benign configurations are acceptance expectations only and remain unmaterialized. Their construction requires separate authorization and independent verification. Validation/test tasks, ToN-IoT rebuilding, graphs and models remain deferred.

**Output/gate:** Reviewed constructor and tests; immutable primary task references; verified production membership and sequences; publication-reviewed Phase 3 evidence. Step 3.10 passed independent review and was formally researcher-approved on 2026-12-04. Phase 4 execution was separately authorized and is summarized below.

## Phase 4 — Heterogeneous graph construction

**Objective:** Expose meaningful network relationships to flow-level prediction.

One independent graph is constructed lazily for each authorized controlled task window. The approved schema has six node types: Flow, Host, directed HostPair, protocol-qualified Port, Protocol and Service. Seven semantic relations—source host, destination host, host pair, source port, destination port, protocol and service—each have a separately named reverse edge, yielding fourteen directed computational edge types. No additional edges are introduced.

Flow nodes preserve the frozen 38-dimensional F0-v1 Float32 vectors exactly. Every auxiliary node has the constant Float32 feature `[1.0]`. Binary flow labels and stable record IDs remain nonpredictive supervision or verification metadata. Host and directed HostPair identities are graph-local equality keys; Port identity is `(protocol, port)` and is present only for TCP/UDP; Service identity is the exact valid raw L7 UTF-8 byte string. Missing service information omits the relation and never creates a shared unknown identity. No global vocabulary, endpoint embedding or fitted graph state is allowed.

Local indices are assigned deterministically on first occurrence in canonical flow order, processing source before destination. Duplicate records remain distinct Flow nodes. Task membership is filtered before graph-local grouping, and trusted orchestration verifies the task binding, authoritative preprocessing manifest and consumed file identities once per loading session. Learner-facing graph objects expose neither unrestricted arrays nor raw structural identities. Graphs are constructed on demand and are not persisted or cached as a dataset.

The approved synthetic fixture contains six flows, 26 total nodes, 38 forward and 38 reverse edges, and exact expected features, labels and edge indices. The corrected implementation passed 12 focused graph tests and the complete 156-test regression suite.

The complete primary training audit constructed every one of 8,889 graphs exactly once: 675,406 Flow nodes, 1,787,491 total graph-local nodes and 9,449,008 directed edges. There were 1,214 singleton-flow graphs and no missing, duplicated, isolated or truncated flow nodes. Flow count was strongly skewed (median 7, P95 311, maximum 1,061); the largest graph had 2,147 nodes and 14,854 directed edges. Source-port sharing was 22.66% of applicable flows, substantially below destination-port sharing (72.26%) and the other relation groups. Protocol, Service and destination-Port nodes exhibited high local degrees. These structural measurements are descriptive and do not establish detection benefit or learned knowledge transfer.

Measured lazy loading and construction took 22.580 seconds; the full independent audit took 119.246 seconds. Maximum learner array payload was calculated as 404,341 bytes, and the hypothetical sum across all graphs was 258,969,586 bytes. These calculated payloads are not measured process, framework or GPU memory. Peak process RAM was unavailable in Step 4.4 and its measurement is explicitly deferred to Phase 5 with researcher acceptance.

**Output/gate:** Steps 4.1–4.5 are researcher-approved. Step 4.5 preserves the implementation and evidence; methodology v1.5 and Phase 4 were formally approved on 2026-12-08. Verdict `PASS_RESEARCHER_APPROVED`; verify the authorized annotated freeze tag separately. Phase 5 remains unauthorized.

## Phase 5 — Static intrusion detection and representation learning

**Objective:** Establish a functional IDS and justify the graph architecture before continual learning.

Steps 5.1–5.4 are researcher-approved. The approved implementation uses native PyTorch and preserves the Phase 4 learner boundary. Model forward methods consume only task-scoped graph features and edge indices; labels remain separate and are used only for loss or evaluation. Graphs remain lazy and uncached.

### Frozen architecture roles

| Architecture | Role | Trainable parameters |
|---|---|---:|
| Flat MLP | Conventional flow-only baseline | 2,337 |
| Host-aware GNN | Restricted source/destination-host graph baseline | 6,561 |
| Heterogeneous GNN | Primary research architecture | 17,121 |
| Flat-plus-structural MLP | Strongest observed static baseline and proposed transfer comparator | 18,465 |

All models use a `38 → 32` ReLU flow encoder and one raw binary output logit. The Flat MLP adds a `32 → 32` hidden projection. Each graph branch aggregates applicable flow representations by graph-local relation-specific mean, concatenates `log1p(degree)`, then applies an independent `33 → 32` ReLU transform. Source and destination roles remain independent. The Heterogeneous GNN uses all seven approved relations and concatenation/projection fusion; its pre-fusion relation embeddings and parameter groups remain identifiable. The Structural MLP instead computes fixed graph-local means of the original 38 F0 features plus `log1p(degree)` and projects each 39-dimensional statistic independently, without learned aggregation.

The Heterogeneous GNN is selected as the primary research architecture because its independently identifiable learned relation representations align with the transfer objective. The Structural MLP is retained as the strongest static baseline and proposed transfer comparator. This is a research-role decision, not a claim that the Heterogeneous GNN achieved superior static detection. At Phase 5 closure the exact Structural-MLP transfer matrix remained subject to Phase 6 approval; the subsequently approved scope is recorded in Phase 6 below.

### Frozen training and evaluation recipe

- F0-v1 with 38 Float32 inputs; hidden and relation dimensions 32; ReLU; concatenation/projection fusion.
- Adam, learning rate `0.001`, zero weight decay, unweighted `BCEWithLogitsLoss`, mean loss per graph.
- One lazy graph per optimizer update in canonical chronological cyclic order; one continuous optimizer across checkpoints.
- Reference budget 2,297 updates; checkpoints 0, 23, 230, 575, 1,149 and 2,297.
- Seeds 11, 23, 37, 53 and 71 with group-specific comparable initialization.
- CPU execution with four PyTorch intra-operation threads; no dropout, batch normalization, scheduler, mixed precision or early stopping.
- Ranking metrics use finite raw logits. Threshold-zero metrics correspond to probability 0.5. Validation threshold selection maximizes recall under an empirical 1% FPR cap while preserving tied scores and the no-detection option.

The separate validation root is checksum- and manifest-bound to the same F0-v1 contract and contains only strict validation. Split-local 10-second unique-benign ownership is reconstructed independently across the five primary categories. Evaluator access exposes only the requested category; validation arrays, memberships and supervision do not reach the optimizer or training loader. Test remains absent.

### Verified development result

The Exploits training population contains 2,297 graphs and 177,976 flows; its authorized validation-development population contains 1,164 graphs and 89,780 flows. Twenty runs (four architectures × five seeds) completed 45,940 optimizer updates and 120 full-population checkpoint evaluations under matched exposure.

| Architecture | Mean final AP | Sample SD |
|---|---:|---:|
| Flat MLP | 0.9862935445476247 | 0.007596486480690883 |
| Host-aware GNN | 0.9933763000820204 | 0.0008110531780418025 |
| Heterogeneous GNN | 0.9976151534077391 | 0.001217869469078866 |
| Structural MLP | 0.9980809941098887 | 0.0007931615436678061 |

Context-aware models learned faster than Flat under matched exposure. Heterogeneous and Structural improved over Flat on every seed. Heterogeneous exceeded Host on every seed, while Heterogeneous-versus-Structural outcomes were mixed (two versus three) near the validation ceiling. Full experiments used CPU based on the engineering benchmark; CUDA feasibility was measured only on bounded benchmark workloads.

These are controlled Exploits validation-development results, not independent test estimates. Supervised task construction may create contextual shortcuts. Five seeds characterize initialization/optimization variability on the same data, not independent traffic populations. The evidence establishes neither statistical equivalence nor superiority between Heterogeneous and Structural, and static gains do not establish transfer or continual-learning benefit. Historical exposure remains qualified by A17; natural-traffic evaluation, test evaluation and professor approval remain pending. Sampled RSS may be below the absolute process peak.

**Output/gate:** Approved implementations, 173 passing regression tests, a verified validation boundary, twenty completed static runs and a frozen primary architecture/training recipe. Step 5.5, methodology v1.6 and Phase 5 were formally researcher-approved on 2026-12-11; verdict `PASS_RESEARCHER_APPROVED`. Phase 6 was unauthorized at this gate and was authorized separately afterward.

## Phase 6 — Knowledge transfer investigation

**Objective:** Measure actual source-to-target transfer before developing preservation mechanisms.

The approved primary matrix uses the Heterogeneous GNN for DoS→Fuzzers, Fuzzers→DoS, Generic→Exploits, Exploits→Generic, Exploits→Fuzzers and Fuzzers→Exploits, plus the prespecified Structural-MLP Exploits→Fuzzers comparator. Every direction uses seeds 11, 23, 37, 53 and 71. Source references are independently trained final 2,297-update checkpoints bound to trusted Phase 5 evidence. Target adaptation uses the frozen recipe: Adam `0.001`, zero weight decay, unweighted mean-per-graph BCE-with-logits, Float32, one lazy graph per chronological cyclic update and checkpoints 0/23/230/575/1149/2297.

Compare five matched training arms and one evaluation-only reference:

| Arm | Initialization |
|---|---|
| Target-only scratch | Random encoder and fresh head |
| Full warm-start | Source encoder and source head |
| Encoder-only transfer | Source encoder and fresh head paired with scratch |
| Frozen-source | Frozen source encoder and trainable fresh head |
| Frozen-random | Frozen seed-matched random encoder and trainable fresh head |
| Untrained reference | Seed-matched initial model; evaluation only |

Each arm has an independent model and fresh optimizer; frozen arms optimize only the 33-parameter classifier. Comparable arms receive identical target graph order and cumulative flow exposure. Zero-shot evaluation precedes target-training graph access and uses the exact logit≥0 fixed decision without target-derived threshold calibration. Positive checkpoints additionally report validation-selected recall under the empirical 1% FPR cap. AP and AUROC use raw logits pooled over the complete controlled target validation population.

Final matched-budget overall transfer remains primary: `T = AP_full_warm − AP_scratch`. Secondary measurements are encoder transfer `T_enc = AP_encoder_only − AP_scratch`, classifier reuse `T_head = AP_full_warm − AP_encoder_only`, frozen representation advantage `T_frozen = AP_frozen_source − AP_frozen_random`, zero-shot advantage `Z = AP_full_warm(0) − AP_scratch(0)`, and trapezoidal AUTC of the matched warm-start advantage over actual normalized checkpoint updates including zero. The arithmetic identity `T = T_enc + T_head` is mandatory. The descriptive labels are positive for `T > 0.001`, negative for `T < -0.001` and negligible otherwise; this is not a statistical equivalence test.

The completed matrix contains 175 logical configurations, 155 unique fits, 140 new Step 6.4 fits, 10 reused Step 6.3 pilot fits and 5 compatible Phase 5 scratch references. The 140 new fits performed 321,580 completed-fit optimizer updates. There are 1,050 logical arm-checkpoint measurements and 35 direction-seed comparisons. Final transfer was positive in 14, negligible in 19 and negative in 2 comparisons. Every comparison had positive zero-shot, frozen-representation and AUTC advantages. Generic→Exploits and Fuzzers→Exploits had mean final transfer above the positive margin; Exploits→Generic had a negative classifier-reuse effect in all seeds. The Heterogeneous-versus-Structural Exploits→Fuzzers transfer difference was mixed across seeds, so architecture superiority remains unestablished.

Two host interruptions were resumed without scientific-code changes. Nine partial checkpoint files were preserved. Their discarded computation is bounded at 1,724–4,592 updates and excluded from completed-fit exposure totals because the exact post-checkpoint work is unrecoverable. Independent Step 6.5 verification passed logical coverage, source states, artifacts, matched exposures, confusion metrics, fixed thresholds, calibration boundaries, FPR caps, transfer arithmetic, AUTC and frozen-encoder integrity. The complete 183-test regression suite passed.

These findings concern supervised controlled validation-development populations. Shared references, paired dependence, contextual shortcuts, dataset-specific structure, near-ceiling AP and five seeds on the same traffic constrain inference. Strong frozen-source gains do not alone establish higher absolute or category-specific representation quality. Similar transfer from distinct sources may reflect general malicious-versus-benign discrimination. Relation-specific transfer, continual retention, natural-traffic generalization and reserved-test performance remain unverified.

**Output/gate:** Phase 6 evidence and methodology v1.7 were formally researcher-approved on 2026-12-16. Verdict `PASS_RESEARCHER_APPROVED`; status `CLOSED_RESEARCHER_APPROVED`. The closure commit, push and annotated freeze tag are authorized with separate identity verification. Phase 7 is not authorized.

## Phase 7 — Relation-specific transfer analysis

**Objective:** Identify conditional contributions of relations.

1. Frozen relation probes: extract source-trained relation embeddings on target graphs; train a small linear classifier on permitted target training data. Compare with equivalent probes of untrained representations and evaluate on held-out data.
2. Relation masking: consistently remove the designated relation in source, target and scratch arms. Define C_r = T_full − T_without_r. Distinguish edge-only ablation (message-passing contribution) from removal of the relation and its duplicated direct features (information-group contribution). Keep the supervised flow population constant and control remaining architecture/initialization as far as possible.
3. Selective parameter transfer (where feasible): reuse all source parameters except a reinitialized relation branch; compare with full encoder transfer using matched target conditions.
4. Record source, target, relation, seed, probe AP/gain, full and masked transfer advantage, and selective transfer effect when run.

The probe measures discriminative information; masking and reinitialization measure conditional incremental effects, not independent causal importance. Shared representations, capacity and correlated relations limit attribution.

**Output/gate:** Quantitative relation-level transfer evidence.

## Phase 8 — Transferability estimation and prototypes

**Objective:** Test whether inexpensive representation measurements predict actual transfer.

1. Freeze a trained source encoder; compute source and target embeddings in the same representation space.
2. For class/task c and relation r, compute attack prototype p+ = mean(z | attack) and benign prototype p− = mean(z | benign); discriminative prototype d = p+ − p−.
3. Define weighting (flow-weighted initially; graph-weighted sensitivity if justified), minimum support, treatment of missing/zero-norm vectors and encoder version. Do not silently assign a similarity to undefined cases.
4. Compare candidate scores: archived raw statistical similarity, attack-prototype cosine, discriminative-prototype cosine and frozen linear-probe gain. LogME or gradient alignment are optional alternatives. Cosine(a,b) = dot(a,b)/(norm(a)*norm(b)) for nonzero vectors.
5. Use a predetermined permitted labeled target-training prefix/sample or budget, identical across estimators. This is not zero-shot. Account for estimator data access and computational cost; do not use target test data.
6. Compare scores against measured directional transfer and C_r using rank correlation, ability to identify useful/harmful transfer and, if a calibrated predictor is fitted, prediction error. Group validation by attack category or transfer condition; repeated seeds, flows and relations are not independent transfer experiments. Hold out target categories where feasible; with few classes, restrict claims to exploratory evidence.
7. Optional warm-up comparison: before adaptation versus after a small prespecified target warm-up. Count its exposure and updates in the target budget; recompute both prototypes compatibly. Post-full-training estimates are diagnostic, not prospective.

Same-encoder comparison avoids immediate coordinate drift; cosine similarity alone does not establish transfer, and attack-only similarity may ignore benign separability or embedding collapse. If scores are not predictive, try one justified alternative or report a negative finding. Do not force a weighting mechanism.

**Output/gate:** Validated estimator with known limits and cost, or documented evidence of insufficient predictive validity.

## Phase 9 — Conventional continual learning baselines

**Objective:** Compare standard strategies on the same data, encoder and task schedule.

- Sequential fine-tuning: retain parameters; train on current data without explicit retention.
- Standard EWC: preserve parameter reference theta*, estimate diagonal Fisher F from permitted prior training graphs, add (lambda/2) sum_i F_i (theta_i − theta_i*)² to current loss. Specify and verify Fisher estimation (do not equate squared averaged minibatch gradient with per-example Fisher), parameter scope, shared parameters, strength and separate-task versus online consolidation policy.
- Ordinary experience replay: retain complete training graph windows initially, preserving graph context. Define buffer capacity, selection, eviction, task coverage, frequency, replay loss weight and memory bytes. Current loss + gamma * replay loss is the initial objective. No test/validation examples in replay.
- Offline joint training: train using all relevant task training examples as an offline reference, not a streaming competitor or guaranteed upper bound.

Implement independently, one at a time; validate on two tasks before full sequences. DER++ is optional if justified; hybrid EWC+replay is deferred. Replay is an essential practical comparator, not presumed superior. The archived no-replay protocol must be explicitly extended for these arms.

Match architecture, target exposure, task order, evaluation graphs, seeds and comparable tuning opportunities. Account for source training, Fisher estimation, replay exposures and storage. Compare persistent method-state bytes (parameters/Fisher, graphs, labels, prototypes, extra encoders, logits as applicable); graph count alone is insufficient. Where feasible include separate compute- and memory-controlled comparisons.

**Output/gate:** Reliable adaptation, retention and resource comparison; identify a viable parent method.

## Phase 10 — Relation-guided continual learning

**Objective:** Investigate whether validated relation information improves a conventional parent strategy. Select one primary adaptive mechanism based on prior evidence, not final test results.

### Candidate A: transferability-guided EWC

Partition parameters into relation groups Theta_r and shared parameters. Candidate objective:

L = L_current + (lambda/2) sum_r w_r sum_{i in Theta_r} F_i (theta_i − theta_i*)² + L_shared.

Test bounded deterministic weights: uniform, similarity-guided, inverse-guided and shuffled-score controls, with comparable effective consolidation strength. Define how shared parameters are preserved. Higher compatibility does not necessarily require stronger preservation; the direction is a hypothesis.

### Candidate B: transferability-guided replay

Use validated relation scores to guide historical graph selection or allocation of replay opportunities, retaining minimum coverage of previous attacks. Compare ordinary replay and matched non-guided/shuffled-score controls under the same buffer, replay frequency, replay loss weight and target exposure. Define how relation scores aggregate into graph or task priorities. If justified later, investigate replay-supported relation embedding preservation (distillation) as an extension; account for teacher state and additional loss.

### Decision policy

If replay-free learning is required, prioritize A and retain replay as external comparator. If replay is allowed and is the stronger practical foundation, prioritize B. Hybrid methods require demonstrated complementary benefit. Defer the relation-importance MLP until sufficient independent transfer conditions, target supervision, loss and held-out validation exist. Do not optimize unconstrained weights merely to lower the new-task penalty. If no valid estimator or no benefit over the parent baseline, report the limitation; avoid indefinite method searching. Resolve Phase 11 memory feasibility before running full adaptive sequences.

**Output/gate:** Evidence-supported adaptive mechanism and controls, or a defensible negative finding.

## Phase 11 — Prototype memory and sequential representation maintenance

**Objective:** Keep historical representations valid within the chosen method's information and resource constraints.

1. Retain compact prototypes only where needed; record class/task, relation, attack/benign means, support, dimensions, encoder version and checkpoint.
2. Define update schedule and drift checks; do not compare embeddings from incompatible changing encoders without correction.
3. For replay, recompute historical prototypes using permitted retained graphs and the current encoder; measure support/representativeness of the buffer.
4. For replay-free learning, evaluate a fixed reference encoder or validated alignment strategy; do not assume an old reference stays informative. Account for any retained checkpoint, reference encoder and alignment cost.
5. Finalize lifecycle before full adaptive sequential runs. Restrict or reject mechanisms that cannot maintain meaningful scores under the stated memory policy.

**Output/gate:** Reproducible, resource-accounted memory lifecycle or explicit rejection of an infeasible candidate.

## Phase 12 — Final evaluation and research validation

**Objective:** Answer each research question using frozen confirmatory conditions.

### Detection and transfer

Primary detection metric: non-interpolated AP (scikit-learn average_precision_score) with counts and attack prevalence as the conventional no-skill PR reference (not the exact expected finite-sample random-ranking AP). Secondary: AUROC (no-skill 0.5), recall, FPR, precision and F1. Use fixed thresholds (archived 0.5) or thresholds chosen only on allowed validation. Report recall and realized test FPR at a threshold selected on validation to maximize recall under an empirical 1% FPR cap, including the no-detection option and archived tie rules. Task-specific thresholds are diagnostic only; use a task-agnostic threshold for operational results.

Report zero-shot detection, matched final transfer advantage (primary transfer endpoint), early learning curves, encoder-only transfer and direction-specific effects. Supplement with trapezoidal area under the matched AP-advantage curve over normalized actual update fractions; specify whether zero is included. Primary relation endpoint is C_r using matched encoder-only transfer. Primary estimator endpoint is held-out Spearman rank correlation, with within-pair relation ranking distinguished from across-pair generalization; report undefined scores rather than inventing values. Report top-k and harmful-transfer identification only with a prespecified rule; calibrated error metrics only for predictions in AP units.

### Continual learning

Let R_{i,j} be AP (or separately AUROC) on immutable task j evaluation graphs after learning phase i. Report per-task trajectories, average seen-task performance, final macro average, current-task adaptation and backward transfer:

BWT = mean_{j<T}(R_{T,j} − R_{j,j}).

Forgetting F_j = R_{j,j} − R_{T,j}; retain negative values as improvement. This end-of-own-phase definition is not peak-to-final forgetting. Mean final forgetting equals −BWT and is not independent evidence. Report per-task and average values. Primary CL endpoint is final macro-average AP. At phase i > 1, stability is mean AP on previous tasks and plasticity is current-task AP; report both separately.

### Natural traffic evaluation

Construct natural graphs from all valid flows in held-out physical windows, without using labels to choose membership or build features. Include mixed and benign-only windows. Group predictions afterward by ground truth to report seen and unseen attacks, and overall benign/attack performance. Count each benign flow once in pooled metrics. For category-specific AP specify the benign reference; do not relabel other attacks as benign. Use one task-agnostic threshold fitted only on permitted validation data, without future attack context. ToN natural evaluation requires a physically isolated holdout; do not combine training flows into test graphs. This evaluates retrospective traffic, not live deployment.

### Resources and uncertainty

Report parameter count, persistent memory in bytes, peak RAM/GPU memory, graph construction, source training, adaptation, method overhead and inference time. Report individual paired-seed results, means, sample standard deviations and suitable uncertainty. Account for temporal dependence; do not treat flows, windows, seeds or relation scores as independent attack-level repetitions. Distinguish screening bootstrap uncertainty from training-run variability. Prespecify practical effect margins and any statistical tests/multiple-comparison corrections after development and before confirmatory testing. Small numbers of independent attack classes constrain inference. Compare adaptive versus parent and matched guidance controls; an improvement must be considered alongside stability, plasticity and resource costs. Preserve direction-specific results; use equal target weighting within full orders and equal order weighting if using the archived aggregation.

### Ablations and sensitivity

Compare parent method vs adaptive method and meaningful vs non-guided/shuffled relation scores, under matched conditions. Select scientifically relevant tests of window size (10 vs 5 seconds), task order, seeds, relation masking, estimator data budget, benign allocation, replay capacity or EWC strength. Avoid a full factorial matrix. Keep attention/fusion comparisons optional. Use a separately declared feasible secondary ToN study to test cross-dataset generalization of findings, not necessarily cross-dataset model transfer. Document dataset-specific changes and limitations.

**Output/gate:** Reproducible results, conclusions for each RQ, resource comparisons and limitations.

---

## 3. Experiment families and development tiers

| Family | Purpose |
|---|---|
| E1 | Static flat/host/heterogeneous comparison (RQ1) |
| E2–E4 | Zero-shot, matched target learning and encoder-only transfer (RQ2) |
| E5–E6 | Relation probes, masking and optional selective transfer (RQ3) |
| E7 | Transfer estimator validation (RQ4) |
| E8–E10 | Fine-tuning, EWC, replay and offline joint reference (RQ5 baselines) |
| E11–E12 | One justified adaptive method and its controls (RQ5) |
| E13–E15 | Natural traffic, secondary dataset and resources |

Tier 0: synthetic correctness and hand calculations. Tier 1: UNSW engineering pilot, one task/seed. Tier 2: two-attack end-to-end pilot. Tier 3: primary UNSW investigations with approved paired seeds and directions. Tier 4: frozen confirmatory runs and secondary dataset evaluation. Start small and measure per-update runtime, graph sizes and total cost before scheduling full experiments. The archived matrix (five full orders and five seeds per dataset plus directed pairs) is ambitious; retain scientific controls and reduce optional breadth if needed, documenting amendments before final tests.

Core: UNSW pipeline, static baselines, matched transfer, probes/masking, prototype estimator validation, conventional CL comparison, one adaptive candidate if justified, natural evaluation and resource accounting. Extended: all pairs, large-scale ToN, selective parameter transfer, attention, LogME/gradient alignment, warm-up, DER++, hybrid and learned weighting. ToN remains a planned secondary dataset; report if resource limits prevent it.

## 4. Implementation and verification

The project will be developed incrementally with human approval, not generated as an entire codebase. Before implementing any operation define its purpose, input, assumptions, algorithm/mathematics, alternatives, expected output, manual example, verification and failure handling. Keep a single [operational flow](FLOW.md); add code and artifacts only as required. Preserve the archive. Trace experiments to dataset checksums, code commit, configuration and seeds. Verify and understand each operation before advancing. Passing tests alone is insufficient.

## 5. Completion and expected contributions

Scientific completion means a validated flow/graph pipeline, reliable baselines, controlled attack-transfer measurements, relation contribution analysis, estimator validation, fair conventional CL comparison, evaluation of a justified adaptive candidate if supported, and documented detection, forgetting, efficiency and limitations. Success is not defined as beating all baselines.

Expected (not yet established) contributions: a controlled heterogeneous graph transfer framework for attack categories; empirical characterization of positive/negative directional and relation-level transfer; evaluation of representation-based estimators; resource-aware conventional and relation-guided learning comparisons; evidence of conditions under which relation guidance is useful or ineffective. Novelty and effectiveness require validation; literature alone cannot guarantee either.

## 6. Selected methodological references

- [UQ NetFlow datasets](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) — provenance and feature definitions.
- [Kirkpatrick et al. (2017), Overcoming Catastrophic Forgetting in Neural Networks](https://doi.org/10.1073/pnas.1611835114) — EWC.
- [Schlichtkrull et al. (2018), Modeling Relational Data with Graph Convolutional Networks](https://arxiv.org/abs/1703.06103) — relation-specific message passing.
- [Yu et al. (2020), Semantic Drift Compensation for Class-Incremental Learning](https://openaccess.thecvf.com/content_CVPR_2020/html/Yu_Semantic_Drift_Compensation_for_Class-Incremental_Learning_CVPR_2020_paper.html) — representation drift.
- [Buzzega et al. (2020), Dark Experience Replay](https://arxiv.org/abs/2004.07211) — replay-based comparison.
- [Nguyen et al. (2020), LEEP](https://proceedings.mlr.press/v119/nguyen20b.html) — transferability estimation.
- [You et al. (2021), LogME](https://proceedings.mlr.press/v139/you21b.html) — representation transferability.
- [van de Ven et al. (2022), Three Types of Incremental Learning](https://doi.org/10.1038/s42256-022-00568-3) — continual learning taxonomy.
- [On the Computation of Fisher Information in Continual Learning (2025)](https://iclr-blogposts.github.io/2025/blog/fisher/) — Fisher implementation choices.

References motivate the design; they do not establish the novelty or expected performance of TRENCH-IDS.

## 7. Decision register

**Frozen/approved:** domain-incremental binary flow detection; UNSW primary/ToN secondary; graph-based relation transfer with matched comparisons; AP; fine-tuning/EWC/replay comparators; leakage-controlled evaluation; A01–A18; exact UNSW identity and stable IDs; strict completed-flow splits; duplicate retention; fixed parameter-free 38-dimensional F0-v1; explicit partition authorization; the 112-policy primary task specification; reviewed task implementation; 10-second unique-benign training membership; six directional contrasts; five order seeds; five training seeds; canonical manifests and primary sequence identities; the six-node, seven-relation, fourteen-edge task-scoped graph representation; exact graph-local structural identities; constant auxiliary features; lazy verified construction; the complete primary training graph audit; four static architectures and their stated roles; the Heterogeneous GNN as primary research architecture; the Structural MLP as strongest static baseline/proposed transfer comparator; the common Phase 5 training recipe, budget, checkpoints and CPU execution configuration; and the researcher-approved Phase 6 Steps 6.1–6.4 transfer protocol, implementation and complete directional experiment matrix.

**Provisional:** independent test and natural-traffic support, ToN-IoT rebuild policy, relation-specific transfer attribution, continual-learning breadth and confirmatory resource caps. Amendments require approval and renewed validation where applicable.

**Experimental:** relation contribution, estimator validity, prototype design, warm-up, fusion, continual-learning performance, weighting direction, memory lifecycle and any adaptive mechanism. Phase 6 provides controlled directional learned-transfer evidence but not natural-traffic generalization or relation-level attribution.

Phases 0–6 are formally researcher-approved and closed. Step 6.5 and methodology v1.7 were approved on 2026-12-16 with verdict `PASS_RESEARCHER_APPROVED` and status `CLOSED_RESEARCHER_APPROVED`. The final closure commit, push and annotated `phase6-frozen` tag are authorized and require separate verification. Phase 7 is unauthorized. Professor review remains separate and pending.
