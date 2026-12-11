# TRENCH-IDS

Transferable representation learning for continual heterogeneous graph-based network intrusion detection.

**Current status:** Phases 0–5 are formally researcher-approved and closed. Steps 5.1–5.5 and methodology v1.6 were approved on 2026-12-11; closure verdict `PASS_RESEARCHER_APPROVED` and status `CLOSED_RESEARCHER_APPROVED`. The final commit, push and annotated `phase5-frozen` tag are authorized; verify the actual tag separately. Phase 6 remains unauthorized. Professor approval remains separate and pending.

This solo research project investigates whether representations learned from previous attack categories help a binary intrusion detector adapt to new categories, which network relations contribute to transfer, and whether validated relation guidance improves continual learning. The rebuilt pipeline constructs verified task-scoped heterogeneous graphs lazily and has completed controlled static detection experiments; no graph dataset has been persisted and no transfer or continual-learning experiment has begun.

## Repository navigation

| Path | Purpose |
|---|---|
| [METHODOLOGY.md](METHODOLOGY.md) | Methodology v1.6 — Phase 5 closure candidate pending researcher approval |
| [FLOW.md](FLOW.md) | Operation history, approvals, evidence and next gate |
| [AGENTS.md](AGENTS.md) | Human-guided execution, artifact protection and information-access rules |
| [src/preprocess.py](src/preprocess.py) | Approved checksum-gated UNSW F0-v1 preprocessing implementation |
| [tests/test_preprocess.py](tests/test_preprocess.py) | 67 preprocessing regression tests |
| [src/task_construct.py](src/task_construct.py) | Reviewed deterministic task-construction implementation |
| [tests/test_task_construct.py](tests/test_task_construct.py) | 77 task-construction regression tests |
| [src/graph_construct.py](src/graph_construct.py) | Approved lazy task-scoped heterogeneous graph construction |
| [tests/test_graph_construct.py](tests/test_graph_construct.py) | 12 focused graph-construction and loader-integrity tests |
| [src/models.py](src/models.py) | Four approved lightweight static-detection architectures |
| [src/train.py](src/train.py) | Shared deterministic training, evaluation, threshold and checkpoint utilities |
| [src/validation.py](src/validation.py) | Bound validation membership and graph-loading adapter |
| [tests/test_models.py](tests/test_models.py) | 17 focused model, metric, training and validation tests |
| [evidence/phase-1/](evidence/phase-1/) | Phase 1 dataset-inspection evidence and feature dictionary |
| [evidence/phase-2/](evidence/phase-2/) | Phase 2 policies, preprocessing evidence and verification bundle |
| [phase3_results.json](evidence/phase-3/phase3_results.json) | Consolidated Phase 3 policies, measurements, identities and closure state |
| [verification_bundle.zip](evidence/phase-3/verification_bundle.zip) | Publication-reviewed Step 3.2, 3.4, 3.6 and 3.9b evidence |
| [phase4_results.json](evidence/phase-4/phase4_results.json) | Consolidated Phase 4 schema, verification and production audit evidence |
| [verification_bundle.zip](evidence/phase-4/verification_bundle.zip) | Original Step 4.4 audit program, results and reproduction inventory |
| [phase5_results.json](evidence/phase-5/phase5_results.json) | Consolidated model definitions, validation-development results and artifact identities |
| [verification_bundle.zip](evidence/phase-5/verification_bundle.zip) | Publication-safe Step 5.3/5.4 drivers, original results, plots and inventory |
| [archive/](archive/) | Preserved historical research and evidence |
| `data/` | Local raw, processed and task artifacts; intentionally Git-ignored |

The original Step 1 layout is preserved at tag `step1-frozen`; the approved Phase 2 state is preserved at `phase2-frozen`.

## Verified local data and task artifacts

The University of Queensland NF-UNSW-NB15-v3 CSV ([DOI 10.48610/6e0eda1](https://doi.org/10.48610/6e0eda1)) contains 2,365,424 records and 55 columns. Its immutable local identity is 577,360,958 bytes with SHA-256 `4ebb97bd74412d566137d95a6fc3ffd8f374f1cf8cfe204d007848e7a668f9b5`.

The frozen training root contains 1,655,479 rows × 38 Float32 features plus aligned metadata, supervision, quality and exact L7 storage. A separately authorized validation-only root contains 354,582 rows; its Exploits controlled evaluation population contains 1,164 graphs and 89,780 flows. The training root remains unchanged. Test remains absent and deferred.

The approved primary task configuration is local at `data/tasks/NF-UNSW-NB15-v3/F0-v1/task-v1/train/w10000/unique-benign-v1/`. Its specification fingerprint is `78e6edcd85dd195a90978e3ebba170109258f4804e0f4a45d78de160614da361`; its canonical configuration fingerprint is `e09d2f8d7063b1787b4484c008d24beac4ba2c492e6f8a840fe0c2a2f126e8a4`.

| Task | Malicious | Allocated benign | Memberships | Task windows |
|---|---:|---:|---:|---:|
| DoS | 3,231 | 92,474 | 95,705 | 1,317 |
| Exploits | 21,407 | 156,569 | 177,976 | 2,297 |
| Fuzzers | 17,591 | 96,472 | 114,063 | 1,411 |
| Generic | 9,234 | 120,378 | 129,612 | 1,715 |
| Reconnaissance | 8,300 | 149,750 | 158,050 | 2,149 |
| **Total** | **59,763** | **615,643** | **675,406** | **8,889** |

The reference-based configuration comprises 18 files: a physical-window inventory, five category-specific membership/window pairs and manifests, a deterministic sequence catalog, and a configuration manifest. These are controlled task populations, not heterogeneous graphs. Raw, processed and task data are not committed.

Each authorized task window is converted lazily into an independent heterogeneous graph with Flow, Host, directed HostPair, protocol-qualified Port, Protocol and exact valid Service nodes. Seven semantic relations produce fourteen directed computational edge types. Flow nodes retain the frozen 38-dimensional F0 vectors; auxiliary nodes use constant `[1.0]` features. The complete production audit verified 8,889 graphs, 675,406 Flow nodes and 9,449,008 directed edges without missing, duplicated, isolated or truncated flows. Graph sizes are skewed and source-port sharing is substantially lower than other relations; neither observation establishes learned transfer.

The 5-second unique, 30-second unique and 10-second repeated-benign configurations remain expectation-only sensitivities and have not been materialized. Validation/test task construction also remains unauthorized.

## Phase 5 static detection result

Four models were trained on the same controlled Exploits task for seeds 11, 23, 37, 53 and 71: Flat MLP, Host-aware GNN, Heterogeneous GNN and Flat-plus-structural MLP. Each run used 2,297 chronological one-graph updates and the same six evaluation checkpoints. Mean final validation-development AP was 0.986294, 0.993376, 0.997615 and 0.998081 respectively.

The Heterogeneous GNN is the selected primary research architecture because it exposes independently identifiable learned relation representations aligned with the research objective. The Structural MLP is the strongest observed static baseline and proposed transfer comparator. The selection does **not** claim superior static detection by the Heterogeneous GNN: heterogeneous-versus-structural outcomes were mixed across seeds and both were near the validation ceiling.

All results concern one supervised controlled Exploits validation-development population. They do not establish natural-traffic or independent test performance, statistical equivalence, knowledge transfer or continual-learning benefit.

## Verification commands

Run the complete 173-test synthetic regression suite in the approved Phase 5 environment:

```powershell
python -B -m unittest discover -s tests
```

Read-only verification of the existing primary task configuration is permitted only when explicitly authorized:

```powershell
python -B src/task_construct.py verify --processed-root data/processed/NF-UNSW-NB15-v3/F0-v1 --partition train --window-ms 10000 --allocation unique-benign-v1 --output-root data/tasks/NF-UNSW-NB15-v3/F0-v1/task-v1
```

Do not rerun task preparation, preprocessing, validation preparation, the production graph audit or the completed static experiments against existing approved local outputs.

## Next gate

Steps 5.1–5.5, methodology v1.6, the selected Heterogeneous research architecture, frozen training recipe and Phase 5 closure package were formally researcher-approved on 2026-12-11. The final commit, push and annotated `phase5-frozen` tag are authorized; verify the tag against the closure commit after creation. Phase 6 transfer learning remains unauthorized, and professor approval remains pending.
