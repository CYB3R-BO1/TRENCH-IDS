# TRENCH-IDS

Transferable representation learning for continual heterogeneous graph-based network intrusion detection.

**Current status:** Phases 0–4 are formally researcher-approved and closed. Methodology v1.5 and Step 4.5 were approved on 2026-12-08; closure verdict `PASS_RESEARCHER_APPROVED`. The final status-only commit, push and annotated `phase4-frozen` tag are authorized; verify the actual tag separately. Phase 5 remains unauthorized. Professor approval remains separate and pending.

This solo research project investigates whether representations learned from previous attack categories help a binary intrusion detector adapt to new categories, which network relations contribute to transfer, and whether validated relation guidance improves continual learning. The rebuilt pipeline now constructs verified task-scoped heterogeneous graphs lazily; no graph dataset has been persisted and no model has been trained.

## Repository navigation

| Path | Purpose |
|---|---|
| [METHODOLOGY.md](METHODOLOGY.md) | Methodology v1.5 — researcher-approved Phase 4 closure |
| [FLOW.md](FLOW.md) | Operation history, approvals, evidence and next gate |
| [AGENTS.md](AGENTS.md) | Human-guided execution, artifact protection and information-access rules |
| [src/preprocess.py](src/preprocess.py) | Approved checksum-gated UNSW F0-v1 preprocessing implementation |
| [tests/test_preprocess.py](tests/test_preprocess.py) | 67 preprocessing regression tests |
| [src/task_construct.py](src/task_construct.py) | Reviewed deterministic task-construction implementation |
| [tests/test_task_construct.py](tests/test_task_construct.py) | 77 task-construction regression tests |
| [src/graph_construct.py](src/graph_construct.py) | Approved lazy task-scoped heterogeneous graph construction |
| [tests/test_graph_construct.py](tests/test_graph_construct.py) | 12 focused graph-construction and loader-integrity tests |
| [evidence/phase-1/](evidence/phase-1/) | Phase 1 dataset-inspection evidence and feature dictionary |
| [evidence/phase-2/](evidence/phase-2/) | Phase 2 policies, preprocessing evidence and verification bundle |
| [phase3_results.json](evidence/phase-3/phase3_results.json) | Consolidated Phase 3 policies, measurements, identities and closure state |
| [verification_bundle.zip](evidence/phase-3/verification_bundle.zip) | Publication-reviewed Step 3.2, 3.4, 3.6 and 3.9b evidence |
| [phase4_results.json](evidence/phase-4/phase4_results.json) | Consolidated Phase 4 schema, verification and production audit evidence |
| [verification_bundle.zip](evidence/phase-4/verification_bundle.zip) | Original Step 4.4 audit program, results and reproduction inventory |
| [archive/](archive/) | Preserved historical research and evidence |
| `data/` | Local raw, processed and task artifacts; intentionally Git-ignored |

The original Step 1 layout is preserved at tag `step1-frozen`; the approved Phase 2 state is preserved at `phase2-frozen`.

## Verified local data and task artifacts

The University of Queensland NF-UNSW-NB15-v3 CSV ([DOI 10.48610/6e0eda1](https://doi.org/10.48610/6e0eda1)) contains 2,365,424 records and 55 columns. Its immutable local identity is 577,360,958 bytes with SHA-256 `4ebb97bd74412d566137d95a6fc3ffd8f374f1cf8cfe204d007848e7a668f9b5`.

The local F0-v1 output contains only the strict training partition: 1,655,479 rows × 38 Float32 features plus aligned metadata, supervision, quality and exact L7 storage. Validation and test remain absent and deferred.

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

## Verification commands

Run the complete 156-test synthetic regression suite:

```powershell
python -B -m unittest discover -s tests
```

Read-only verification of the existing primary task configuration is permitted only when explicitly authorized:

```powershell
python -B src/task_construct.py verify --processed-root data/processed/NF-UNSW-NB15-v3/F0-v1 --partition train --window-ms 10000 --allocation unique-benign-v1 --output-root data/tasks/NF-UNSW-NB15-v3/F0-v1/task-v1
```

Do not rerun task preparation, preprocessing or the production graph audit against existing frozen local outputs. No learner process or model training is authorized by these commands.

## Next gate

Step 4.5 passed final review and was researcher-approved on 2026-12-08. Preserve the approved artifacts and verify the annotated `phase4-frozen` tag against the final closure commit. All Phase 5 model work requires separate authorization. Professor approval remains pending.
