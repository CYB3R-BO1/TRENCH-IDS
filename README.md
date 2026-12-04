# TRENCH-IDS

Transferable representation learning for continual heterogeneous graph-based network intrusion detection.

**Current status:** Phases 0, 1, 2 and 3 are formally researcher-approved and closed. Phase 3 and methodology v1.4 were approved on 2026-12-04 after independent review and CR01–CR03 reconciliation. The final closure commit and annotated `phase3-frozen` tag are authorized under Step 3.10d; verify the actual tag separately. Phase 4 is not authorized. Professor approval remains separate.

This solo research project investigates whether representations learned from previous attack categories help a binary intrusion detector adapt to new categories, which network relations contribute to transfer, and whether validated relation guidance improves continual learning. No graph or model has yet been constructed or trained in the rebuilt pipeline.

## Repository navigation

| Path | Purpose |
|---|---|
| [METHODOLOGY.md](METHODOLOGY.md) | Methodology v1.4 — researcher-approved Phase 3 closure |
| [FLOW.md](FLOW.md) | Operation history, approvals, evidence and next gate |
| [AGENTS.md](AGENTS.md) | Human-guided execution, artifact protection and information-access rules |
| [src/preprocess.py](src/preprocess.py) | Approved checksum-gated UNSW F0-v1 preprocessing implementation |
| [tests/test_preprocess.py](tests/test_preprocess.py) | 67 preprocessing regression tests |
| [src/task_construct.py](src/task_construct.py) | Reviewed deterministic task-construction implementation |
| [tests/test_task_construct.py](tests/test_task_construct.py) | 77 task-construction regression tests |
| [evidence/phase-1/](evidence/phase-1/) | Phase 1 dataset-inspection evidence and feature dictionary |
| [evidence/phase-2/](evidence/phase-2/) | Phase 2 policies, preprocessing evidence and verification bundle |
| [phase3_results.json](evidence/phase-3/phase3_results.json) | Consolidated Phase 3 policies, measurements, identities and closure state |
| [verification_bundle.zip](evidence/phase-3/verification_bundle.zip) | Publication-reviewed Step 3.2, 3.4, 3.6 and 3.9b evidence |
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

The 5-second unique, 30-second unique and 10-second repeated-benign configurations remain expectation-only sensitivities and have not been materialized. Validation/test task construction also remains unauthorized.

## Verification commands

Run the complete 144-test synthetic regression suite:

```powershell
python -B -m unittest discover -s tests
```

Read-only verification of the existing primary task configuration is permitted only when explicitly authorized:

```powershell
python -B src/task_construct.py verify --processed-root data/processed/NF-UNSW-NB15-v3/F0-v1 --partition train --window-ms 10000 --allocation unique-benign-v1 --output-root data/tasks/NF-UNSW-NB15-v3/F0-v1/task-v1
```

Do not rerun task preparation or preprocessing against existing frozen local outputs. No learner process, graph construction or model training is authorized by these commands.

## Next gate

Step 3.10 independent review passed and the researcher approved Phase 3 closure on 2026-12-04. Preserve the approved artifacts and verify the annotated `phase3-frozen` tag against the final closure commit. Phase 4 planning requires separate authorization. Professor approval remains pending.
