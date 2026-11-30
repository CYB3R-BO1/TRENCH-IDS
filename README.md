# TRENCH-IDS

Transferable representation learning for continual heterogeneous graph-based network intrusion detection.

**Current status:** Phase 0 and Phase 1, including Step 1.8, were approved by the researcher on 2026-11-30. Phase 1 is formally closed and methodology v1.2 is approved. Phase 2 implementation has not started and is not authorized. Professor review remains separate.

Solo research under professor supervision, started August 2026. Primary execution target: Intel Core i5, 16 GB RAM, RTX 3050 (4 GB VRAM), 512 GB SSD; CUDA-enabled PyTorch/PyG with CPU compatibility.

The project investigates whether representations learned from previous attack categories help a binary intrusion detector adapt to new attack categories, which network relations contribute to transfer, and whether validated relation guidance improves continual learning. EWC and experience replay will be compared rather than assuming a winner.

## Start here

| Path | Purpose |
|---|---|
| [METHODOLOGY.md](METHODOLOGY.md) | Authoritative researcher-approved research methodology, hypotheses, phases and evaluation |
| [FLOW.md](FLOW.md) | Operational roadmap and approval status |
| [AGENTS.md](AGENTS.md) | Human-guided implementation rules |
| [evidence/phase-1/step16_inspect.py](evidence/phase-1/step16_inspect.py) | Reproducible, read-only Step 1.6 inspection program |
| [evidence/phase-1/step16_results.json](evidence/phase-1/step16_results.json) | Reproduced machine-readable Step 1.6 evidence |
| [evidence/phase-1/feature_dictionary.csv](evidence/phase-1/feature_dictionary.csv) | Preliminary 55-column feature dictionary |
| [archive/](archive/) | Previous research, code, notebooks and evidence |
| data/ | Local raw datasets (gitignored) |

The previous Step 1 investigation is preserved in [archive/step-1](archive/step-1/). Its original reproducible paths are available at the [step1-frozen tag](https://github.com/CYB3R-BO1/TRENCH-IDS/tree/step1-frozen). Moving files into the archive may affect old relative paths; do not edit frozen artifacts to work around this. See the [closure report](archive/step-1/STEP1_FINAL_REPORT.md).

## Verified primary dataset

NF-UNSW-NB15-v3 was obtained from the University of Queensland ([DOI 10.48610/6e0eda1](https://doi.org/10.48610/6e0eda1)). The verified local CSV has 2,365,424 records, 55 columns, size 577,360,958 bytes and SHA-256 `4ebb97bd74412d566137d95a6fc3ffd8f374f1cf8cfe204d007848e7a668f9b5`. It remains immutable, untracked and gitignored.

## Development

Start with NF-UNSW-NB15-v3 only. Discuss, specify, approve, implement and verify each operation before proceeding. Create files only when required. The raw data remain local. Phase 1 evidence does not authorize preprocessing, graph construction or model training.
