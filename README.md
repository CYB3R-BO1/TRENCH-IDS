# TRENCH-IDS

Transferable representation learning for continual heterogeneous graph-based network intrusion detection.

**Current status:** Phases 0, 1 and 2 are formally closed. The researcher approved Step 2.11, methodology v1.3 and the verified UNSW F0-v1 training artifacts on 2026-11-30. Phase 3 planning is authorized; implementation, validation/test preparation, graph construction and model training require separate approval. Professor approval remains separate.

This solo research project investigates whether representations learned from previous attack categories help a binary intrusion detector adapt to new categories, which network relations contribute to transfer, and whether validated relation guidance improves continual learning. EWC and replay remain comparisons rather than assumed winners.

## Repository navigation

| Path | Purpose |
|---|---|
| [METHODOLOGY.md](METHODOLOGY.md) | Authoritative researcher-approved methodology v1.3 and approved Phase 0–2 scientific contract |
| [FLOW.md](FLOW.md) | Operation history, approvals, evidence and next gate |
| [AGENTS.md](AGENTS.md) | Human-guided execution and information-access rules |
| [src/preprocess.py](src/preprocess.py) | Approved checksum-gated UNSW F0-v1 preprocessing implementation |
| [tests/test_preprocess.py](tests/test_preprocess.py) | Sixty-seven-test preprocessing regression suite |
| [evidence/phase-1/](evidence/phase-1/) | Phase 1 inspection program, results and 55-column dictionary |
| [evidence/phase-2/phase2_results.json](evidence/phase-2/phase2_results.json) | Consolidated Phase 2 policies, measurements, provenance and freeze record |
| [evidence/phase-2/verification_bundle.zip](evidence/phase-2/verification_bundle.zip) | Publication-reviewed Step 2.3/2.4/2.5/2.7/2.10 programs and results |
| [archive/](archive/) | Preserved historical research and evidence |
| `data/` | Local raw and processed datasets; intentionally gitignored |

The original Step 1 layout remains available at tag `step1-frozen`. Do not edit archived or frozen evidence to repair historical paths.

## Verified UNSW data and F0-v1 output

NF-UNSW-NB15-v3 was published by the University of Queensland ([DOI 10.48610/6e0eda1](https://doi.org/10.48610/6e0eda1)). The immutable local CSV contains 2,365,424 records and 55 columns, is 577,360,958 bytes, and has SHA-256 `4ebb97bd74412d566137d95a6fc3ffd8f374f1cf8cfe204d007848e7a668f9b5`.

The verified local output `data/processed/NF-UNSW-NB15-v3/F0-v1/` contains only the strict training partition: 1,655,479 rows × 38 little-endian Float32 features plus aligned metadata, supervision, quality and exact raw L7 storage. Its complete output size is 393,452,153 bytes. Training uses strict completed-flow isolation at the frozen cutoffs; all 36 cutoff-crossing flows are excluded without reassignment. Exact duplicates are retained. Validation and test directories do not exist.

Raw and processed datasets are local, ignored and untracked. Compact reproducibility evidence is committed; arrays and endpoint identities are not.

## Reproducibility commands

Run the regression suite:

```powershell
python -B -m unittest discover -s tests -v
```

Run the approved integrity/metadata inspection:

```powershell
python -B src/preprocess.py inspect --dataset data/UNSW/data/NF-UNSW-NB15-v3.csv
```

Verify the existing frozen training partition without regenerating it:

```powershell
python -B src/preprocess.py verify --output data/processed/NF-UNSW-NB15-v3/F0-v1 --partition train
```

The production preparation command is recorded for fresh-output reproduction only:

```powershell
python -B src/preprocess.py prepare --dataset data/UNSW/data/NF-UNSW-NB15-v3.csv --partition train --output <fresh-ignored-output-root>
```

Do **not** rerun preparation against the existing frozen F0-v1 root. Preparation is single-process, partition-explicit and non-overwriting. Validation/test preparation requires separate researcher authorization.

## Next gate

Phase 2 is formally closed. The next gate is Phase 3 planning; task eligibility, window support, deterministic membership, benign allocation, task order and learner-facing access controls must be separately specified and approved before implementation. The researcher authorized the final status-only closure commit and annotated `phase2-frozen` tag. Preserve all frozen train artifacts and existing historical tags.
