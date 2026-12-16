# Phase 6 — Directional Transfer Results and Closure Preparation

**Status:** `CLOSED_RESEARCHER_APPROVED`

**Verdict:** `PASS_RESEARCHER_APPROVED`

**Researcher approval date:** 2026-12-16
**Scope:** controlled UNSW validation-development populations only

Phase 6 implemented the approved directional-transfer mechanism and completed the prespecified transfer matrix without changing the frozen Phase 5 architectures, data populations, optimizer recipe, primary endpoint or descriptive margin. Step 6.5 and methodology v1.7 passed independent review and were formally researcher-approved on 2026-12-16. The closure commit, push and annotated freeze tag are authorized and verified separately from this scientific report.

## 1. Protocol and coverage

The primary endpoint is final-budget overall transfer:

`T = AP_full_warm(2297) - AP_scratch(2297)`

The approved descriptive labels are positive for `T > 0.001`, negative for `T < -0.001`, and negligible otherwise. This margin is a reporting convention, not a test of statistical equivalence.

The matrix contains five seeds (`11`, `23`, `37`, `53`, `71`), five arms (`scratch`, `full_warm`, `encoder_only`, `frozen_source`, `frozen_random`), six heterogeneous directions, and the prespecified structural-MLP Exploits-to-Fuzzers comparator. Evaluation checkpoints are `0`, `23`, `230`, `575`, `1149`, and `2297` updates.

Verified coverage:

- 175 logical direction-seed-arm configurations.
- 155 unique completed fits.
- 140 newly trained Step 6.4 fits.
- 10 reused Step 6.3 pilot fits.
- 5 compatible reused Phase 5 scratch references.
- 321,580 optimizer updates across the 140 newly completed fits.
- 1,050 logical arm-checkpoint measurements.
- 35 direction-seed comparisons.
- 25 independently identified source checkpoints.
- 840 new checkpoint files and 140 new learning curves.

## 2. Independent verification

The Step 6.5 verifier independently checked the logical matrix, every recorded checkpoint and learning-curve hash, source-model state identities, matched graph and flow exposures, confusion-matrix arithmetic, AP/AUROC records, exact zero-logit fixed-threshold rule, absence of target calibration at update zero, positive-checkpoint FPR-cap compliance, transfer identities, nonuniform-checkpoint AUTC, and frozen-encoder preservation.

All mandatory checks passed. Frozen artifact inventories before and after Step 6.4 were identical, the reserved test partition remained absent, and no original Phase 6 evidence was rewritten.

The final original identities are:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `step64_results.json` | 123,648 | `5bb0ac90fdaac452e1e4203e7fcfbc2eb71b731e38e0e4ed74340417a380e214` |
| `execution_manifest.json` | 493,316 | `6521be9602c412100de57f4135869d897482158c73aa6069b77579becb12d40a` |
| `step64_full_transfer.py` | 55,911 | `bdf748f552f95ff4ea5b97b99000adab003c16bc90309bf5158ba485e1ad25f8` |
| `src/transfer.py` | 25,683 | `8367a6469a8736d51c73c7ac2e7d5f28c77325f1c8bb191d14468caf8f421659` |
| `tests/test_transfer.py` | 18,700 | `2d3e135206adba2c26fc3f1c104352ae00695a98460f5dae65c86c23c2151459` |

The manifest-publication ordering is documented rather than repaired: the results file recorded the pre-finalization manifest hash `75de4beab449314f70a5f37c72643bd83eb42112d29ce3c34b780c2ff444e975`; the final manifest then recorded the unchanged results hash above and has final hash `6521be...`. The final manifest-to-results binding was independently verified.

## 3. Driver changes and interruptions

The initial driver (`7f660fae9ce0a46d6e66854aee55bd8695c144f8f4c9ad7b8d4dc5b48489ac0b`), first-resume driver (`454c89e0fbcd33ca386fd921278151874c637f0a3462b869e2f57fc8aa9b5316`) and final driver were compared. Changes after host interruptions were limited to:

- archiving a single interrupted running fit and its partial checkpoint inventory;
- recording retry provenance and resetting that fit to pending;
- resuming only pending fits;
- accepting only the two recorded host-interruption retry reasons during final verification; and
- adding the explicit `--resume` entry point.

The scientific training, initialization, evaluation, transfer-metric and artifact-writing code paths were unchanged.

Two host interruptions occurred:

| Interrupted fit | Last preserved checkpoint | Preserved files | Preserved bytes | Discarded-attempt updates |
|---|---:|---:|---:|---:|
| Heterogeneous Generic→Exploits, seed 71, encoder-only | 1,149 | 5 | 997,763 | at least 1,149, at most 2,296 |
| Heterogeneous DoS→Fuzzers, seed 23, encoder-only | 575 | 4 | 767,584 | at least 575, at most 2,296 |

The exact computation after each last persisted checkpoint is unrecoverable. Therefore, 321,580 counts only completed-fit optimizer updates; discarded-attempt computation is reported separately as a bounded 1,724–4,592 updates and is not included in scientific exposure totals.

## 4. Consolidated transfer results

Values below are means across five seeds; SD is sample standard deviation. All values are AP units.

| Architecture | Direction | Mean T | SD T | Mean T_enc | Mean T_head | Mean T_frozen | Mean Z | Mean AUTC | Final labels (P/Ngl/N) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Heterogeneous | DoS→Fuzzers | 0.000475016 | 0.000685503 | -0.000360660 | 0.000835675 | 0.254496632 | 0.719383938 | 0.018199254 | 2/3/0 |
| Heterogeneous | Fuzzers→DoS | 0.000450708 | 0.002198280 | 0.000440872 | 0.000009835 | 0.425740499 | 0.859107846 | 0.050872787 | 3/0/2 |
| Heterogeneous | Generic→Exploits | 0.001540965 | 0.001116952 | 0.001321652 | 0.000219313 | 0.267505515 | 0.852855402 | 0.027604422 | 3/2/0 |
| Heterogeneous | Exploits→Generic | 0.000734710 | 0.001873183 | 0.003660185 | -0.002925475 | 0.465992519 | 0.548917706 | 0.062276850 | 2/3/0 |
| Heterogeneous | Exploits→Fuzzers | 0.000561164 | 0.000642601 | 0.000171162 | 0.000390002 | 0.253975886 | 0.718519456 | 0.018721826 | 1/4/0 |
| Heterogeneous | Fuzzers→Exploits | 0.001191230 | 0.001299799 | 0.001085668 | 0.000105562 | 0.248376549 | 0.829959055 | 0.026976227 | 3/2/0 |
| Structural MLP | Exploits→Fuzzers | 0.000472265 | 0.000445376 | 0.000477940 | -0.000005675 | 0.120770708 | 0.764022966 | 0.017645672 | 0/5/0 |

Across all 35 comparisons, final-budget transfer was positive in 14, negligible in 19 and negative in 2. Every comparison had positive zero-shot advantage, positive frozen-representation advantage and positive AUTC.

Generic→Exploits and Fuzzers→Exploits had mean final transfer above the positive descriptive margin. Exploits→Generic had negative incremental classifier reuse for all five seeds even though its mean encoder transfer was positive. Directional results were asymmetric.

For Exploits→Fuzzers, heterogeneous minus structural final transfer by seed was `[-0.000397176, -0.000863756, 0.001081062, 0.001308258, -0.000683893]`; the mean was `0.000088899` (sample SD `0.001026188`). Heterogeneous superiority is therefore not established.

Complete per-seed transfer quantities, absolute AP/AUROC, fixed-threshold metrics, confusion matrices, target prevalence, frozen-arm performance and all learning curves are preserved in `phase6_results.json` and the original Step 6.3/6.4 evidence.

## 5. Learning-curve findings

The figures use only the six observed checkpoint positions. AUTC is integrated over their actual normalized update fractions; visualization lines connect observed points and are not additional measurements.

- Warm-start models had large zero-shot advantages and generally retained an early adaptation advantage.
- Frozen source representations outperformed seed-matched frozen random representations in every comparison.
- Final full-warm and scratch AP often converged near the controlled-population ceiling, limiting the measurable final-budget difference.
- Encoder-only and full-warm curves show that classifier reuse can help, be negligible, or hurt; the consistently negative Exploits→Generic head effect is the clearest contradictory result.
- The prespecified structural comparator was competitive with the heterogeneous model on Exploits→Fuzzers.

## 6. Resources and reproducibility

For the 140 newly completed fits, summed fit wall time was 8,827.056 seconds, mean fit time 63.050 seconds, and maximum fit time 310.427 seconds. Maximum sampled RSS was 1,070,125,056 bytes. Sampled RSS is not guaranteed to be the absolute process-memory peak. The Step 6.4 output occupied 143,384,026 bytes after final results; nine preserved partial-attempt files account for 1,765,347 bytes.

The verification bundle contains the original drivers, original manifest, a publication-safe derivative of the Step 6.4 results, transfer source/tests, verification report, artifact manifest and seven publication figures. Checkpoints and complete learning curves remain in the ignored local experiment directories and are represented by their verified inventories rather than duplicated into Git.

## 7. Scientific qualifications

- These are controlled validation-development results, not reserved-test or natural-traffic estimates.
- Supervised task construction can introduce contextual shortcuts.
- Five seeds describe initialization and optimization variability on shared traffic, not independent datasets.
- Reused scratch and frozen-random references create paired dependence and are not independent runs.
- The descriptive margin does not establish statistical equivalence.
- Strong frozen-source gains do not by themselves establish higher absolute representation quality or category-specific knowledge.
- Similar transfer from distinct sources may reflect general attack-versus-benign discrimination or dataset-specific shortcuts.
- Near-perfect AP compresses final-budget differences.
- Relation-specific transfer, continual retention, natural-traffic generalization, ToN-IoT transfer and reserved-test performance remain unverified.
- Historical researcher-level exposure remains qualified by amendment A17.
- Professor approval remains separate.

## 8. Closure scope and next gate

Proposed Phase 6 freeze scope:

- `src/transfer.py` and `tests/test_transfer.py`;
- this final report, `phase6_results.json` and `verification_bundle.zip`;
- Phase 6 documentation updates in `README.md`, `METHODOLOGY.md`, `FLOW.md` and `AGENTS.md`;
- ignored Step 6.3/6.4 checkpoints, curves, manifests and original evidence by recorded identity.

The complete 183-test suite passed locally during closure preparation (`80.710s`, no failures, errors or skips). Independent review verified the numerical results, publication artifacts and five supplied artifact fingerprints and statically reviewed the transfer implementation and post-interruption driver changes. The external reviewer did not rerun production training, independently execute the complete regression suite or directly inspect binary checkpoint contents.

The review recorded one non-blocking observation: the final resume driver validates recognized host-interruption reasons but does not explicitly enforce a maximum retry count. The actual execution manifest records exactly two interruptions. This does not alter the scientific matrix, completed-fit accounting or evidence identities, and no implementation change or retraining was required.

Phase 6 is formally researcher-approved and closed with verdict `PASS_RESEARCHER_APPROVED` and status `CLOSED_RESEARCHER_APPROVED`. The nine-path closure commit, push and annotated `phase6-frozen` tag are authorized. Phase 7, additional transfer experiments and reserved-test access remain unauthorized. Professor approval remains separate and pending.
