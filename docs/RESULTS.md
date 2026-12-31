# Results

**Scope.** This file separates completed, committed results from pre-registered result shells. The public-EEG numbers below come from committed artifacts under `reports/`; no TUH EEG Corpus experiment has been run. The root-level [../results.md](../results.md) remains a separate test-robustness note.

## Completed validation results

| Quantity | Value | Source | Interpretation |
|---|---:|---|---|
| Public validation corpus | PhysioNet eegmmidb (ODC-BY) | `docs/METHODS.md`; `src/eegfm/tuh.py` | Credential-free real-EEG stand-in used to exercise the pipeline before TUH access. |
| Staged pretraining windows | 243 | `docs/METHODS.md` | Real EDF recordings staged into the canonical 19-channel montage. |
| Pretraining epochs | 15 | `reports/pretrain_history_eegmmidb.csv` | Small validation run, not a scaled pretraining claim. |
| Initial reconstruction MSE | 0.9808 | `reports/pretrain_history_eegmmidb.csv` | Epoch 1 channel-masked reconstruction loss. |
| Final reconstruction MSE | 0.9326 | `reports/pretrain_history_eegmmidb.csv` | Epoch 15 channel-masked reconstruction loss. |
| Relative MSE reduction | 4.9% | Computed from the committed history | The implemented SSL loop trains on real public EEG. |

*Table 1. Public-EEG pretraining validation. This establishes that EDF staging and channel-masked reconstruction run end-to-end on real EEG; it does not establish downstream utility.*

![Public-demo pretraining loss over 15 epochs](figures/03-public-demo-pretraining-loss.svg)

*Figure 3. Public-demo pretraining loss over 15 epochs. The committed PhysioNet eegmmidb validation history falls from MSE 0.9808 at epoch 1 to 0.9326 at epoch 15 (4.9% relative reduction). This is a pipeline-validation result on public EEG, not a TUH corpus result or evidence of downstream utility. Source: `reports/pretrain_history_eegmmidb.csv` (SHA-256 `5fb96453363e7a80b92b65c4fd74a2a1a119203c1d4b2d8a5bcecd07557b69e2`).*

| Method | AUROC | AUPRC | Honest reading |
|---|---:|---:|---|
| SSL-pretrained + linear probe | 0.734 | 0.615 | The frozen pretrained representation is above chance on the tiny public demo. |
| From-scratch supervised | 0.918 | 0.880 | The from-scratch baseline wins this two-subject eyes-open/eyes-closed task. |

*Table 2. Public-EEG benchmark validation from `reports/benchmark_results_eegmmidb.csv`. The task uses 120 baseline windows from two subjects and is a pipeline smoke test; it is not evidence that the SSL method is superior. This negative comparison is reported explicitly.*

![Concept schematic for the EEG foundation-model benchmark](figures/01-concept-schematic.png)

*Figure 1. Benchmark concept: EDF staging into a canonical montage, SSL pretraining on unlabeled windows, and downstream linear-probe/fine-tune evaluation. Committed under `docs/figures/`.*

## Pre-registered result shells

| Planned result | Required content | Authorizing issue | Status |
|---|---|---|---|
| TUEG pretraining run summary | Final loss curve, deviations from the registered plan, checkpoint locations, checkpoint hashes, and compute log. | #6, #7 | Pending TUEG access and pretraining. |
| Checkpoint manifest | Content hashes for every encoder checkpoint used by Papers 2–4. | #6, #7 | Pending. |
| Public-demo loss figure | One-command figure generated from `reports/pretrain_history_eegmmidb.csv`. | #16 | **Committed 2026-12-26** as Figure 3; `figures/make_public_demo_loss_figure.py --check` verifies the SVG and caption byte-for-byte against the committed CSV. |

*Table 3. Pretraining result package. Empty cells are intentional pre-registered placeholders, not missing results.*

| Evaluation component | Registered output | Authorizing issue | Status |
|---|---|---|---|
| Benchmark harness | Pre-registered per-task metrics and fixed splits in `configs/`; runnable evaluation entry point. | #11 | Pending TUEG pretraining. |
| TUSZ seizure detection | Per-task table with AUROC, AUPRC, balanced accuracy, split manifest, and negative results if observed. | #10 | Pending harness. |
| TUAB abnormality detection | Per-task table with AUROC, AUPRC, balanced accuracy, split manifest, and negative results if observed. | #10 | Pending harness. |
| Sleep-EDF staging | Per-task table under the same harness and fixed-split rules. | #12 | Pending harness. |
| CHB-MIT validation | Per-task table under the same harness and fixed-split rules. | #12 | Pending harness. |

*Table 4. Cross-task benchmark result shells. No TUAB/TUSZ/Sleep-EDF/CHB-MIT result is claimed before the corresponding issue closes.*

| Model | Task | Metric | Estimate | 95% CI | Split | Status |
|---|---|---|---|---|---|---|
| SSL encoder + linear probe | TUSZ | AUROC/AUPRC | — | — | Fixed subject-wise split | Pending #10 |
| SSL encoder + fine-tune | TUSZ | AUROC/AUPRC | — | — | Fixed subject-wise split | Pending #10 |
| Task-specific baseline | TUSZ | AUROC/AUPRC | — | — | Fixed subject-wise split | Pending #10 |
| SSL encoder + linear probe | TUAB | AUROC/AUPRC | — | — | Fixed subject-wise split | Pending #10 |
| SSL encoder + fine-tune | TUSZ | AUROC/AUPRC | — | — | Fixed subject-wise split | Pending #10 |
| Task-specific baseline | TUAB | AUROC/AUPRC | — | — | Fixed subject-wise split | Pending #10 |
| Session-scale model | Ablation | Task metrics | — | — | Fixed subject-wise split | Pending #13 |
| Window-level model | Ablation | Task metrics | — | — | Fixed subject-wise split | Pending #13 |

*Table 5. Pre-registered leaderboard and ablation shell for issue #13. Confidence intervals must be resampled by subject, not by window, per `docs/METHODS.md`.*

| Package component | Planned content | Authorizing issue | Status |
|---|---|---|---|
| Paper 1 figure scripts | One script per figure, reading committed result tables only. | #16 | In progress: the public-demo loss figure script is committed; Paper 1 result figures remain blocked by #5. |
| Evaluation harness release | One-command leaderboard reproduction for Papers 2–4. | #15 | Blocked by #5. |
| Clean-checkout re-run | Reproduced leaderboard diffed against committed results, with mismatches explained. | #17 | Blocked by #15. |
| Manuscript outline | Section-by-section Paper 1 outline with claims mapped to committed tables/figures. | #14 | Draft committed 2026-12-31 as `docs/MANUSCRIPT_OUTLINE.md`; every claim maps to a committed artifact or a gated shell, and scientific owner review is requested before any submission step. Result-figure claims remain gated on #16/#5. |

*Table 6. Results-package shell under umbrella issue #2. Drafting and release tasks do not authorize new empirical claims.*

## Validation record

| Branch | Commit | Command | Result | Environment | Notes |
|---|---|---|---|---|---|
| `main` | `74392c3` | `PYTHONPATH=$PWD:$PWD/src python -m pytest -q` | 13 passed, 1 skipped, 0 failed (19.52 s) | Python 3.12.12, CPU, torch 2.8.0+cu128, numpy 2.2.5, pandas 2.3.2, scipy 1.16.2, scikit-learn 1.7.2, pytest 9.2.0 | `tests/test_tuh.py` skipped because optional `pyedflib` is not installed. |
| `fix/seeded-benchmark-init` | `d1065be` | `PYTHONPATH=$PWD:$PWD/src python -m pytest -q` | 13 passed, 1 skipped, 0 failed (17.48 s) | Same as above | Branch code tree matches the seeded-benchmark fix already merged into `main`; it lacks only the later root `results.md` documentation commits. |
| `main` | `d7b7207` | `PYTHONPATH=$PWD:$PWD/src python -m pytest -q` | 17 passed, 0 skipped, 0 failed (22.2 s) | Python 3.12.12, CPU, torch 2.8.0+cu128, numpy 2.2.5, pandas 2.3.2, scipy 1.16.2, scikit-learn 1.7.2, pytest 9.2.0, pyedflib 0.1.42 | Post-#19 (Google-style docstrings) and #20 part 1 (benchmark-test hardening) tree; pyedflib installed, so the four `tests/test_tuh.py` EDF staging tests run instead of skipping. |
| `main` | `e6bc025` | `python -m pytest -q` | 17 passed, 0 skipped, 0 failed (21.49 s) | Python 3.12.12, CPU, torch 2.8.0+cu128, numpy 2.2.5, pandas 2.3.2, scipy 1.16.2, scikit-learn 1.7.2, pytest 9.2.0, pyedflib 0.1.42 | Fresh codeload tarball; same environment as the row above. This run also re-ran the full public-demo pipeline (staging → 15-epoch pretraining → benchmark); see `reports/VERIFICATION_RERUN.md`. |
| `main` | `25010c1` | `python -m pytest -q` | 17 passed, 0 skipped, 0 failed (22.87 s) | Python 3.12.12, CPU, torch 2.8.0+cu128, numpy 2.2.5, pandas 2.3.2, scipy 1.16.2, scikit-learn 1.7.2, pytest 9.2.0, pyedflib 0.1.42 | Fresh codeload tarball; third independent verification of the unchanged head (tree identical to the `e6bc025` row's tested tree). All 17 tests green, including the four `tests/test_tuh.py` EDF staging tests. |
| `main` | `c49b52d` | `PYTHONPATH=$PWD:$PWD/src python -m pytest -q` | 17 passed, 0 skipped, 0 failed (23.40 s) | Python 3.12.12, CPU, torch 2.8.0+cu128, numpy 2.2.5, pandas 2.3.2, scipy 1.16.2, scikit-learn 1.7.2, pytest 9.2.0, pyedflib 0.1.42 | Fresh codeload tarball; fourth independent verification of the unchanged head (tree identical to the `25010c1` row's tested tree). A parallel run on a second fresh extraction with `pip install -e .` also gave 17 passed (22.88 s). |
| `main` | `ed40aaa` | `PYTHONPATH=$PWD:$PWD/src python -m pytest -q` | 17 passed, 0 skipped, 0 failed (23.92 s) | Python 3.12.12, CPU, torch 2.8.0+cu128, numpy 2.2.5, pandas 2.3.2, scipy 1.16.2, scikit-learn 1.7.2, pytest 9.2.0, pyedflib 0.1.42 | Fresh clone of the unchanged head; fifth independent verification of this tree on an idle machine. |
| `main` | `ed40aaa` | `python -m pytest -q` (whole suite) and `python -m pytest -q tests/test_benchmark.py`, both under 3× CPU contention (6 busy workers on 2 cores) | Full suite: 17 passed, 0 skipped, 0 failed (112.94 s); benchmark file alone: 4 passed, 0 failed (79.52 s) | Same environment as the row above | **First contention verification of the #20 hardening.** Pre-hardening, the same 3× load exceeded a 900 s harness timeout and an ordering assertion flipped after back-to-back suites (root `results.md`). With the single-thread pin in place, the seeded comparison is stable and no run starves; the heavy test stays far inside its declared 300 s budget. The budget fail path was also exercised as a negative control (`BUDGET_SECONDS = 0` in a scratch copy): the heavy test fails with the declared clear message in 13.80 s, as designed. |
| `chore/daily-2026-12-20-eeg-foundation-benchmark` | `2d1546f` | `python -m pytest -q` | 20 passed, 0 skipped, 0 failed (41.49 s) | Python 3.11.2, CPU, torch 2.16.0+cpu, numpy 2.4.6, pandas 3.1.2, scipy 1.17.1, scikit-learn 1.9.1, pytest 9.2.0, pyedflib 0.1.42 | Daily sweep of 2026-12-20: the three new tests cover the two input contracts now enforced (issues #21, #22) and the EDF truncation path. pyedflib installed, so all six `tests/test_tuh.py` tests run. |
| `main` | `9a6df08` | `python -m pytest -q` and `python tools/check_test_count.py`, run by the CI workflow added in issue #23 | 20 passed, 0 skipped, 0 failed (28.79 s); the count guard reported "Collected 20 tests" and "OK: 2 current count(s) match the suite" | GitHub Actions run 50595100628, jobs "pytest (Python 3.10)", "pytest (Python 3.11)" and "pytest (Python 3.12)", all successful; Python 3.10, 3.11 and 3.12 on ubuntu-latest | First CI run of this repository. The `pyedflib` extra was installed, so the six `tests/test_tuh.py` tests ran instead of being skipped; the count guard step ran on every job. |
| `main` | `7473c23` | `python -m pytest -q`, `python figures/make_public_demo_loss_figure.py --check`, and `python tools/check_test_count.py` | 26 passed, 0 skipped, 0 failed (22.39 s); figure and caption byte-check OK; count guard OK | Python 3.12.12, CPU, torch 2.8.0+cu128, numpy 2.2.5, pandas 2.3.2, scipy 1.16.2, scikit-learn 1.7.2, pytest 9.2.0, pyedflib 0.1.42 | Public-demo loss figure contract (issue #16 demo track): six new tests cover committed-output freshness, byte-deterministic regeneration, source values/scope labeling, and three fail-closed CSV validation paths. |
| `main` | `0ac329a` | `python -m pytest -q`, `python figures/make_public_demo_loss_figure.py --check`, and `python tools/check_test_count.py` | 32 passed, 0 skipped, 0 failed (23.16 s); figure and caption byte-check OK; count guard OK | Python 3.12.12, CPU, torch 2.8.0+cu128, numpy 2.2.5, pandas 2.3.2, scipy 1.16.2, scikit-learn 1.7.2, pytest 9.2.0, pyedflib 0.1.42 | Paper 1 manuscript outline draft (issue #14): `docs/MANUSCRIPT_OUTLINE.md` maps claims to committed artifacts and gated shells only; six new tests cover the series position, owner-review request, existing-path/anchor references, and a fail-closed guard against TUH-task metric claims. |

*Table 7. Cheap-test audits (2026-11-17, 2026-11-22, 2026-11-27, 2026-12-02, 2026-12-06, 2026-12-20, 2026-12-26, 2026-12-31). Heavy compute — TUEG pretraining (#6), cross-task benchmarks (#10/#12), and leaderboard reproduction (#17) — is deferred: needs environment/data and issue-gated corpus access.*

## Negative and boundary results

- The from-scratch supervised model outperforms the SSL-pretrained linear probe on the tiny public eegmmidb demo (Table 2). This is reported as a pipeline-validation result, not as a claim about scaled pretraining.
- No TUH EEG Corpus result exists yet; TUEG access remains issue #1 and all TUH experiments are blocked until the DUA path is complete.
- No clinical claim is supported by the current synthetic or public-demo validations.
- The docstring-style gap (issue #19) was closed on 2026-11-17: every public module, class, function, and method across `src/`, `scripts/`, and `tests/` now carries a Google-style docstring. The change was documentation-only, verified logic-identical by docstring-stripped AST comparison against the pre-change tree.
- The root-level [../results.md](../results.md) documents a separate robustness finding: the benchmark test passed in isolation but was not robust under resource contention. That note concerns test reliability, not a scientific result. All three of its recommendations are now implemented: the single-thread pinning and the declared wall-clock budget in `tests/test_benchmark.py` (issue #20, 2026-12-06), and the CI workflow under `.github/workflows/ci.yml` (issue #23, 2026-12-20). The CI item was blocked until then because the automation tokens of 2026-11-17 through 2026-12-06 lacked the `workflow` scope; the token used on 2026-12-20 carries it, and the workflow is committed. On 2026-12-06 the hardening was verified under measured 3× CPU contention for the first time (Table 7) and the wall-clock-budget fail path was exercised as a negative control. CI additionally runs `tools/check_test_count.py`, which collects the suite and compares the count with the one these documents quote, so a test that is added, removed or silently skipped cannot leave the documents stale.
- **Artifact-provenance finding (2026-11-22, full log in `reports/VERIFICATION_RERUN.md`).** A clean-checkout re-run of the public-demo pipeline reproduced staging exactly (243 windows) and pretraining within float tolerance (MSE 0.9826 → 0.9324 vs committed 0.9808 → 0.9326), and the benchmark's from-scratch arm reproduced (AUROC 0.9190 vs 0.9182). The SSL-pretrained probe arm did **not** reproduce (AUROC 0.6153 vs committed 0.7341): the committed CSV predates the 2026-10-03 seeding fix (`010cb92`, issue #18) and was produced by the unseeded code path, so its SSL-arm point value is not reproducible by the current harness. The Table 2 conclusion (from-scratch wins the tiny demo) is unchanged in the re-run. Regenerating `reports/benchmark_results_eegmmidb.csv` under the seeded harness is recommended as an owner action and is tracked on issue #17.
- **Public-demo figure boundary (2026-12-26).** Figure 3 renders only the committed pretraining-history CSV and carries that table's SHA-256 in both the SVG and caption. The benchmark-results CSV is deliberately not rendered by this figure contract because the provenance finding above makes its SSL-arm point value non-reproducible under the current seeded harness; replacing that reported artifact remains an owner action.
