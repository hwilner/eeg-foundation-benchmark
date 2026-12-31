# Paper 1 Manuscript Outline (Draft)

**Status:** draft for scientific owner review — **review is requested before any
submission step**. This document is an outline only: it drafts no result,
introduces no number beyond artifacts already committed in this repository,
and authorizes no submission. Every claim below is either mapped to a
committed, captioned artifact or explicitly marked as a pre-registered shell
gated on an open issue.

**Series position:** **Paper 1 of 4.** This paper carries the cross-task
benchmark itself — the shared harness, fixed splits, pre-registered metrics,
and the head-to-head comparison of self-supervised pretraining against
from-scratch and task-specific baselines on clinical EEG. Papers 2–4 are the
downstream papers served by the released evaluation harness tracked on
issue #15; their outlines are out of scope here.

**Gating:** the result-bearing sections are blocked by the open dependency
chain — TUEG license (#1) → pretraining (#8/#9/#6/#7, umbrella #4) →
benchmark harness and runs (#11/#10/#12, umbrella #5) → leaderboard (#13) →
Paper 1 result figures (#16), harness release (#15), and clean-checkout
re-run (#17). This outline does not relax any of those gates.

## Working title

*A Cross-Task Benchmark for Clinical EEG Foundation Models: Self-Supervised
Pretraining vs. From-Scratch and Task-Specific Baselines Under One Harness.*

## Abstract (sketch)

- Motivation: clinical EEG interpretation is expert-limited; self-supervised
  foundation models promise transfer from abundant unlabeled recordings, but
  cross-paper comparison is unreliable because windows, montages, splits, and
  baselines differ (background in `docs/INTRODUCTION.md`).
- Approach: one codebase, one harness, fixed subject-wise splits,
  pre-registered metrics; channel-masked reconstruction pretraining on the
  Temple University Hospital EEG Corpus family; linear-probe and fine-tune
  evaluation against from-scratch and task-specific baselines
  (`docs/METHODS.md`).
- Results: placeholder — populated only from the committed results package
  once the #5 chain closes; the currently committed public-EEG validation
  (Tables 1–2, Figure 3 of `docs/RESULTS.md`) is pipeline validation, not the
  paper's headline.
- Boundary: research-grade benchmark; no diagnostic or clinical-deployment
  claim (`docs/INTRODUCTION.md`, Scope and boundary).

## Section-by-section outline

### 1. Introduction

- Clinical bottleneck: EEG is cheap and ubiquitous, but expert interpretation
  is scarce and inter-rater agreement is modest.
- Prior pathologies in EEG deep learning: small single-site datasets,
  heterogeneous preprocessing, leakage-prone splits, limited external
  validation.
- The pretraining paradigm and why clinical corpora (TUEG, TUAB, TUSZ, TUEV)
  make this benchmark possible now.
- The three gaps this paper closes: no shared harness across TUAB/TUSZ/TUEV;
  few head-to-head objective comparisons; session-scale benefit untested.
- Research questions RQ1–RQ4 as stated in `docs/INTRODUCTION.md`
  (transfer across tasks; objective choice; where encoders beat baselines;
  session- vs window-level context).
- Contribution bullets: unified reproducible benchmark; reusable encoder and
  harness; explicit negative-result reporting.
- Source material: `docs/INTRODUCTION.md`; extended reader background in
  `docs/EXTENDED_INTRODUCTION.md` (supplementary role).

### 2. Data

- TUEG for pretraining; TUAB and TUSZ as the primary TUH evaluation tasks;
  TUEV; external controls CHB-MIT and Sleep-EDF as sanity/cross-dataset
  checks. Scale and access rows per the Data table in
  `docs/INTRODUCTION.md`; license terms per `docs/DATA_ACCESS.md`.
- Subject-wise splitting, patient-level leakage checks, and the integrity
  manifest of the staging pipeline (`docs/METHODS.md`; implementation
  `src/eegfm/tuh.py`, validated end-to-end on the public PhysioNet eegmmidb
  stand-in — 243 staged windows, Table 1 of `docs/RESULTS.md`).
- No clinical data are redistributed (license boundary).

### 3. Methods

- Canonical 19-channel 10–20 montage, 128 Hz resampling, 2-second windows;
  rationale in `docs/METHODS.md` ("Why 128 Hz…", "Why 2-second windows?").
- Encoder: channel×time patch transformer; MAE-style channel-masked
  reconstruction pretraining (`src/eegfm/models.py`, `src/eegfm/pretrain.py`).
- Adaptation: linear probe and fine-tune; rationale in `docs/METHODS.md`
  ("Why linear probe vs fine-tune?").
- Metrics: AUROC and AUPRC reported together, balanced accuracy per task;
  bootstrap confidence intervals **by subject, not by window**
  (`docs/METHODS.md`, statistics sections).
- Pre-registered harness: per-task metrics and fixed splits under a
  configs directory (issue #11, pending — not yet committed); evaluation
  entry point (`src/eegfm/benchmark.py`, `scripts/run_benchmark.py`).
- Statistical hygiene: subject-disjoint folds, leakage checks, explicit
  negative-result reporting (`docs/METHODS.md`, "Leakage and hygiene").

### 4. Results

Committed, citable today (all in `docs/RESULTS.md`):

- Pipeline validation on public EEG: staging and pretraining run end-to-end;
  reconstruction MSE 0.9808 → 0.9326 over 15 epochs, 4.9% relative reduction
  (Table 1; Figure 3; source `reports/pretrain_history_eegmmidb.csv`).
- Tiny two-subject benchmark smoke test: from-scratch supervised (AUROC
  0.918, AUPRC 0.880) beats the SSL-pretrained linear probe (AUROC 0.734,
  AUPRC 0.615) — reported as-is as a pipeline validation, **not** as evidence
  about scaled pretraining (Table 2; source
  `reports/benchmark_results_eegmmidb.csv`).
- Provenance caveat that must accompany Table 2 wherever it appears: the
  committed CSV's SSL-arm point value is not reproducible under the current
  seeded harness because it predates the 2026-10-03 seeding fix; the
  from-scratch arm and the Table 2 conclusion reproduced in the 2026-11-22
  clean-checkout re-run (`reports/VERIFICATION_RERUN.md`); regeneration of
  the CSV is an owner action tracked on issue #17.

Pre-registered shells (no values until the authorizing issues close):

- TUEG pretraining run summary and checkpoint manifest — Table 3 shell;
  issues #6/#7.
- Cross-task per-task tables (TUSZ, TUAB, Sleep-EDF, CHB-MIT) — Table 4
  shell; issues #10/#12.
- Leaderboard with subject-resampled confidence intervals and the
  session-scale vs window-level ablation — Table 5 shell; issue #13.
- Results-package components — Table 6 shell; issues #16/#15/#17/#14.

### 5. Discussion

- Where self-supervised pretraining helps and where it does not (RQ3):
  populated only after the #5 chain; the tiny-demo negative result is the
  placeholder example of the reporting norm, not evidence.
- Objective comparison and scale (RQ2); session-scale context (RQ4).
- Limitations: public-demo validation is small and non-clinical; the
  Table 2 provenance caveat; no clinical claim is supported by synthetic or
  public-demo validations (`docs/RESULTS.md`, "Negative and boundary
  results").
- Reproducibility posture: deterministic figure contract
  (`figures/make_public_demo_loss_figure.py`, byte-verified via its
  `--check` mode), CI with the documented-test-count guard
  (`tools/check_test_count.py`), and the cheap-test audit record
  (Table 7 of `docs/RESULTS.md`).

### 6. Data and code availability

- Code: this repository; data access under the TUEG academic license per
  `docs/DATA_ACCESS.md`; no redistribution of clinical data.
- Checkpoints: content-hashed manifest (issue #7, pending).

## Claims-to-artifacts map

| Claim | Status | Artifact / gate |
|---|---|---|
| Staging + SSL pretraining run end-to-end on real public EEG | Committed | Table 1 and Figure 3 of `docs/RESULTS.md`; `reports/pretrain_history_eegmmidb.csv` |
| The benchmark path runs end-to-end; from-scratch wins the tiny demo | Committed, with provenance caveat | Table 2 of `docs/RESULTS.md`; `reports/benchmark_results_eegmmidb.csv`; caveat in `reports/VERIFICATION_RERUN.md` (#17) |
| Benchmark concept and staging overview figures | Committed | Figures 1–2 (`docs/figures/01-concept-schematic.png`, `docs/figures/02-data-collection.png`) |
| Cross-task transfer of TUEG pretraining (RQ1–RQ4 headline claims) | Pre-registered shells only | Tables 4–5 of `docs/RESULTS.md`; gated on #4 → #5 → #10/#12 → #13 |
| Paper 1 result figures regenerate from committed results | Partially committed | Public-demo loss figure committed (`figures/make_public_demo_loss_figure.py`); result figures gated on #16/#5 |

## Figure and table plan

- Figure 1 — benchmark concept (committed).
- Figure 2 — data-collection and staging overview (committed).
- Figure 3 — public-demo pretraining loss (committed; byte-verified against
  its source CSV).
- Planned Paper 1 result figures (leaderboard, per-task comparisons,
  session vs window ablation): pending #5 and the figure scripts of #16;
  no anchor is claimed until the scripts and source tables are committed.
- Tables 1–7 as committed in `docs/RESULTS.md`; the pre-registered shells
  of Tables 3–6 are intentional placeholders, not missing results.

## Open questions for scientific owner review

1. Target venue and scope for Paper 1 (workshop vs journal) — the venue
   decision is the owner's.
2. Placement of the tiny-demo negative result: main text as a reporting-norm
   example, or supplement only.
3. Sequencing of the #17 CSV regeneration relative to the first submission
   milestone: the provenance caveat must not ship unregenerated without an
   explicit owner decision.
4. Confirmation of the Paper 1–4 series split and which downstream papers
   the shared harness of #15 is expected to serve.
5. Whether the external controls (CHB-MIT, Sleep-EDF) belong in Paper 1 or
   are deferred to a later series paper.

## Boundary

Drafting only; no submission. This outline introduces no empirical claim
beyond the committed artifacts cited above, and it does not close or relax
any open issue gate. Scientific owner review is requested before any
submission step.
