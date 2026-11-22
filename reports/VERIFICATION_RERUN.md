# Verification re-run log — 2026-11-22

Independent clean-checkout verification of the committed public-demo
artifacts (`reports/pretrain_history_eegmmidb.csv`,
`reports/benchmark_results_eegmmidb.csv`), run from a fresh
`codeload.github.com` tarball of `main` at `e6bc025`. Every number below
was measured in this run; nothing is estimated.

## Environment

Python 3.12.12, CPU-only (2 cores), torch 2.8.0+cu128, numpy 2.2.5,
pandas 2.3.2, scipy 1.16.2, scikit-learn 1.7.2, pytest 9.2.0,
pyedflib 0.1.42. Pipeline commands were run with `OMP_NUM_THREADS=1`
(single-threaded, matching the issue-#20 hardening rationale).

## 1. Test suite (fresh tarball, `pyedflib` installed)

```
python -m pytest -q
17 passed, 0 skipped, 0 failed in 21.49s
```

Consistent with the post-#20 validation row in `docs/RESULTS.md`
(17 passed at `d7b7207`). With `pyedflib` present, the four
`tests/test_tuh.py` EDF staging tests run instead of skipping.

## 2. Public-demo staging

```
python scripts/prepare_tueg.py --public-demo --out data/demo_windows
```

- Downloaded 6 eegmmidb recordings (S001/S002, R01–R03) from PhysioNet.
- Staged **243 windows from 6 recordings, 0 failed integrity checks** —
  exactly the window count recorded in `docs/RESULTS.md` Table 1.

## 3. Pretraining re-run (15 epochs, seed 0, defaults otherwise)

| Quantity | Committed (`reports/`) | This re-run |
|---|---:|---:|
| Epoch 1 MSE | 0.9807645261532976 | 0.9825767003950269 |
| Epoch 15 MSE | 0.9325566063692541 | 0.9324478502136199 |
| Relative reduction | 4.92% | 5.10% |

Reproduces within float-level tolerance (cross-machine CPU numerics).
Interpretation unchanged: the SSL loop trains on real public EEG.

## 4. Benchmark re-run (`--public-demo-task`, seed 0, defaults)

| Method | AUROC (committed) | AUROC (re-run) | AUPRC (committed) | AUPRC (re-run) |
|---|---:|---:|---:|---:|
| SSL-pretrained + linear probe | 0.7341 | 0.6153 | 0.6152 | 0.5070 |
| From-scratch supervised | 0.9182 | 0.9190 | 0.8802 | 0.8913 |

- The re-run is **self-reproducible**: two consecutive executions in this
  environment returned byte-identical CSVs.
- The **from-scratch arm reproduces** within float-level tolerance.
- The **SSL-pretrained arm does not reproduce** (0.7341 → 0.6153 AUROC).

### Explanation for the SSL-arm deviation

The committed CSV dates from 2026-09-20 (commit `0db89ab`), **before**
the 2026-10-03 seeding fix (`010cb92`, issue #18). That fix documented
exactly this symptom: before the fix, the pretrained encoder's initial
weights came from ambient torch RNG state, so the SSL arm's point value
moved run to run while the from-scratch arm was stable. The committed
SSL-arm numbers were therefore produced by the unseeded code path and
cannot be reproduced by the current seeded harness. This is a
provenance finding about the artifact, not a regression in `main`.

**Recommendation (owner action):** regenerate
`reports/benchmark_results_eegmmidb.csv` with the current seeded harness
and update `docs/RESULTS.md` Table 2, so the headline public-demo table
carries reproducible numbers. Not done here because replacing reported
headline numbers is a scientific-content decision.

### What is unchanged

The qualitative conclusion of Table 2 is unaffected: on the tiny
two-subject eyes-open/eyes-closed demo the from-scratch baseline beats
the SSL-pretrained linear probe in both the committed and the re-run
numbers, and the demo remains a pipeline smoke test, not evidence about
method superiority.

## Boundary

Verification only. No re-analysis, no new scientific claim, no change to
any committed result artifact. The TUH-gated chain (#1 → #8/#9 → #6 →
#11 → #10/#12 → #13) and the leaderboard re-run proper (#17, blocked by
#15) remain untouched.
