# Lane matrix report (S3 + S4)

10-step run, 8 probe seeds; S4 graded at steps 1, 2, 10. Limits: S3 max ULP 0; S4 err/bound <= 1.0 (derived margins, `docs/theory/margins.md`); each lane stage <= 60 s.

## Stages

| Stage | Lane | Verdict | Time | Within budget | Detail |
| --- | --- | --- | --- | --- | --- |
| S3_BIT_EXACT | cpu | 🟢 PASS | 47.9 s | 🟢 yes | cpu vs cpu (rerun of itself, no same-arithmetic partner): max ULP 0; leakage PASS |
| S4_ONE_STEP_FP64 | cpu | 🟢 PASS | 48.0 s | 🟢 yes | 816 fp64 checks and every pair blamed on this trainer are within the arbiter bound at steps [1, 2, 10]; pair err/bound vs each trainer: {'ea |
| S3_BIT_EXACT | eager_gpu | 🟢 PASS | 5.7 s | 🟢 yes | eager_gpu vs eager_gpu (rerun of itself, no same-arithmetic partner): max ULP 0; leakage PASS |
| S4_ONE_STEP_FP64 | eager_gpu | 🟢 PASS | 49.8 s | 🟢 yes | 816 fp64 checks and every pair blamed on this trainer are within the arbiter bound at steps [1, 2, 10]; pair err/bound vs each trainer: {'cp |
| S3_BIT_EXACT | cudagraph | 🟢 PASS | 4.7 s | 🟢 yes | cudagraph vs cudagraph (rerun of itself, no same-arithmetic partner): max ULP 0; leakage PASS |
| S4_ONE_STEP_FP64 | cudagraph | 🟢 PASS | 39.7 s | 🟢 yes | 432 fp64 checks and every pair blamed on this trainer are within the arbiter bound at steps [1, 2, 10]; pair err/bound vs each trainer: {'cp |
| S3_BIT_EXACT | vectorized | 🟢 PASS | 9.7 s | 🟢 yes | vectorized vs vectorized (rerun of itself, no same-arithmetic partner): max ULP 0; leakage WARN batched-vs-singleton numeric noise (lanes in |
| S4_ONE_STEP_FP64 | vectorized | 🟢 PASS | 39.4 s | 🟢 yes | 816 fp64 checks and every pair blamed on this trainer are within the arbiter bound at steps [1, 2, 10]; pair err/bound vs each trainer: {'cp |

## S4 pair matrix, err/bound (row lane vs column lane)

| | cpu | eager_gpu | cudagraph | vectorized |
| --- | --- | --- | --- | --- |
| cpu | - | 🟢 0.291 | 🟢 0.291 | 🟢 0.291 |
| eager_gpu | 🟢 0.291 | - | 🟢 0.0129 | 🟢 0.283 |
| cudagraph | 🟢 0.291 | 🟢 0.0129 | - | 🟢 0.283 |
| vectorized | 🟢 0.291 | 🟢 0.283 | 🟢 0.283 | - |

**Overall: 🟢 PASS**
