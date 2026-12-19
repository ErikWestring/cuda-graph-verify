# cgeval run

**🟢 PASS: 17 PASS, 6 not run**

Spec digest `ef9e64964e7d`.

## Run-level stages

| stage | verdict | reason |
|---|---|---|
| S0_PREFLIGHT | 🟢 PASS | the environment matches the pin (waived by the caller: clocks_locked, gpu_exclusive) |
| S1_AA_CALIBRATE | 🟢 PASS | cpu rerun max ULP 0; onset pairs 0 of 8 seeds |

| stage | cpu | eager_gpu | eager_gpu_tf32 | cudagraph | cudagraph_async | cudagraph_tf32 | vectorized |
|---|---|---|---|---|---|---|---|
| S2_PER_OP | 🟢 PASS | 🟢 PASS | ⚪ not run | 🟢 PASS | 🟢 PASS | ⚪ not run | 🟢 PASS |
| S3_BIT_EXACT | 🟢 PASS | 🟢 PASS | ⚪ not run | 🟢 PASS | 🟢 PASS | ⚪ not run | 🟢 PASS |
| S4_ONE_STEP_FP64 | 🟢 PASS | 🟢 PASS | ⚪ not run | 🟢 PASS | 🟢 PASS | ⚪ not run | 🟢 PASS |

## Parity checks

| check | mode | measured | limit | result |
|---|---|---|---|---|
| S2 cpu attn_scores | limit | 0.0376 | 1 | 🟢 PASS |
| S2 cpu attn_out_proj | limit | 0.0305 | 1 | 🟢 PASS |
| S2 cpu attn_softmax | limit | 0.377 | 1 | 🟢 PASS |
| S2 cpu adamw_update | limit | 0.301 | 1 | 🟢 PASS |
| S2 cuda attn_scores | limit | 0.0376 | 1 | 🟢 PASS |
| S2 cuda attn_out_proj | limit | 0.029 | 1 | 🟢 PASS |
| S2 cuda attn_softmax | limit | 0.486 | 1 | 🟢 PASS |
| S2 cuda adamw_update | limit | 0.328 | 1 | 🟢 PASS |
| S2 cpu worst_measured_over_margin | limit | 0.377 | 1 | 🟢 PASS |
| S2 eager_gpu worst_measured_over_margin | limit | 0.486 | 1 | 🟢 PASS |
| S2 eager_gpu_tf32 | - | - | - | ⚪ not run |
| S2 cudagraph worst_measured_over_margin | limit | 0.486 | 1 | 🟢 PASS |
| S2 cudagraph_async worst_measured_over_margin | limit | 0.486 | 1 | 🟢 PASS |
| S2 cudagraph_tf32 | - | - | - | ⚪ not run |
| S2 vectorized worst_measured_over_margin | limit | 0.486 | 1 | 🟢 PASS |
| S3 cpu max_ulp | bit-exact | 0 | 0 | 🟢 PASS |
| S3 cpu lane_coupling | bit-exact | 0 | 0 | 🟢 PASS |
| S3 eager_gpu max_ulp | bit-exact | 0 | 0 | 🟢 PASS |
| S3 eager_gpu lane_coupling | bit-exact | 0 | 0 | 🟢 PASS |
| S3 eager_gpu_tf32 | - | - | - | ⚪ not run |
| S3 cudagraph max_ulp | bit-exact | 0 | 0 | 🟢 PASS |
| S3 cudagraph lane_coupling | bit-exact | 0 | 0 | 🟢 PASS |
| S3 cudagraph_async max_ulp | bit-exact | 0 | 0 | 🟢 PASS |
| S3 cudagraph_async lane_coupling | bit-exact | 0 | 0 | 🟢 PASS |
| S3 cudagraph_tf32 | - | - | - | ⚪ not run |
| S3 vectorized max_ulp | bit-exact | 0 | 0 | 🟢 PASS |
| S3 vectorized lane_coupling | bit-exact | 0 | 0 | 🟢 PASS |
| S4 cpu worst_err_over_bound | limit | 0.5 | 1 | 🟢 PASS |
| S4 eager_gpu worst_err_over_bound | limit | 0.844 | 1 | 🟢 PASS |
| S4 eager_gpu_tf32 | - | - | - | ⚪ not run |
| S4 cudagraph worst_err_over_bound | limit | 0.513 | 1 | 🟢 PASS |
| S4 cudagraph_async worst_err_over_bound | limit | 0.513 | 1 | 🟢 PASS |
| S4 cudagraph_tf32 | - | - | - | ⚪ not run |
| S4 vectorized worst_err_over_bound | limit | 0.844 | 1 | 🟢 PASS |
