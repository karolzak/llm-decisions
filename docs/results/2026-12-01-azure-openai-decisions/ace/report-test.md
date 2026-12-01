# Benchmark report: `ace` / `test`

Generated 2026-12-01T15:34:15+00:00. Temperature `T` is fit on each run's `calibration` split (never on the evaluated split); `*_cal` columns use it. Failed requests count as errors with a uniform distribution. `supervised` runs fit on the dataset's train labels; `zero_shot` runs do not.

## Products and baselines: GPT-6 Luna, Decision-1, embeddings (A / B / S)

| run | method | model | supervision | labels | n | err | acc | macro_f1 | nll | brier | ece | aurc | acc@80 | acc@90 | T | nll_cal | ece_cal | p50_ms | p95_ms | ttft_p50_ms | in_tok | out_tok | usd_per_1k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a2az_azure_openai_decisions__short | openai_decisions | gpt-6-luna-decisions | zero_shot | short | 1100 | 0 | 0.862 | 0.865 | 0.332 | 0.201 | 0.026 | 0.037 | 0.921 | 0.894 | 0.733 | 0.365 | 0.059 | 602 | 2741 | - | 857 | 0.000 | 0.093 |
| a2az_azure_openai_decisions__verbose | openai_decisions | gpt-6-luna-decisions | zero_shot | verbose | 1100 | 0 | 0.848 | 0.850 | 0.367 | 0.216 | 0.054 | 0.040 | 0.912 | 0.881 | 0.394 | 0.382 | 0.064 | 675 | 3117 | - | 919 | 0.000 | 0.067 |
| s1_emb_logreg__short | embedding | text-embedding-3-large | supervised | short | 1100 | 0 | 0.800 | 0.800 | 0.465 | 0.271 | 0.036 | 0.067 | 0.878 | 0.837 | 0.945 | 0.468 | 0.043 | 199 | 399 | - | 727 | 0.000 | 0.094 |
| b1_decision1__verbose | azure_foundry_decision | decision-1 | zero_shot | verbose | 1100 | 0 | 0.741 | 0.730 | 0.727 | 0.402 | 0.106 | 0.154 | 0.775 | 0.758 | 1.647 | 0.644 | 0.065 | 636 | 1693 | - | 859 | 1.000 | 0.036 |
| a1v_gpt6_luna_verbalized__short | azure_openai_autoregressive | gpt-6-luna | zero_shot | short | 1100 | 3 | 0.707 | 0.718 | 0.889 | 0.480 | 0.189 | 0.137 | 0.756 | 0.727 | 1.005 | 0.886 | 0.188 | 2241 | 7200 | 2024 | 864 | 263 | 0.226 |
| a1_gpt6_luna__short | azure_openai_autoregressive | gpt-6-luna | zero_shot | short | 1100 | 3 | 0.701 | 0.710 | 8.192 | 0.595 | 0.296 | 0.297 | 0.703 | 0.703 | 4.122 | 1.064 | 0.231 | 2072 | 6193 | 1892 | 801 | 215 | 0.196 |
| a1_gpt6_luna__verbose | azure_openai_autoregressive | gpt-6-luna | zero_shot | verbose | 1100 | 3 | 0.690 | 0.698 | 8.493 | 0.616 | 0.307 | 0.308 | 0.692 | 0.692 | 4.368 | 1.056 | 0.229 | 2222 | 8358 | 2042 | 863 | 295 | 0.243 |
| a1v_gpt6_luna_verbalized__verbose | azure_openai_autoregressive | gpt-6-luna | zero_shot | verbose | 1100 | 3 | 0.685 | 0.694 | 0.948 | 0.514 | 0.205 | 0.156 | 0.724 | 0.709 | 1.010 | 0.942 | 0.203 | 2716 | 8658 | 2485 | 925 | 347 | 0.276 |
| b1_decision1__short | azure_foundry_decision | decision-1 | zero_shot | short | 1100 | 0 | 0.619 | 0.527 | 1.154 | 0.582 | 0.222 | 0.242 | 0.667 | 0.639 | 2.751 | 0.836 | 0.039 | 777 | 1696 | - | 809 | 1.000 | 0.034 |

**Selective prediction** (threshold fit on calibration split):

| run | target_cov | threshold | coverage | accuracy |
|---|---|---|---|---|
| a1_gpt6_luna__short | 0.800 | 0.935 | 0.997 | 0.703 |
| a1_gpt6_luna__short | 0.900 | 0.935 | 0.997 | 0.703 |
| a1_gpt6_luna__short | 0.950 | 0.935 | 0.997 | 0.703 |
| a1_gpt6_luna__verbose | 0.800 | 0.922 | 0.997 | 0.692 |
| a1_gpt6_luna__verbose | 0.900 | 0.922 | 0.997 | 0.692 |
| a1_gpt6_luna__verbose | 0.950 | 0.922 | 0.997 | 0.692 |
| a1v_gpt6_luna_verbalized__short | 0.800 | 0.909 | 0.571 | 0.822 |
| a1v_gpt6_luna_verbalized__short | 0.900 | 0.838 | 0.750 | 0.770 |
| a1v_gpt6_luna_verbalized__short | 0.950 | 0.788 | 0.820 | 0.747 |
| a1v_gpt6_luna_verbalized__verbose | 0.800 | 0.867 | 0.647 | 0.761 |
| a1v_gpt6_luna_verbalized__verbose | 0.900 | 0.817 | 0.790 | 0.728 |
| a1v_gpt6_luna_verbalized__verbose | 0.950 | 0.777 | 0.873 | 0.713 |
| a2az_azure_openai_decisions__short | 0.800 | 0.938 | 0.680 | 0.951 |
| a2az_azure_openai_decisions__short | 0.900 | 0.818 | 0.812 | 0.919 |
| a2az_azure_openai_decisions__short | 0.950 | 0.699 | 0.901 | 0.895 |
| a2az_azure_openai_decisions__verbose | 0.800 | 0.947 | 0.645 | 0.952 |
| a2az_azure_openai_decisions__verbose | 0.900 | 0.817 | 0.801 | 0.915 |
| a2az_azure_openai_decisions__verbose | 0.950 | 0.675 | 0.897 | 0.883 |
| b1_decision1__short | 0.800 | 0.504 | 0.782 | 0.684 |
| b1_decision1__short | 0.900 | 0.465 | 0.886 | 0.649 |
| b1_decision1__short | 0.950 | 0.432 | 0.941 | 0.633 |
| b1_decision1__verbose | 0.800 | 0.592 | 0.767 | 0.777 |
| b1_decision1__verbose | 0.900 | 0.524 | 0.879 | 0.762 |
| b1_decision1__verbose | 0.950 | 0.486 | 0.946 | 0.752 |
| s1_emb_logreg__short | 0.800 | 0.715 | 0.763 | 0.896 |
| s1_emb_logreg__short | 0.900 | 0.586 | 0.881 | 0.850 |
| s1_emb_logreg__short | 0.950 | 0.523 | 0.940 | 0.821 |

![reliability](reliability_product.png)

![risk-coverage](risk_coverage_product.png)

## Open-weight model: gpt-oss-20b, same weights, different readout (C-series)

| run | method | model | supervision | labels | n | err | acc | macro_f1 | nll | brier | ece | aurc | acc@80 | acc@90 | T | nll_cal | ece_cal | p50_ms | p95_ms | ttft_p50_ms | in_tok | out_tok | usd_per_1k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c2_oss_sequence_scoring__verbose | local_sequence_scoring | gpt-oss-20b | zero_shot | verbose | 1100 | 0 | 0.497 | 0.459 | 1.802 | 0.749 | 0.312 | 0.322 | 0.524 | 0.507 | 3.691 | 1.017 | 0.143 | 268 | 1077 | - | 2811 | 0.000 | 0.547 |
| c2_oss_sequence_scoring__short | local_sequence_scoring | gpt-oss-20b | zero_shot | short | 1100 | 0 | 0.472 | 0.427 | 2.037 | 0.789 | 0.337 | 0.358 | 0.501 | 0.485 | 4.355 | 1.046 | 0.147 | 243 | 1064 | - | 2625 | 0.000 | 0.507 |
| c6p_oss_letter_debiased__short | local_letter_readout | gpt-oss-20b | zero_shot | short | 1100 | 0 | 0.462 | 0.335 | 3.594 | 0.970 | 0.470 | 0.350 | 0.497 | 0.476 | 10.894 | 1.004 | 0.147 | 279 | 542 | - | 916 | 0.000 | 0.431 |
| c6p_oss_letter_debiased__verbose | local_letter_readout | gpt-oss-20b | zero_shot | verbose | 1100 | 0 | 0.445 | 0.343 | 2.805 | 0.984 | 0.492 | 0.321 | 0.486 | 0.459 | 7.165 | 0.944 | 0.201 | 316 | 578 | - | 1105 | 0.000 | 0.481 |

**Selective prediction** (threshold fit on calibration split):

| run | target_cov | threshold | coverage | accuracy |
|---|---|---|---|---|
| c2_oss_sequence_scoring__short | 0.800 | 0.475 | 0.789 | 0.521 |
| c2_oss_sequence_scoring__short | 0.900 | 0.444 | 0.915 | 0.489 |
| c2_oss_sequence_scoring__short | 0.950 | 0.414 | 0.959 | 0.480 |
| c2_oss_sequence_scoring__verbose | 0.800 | 0.481 | 0.805 | 0.546 |
| c2_oss_sequence_scoring__verbose | 0.900 | 0.447 | 0.903 | 0.514 |
| c2_oss_sequence_scoring__verbose | 0.950 | 0.421 | 0.942 | 0.507 |
| c6p_oss_letter_debiased__short | 0.800 | 0.434 | 0.796 | 0.511 |
| c6p_oss_letter_debiased__short | 0.900 | 0.415 | 0.885 | 0.487 |
| c6p_oss_letter_debiased__short | 0.950 | 0.399 | 0.951 | 0.477 |
| c6p_oss_letter_debiased__verbose | 0.800 | 0.456 | 0.821 | 0.481 |
| c6p_oss_letter_debiased__verbose | 0.900 | 0.423 | 0.905 | 0.460 |
| c6p_oss_letter_debiased__verbose | 0.950 | 0.395 | 0.955 | 0.453 |

![reliability](reliability_controlled.png)

![risk-coverage](risk_coverage_controlled.png)

## Decision-1 vs. its frozen base (Qwen3.5) and small trained deciders (R-series)

| run | method | model | supervision | labels | n | err | acc | macro_f1 | nll | brier | ece | aurc | acc@80 | acc@90 | T | nll_cal | ece_cal | p50_ms | p95_ms | ttft_p50_ms | in_tok | out_tok | usd_per_1k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b1_decision1__verbose | azure_foundry_decision | decision-1 | zero_shot | verbose | 1100 | 0 | 0.741 | 0.730 | 0.727 | 0.402 | 0.106 | 0.154 | 0.775 | 0.758 | 1.647 | 0.644 | 0.065 | 636 | 1693 | - | 859 | 1.000 | 0.036 |
| b1_decision1__short | azure_foundry_decision | decision-1 | zero_shot | short | 1100 | 0 | 0.619 | 0.527 | 1.154 | 0.582 | 0.222 | 0.242 | 0.667 | 0.639 | 2.751 | 0.836 | 0.039 | 777 | 1696 | - | 809 | 1.000 | 0.034 |

**Selective prediction** (threshold fit on calibration split):

| run | target_cov | threshold | coverage | accuracy |
|---|---|---|---|---|
| b1_decision1__short | 0.800 | 0.504 | 0.782 | 0.684 |
| b1_decision1__short | 0.900 | 0.465 | 0.886 | 0.649 |
| b1_decision1__short | 0.950 | 0.432 | 0.941 | 0.633 |
| b1_decision1__verbose | 0.800 | 0.592 | 0.767 | 0.777 |
| b1_decision1__verbose | 0.900 | 0.524 | 0.879 | 0.762 |
| b1_decision1__verbose | 0.950 | 0.486 | 0.946 | 0.752 |

![reliability](reliability_replication.png)

![risk-coverage](risk_coverage_replication.png)
