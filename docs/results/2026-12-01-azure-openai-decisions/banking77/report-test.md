# Benchmark report: `banking77` / `test`

Generated 2026-12-01T15:53:37+00:00. Temperature `T` is fit on each run's `calibration` split (never on the evaluated split); `*_cal` columns use it. Failed requests count as errors with a uniform distribution. `supervised` runs fit on the dataset's train labels; `zero_shot` runs do not.

## Products and baselines: GPT-6 Luna, Decision-1, embeddings (A / B / S)

| run | method | model | supervision | labels | n | err | acc | macro_f1 | nll | brier | ece | aurc | acc@80 | acc@90 | T | nll_cal | ece_cal | p50_ms | p95_ms | ttft_p50_ms | in_tok | out_tok | usd_per_1k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_emb_logreg__short | embedding | text-embedding-3-large | supervised | short | 3080 | 0 | 0.943 | 0.943 | 0.214 | 0.089 | 0.015 | 0.008 | 0.988 | 0.979 | 1.216 | 0.214 | 0.014 | 117 | 178 | - | 15.589 | 0.000 | 0.002 |
| b1_decision1__short | azure_foundry_decision | decision-1 | zero_shot | short | 3080 | 0 | 0.870 | 0.867 | 0.492 | 0.199 | 0.015 | 0.031 | 0.944 | 0.910 | 1.018 | 0.492 | 0.014 | 744 | 1478 | - | 817 | 1.000 | 0.034 |
| a1_gpt6_luna__short | azure_openai_autoregressive | gpt-6-luna | zero_shot | short | 3080 | 0 | 0.829 | 0.823 | 4.728 | 0.342 | 0.171 | 0.171 | 0.829 | 0.829 | 2.407 | 1.201 | 0.025 | 1510 | 3179 | 1341 | 532 | 59.641 | 0.083 |
| a1v_gpt6_luna_verbalized__short | azure_openai_autoregressive | gpt-6-luna | zero_shot | short | 3080 | 0 | 0.829 | 0.823 | 1.149 | 0.295 | 0.078 | 0.061 | 0.894 | 0.868 | 1.190 | 1.112 | 0.024 | 1113 | 2872 | 909 | 983 | 81.569 | 0.139 |
| a2az_azure_openai_decisions__short | openai_decisions | gpt-6-luna-decisions | zero_shot | short | 3080 | 2 | 0.779 | 0.773 | 2.082 | 0.339 | 0.088 | 0.072 | 0.865 | 0.826 | 1.835 | 1.063 | 0.075 | 604 | 4165 | - | 659 | 0.000 | 0.066 |

**Selective prediction** (threshold fit on calibration split):

| run | target_cov | threshold | coverage | accuracy |
|---|---|---|---|---|
| a1_gpt6_luna__short | 0.800 | 0.803 | 1.000 | 0.829 |
| a1_gpt6_luna__short | 0.900 | 0.803 | 1.000 | 0.829 |
| a1_gpt6_luna__short | 0.950 | 0.803 | 1.000 | 0.829 |
| a1v_gpt6_luna_verbalized__short | 0.800 | 0.655 | 0.827 | 0.888 |
| a1v_gpt6_luna_verbalized__short | 0.900 | 0.558 | 0.907 | 0.866 |
| a1v_gpt6_luna_verbalized__short | 0.950 | 0.430 | 0.959 | 0.848 |
| a2az_azure_openai_decisions__short | 0.800 | 0.443 | 0.804 | 0.861 |
| a2az_azure_openai_decisions__short | 0.900 | 0.318 | 0.897 | 0.825 |
| a2az_azure_openai_decisions__short | 0.950 | 0.228 | 0.950 | 0.802 |
| b1_decision1__short | 0.800 | 0.692 | 0.820 | 0.936 |
| b1_decision1__short | 0.900 | 0.536 | 0.917 | 0.905 |
| b1_decision1__short | 0.950 | 0.458 | 0.950 | 0.892 |
| s1_emb_logreg__short | 0.800 | 0.923 | 0.796 | 0.988 |
| s1_emb_logreg__short | 0.900 | 0.780 | 0.895 | 0.980 |
| s1_emb_logreg__short | 0.950 | 0.586 | 0.949 | 0.966 |

![reliability](reliability_product.png)

![risk-coverage](risk_coverage_product.png)

## Open-weight model: gpt-oss-20b, same weights, different readout (C-series)

| run | method | model | supervision | labels | n | err | acc | macro_f1 | nll | brier | ece | aurc | acc@80 | acc@90 | T | nll_cal | ece_cal | p50_ms | p95_ms | ttft_p50_ms | in_tok | out_tok | usd_per_1k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c6p_oss_letter_debiased__short | local_letter_readout | gpt-oss-20b | zero_shot | short | 3080 | 0 | 0.804 | 0.797 | 1.393 | 0.340 | 0.150 | 0.060 | 0.889 | 0.851 | 1.950 | 0.917 | 0.050 | 660 | 669 | - | 2621 | 0.000 | 0.876 |
| c2_oss_sequence_scoring__short | local_sequence_scoring | gpt-oss-20b | zero_shot | short | 3080 | 0 | 0.781 | 0.774 | 1.438 | 0.360 | 0.144 | 0.068 | 0.873 | 0.830 | 1.961 | 0.952 | 0.030 | 4543 | 4705 | - | 46549 | 0.000 | 6.047 |

**Selective prediction** (threshold fit on calibration split):

| run | target_cov | threshold | coverage | accuracy |
|---|---|---|---|---|
| c2_oss_sequence_scoring__short | 0.800 | 0.585 | 0.814 | 0.868 |
| c2_oss_sequence_scoring__short | 0.900 | 0.429 | 0.905 | 0.834 |
| c2_oss_sequence_scoring__short | 0.950 | 0.349 | 0.947 | 0.812 |
| c6p_oss_letter_debiased__short | 0.800 | 0.691 | 0.801 | 0.893 |
| c6p_oss_letter_debiased__short | 0.900 | 0.460 | 0.906 | 0.849 |
| c6p_oss_letter_debiased__short | 0.950 | 0.325 | 0.950 | 0.829 |

![reliability](reliability_controlled.png)

![risk-coverage](risk_coverage_controlled.png)

## Decision-1 vs. its frozen base (Qwen3.5) and small trained deciders (R-series)

| run | method | model | supervision | labels | n | err | acc | macro_f1 | nll | brier | ece | aurc | acc@80 | acc@90 | T | nll_cal | ece_cal | p50_ms | p95_ms | ttft_p50_ms | in_tok | out_tok | usd_per_1k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b1_decision1__short | azure_foundry_decision | decision-1 | zero_shot | short | 3080 | 0 | 0.870 | 0.867 | 0.492 | 0.199 | 0.015 | 0.031 | 0.944 | 0.910 | 1.018 | 0.492 | 0.014 | 744 | 1478 | - | 817 | 1.000 | 0.034 |

**Selective prediction** (threshold fit on calibration split):

| run | target_cov | threshold | coverage | accuracy |
|---|---|---|---|---|
| b1_decision1__short | 0.800 | 0.692 | 0.820 | 0.936 |
| b1_decision1__short | 0.900 | 0.536 | 0.917 | 0.905 |
| b1_decision1__short | 0.950 | 0.458 | 0.950 | 0.892 |

![reliability](reliability_replication.png)

![risk-coverage](risk_coverage_replication.png)
