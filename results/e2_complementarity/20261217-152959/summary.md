# E2 - complementarity (H2)

Missed by recon but caught by distance: 189 of 1115 test frauds (8 of them novel), pooled over 15 runs.

H2 holds if P(dist flags | recon missed) is clearly above P(dist flags | normal) (random-flag baseline).

## Regions of test frauds (pooled counts)

| subset | frauds | both | recon only | dist only | neither |
| --- | --- | --- | --- | --- | --- |
| all | 1115 | 523 | 55 | 189 | 348 |
| familiar | 940 | 398 | 43 | 181 | 318 |
| novel | 175 | 125 | 12 | 8 | 30 |

## Hybrid alerts on frauds by signal type (pooled counts)

| subset | hybrid caught | recon type | distance type | both | combination only |
| --- | --- | --- | --- | --- | --- |
| all | 736 | 17 | 178 | 523 | 18 |
| familiar | 601 | 16 | 170 | 398 | 17 |
| novel | 135 | 1 | 8 | 125 | 1 |

## Statistics

| statistic | mean [95% CI over runs] |
| --- | --- |
| p_dist_given_recon_missed | 0.319 [0.231, 0.399] |
| p_dist_given_normal | 0.001 [0.000, 0.001] |
| pearson_normal | 0.215 [0.189, 0.246] |
| spearman_normal | 0.060 [0.024, 0.102] |
| pearson_fraud | 0.841 [0.808, 0.875] |
| spearman_fraud | 0.827 [0.785, 0.869] |
