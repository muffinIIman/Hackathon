# v1 vs v2

Test period is days 76–90. Validation PR-AUC and training frauds come from
`models/xgb_metrics.json` (v2 on disk, v1 from git tag `v1-baseline-dataset`).
The other rows come from `models/test_metrics_v1.json` and `models/test_metrics_v2.json`.
Both datasets are synthetic.

| | v1 | v2 |
|---|---:|---:|
| Dataset rows | 208,035 | 490,813 |
| Training frauds | 959 | 2,352 |
| Test frauds | 435 | 1,093 |
| Validation PR-AUC | 0.9848 | 0.9826 |
| Test PR-AUC | 0.9612 | 0.9769 |
| Block precision (model) | 96.30% | 97.06% |
| Block recall (model) | 95.63% | 93.50% |
| Review+block precision (model) | 94.81% | 96.68% |
| Review+block recall (model) | 96.55% | 95.88% |
| Legit flagged (model) | 23 (0.07%) | 36 (0.04%) |
| Block precision (model + rules) | 96.30% | 97.06% |
| Block recall (model + rules) | 95.63% | 93.50% |
| Review+block precision (model + rules) | 91.90% | 92.33% |
| Review+block recall (model + rules) | 96.55% | 95.88% |
| Legit flagged (model + rules) | 37 (0.11%) | 87 (0.10%) |

Recall at review+block, caught/fraud.

| Scenario | v1 model | v2 model | v1 model + rules | v2 model + rules |
|---|---:|---:|---:|---:|
| burst | 65/71 (91.55%) | 170/187 (90.91%) | 65/71 (91.55%) | 170/187 (90.91%) |
| account_takeover | 48/49 (97.96%) | 115/117 (98.29%) | 48/49 (97.96%) | 115/117 (98.29%) |
| mule_merchant | 168/168 (100.00%) | 436/440 (99.09%) | 168/168 (100.00%) | 436/440 (99.09%) |
| tampered_qr | 48/49 (97.96%) | 114/116 (98.28%) | 48/49 (97.96%) | 114/116 (98.28%) |
| night_high_amount | 47/48 (97.92%) | 114/116 (98.28%) | 47/48 (97.92%) | 114/116 (98.28%) |
| social_engineering | 44/50 (88.00%) | 99/117 (84.62%) | 44/50 (88.00%) | 99/117 (84.62%) |
