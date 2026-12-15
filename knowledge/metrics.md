# Metrics

Precision, recall, and PR-AUC are read from the saved test reports. They are not recomputed when the console opens. The held-out period is days 76–90.

Precision here is the share of flagged payments that are fraud. Block precision uses only the block decision. Review-plus-block precision uses review and block together. Recall is the share of fraud payments that were flagged. PR-AUC is the area under the precision-recall curve saved for that model. A higher PR-AUC means the ranking separates the rare fraud rows from the legitimate ones across cutoffs, which is why the project reports it instead of accuracy.

## What is the test PR-AUC for v2?

The v2 test PR-AUC is `0.9769217355720581`. It is the `model_alone.pr_auc` in `models/test_metrics_v2.json` for model `xgb-v2-2026-12-14`. The same value is stored on `model_plus_rules`, because rules change the decision after the score and do not change the ranking.

v1 test PR-AUC, model `xgb-v1-2026-12-14`, is `0.9612244244661343` in `models/test_metrics_v1.json`. `models/comparison_v1_v2.md` rounds those to 0.9612 and 0.9769. That file also records validation PR-AUC 0.9848 for v1 and 0.9826 for v2, training frauds 959 and 2,352, and test frauds 435 and 1,093. Dataset rows are 208,035 (v1) and 490,813 (v2).

v2 model alone on the test period: 84,306 payments, 1,093 fraud, 83,213 legitimate. Approve 83,222 payments (45 fraud, 83,177 legitimate). Review 31 (26 fraud, 5 legitimate). Block 1,053 (1,022 fraud, 31 legitimate). Block precision `0.9705603038936372`. Block recall `0.9350411710887465`. Review-plus-block precision `0.966789667896679`. Review-plus-block recall `0.958828911253431`. Legitimate payments flagged: 36, rate `0.0004326247100813575`.

v2 model plus rules: approve 83,171 (45 fraud), review 82 (26 fraud, 56 legitimate), block 1,053 (1,022 fraud, 31 legitimate). Block precision and block recall stay the same. Review-plus-block precision falls to `0.9233480176211454`. Review-plus-block recall stays `0.958828911253431`. Legitimate payments flagged: 87, rate `0.0010455097160299472`.

Caught over fraud, model alone and model plus rules, from the same v2 file: burst 170/187, account takeover 115/117, mule merchant 436/440, tampered_qr 114/116, night high amount 114/116, social engineering 99/117.

v1 model alone: block precision `0.9629629629629629`, block recall `0.9563218390804598`, review-plus-block precision `0.9480812641083521`, review-plus-block recall `0.9655172413793104`, legitimate flagged 23, rate `0.0006574434026983764`.

## Version française

L'aire sous la courbe précision-rappel au test v2 est `0.9769217355720581`. Au test v1 elle est `0.9612244244661343`. La précision de blocage v2, modèle seul, est `0.9705603038936372` (1 022 fraudes sur 1 053 blocages). Le rappel de blocage v2 est `0.9350411710887465`. Source : `models/test_metrics_v2.json` et `models/test_metrics_v1.json`.
