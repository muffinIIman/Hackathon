# Rules

Four business rules live in `src/rules.py`. Parameters live in `src/config.py`. The action each rule is allowed to take is stored in `models/rule_severities.json`: BURST review, ATO review, YOUNG_MERCHANT_SPIKE review, HARD_BLOCK block. A fired rule is recorded as name, severity, and text. The final decision is the more severe of the model and those actions.

## What does the BURST rule require?

The BURST rule requires at least 5 payments in 10 minutes from a new device. `BURST_MIN_TXS` is 5 and counts the current payment. `payer_cnt_10min` counts only earlier payments, so the check fires when that count is at least 4 and `is_new_device_for_payer` is 1. The window is `BURST_WINDOW_MIN` = 10. The sentence includes the count and the window, for example "5 payments in the last 10 minutes from a new device". Allowed action: review.

ATO fires when three things are true together: a new device, the merchant wilaya differs from the payer's home wilaya, and the amount is more than 5 times the payer's median (`ATO_AMOUNT_MULT` = 5.0). The sentence quotes that multiple. Allowed action: review.

YOUNG_MERCHANT_SPIKE fires when the merchant is under 14 days old (`YOUNG_MERCHANT_MAX_AGE_DAYS`) and at least 20 new first-time payers appeared in 24 hours (`YOUNG_MERCHANT_MIN_NEW_PAYERS_24H`). Allowed action: review. The validation note in config says every tighter cell on days 61–75 dropped fraud this rule catches on payments the model had approved.

HARD_BLOCK fires when the amount is over 20,000 DZD (`HARD_BLOCK_AMOUNT_DZD`), the device is new, and the hour is in the night window 01:00–05:00 (`NIGHT_START_HOUR` 1, `NIGHT_END_HOUR` 5). Allowed action: block. The sentence quotes the amount and that night window.

On the v2 test report, rules that sent a payment to review when the model had approved it were BURST (40 payments, 0 fraud) and YOUNG_MERCHANT_SPIKE (11 payments, 0 fraud). ATO contributed 0 such payments. Together that is 51 payments, all labelled legitimate in `models/test_metrics_v2.json`.

## Version française

La règle BURST exige au moins 5 paiements en 10 minutes depuis un nouvel appareil. Son action autorisée est la revue. ATO : nouvel appareil, wilaya différente, montant supérieur à 5 fois la médiane du payeur, action revue. YOUNG_MERCHANT_SPIKE : marchand de moins de 14 jours et au moins 20 nouveaux payeurs en 24 heures, action revue. HARD_BLOCK : plus de 20 000 DZD, nouvel appareil, entre 01:00 et 05:00, action blocage. Source : `src/rules.py`, `src/config.py`, `models/rule_severities.json`.
