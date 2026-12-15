# Fraud scenarios

The generator in `src/generate_data.py` plants six fraud scenarios. `data/DATASHEET.md` counts them before the 2% label flip: burst 861, account_takeover 576, mule_merchant 1457, tampered_qr 576, night_high_amount 576, social_engineering 528. Rows whose scenario name ends in `__label_noise` keep the scenario but have `is_fraud` 0 on purpose.

Burst is card-testing: several payments close together. The datasheet also plants legitimate look-alikes, about 1% of payers making 3–6 top-ups of 100–800 DZD within 10 minutes from their usual device, so velocity alone is not proof.

Account takeover is a new device, a different wilaya, and a large amount. About 30% of those rows (`ATO_FRAC_KNOWN_MERCHANT` 0.30) pay a favourite merchant.

Mule merchant is a recently registered merchant that suddenly receives many first-time payers.

The synthetic scenario named tampered_qr is a payment to an unknown merchant registered within the 60 days before the payment, with the coordinates placed in a wilaya that is neither the payer's home nor the merchant's wilaya. Amounts in the generator are drawn between 1,500 and 15,000 DZD. That labelled pattern is not the same check as the live HMAC on a QR picture. The live check is described in `knowledge/qr_payments.md`.

Night high amount is a large payment between 01:00 and 05:00. About 30% pay a merchant the payer has already used, and about 40% pay a merchant in the home wilaya.

## Why is social engineering hard to catch?

Social engineering is hard to catch because the generator builds it as a usual device and a home location with a large amount. About 40% of those payments use a favourite merchant (`SOCIAL_FRAC_KNOWN_MERCHANT` 0.40) and about 70% stay in the payer's home wilaya (`SOCIAL_FRAC_LOCAL` 0.70). The datasheet says these scams often target businesses the victim already uses locally, so `is_new_merchant_for_payer` and `wilaya_mismatch` are not reliable on their own.

On the held-out test (days 76–90) this scenario has the lowest recall of the six. Model alone in `models/test_metrics_v2.json` caught 99 of 117 social-engineering frauds, recall `0.8461538461538461`. The same 99/117 figure is reported for model plus rules. v1 caught 44 of 50, recall 0.88.

## Version française

L'ingénierie sociale est difficile à attraper parce que l'appareil est souvent habituel et le lieu est souvent le wilaya du domicile. Environ 40% des paiements vont chez un marchand favori et environ 70% restent dans le wilaya du domicile. Au test v2, 99 fraudes sur 117 ont été prises, le rappel le plus bas des six scénarios. Source : `data/DATASHEET.md` et `models/test_metrics_v2.json`.
