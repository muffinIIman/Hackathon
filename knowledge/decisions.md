# Decisions

## What does review mean?

Review means the payment is sent to an analyst before it goes through. That wording is the console label in `app/common.py`.

The model maps a score to three decisions, saved in `models/thresholds.json` for model `xgb-v2-2026-12-14`. The cutoffs were chosen on validation days 61–75.

- Approve: the score is below the review threshold `0.9555308222770691`. The console label is "Payment goes through".
- Review: the score is at least that review threshold and below the block threshold. The payment waits for an analyst.
- Block: the score is at least the block threshold `0.9756154417991638`. The console label is "Payment stopped".

## What is the block threshold?

The block threshold is `0.9756154417991638`. It is the lowest score cutoff whose precision on validation, among payments with a score at least that high, is at least 97%. The file records achieved block precision `0.9705882352941176` and block recall `0.9219653179190751`.

The review threshold is the highest cutoff at which review-plus-block recall is at least 95%, while keeping the review band within 2% of validation payments. Achieved review-plus-block recall is `0.953757225433526`. On that validation slice the review band was 45 payments, a review rate of `0.0005685335624313022`. Combined precision was `0.9602327837051406`. Legitimate payments flagged there: 41, a rate of `0.0005248806216634875`.

`src/scoring.py` then takes the more severe of the model decision and any fired rule. Severity order is approve, then review, then block. A rule whose saved action is review cannot turn an approve into a block by itself. `HARD_BLOCK` is the rule whose saved action is block.

A QR that fails its signature, merchant, or lifetime check is logged as a block with score `0.0` and the reason "Tampered or invalid QR". That row is written without calling the model. The live thresholds are copied into the log row and are not changed.

## Version française

Revue : le paiement est envoyé à un analyste avant de passer. Le seuil de revue est `0.9555308222770691`. Le seuil de blocage est `0.9756154417991638`. Approuver signifie que le paiement passe. Bloquer signifie que le paiement est arrêté. La décision finale est la plus sévère entre le modèle et les règles. Ces chiffres viennent de `models/thresholds.json` et de `app/common.py`.
