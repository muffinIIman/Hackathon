# QR payments

Payment QR codes are built in `src/qr.py` and shown on the QR payments page. Nothing in that path calls a remote host. The HMAC key is created on first use in `data/qr_secret.key`, which is gitignored.

`build_payload` looks the merchant up in the synthetic history and writes compact JSON: version 1, merchant_id, merchant_wilaya, amount_dzd, currency DZD, reference, created_at, and a random nonce. `sign_payload` computes HMAC-SHA256 of that canonical JSON with the local key. The text in the picture is the JSON, a dot, and 64 hex characters. Segno draws the PNG. OpenCV reads it back.

## How is a tampered QR detected?

A tampered QR is detected by checking that signature before any model score. `verify` returns one of four reasons: malformed, signature mismatch (QR altered), unknown merchant, or expired.

- malformed: the text is not JSON plus a 64-character hex signature, a required field has the wrong type, or version, currency, or amount is not a positive DZD payment of version 1.
- signature mismatch (QR altered): the HMAC does not match the payload. Changing the amount or the merchant and keeping the old signature produces this reason. The button "Simulate a tampered QR" adds 1,000 DZD and does not re-sign.
- unknown merchant: the signature is valid and the merchant_id is not in the local history.
- expired: the signature is valid, the merchant is known, and `created_at` is older than 15 minutes. A code that is exactly 15 minutes old still passes, because the check is `age > 15 minutes`.

The signature is compared before the merchant lookup and before the lifetime check.

A code that passes is turned into a payment. Amount and reference come from the payload. Category, wilaya, and registration date come from the merchant directory. The payer, device, and location come from the form. That payment is the one passed to `score_payment`.

A code that fails is not scored. The log stores a block, score 0.0, model decision approve, no rules, and the reason text "Tampered or invalid QR". The specific verify reason is stored on the payment as `qr_reject_reason`.

The labelled fraud scenario `tampered_qr` in the synthetic file is a different thing: a generated payment pattern. It is described in `knowledge/fraud_scenarios.md`.

## Version française

Un QR altéré est détecté parce que la signature HMAC-SHA256 ne correspond plus au contenu. Les quatre motifs sont : malformed, signature mismatch (QR altered), unknown merchant, et expired (plus de 15 minutes). Un code valide est ensuite scoré. Un code refusé est journalisé comme blocage avec la raison "Tampered or invalid QR", sans appeler le modèle. Source : `src/qr.py`.
