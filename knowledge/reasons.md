# Reasons

`src/explain.py` turns a feature value into one sentence. The score keeps at most three sentences, from the features whose SHAP value pushes the fraud score up by more than 0.001. Fired rule sentences are added after those, and a sentence already used is not repeated. A stored reason can be that sentence alone, or an object with `text`, `contribution`, and `feature`. Rule sentences have no contribution.

Amount over the payer median: "No usual amount yet for this payer" when the value is missing, otherwise "Amount is {value}× this payer's usual" with one decimal.

New device: "Device information missing", "First payment from this device", or "Payment from a device this payer has used".

Counts: "1 payment in the last 10 minutes" or "{n} payments in the last 10 minutes", and the same shapes for "hour" and "24 hours". The amount in the last hour is "{n} DZD paid in the last hour".

Time since the previous payment: "No earlier payment from this payer" when missing. Under 90 seconds the sentence uses seconds. Under 90 minutes it uses minutes. Otherwise it uses hours with one decimal, always ending in "since the previous payment".

Distinct devices in 24 hours: "1 different device in the last 24 hours" or "{n} different devices in the last 24 hours".

Device id missing: "Device information missing" or "Device information is on the payment".

Category z-score: "Amount cannot be compared with this category yet", or "Amount is {z} standard deviations above the usual for this category", or the same sentence with "below".

Distance: "Distance from home is unavailable" or "Payment {km} km from home".

Wilaya: "Merchant is outside this payer's home wilaya" or "Merchant is in this payer's home wilaya".

Location missing: "Location unavailable" or "Location is on the payment".

Merchant age: "Merchant registration date is missing" or "Merchant registered {n} day ago" or "days".

New payers at the merchant: "1 new payer at this merchant in the last 24 hours" or "{n} new payers at this merchant in the last 24 hours".

New merchant for the payer: "First payment at this merchant" or "A merchant this payer has paid before".

Hour: "Payment at {HH}:00". Night: "Payment during the night (01:00–05:00)" or "Payment is outside the night window (01:00–05:00)". Weekday: "Payment on Monday" through Sunday, with Monday as index 0. Usual time: "No usual time of day yet for this payer" or "{hours} hours from this payer's usual time".

Missingness flags that have their own sentences: `secs_since_prev_payer_tx_is_missing` is "No earlier payment from this payer" or "An earlier payment from this payer is on record". `is_new_device_for_payer_is_missing` repeats the device-information sentences. `amount_over_payer_median_is_missing` is "No usual amount yet for this payer" or "A usual amount is on record for this payer". `distance_from_home_km_is_missing` is "Distance from home is unavailable" or "Distance from home is on record". `hour_deviation_from_payer_usual_is_missing` is "No usual time of day yet for this payer" when the flag is on, and "A usual time of day is on record for this payer" when it is off. Merchant category: "Merchant category is {label}" with underscores shown as spaces.

Any other feature name falls back to "{name} is {value}" or "{name} is missing".

Rule sentences are separate and include the live numbers. BURST: "{count} payments in the last {minutes} minutes from a new device". ATO: "New device, different wilaya, amount {ratio}x this payer's usual spending". Young merchant: "Merchant registered {days} days ago with {payers} new first-time payers in the last 24 hours". Hard block: "Large night-time payment ({amount} DZD) from a new device between 01:00 and 05:00".

## Version française

Les phrases viennent de `src/explain.py`. Au plus trois phrases SHAP, celles qui poussent le score vers la fraude, puis le texte de chaque règle déclenchée. "First payment from this device" signifie un premier paiement depuis cet appareil. "Merchant is outside this payer's home wilaya" signifie que le marchand est hors du wilaya du domicile. "Payment during the night (01:00–05:00)" signifie un paiement de nuit.
