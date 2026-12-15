# Analyst FAQ

## How do I handle a review case?

Open Analyst queue. The subtitle is "Open reviews, highest score first". Each card shows the payer, home wilaya, score, amount, merchant category, time, and up to the reason bars from the score. A tag reads "Sent by model" or "Sent by rule: " plus the rule names. That tag comes from `review_origin` in `app/common.py`: if the model decision was approve and a rule fired, the case was sent by the rule; otherwise it was sent by the model.

Choose Fraud, Legitimate, or Escalate. Enter the analyst name. A note is optional. Confirm writes a disposition through `record_disposition`. Cancel closes the form without writing. The toasts are: "Marked as fraud. The case left the queue.", "Marked as legitimate. The case left the queue.", and "Escalated. This case stays open."

`src/db.py` allows three dispositions: `confirmed_fraud`, `legitimate`, and `escalated`. `get_review_queue` returns review rows that do not yet have `confirmed_fraud` or `legitimate`. Escalated does not close the case, so the card remains.

## What is the difference between a simulated disposition and a human one?

A simulated disposition has `is_simulated` equal to 1. A human disposition has `is_simulated` equal to 0. The database comment says `is_simulated` is 1 for a label-driven stand-in and 0 for a person. The Confirm button on the queue always writes `is_simulated` 0.

`get_metrics` counts simulated and human dispositions in separate buckets. A simulated confirmation is not counted as a human one. The queue page lists simulated rows under the heading "Simulated dispositions" and marks them with the SIMULATED pill. They are not the same number as the known `is_fraud` label on a payment, and they are not the same number as payments the model only flagged.

Demo cases are a third mark. `is_demo_case` is true when the logged payment has `demo` set, which the burst demo does. The toggle "Show demo cases" hides those cards from the queue when it is off. Hiding them does not delete the log row.

The decision log can filter disposition to none, confirmed_fraud, legitimate, or escalated. An empty analyst name is shown as Pending while a review has no disposition, and as a dash otherwise.

## Version française

Un cas en revue se traite dans Analyst queue. Fraud enregistre confirmed_fraud et ferme le cas. Legitimate enregistre legitimate et ferme le cas. Escalate enregistre escalated et laisse le cas ouvert. Une disposition simulée a is_simulated égal à 1. Une disposition humaine a is_simulated égal à 0. Le bouton Confirm écrit 0. Les deux comptages restent séparés dans `src/db.py`.
