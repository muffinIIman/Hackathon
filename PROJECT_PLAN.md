# PROJECT BRIEF: C1 Instant QR Payment Fraud Detection

> **Instructions for the planning model:** read this whole brief, plus `.cursor/rules/data-cleaning.mdc`, `data/reference/calibration.md` and `data/reference/wilaya_weights.csv`. Produce a detailed, ordered implementation plan. **Do not write code yet.** For each phase, list the files to create, the functions/classes and their responsibilities, the acceptance checks, and the risks. Ask me any blocking questions before finalizing. Keep the plan realistic for **2 students and about 36 remaining hours**.

---

## 1. Context

- **Event:** BankTech AI & Deep Tech Hackathon, University of Constantine 2, 13–15 Dec 2026. 48h, teams of 2.
- **Challenge C1:** QR payments are fast and hard to reverse. Classify each payment as **approve / review / block** while limiting disruption to legitimate customers, and give analysts useful reasons for review cases.
- **The deliverable must be a working web application.** The stack is free; we chose Python.
- The organisers say a small, reliable, well-tested solution beats a broad one that fails during the demo. **Reliability first.**

## 2. Mandatory requirements from the official guide (all must be covered)

1. Accept a payment with: amount in DZD, merchant, payer, time, and device/location signals.
2. Return one of **approve / review / block**.
3. Explain the main signals behind each decision in language an analyst understands.
4. An **analyst queue** for review cases. The analyst records a disposition (**confirmed fraud / legitimate / escalated**), and a **decision log** is kept.
5. Report **fraud detection and false alarms separately**. Distinguish *flagged for review* from *fraud confirmed after human review*.
6. Combine a **simple supervised model with transparent business rules**, using **two thresholds** (approve / review / block).
7. Report precision, recall and the **precision-recall curve**. Explain the trade-off between missed fraud and false alarms.
8. **Split by time:** train on earlier transactions, evaluate on later ones. No future information and no target in the features.
9. Report the number of fraud cases flagged for review/block and the number of legitimate payments wrongly flagged. **Label simulated dispositions as simulated.**
10. Demo a **hard case: a burst of small payments from a new device.**
11. A review flag is a *candidate*, not confirmed fraud. Report confirmed catches only from a human disposition or a known test label.
12. Data: a **clearly labelled synthetic Algerian dataset** (DZD amounts, local merchant context, simulated device/location). Never present it as real or statistically representative. Document origin, version/date, license, preprocessing and synthetic fields.
13. No real personal data, and no API keys in code or git history.

## 3. Tech stack

- Python 3.11+, pandas, numpy, scikit-learn, **LightGBM**, **SHAP**, **SQLite** (decision log and dispositions), **Streamlit** (multi-page web app), plotly for charts, pytest for tests.
- Everything runs locally on a laptop CPU. No GPU, and no external AI API needed for the core.

## 4. Target structure

```
HACKATHON/
├── .cursor/rules/data-cleaning.mdc
├── data/
│   ├── raw/transactions.csv           (generated)
│   ├── processed/                     (features, splits)
│   ├── reference/                     (calibration.md, wilaya_weights.csv, pdfs/)
│   └── DATASHEET.md
├── src/
│   ├── config.py                      (paths, seeds, split days, thresholds, rule params)
│   ├── generate_data.py               (synthetic generator)
│   ├── audit.py                       (data audit report)
│   ├── features.py                    (past-only behavioural features, works both batch and online)
│   ├── rules.py                       (transparent business rules)
│   ├── train.py                       (LightGBM + time split + calibration)
│   ├── thresholds.py                  (choose the 2 thresholds on validation)
│   ├── evaluate.py                    (test metrics, PR curve, per-scenario recall)
│   ├── explain.py                     (SHAP to plain-language reasons)
│   ├── scoring.py                     (single entry point: score_payment(payment) -> decision, score, reasons, rules_fired)
│   └── db.py                          (SQLite: decisions, dispositions, audit log)
├── app/
│   ├── Home.py                        (overview + KPIs)
│   └── pages/
│       ├── 1_Score_a_payment.py
│       ├── 2_Analyst_queue.py
│       ├── 3_Decision_log.py
│       ├── 4_Model_performance.py
│       ├── 5_Live_simulation.py       (replays test-period traffic incl. the burst attack)
│       └── 6_About_the_data.py        (shows DATASHEET + sources)
├── models/                            (model.pkl, thresholds.json, feature_list.json)
├── tests/
├── README.md
└── requirements.txt
```

## 5. Phases

### Phase 1: Synthetic data generator (`src/generate_data.py`)
- Seed 42. 90 days. About 5,000 payers, about 400 merchants, 150k–200k transactions, about 0.8% fraud.
- Raw columns: `transaction_id, timestamp, amount_dzd, payer_id, payer_home_wilaya, payer_account_age_days, merchant_id, merchant_category, merchant_wilaya, merchant_registration_date, device_id, device_os, tx_latitude, tx_longitude, is_fraud, fraud_scenario`.
- Merchant categories: grocery, pharmacy, café/restaurant, fuel station, mobile top-up, clothing, electronics, e-commerce.
- **Calibration** from `calibration.md`: everyday QR payments have a median of about 600–900 DZD and a mean of about 900 DZD, with log-normal amounts per category and a long tail for electronics/clothing (about 8k–13k DZD). Wilaya sampling uses `wilaya_weights.csv`, with approximate wilaya coordinates. Ramadan/Eid-style spending uplift, quieter Fridays, a month-start spike, and a slight upward trend.
- Per-payer habits: home wilaya, 1–2 usual devices, favourite merchants, typical spend.
- **6 fraud scenarios** (store the name in `fraud_scenario`):
  1. Card testing / burst: many small payments (200–2,000 DZD) from a new device within minutes
  2. Account takeover: new device + different wilaya + an unusually high amount
  3. Mule merchant: a recently registered merchant suddenly receiving many first-time payers
  4. Tampered QR: payment to an unknown, recently registered merchant, with a location/wilaya mismatch
  5. Night high amount: large payments between 01:00 and 05:00 to unusual merchants
  6. Social engineering (hard): usual device and location, but an unusually large amount to a new merchant
- **Legitimate look-alikes:** travellers in another wilaya, a new phone with normal behaviour, big legitimate month-start/Eid/electronics purchases.
- **2% label noise** (some fraud labelled 0).
- **Missingness:** `device_id` about 3% and lat/long about 8%, slightly more often on fraud (informative).
- Outputs: `data/raw/transactions.csv`, `data/DATASHEET.md`, and a printed summary (rows, fraud rate overall and per scenario, missing % per column).

### Phase 2: Audit (`src/audit.py`)
- Follow the audit rules in `.cursor/rules`. Output the summary table and **stop for human review** before cleaning.

### Phase 3: Features (`src/features.py`), the critical part
- **Past-only** features, computed identically in batch (training) and online (scoring one new payment against history):
  - payer transaction count in the last 10 min / 1 h / 24 h
  - payer sum of amounts in the last 1 h
  - `is_new_device` for this payer, `is_new_merchant_for_payer`
  - `amount / payer_median_amount_to_date`
  - distance between the transaction location and the payer's home wilaya; `wilaya_mismatch`
  - merchant age (days), merchant unique new payers in the last 24 h
  - hour of day, night flag, day of week
  - `device_missing`, `location_missing` flags
- A unit test must prove no feature uses data at or after the current timestamp.

### Phase 4: Rules (`src/rules.py`)
- Transparent, configurable rules, each returning `(fired: bool, reason_text)`. Examples:
  - BURST: new device AND 5 or more payments in 10 min → at least *review*
  - ATO: new device AND wilaya mismatch AND amount above 5× payer median → at least *review*
  - YOUNG_MERCHANT_SPIKE: merchant under 14 days old AND 20 or more new payers in 24 h → at least *review*
  - HARD_BLOCK: amount above a configurable ceiling from a new device at night → *block*
- Final decision = the most severe of (model decision, rule decision).

### Phase 5: Model (`src/train.py`, `src/thresholds.py`)
- Time split: days 1–60 train, 61–75 validation, 76–90 test.
- First, a baseline (logistic regression or rules only). Then LightGBM with class imbalance handled (`scale_pos_weight` or weights).
- Check calibrated probabilities.
- Choose the **two thresholds on validation**: block threshold at high precision (for example 90% or more), review threshold to reach a target recall, with an analyst-workload cap (for example at most 1–2% of payments sent to review). Save them to `models/thresholds.json`.
- Compare whether imputation helps versus LightGBM's native NaN handling; keep whichever is better.

### Phase 6: Evaluation (`src/evaluate.py`)
- On the test period only: precision, recall, PR curve, PR-AUC, confusion matrix for the 3 decisions.
- **Fraud caught (review + block)** vs **legitimate payments wrongly flagged**, reported separately.
- Recall **per fraud scenario**.
- Comparison of baseline vs final model.
- Save the metrics as JSON for the app.

### Phase 7: Explanations (`src/explain.py`)
- SHAP top 3 contributors → plain-language reasons, for example "Amount is 7.2× this payer's usual spending", "First payment from this device", "6 payments in the last 10 minutes".
- Plus the text of any rules that fired.

### Phase 8: Scoring service + database (`src/scoring.py`, `src/db.py`)
- `score_payment(payment_dict)` → `{decision, score, reasons[], rules_fired[], timestamp}`
- SQLite tables:
  - `decisions` (payment, decision, score, reasons, model_version)
  - `dispositions` (decision_id, analyst, disposition ∈ {confirmed_fraud, legitimate, escalated}, note, time, **is_simulated** flag)
- Never store unnecessary personal data.

### Phase 9: Streamlit web app (`app/`)
- **Score a payment:** a form, then the decision badge (green/orange/red), score, reasons and rules fired.
- **Analyst queue:** review cases sorted by score, details + reasons, disposition buttons, written to the DB.
- **Decision log:** a filterable table of all decisions and dispositions.
- **Model performance:** PR curve, an interactive threshold slider showing the trade-off between missed fraud and false alarms, metrics per scenario, flagged vs confirmed reported separately.
- **Live simulation:** replays the test-period stream. Includes a **"Launch burst attack" button** (a burst of small payments from a new device) to show the system catching it live.
- **About the data:** the datasheet, sources (GIE Monétique, ONS) and the synthetic disclaimer.
- Every simulated element is labelled **SIMULATED**.

### Phase 10: Tests, docs, demo
- pytest: no leakage in features, thresholds load, `score_payment` returns valid output, the burst case gets at least *review*.
- README: setup, run commands, architecture, limits.
- A demo script (3 minutes) plus a recorded backup video.

## 6. Priorities if time runs short

**Must have:** Phases 1, 3, 4, 5, 8, and the app pages Score + Queue + Performance + the burst demo.

**Nice to have:** live simulation, an interactive threshold slider, SHAP plots, About page polish.

## 7. Work split (2 people)

- **Person A:** Phases 1 → 7 (data, features, model).
- **Person B:** Phases 8 → 9 (database + app). Start immediately with a **stub `score_payment`** that returns random decisions using the same output format, then swap in the real model.
- **Shared interface contract:** the `score_payment` input/output schema. Define it first.

## 8. What the plan must contain

1. The ordered task list with estimated hours, mapped to Person A / Person B.
2. The exact interface contract for `score_payment` and the DB schema.
3. Acceptance checks for each phase.
4. The main risks (leakage, data that is too easy, demo failure) and how to mitigate each.
5. Checkpoints where I should stop and review results before continuing (at least: after the generator summary, after the audit, after the first evaluation).
