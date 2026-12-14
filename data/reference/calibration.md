# Calibration settings for the synthetic QR-payment generator

These are real public **aggregate** figures. They are used only to choose believable settings for synthetic data, never as training data. Each line gives its source.

## 1. Amounts (DZD): average value per transaction, 2026

| Channel | Monthly average range | Source |
|---|---|---|
| Mobile payment (intra-bank) | 862.60 – 975.44 DZD | GIE Monétique, "Activité paiement mobile", Jan–Oct 2026 |
| Mobile payment, yearly average | 709.09 (2023) → 745.57 (2024) → 825.79 (2025) | GIE Monétique, "Activité paiement mobile (annuel)" |
| In-store card payment (TPE) | 8,599.95 – 12,850.82 DZD | GIE Monétique, "Activité paiement sur TPE", Jan–Oct 2026 |
| Internet payment (normal months) | about 4,000 DZD (spikes from AADL 3 / Hajj fees) | GIE Monétique, "Activité paiement sur internet", 2026 |
| P2P transfer (intra-bank) | 13,126.59 – 14,274.46 DZD | GIE Monétique, "Activité paiement mobile", Jan–Oct 2026 |

**Generator settings:**
- Most QR/mobile payments are small, everyday payments. GIE Monétique notes these are mainly phone top-ups. Target a **median of about 600–900 DZD and a mean of about 900 DZD**.
- Use a log-normal distribution for each category. The long tail of larger payments (electronics, clothing) should sit near the in-store card range (about 8,000–13,000 DZD average for those categories).

## 2. Seasonality

- **Ramadan and Eid** bring the biggest peaks. ATM withdrawals peak in March and May 2026, and in-store card payment value peaks in May 2026 (+49.8% month on month). Add a spending uplift (for example +15–30%) in the weeks before Eid.
- **Overall growth:** mobile payments rose +18.33% in volume from Jan to Oct 2026. A small upward trend across the 90 days is realistic.
- **Weekend effect on Friday:** this is our own assumption, not taken from these reports.

## 3. Interbank QR payments (DZ Mob Pay): context, not settings

- Interbank mobile payment "DZ Mob Pay" launched in **January 2025** with **7 participating banks**.
- QR-code payments grew from **174 (Mar 2025) to 5,396 (Oct 2026)** transactions per month.
- Accounts in service in Oct 2026: **144,124 individuals** and **20,805 merchants**.
- Source: GIE Monétique, "Activité paiement mobile", 2026.

**Pitch angle:** QR payments are still small but growing very fast. Fraud controls should be built **before** the volume arrives.

**Our dataset scale is deliberately larger** (about 150k–200k transactions over 90 days) so the model has enough examples. Say so in the datasheet.

## 4. Merchant locations by wilaya

`wilaya_weights.csv` gives each wilaya's share of registered individual businesses, covering all 58 wilayas (for example Alger 10.31%, Tizi Ouzou 4.24%, Constantine 4.01%).

- Source: ONS, "Répertoire des agents économiques et sociaux, personnes physiques", situation at 31/12/2023 (Tab. 01).
- Use these shares as sampling weights for `merchant_wilaya` and `payer_home_wilaya`.
- Trade (sector G) makes up 47.91% of these businesses, so retail categories should dominate the merchant mix.

## 5. Market context (pitch / About page only)

- Cards in circulation: 24.08 M, of which 10.52 M are active (Oct 2026). Edahabia cards are 80.42% of the total.
- 135,932 TPE terminals, 5,000 ATMs and 1,119 web merchants (end of Oct 2026).
- Source: GIE Monétique, "Moyens et dispositifs de paiement", Oct 2026.

## 6. Assumptions (no public source; state them as assumptions)

- Fraud rate of 0.8%, the 6 fraud scenarios and 2% label noise.
- Missing values: device 3%, location 8%.
- No public Algerian fraud statistics were found in these sources.
