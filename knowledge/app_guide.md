# App guide

The console is a local Streamlit app. The sidebar order in `app/common.py` is Overview, Score a payment, QR payments, Analyst queue, Decision log, Model performance, Burst attack demo, About the data, and Assistant. The footer says the console runs offline. A pill marks the data as synthetic and shows the model version.

## Overview

Overview reads the saved v2 test report. It shows six figures for the model alone: approved, sent to review, blocked, fraud caught, false alarms, and PR-AUC, plus a bar for each fraud scenario. Below that, "Decisions in the log" counts approve, review, and block already stored locally. "How it works" is the path Payment, Features, Model + Rules, Decision, Analyst. "Recent activity" lists the latest logged rows. This page has no action button.

## Score a payment

Fields: Amount DZD (starts at 500), Payer (a known id, or "Type a payer id" plus a home wilaya), Merchant, Date and time, Device (Usual, New, Missing), Location (Home, Other wilaya, Missing). Buttons: "Score payment" and "Reset form". The right card is the payer profile: home wilaya, usual amount, usual phone, past payments, and up to 10 earlier rows. After a successful score the decision card shows approve, review, or block, the fraud score, the gauge, the reasons, the rules that fired, and the model decision.

## QR payments

Left card "Merchant code": Merchant, Amount DZD, Reference (starts at INV.2026.1), button "Generate QR". Then the picture, "Download PNG", and the decoded fields. Right card "Customer payment": QR choice "Just generated" or "Upload an image", Payer, Device, Location. Buttons: "Verify and score" and "Simulate a tampered QR".

## What buttons are on the analyst queue?

On the analyst queue the buttons are Fraud, Legitimate, and Escalate. A toggle "Show demo cases" is on by default. After one of those three, the card asks for "Analyst name" and "Note (optional)", then "Confirm" or "Cancel". Fraud records disposition `confirmed_fraud` and the case leaves the queue. Legitimate records `legitimate` and the case leaves the queue. Escalate records `escalated` and the case stays open. The queue is ordered by score, highest first. A tag says whether the case was sent by the model or by a rule. Burst-demo rows can show a DEMO tag.

## Decision log

Filters: Decision (All, approve, review, block), Date, Payer, Rule fired (All, BURST, ATO, YOUNG_MERCHANT_SPIKE, HARD_BLOCK), Disposition (All, none, confirmed_fraud, legitimate, escalated). Buttons: "Clear filters", "Download CSV", and "Show 50 more" when the table is longer than the rows on screen. The table columns are Time, Payer, Amount, Score, Decision, Reason, and Analyst.

## Model performance

No buttons. Sections: precision-recall curve and a zoom from 0.80 to 1.00, Decisions (model alone), Missed fraud and false alarms, Flagged vs confirmed (counts from the local log), Fraud caught by scenario, v1 and v2, and Rules contribution. The page says the test period is days 76–90.

## Burst attack demo

Fields: Payer, Payments (2 to 12, default 6), Gap in seconds (default 90), Amount from and amount to in DZD, Merchant. Buttons: "Launch burst attack", "Same burst from the usual device", and "Clear results". Both runs use the same amounts and times. The attack uses a device the payer has never used. The control uses the usual device. Each row is scored and saved in the local log.

## About the data

No buttons. The page renders tables from `models/comparison_v1_v2.md` and states that the history is synthetic.

## Assistant

The Assistant page answers from the local notes. Language is English or Français. Four suggested questions sit above the chat box, and Clear chat wipes that session. Each reply shows the source file names and a tag, LLM or Fallback. The button "Explain this decision" on an analyst-queue card and on each decision-log row opens this page and asks why that payment received its decision. The question is sent with that row's score, decision, reasons, and rules fired.

## Version française

Les pages sont : Overview, Score a payment, QR payments, Analyst queue, Decision log, Model performance, Burst attack demo, About the data, et Assistant. Sur la file analyste, les boutons sont Fraud, Legitimate, Escalate, et Explain this decision, puis Confirm ou Cancel. Sur le journal : Clear filters, Download CSV, Show 50 more, et Explain this decision sur chaque ligne. Sur le QR : Generate QR, Download PNG, Verify and score, Simulate a tampered QR. Sur la file analyste, les boutons sont Fraud, Legitimate et Escalate, puis Confirm ou Cancel. Sur le journal : Clear filters, Download CSV, Show 50 more. Sur le QR : Generate QR, Download PNG, Verify and score, Simulate a tampered QR.
