"""Shared pieces for the offline Streamlit app.

Model, thresholds, rules, and the raw payment history are loaded once.
"""
from __future__ import annotations

import base64
import json
import sys
from collections import Counter
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.i18n import t, ui_language
from app.settings_store import current_settings, ensure_settings
from src import config
from src.explain import reason_contribution, reason_text
from src.model_io import load_model
from src.rules import load_rule_severities
from src.scoring import _day_index, _load_artifacts
from src.wilaya_data import WILAYA_CENTROIDS

ASSETS = Path(__file__).resolve().parent / "assets"
FAVICON = ASSETS / "logo.png"
PAGE_ICON = ASSETS / "icon-192.png"
DECISION_COLOR = {
    "approve": "#34D399",
    "review": "#FBBF24",
    "block": "#F87171",
}
DECISION_MEANING = {
    "approve": "Payment goes through",
    "review": "Sent to an analyst before it goes through",
    "block": "Payment stopped",
}
NAV = (
    ("overview", "nav.overview", "nav_overview.svg", "Home.py"),
    ("score", "nav.score", "nav_score.svg", "pages/1_Score_a_payment.py"),
    ("qr", "nav.qr", "nav_qr.svg", "pages/7_QR_payments.py"),
    ("pay", "nav.pay", "nav_pay.svg", "pages/10_Mobile_pay.py"),
    ("identity", "nav.identity", "nav_id.svg", "pages/11_Identity_check.py"),
    ("watch", "nav.watch", "nav_watch.svg", "pages/12_Security_watch.py"),
    ("queue", "nav.queue", "nav_queue.svg", "pages/2_Analyst_queue.py"),
    ("log", "nav.log", "nav_log.svg", "pages/3_Decision_log.py"),
    ("performance", "nav.performance", "nav_performance.svg", "pages/4_Model_performance.py"),
    ("burst", "nav.burst", "nav_burst.svg", "pages/5_Burst_attack_demo.py"),
    ("about", "nav.about", "nav_about.svg", "pages/6_About_the_data.py"),
    ("assistant", "nav.assistant", "nav_assistant.svg", "pages/8_Assistant.py"),
)
SCENARIO_LABELS = {
    "burst": "Burst",
    "account_takeover": "Account takeover",
    "mule_merchant": "Mule merchant",
    "tampered_qr": "Tampered QR",
    "night_high_amount": "Night, high amount",
    "social_engineering": "Social engineering",
}
_RECENT_COLUMNS = (
    "timestamp",
    "transaction_id",
    "amount_dzd",
    "merchant_id",
    "merchant_category",
    "device_id",
)


def icon_path(name: str) -> Path:
    """Local SVG. The name is the file stem in app/assets/."""
    path = ASSETS / f"{name}.svg"
    if not path.is_file():
        raise FileNotFoundError(f"Missing local icon {path.name}")
    return path


def arabic_font_paths() -> tuple[Path, Path]:
    folder = ASSETS / "fonts"
    return (
        folder / "NotoNaskhArabic-Regular.ttf",
        folder / "NotoNaskhArabic-Bold.ttf",
    )


def arabic_fonts_ready() -> bool:
    regular, bold = arabic_font_paths()
    return regular.is_file() and bold.is_file()


def font_face_css() -> str:
    """Embed the local Arabic faces. An empty string means the files are absent."""
    regular, bold = arabic_font_paths()
    if not regular.is_file() or not bold.is_file():
        return ""
    regular_uri = base64.b64encode(regular.read_bytes()).decode("ascii")
    bold_uri = base64.b64encode(bold.read_bytes()).decode("ascii")
    return (
        "@font-face{font-family:'Noto Naskh Arabic';font-style:normal;font-weight:400;"
        f"src:url(data:font/ttf;base64,{regular_uri}) format('truetype');}}"
        "@font-face{font-family:'Noto Naskh Arabic';font-style:normal;font-weight:700;"
        f"src:url(data:font/ttf;base64,{bold_uri}) format('truetype');}}"
    )


def rtl_css(language: str) -> str:
    """Right-to-left rules for Arabic. Numbers, amounts, dates, and ids stay left-to-right."""
    if language != "ar":
        return ""
    family = (
        '"Noto Naskh Arabic", Tahoma, "Segoe UI", sans-serif'
        if arabic_fonts_ready()
        else 'Tahoma, "Noto Naskh Arabic", "Segoe UI", sans-serif'
    )
    return f"""
        [data-testid="stApp"]:has(.rtl-on),
        [data-testid="stApp"]:has(.rtl-on) [data-testid="stSidebar"],
        [data-testid="stApp"]:has(.rtl-on) [data-testid="stMain"],
        [data-testid="stApp"]:has(.rtl-on) [data-testid="stAppViewContainer"] {{
          direction: rtl;
          font-family: {family};
        }}
        [data-testid="stApp"]:has(.rtl-on) [data-testid="stSidebarHeader"] {{
          right: auto !important; left: 8px !important;
        }}
        [data-testid="stApp"]:has(.rtl-on) .side-head {{ padding: 8px 12px 0 44px; }}
        [data-testid="stApp"]:has(.rtl-on) .app-footer {{ right: auto; left: 16px; }}
        [data-testid="stApp"]:has(.rtl-on) .page-title,
        [data-testid="stApp"]:has(.rtl-on) .page-sub,
        [data-testid="stApp"]:has(.rtl-on) .card-title,
        [data-testid="stApp"]:has(.rtl-on) .kpi-label,
        [data-testid="stApp"]:has(.rtl-on) .bar-name,
        [data-testid="stApp"]:has(.rtl-on) .pct th {{ text-align: start; }}
        [data-testid="stApp"]:has(.rtl-on) .ltr,
        [data-testid="stApp"]:has(.rtl-on) .mono,
        [data-testid="stApp"]:has(.rtl-on) .kpi-value,
        [data-testid="stApp"]:has(.rtl-on) .q-score,
        [data-testid="stApp"]:has(.rtl-on) .bar-count,
        [data-testid="stApp"]:has(.rtl-on) .fraud-score-value,
        [data-testid="stApp"]:has(.rtl-on) .pill.mono,
        [data-testid="stApp"]:has(.rtl-on) [data-testid="stNumberInput"] input,
        [data-testid="stApp"]:has(.rtl-on) [data-testid="stDateInput"] input,
        [data-testid="stApp"]:has(.rtl-on) [data-testid="stTimeInput"] input,
        [data-testid="stApp"]:has(.rtl-on) [data-testid="stDataFrame"],
        [data-testid="stApp"]:has(.rtl-on) [data-testid="stPlotlyChart"],
        [data-testid="stApp"]:has(.rtl-on) [data-testid="stVegaLiteChart"],
        [data-testid="stApp"]:has(.rtl-on) pre,
        [data-testid="stApp"]:has(.rtl-on) code {{
          direction: ltr;
          unicode-bidi: isolate;
        }}
    """


def inject_css() -> None:
    language = ui_language()
    extra = rtl_css(language)
    if language == "ar":
        extra += font_face_css()
    st.markdown(
        home_screen_icons()
        + """
        <style>
        [data-testid="stAppViewContainer"],
        [data-testid="stSidebar"],
        [data-testid="stHeader"] {
          font-family: system-ui, "Segoe UI", Roboto, Ubuntu, sans-serif;
        }
        [data-testid="stDecoration"],
        #MainMenu,
        [data-testid="stMainMenu"],
        [data-testid="stStatusWidget"],
        [data-testid="stToolbarActions"] { display: none !important; }
        [data-testid="stHeader"],
        [data-testid="stToolbar"] {
          background: transparent !important; height: 0 !important; min-height: 0 !important;
          overflow: visible !important; pointer-events: none; border: none !important;
        }
        [data-testid="stMain"] .block-container,
        [data-testid="stMainBlockContainer"] {
          padding-top: 1.5rem; padding-bottom: 3.4rem;
          padding-left: 1.25rem; padding-right: 1.25rem;
        }
        [data-testid="stAppViewContainer"]:has([data-collapsed="true"]) [data-testid="stMainBlockContainer"] {
          padding-left: 3.5rem;
        }
        [data-testid="stMain"] [data-testid="stHorizontalBlock"] { gap: 16px; }
        [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: 16px; }
        [data-testid="stSidebar"] { border-inline-end: 1px solid #243049; }
        [data-testid="stLogoSpacer"] { display: none !important; }
        [data-testid="stSidebarHeader"] {
          position: absolute !important; top: 14px; right: 8px; z-index: 5;
          width: auto !important; height: auto !important; min-height: 0 !important;
          margin: 0 !important; padding: 0 !important;
        }
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stExpandSidebarButton"] { visibility: visible !important; }
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stExpandSidebarButton"] {
          width: 32px !important; height: 32px !important; min-height: 32px !important;
          padding: 0 !important; display: inline-flex !important;
          align-items: center; justify-content: center !important;
          border-radius: 8px; background: transparent; color: transparent !important;
        }
        [data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
        [data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] { display: none !important; }
        [data-testid="stSidebarCollapseButton"] button::before,
        [data-testid="stSidebarCollapseButton"] button::after,
        [data-testid="stExpandSidebarButton"]::before,
        [data-testid="stExpandSidebarButton"]::after {
          content: ""; width: 7px; height: 7px; box-sizing: border-box; flex: 0 0 auto;
          border-bottom: 2px solid #94A3B8; border-left: 2px solid #94A3B8; transform: rotate(45deg);
        }
        [data-testid="stSidebarCollapseButton"] button::after { margin-left: -3px; }
        [data-testid="stExpandSidebarButton"]::before,
        [data-testid="stExpandSidebarButton"]::after {
          border-left: none; border-bottom: none; border-top: 2px solid #94A3B8; border-right: 2px solid #94A3B8;
        }
        [data-testid="stExpandSidebarButton"]::after { margin-left: -3px; }
        [data-testid="stExpandSidebarButton"] {
          pointer-events: auto; position: fixed !important; top: 12px; left: 10px; z-index: 100000;
          background: #111A2E !important; border: 1px solid #243049 !important;
        }
        [data-testid="stSidebarCollapseButton"] button:hover { background: #111A2E !important; }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 4px; }
        [data-testid="stSidebar"] [data-testid="stElementToolbar"] { display: none !important; }
        [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stPageLink"]) {
          margin: 0 !important; padding: 0 !important;
        }
        .side-head { display: flex; align-items: center; gap: 10px; padding: 8px 44px 0 12px; }
        .side-gap { height: 10px; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:has(.side-head) {
          margin: 0 !important;
        }
        [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.side-head),
        [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.side-head) [data-testid="stMarkdown"],
        [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.side-head) [data-testid="stMarkdown"] > div {
          height: auto !important; min-height: fit-content !important; flex: 0 0 auto !important;
        }
        .side-logo { width: 42px; height: 42px; flex: 0 0 42px; display: block; }
        .side-brand { font-size: 1.02rem; font-weight: 700; color: #E2E8F0; line-height: 1.15; }
        .side-sub { color: #64748B; font-size: 0.75rem; margin-top: 2px; }
        [data-testid="stSidebar"] [data-testid="stPageLink"] { width: 100%; }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {
          display: flex !important; align-items: center; justify-content: flex-start;
          gap: 10px; box-sizing: border-box; width: 100%; min-height: 44px;
          padding: 0 12px !important; margin: 0 !important;
          border: 1px solid transparent; border-radius: 12px;
          background: transparent; color: #E2E8F0 !important;
          font-weight: 600; font-size: 0.92rem; line-height: 1.2; text-align: start;
          text-decoration: none !important;
        }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]::before {
          content: ""; width: 42px; height: 20px; flex: 0 0 42px;
          background-position: center; background-repeat: no-repeat; background-size: 20px 20px;
        }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] > span { flex: 1 1 auto; text-align: start; }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p { margin: 0; color: inherit !important; text-align: start; }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {
          background: #111A2E; color: #E2E8F0 !important;
        }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] {
          background: #134E4A; color: #5EEAD4 !important; border-color: #14B8A6;
        }
        .table-scroll { overflow-x: auto; max-width: 100%; }
        [data-testid="stDataFrame"] { overflow-x: auto; }
        .app-footer { position: fixed; right: 16px; bottom: 8px; z-index: 20;
                      color: #64748B; font-size: 0.75rem; pointer-events: none; }
        .field-error { color: #F87171; font-size: 0.82rem; margin: 2px 0 6px; }
        .offline-card { margin-top: 22px; background: #111A2E; border: 1px solid #243049;
                        border-radius: 12px; padding: 16px 16px; color: #94A3B8;
                        font-size: 0.82rem; line-height: 1.5; }
        .offline-card strong { display: block; color: #E2E8F0; margin-bottom: 4px; }
        .page-head { display: flex; align-items: center; justify-content: space-between;
                     gap: 12px; min-height: 64px; }
        .page-head-text { flex: 1 1 auto; min-width: min-content; }
        .page-title { font-size: 26px; font-weight: 700; color: #E2E8F0; line-height: 1.15; white-space: nowrap; }
        .page-sub { color: #94A3B8; font-size: 0.92rem; margin-top: 4px; white-space: nowrap; }
        .pills { display: flex; gap: 8px; justify-content: flex-end; flex-wrap: nowrap;
                 align-items: center; flex: 0 0 auto; }
        .pill { background: #111A2E; color: #E2E8F0; border: 1px solid #243049;
                border-radius: 999px; padding: 4px 8px; font-size: 0.7rem; font-weight: 700;
                white-space: nowrap; }
        .pill.synth { background: #3F2E12; color: #FBBF24; border-color: #92400E; }
        .pill.mono, .mono { font-family: ui-monospace, "Cascadia Mono", "Segoe UI Mono", monospace; }
        .card-title { font-size: 1.05rem; font-weight: 700; color: #E2E8F0; margin: 0 0 12px; }
        .kpi-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 16px; }
        .kpi { background: #111A2E; border: 1px solid #1E293B; border-radius: 14px; padding: 18px 16px; }
        .kpi-label { color: #94A3B8; font-size: 0.78rem; }
        .kpi-value { font-size: 1.65rem; font-weight: 700; line-height: 1.15; margin: 8px 0 6px; }
        .kpi-sub { color: #64748B; font-size: 0.75rem; }
        .scenario { background: #111A2E; border: 1px solid #1E293B; border-radius: 14px;
                    padding: 20px 22px; margin-top: 16px; }
        .bar-row { display: grid; grid-template-columns: 168px 1fr 78px; gap: 12px;
                   align-items: center; margin: 12px 0; }
        .bar-name { color: #E2E8F0; font-size: 0.88rem; }
        .bar-track { background: #0B1220; border: 1px solid #243049; border-radius: 999px; height: 10px; }
        .bar-fill { height: 100%; border-radius: 999px; background: #14B8A6; }
        .bar-fill.weak { background: #FBBF24; }
        .bar-count { color: #94A3B8; text-align: right; font-size: 0.8rem;
                     font-family: ui-monospace, "Cascadia Mono", "Segoe UI Mono", monospace; }
        .profile-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 12px; }
        .fact { background: #0B1220; border: 1px solid #243049; border-radius: 10px; padding: 10px 12px; }
        .fact span { display: block; color: #64748B; font-size: 0.72rem; }
        .fact strong { color: #E2E8F0; font-size: 0.98rem; }
        .tone-strip { height: 4px; border-radius: 4px; margin-bottom: 14px; }
        .decision-word { font-size: 1.85rem; font-weight: 800; letter-spacing: 0.04em; line-height: 1;
                        white-space: nowrap; }
        .decision-mean { color: #94A3B8; margin-top: 6px; font-size: 0.92rem; }
        .fraud-score-label { color: #94A3B8; font-size: 0.78rem; }
        .fraud-score-value { font-family: ui-monospace, "Cascadia Mono", "Segoe UI Mono", monospace;
                             font-size: 1.55rem; color: #E2E8F0; font-weight: 700; }
        .gauge-note { color: #64748B; font-size: 0.75rem; margin-top: 4px; }
        .track { position: relative; display: flex; height: 12px; border-radius: 999px;
                 overflow: hidden; background: #0B1220; border: 1px solid #243049; }
        .seg-ok { background: #34D399; height: 100%; }
        .seg-mid { background: #FBBF24; height: 100%; }
        .seg-bad { background: #F87171; height: 100%; }
        .needle { position: absolute; top: -3px; width: 3px; height: 18px; background: #F8FAFC;
                  border-radius: 2px; }
        .tick-row { position: relative; height: 32px; margin-top: 6px; color: #64748B; font-size: 0.72rem; }
        .tick-row .end { position: absolute; top: 0; }
        .tick-row .mark { position: absolute; top: 0; transform: translateX(-50%); white-space: nowrap; color: #94A3B8; }
        .chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 8px; }
        .chip { border-radius: 999px; padding: 5px 10px; font-size: 0.8rem; line-height: 1.35; }
        .chip.amber { background: #3F2E12; color: #FBBF24; border: 1px solid #92400E; }
        .chip.grey { background: #1E293B; color: #CBD5E1; border: 1px solid #243049; }
        .why-line { color: #94A3B8; font-size: 0.86rem; line-height: 1.45; }
        .why-line strong { color: #E2E8F0; }
        .q-top { display: flex; justify-content: space-between; gap: 8px; align-items: baseline; }
        .q-payer { color: #E2E8F0; font-weight: 700; }
        .q-score { font-family: ui-monospace, "Cascadia Mono", "Segoe UI Mono", monospace;
                   color: #FBBF24; font-weight: 700; }
        .q-meta { color: #94A3B8; font-size: 0.82rem; margin: 4px 0 8px; }
        .prose { color: #94A3B8; line-height: 1.55; }
        .prose strong { color: #E2E8F0; }
        .pct { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
        .pct th { text-align: left; color: #64748B; font-weight: 700; font-size: 0.72rem;
                  letter-spacing: 0.04em; text-transform: uppercase;
                  border-bottom: 1px solid #243049; padding: 8px 10px; }
        .pct td { color: #E2E8F0; border-bottom: 1px solid #1E293B; padding: 8px 10px; }
        .pct th.num, .pct td.num { text-align: right;
                  font-family: ui-monospace, "Cascadia Mono", "Segoe UI Mono", monospace; }
        .burst-line { display: grid; grid-template-columns: 108px 88px 96px 92px 1fr; gap: 8px;
                      align-items: start; padding: 10px 0; border-bottom: 1px solid #1E293B; }
        .burst-alert { background: #3F2E12; color: #FBBF24; border: 1px solid #92400E;
                       border-radius: 10px; padding: 8px 12px; margin: 8px 0; font-weight: 700; }
        .notice { background: #111A2E; color: #E2E8F0; border: 1px solid #243049;
                  border-left: 4px solid #FBBF24; border-radius: 12px;
                  padding: 12px 16px; font-size: 0.92rem; line-height: 1.45; }
        .reason-list { display: flex; flex-direction: column; gap: 8px; margin: 4px 0 8px; }
        .reason-label { color: #E2E8F0; font-size: 0.82rem; line-height: 1.35; }
        .reason-track { margin-top: 4px; background: #0B1220; border: 1px solid #243049;
                        border-radius: 999px; height: 8px; }
        .reason-fill { height: 100%; border-radius: 999px; background: #14B8A6; }
        .tag-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 8px; }
        .origin-tag { display: inline-flex; align-items: center; border-radius: 999px;
                      padding: 3px 10px; font-size: 0.72rem; font-weight: 700; line-height: 1.3; }
        .origin-tag.model { background: #134E4A; color: #5EEAD4; border: 1px solid #14B8A6; }
        .origin-tag.rule { background: #3F2E12; color: #FBBF24; border: 1px solid #92400E; }
        .origin-tag.demo { background: #1E293B; color: #E2E8F0; border: 1px solid #64748B;
                           letter-spacing: 0.06em; }
        .flow { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
        .flow-step { background: #0B1220; border: 1px solid #243049; border-radius: 999px;
                     padding: 8px 14px; color: #E2E8F0; font-weight: 700; font-size: 0.88rem; }
        .flow-arrow { color: #14B8A6; font-weight: 700; }
        .activity-row { display: grid; grid-template-columns: 92px minmax(0, 1fr) 150px 72px 148px;
                        gap: 12px; align-items: center; padding: 10px 0;
                        border-bottom: 1px solid #1E293B; color: #E2E8F0; font-size: 0.88rem; }
        .activity-row span:last-child { color: #94A3B8; text-align: right; }
        [data-testid="stHorizontalBlock"]:has(.queue-card) { align-items: stretch; }
        [data-testid="stColumn"]:has(.queue-card) { align-self: stretch; display: flex; flex-direction: column; }
        [data-testid="stColumn"]:has(.queue-card) > [data-testid="stVerticalBlock"] {
          flex: 1 1 auto; display: flex; flex-direction: column;
        }
        [data-testid="stLayoutWrapper"]:has(.queue-card) {
          flex: 1 1 auto !important; height: 100% !important;
          display: flex !important; flex-direction: column !important;
        }
        [data-testid="stLayoutWrapper"]:has(.queue-card) > [data-testid="stVerticalBlock"] {
          flex: 1 1 auto !important; display: flex !important; flex-direction: column !important;
        }
        [data-testid="stElementContainer"]:has(.queue-actions) { margin-top: auto !important; }
        .rule-hot { color: #FBBF24; font-weight: 700; }
        .rule-quiet { color: #94A3B8; }
        [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] {
          display: flex; flex-wrap: nowrap; background: #0B1220; border: 1px solid #243049;
          border-radius: 12px; padding: 4px; gap: 4px; width: 100%;
        }
        [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] > * {
          flex: 1 1 auto; min-width: max-content;
        }
        [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label,
        [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] p {
          white-space: nowrap; word-break: keep-all; overflow-wrap: normal;
        }
        [data-testid="stMain"] [data-testid="stRadio"] label:has(input:checked) {
          background: #14B8A6; border-radius: 8px;
        }
        [data-testid="stMain"] [data-testid="stRadio"] label:has(input:checked) p { color: #0B1220; font-weight: 700; }
        [data-testid="stMain"] button[data-testid="stBaseButton-primary"],
        [data-testid="stMain"] button[data-testid="stBaseButton-secondary"] {
          min-height: 44px;
        }
        [data-testid="stMain"] button[data-testid="stBaseButton-primary"] {
          background: #14B8A6; color: #0B1220; font-weight: 700; border: none;
        }
        [data-testid="stLayoutWrapper"]:has(.queue-card) [data-testid="stHorizontalBlock"]:not(:has(.queue-card)) {
          width: 100% !important; align-self: stretch !important;
        }
        [data-testid="stLayoutWrapper"]:has(.queue-card) [data-testid="stHorizontalBlock"]:not(:has(.queue-card)) > [data-testid="stColumn"] {
          flex: 1 1 0% !important; width: 0 !important; min-width: 0 !important;
        }
        [data-testid="stLayoutWrapper"]:has(.queue-card) button {
          width: 100% !important; min-width: 0 !important;
        }
        [data-testid="stLayoutWrapper"]:has(.queue-card) button p {
          overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        }
        [data-testid="stSidebar"] button { text-align: start; justify-content: flex-start; }
        [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
          background: transparent; border: 1px solid transparent; color: #E2E8F0;
        }
        [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
          background: #134E4A; color: #5EEAD4; border: 1px solid #14B8A6; min-height: 0;
        }
        [data-testid="stMain"] [data-testid="column"]:has(.slot-fraud) button {
          background: #3F1515; color: #FECACA; border: 1px solid #F87171;
        }
        [data-testid="stMain"] [data-testid="column"]:has(.slot-legit) button {
          background: #064E3B; color: #A7F3D0; border: 1px solid #34D399;
        }
        [data-testid="stMain"] [data-testid="column"]:has(.slot-escalate) button {
          background: #1E293B; color: #CBD5E1; border: 1px solid #243049;
        }
        .qr-reject { background: #3F1515; border: 1px solid #F87171; border-radius: 14px;
                     padding: 16px 18px; color: #FECACA; }
        .qr-reject-row { display: flex; align-items: center; gap: 14px; }
        .qr-reject strong { display: block; color: #F87171; font-size: 1.35rem; margin-bottom: 4px; }
        .qr-reject-note { color: #FECACA; margin-top: 6px; font-size: 0.88rem; }
        [data-testid="stMain"] [data-testid="stVerticalBlock"]:has(.pay-wrap) {
          max-width: 440px; margin-left: auto; margin-right: auto;
        }
        .pay-result { min-height: 70vh; display: flex; flex-direction: column; align-items: center;
                      justify-content: center; text-align: center; border-radius: 16px; padding: 32px 20px; }
        .pay-result strong { font-size: 2rem; line-height: 1.2; display: block; margin-bottom: 12px; }
        .pay-result p { font-size: 1.05rem; line-height: 1.45; margin: 0; max-width: 28rem; }
        .pay-result.approve { background: #064E3B; color: #A7F3D0; }
        .pay-result.review { background: #3F2E12; color: #FBBF24; }
        .pay-result.block, .pay-result.rejected { background: #3F1515; color: #FECACA; }
        [data-testid="stFileUploader"] { width: 100%; }
        [data-testid="stFileUploader"] button { min-height: 48px; width: 100%; }
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stDateInput"] input,
        [data-baseweb="select"] > div {
          background-color: #0B1220;
          border-color: #1E293B;
          color: #E2E8F0;
        }
        @media (max-width: 1280px) {
          [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .queue-card) {
            flex-wrap: wrap !important;
          }
          [data-testid="stMain"] [data-testid="stColumn"]:has(.queue-card) {
            flex: 1 1 100% !important; width: 100% !important;
            min-width: 100% !important; max-width: 100% !important;
          }
        }
        @media (max-width: 1100px) {
          .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        }
        @media (max-width: 767px) {
          html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            overflow-x: hidden !important; max-width: 100%;
          }
          [data-testid="stMain"], [data-testid="stMain"] p, [data-testid="stMain"] label,
          [data-testid="stMain"] button, [data-testid="stMain"] input, [data-testid="stMain"] textarea {
            font-size: 16px;
          }
          [data-testid="stMain"] .block-container, [data-testid="stMainBlockContainer"] {
            padding-left: 0.75rem; padding-right: 0.75rem; max-width: 100%;
          }
          .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
          .profile-grid, .bar-row, .activity-row { grid-template-columns: 1fr; }
          .page-head { flex-wrap: wrap; align-items: flex-start; }
          .page-title, .page-sub { white-space: normal; }
          .pills { justify-content: flex-start; flex-wrap: wrap; }
          [data-testid="stMain"] [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important; flex-direction: column !important;
          }
          [data-testid="stMain"] [data-testid="column"],
          [data-testid="stMain"] [data-testid="stColumn"] {
            width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important; max-width: 100% !important;
          }
          [data-testid="stMain"] button {
            width: 100% !important; min-height: 48px !important;
          }
          [data-testid="stDataFrame"], .table-scroll, .pct {
            display: block; overflow-x: auto; max-width: 100%;
          }
          [data-testid="stSidebar"] {
            position: fixed !important; z-index: 999990; height: 100% !important;
            max-width: min(300px, 88vw);
          }
          [data-testid="stExpandSidebarButton"] {
            width: 48px !important; height: 48px !important; min-height: 48px !important;
          }
          [data-testid="stExpandSidebarButton"]::before {
            width: 18px; height: 2px; border: none; transform: none; background: #E2E8F0;
            box-shadow: 0 6px 0 #E2E8F0, 0 -6px 0 #E2E8F0;
          }
          [data-testid="stExpandSidebarButton"]::after { display: none; }
          [data-testid="stMain"] [data-testid="stVerticalBlock"]:has(.pay-wrap) {
            max-width: 440px; margin-left: auto; margin-right: auto;
          }
        }
        """
        + extra
        + """
        </style>
        """,
        unsafe_allow_html=True,
    )


def is_demo_case(item: dict) -> bool:
    """A burst-demo payment stores a demo flag on the logged payment."""
    payment = item.get("payment") or {}
    return bool(payment.get("demo"))


def review_origin(item: dict) -> tuple[str, str]:
    """Why a case is in review: the model, or the rule that overrode an approve."""
    model = str(item.get("model_decision") or "")
    names = [
        str(rule.get("name"))
        for rule in (item.get("rules_fired") or [])
        if isinstance(rule, dict) and rule.get("name")
    ]
    if model == "approve" and names:
        return "rule", t("origin.rule", names=", ".join(names))
    return "model", t("origin.model")


def decision_label(name: str) -> str:
    label = t(f"decision.{name}")
    return name if label == f"decision.{name}" else label


def scenario_name(key: str) -> str:
    label = t(f"scenario.{key}")
    if label == f"scenario.{key}":
        return SCENARIO_LABELS.get(key, key)
    return label


LEGACY_PAYER = {"Type a payer id": "typed"}
LEGACY_DEVICE = {"Usual": "usual", "New": "new", "Missing": "missing"}
LEGACY_LOCATION = {"Home": "home", "Other wilaya": "other", "Missing": "missing"}
LEGACY_QR_SOURCE = {"Just generated": "generated", "Upload an image": "upload"}


def migrate_choice(key: str, mapping: dict[str, str]) -> None:
    """Map an older widget value onto the current code, once."""
    current = st.session_state.get(key)
    if isinstance(current, str) and current in mapping:
        st.session_state[key] = mapping[current]


def location_mode(choice: str) -> str:
    """Map a settings-safe location code to the scorer's location choice."""
    return {"home": "home wilaya", "other": "other wilaya"}.get(choice, "missing")


def qr_was_altered(reason: str) -> bool:
    return reason == "signature mismatch (QR altered)"


def qr_reason_text(reason: str) -> str:
    key = {
        "malformed": "qr.reason.malformed",
        "signature mismatch (QR altered)": "qr.reason.tampered",
        "unknown merchant": "qr.reason.unknown",
        "expired": "qr.reason.expired",
    }.get(reason)
    return t(key) if key else reason


def visible_reviews(show_demo: bool = True) -> list[dict]:
    from src.db import get_review_queue

    queue = get_review_queue()
    if show_demo:
        return queue
    return [item for item in queue if not is_demo_case(item)]


def payment_clocks() -> dict[str, str]:
    """Payment timestamps already stored on each logged decision."""
    import sqlite3

    path = config.APP_DB
    if not path.is_file():
        return {}
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT transaction_id, json_extract(payment_json, '$.timestamp') FROM decisions"
        ).fetchall()
    finally:
        conn.close()
    return {str(tid): "" if stamp is None else str(stamp) for tid, stamp in rows}


def _png_uri(path: Path) -> str:
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return "data:image/png;base64," + encoded


def home_screen_icons() -> str:
    """Favicon links for Add to Home screen. The pictures stay on this laptop."""
    small = _png_uri(ASSETS / "icon-192.png")
    large = _png_uri(ASSETS / "icon-512.png") or small
    if not small:
        return ""
    return (
        f'<link rel="icon" type="image/png" sizes="192x192" href="{small}"/>'
        f'<link rel="icon" type="image/png" sizes="512x512" href="{large}"/>'
        f'<link rel="apple-touch-icon" sizes="192x192" href="{small}"/>'
    )


def configure_page(title_key: str) -> None:
    """First Streamlit call on a page: title, wide layout, local favicon."""
    ensure_settings()
    st.set_page_config(
        page_title=f"{t(title_key)} · {t('app.name')}",
        page_icon=str(PAGE_ICON if PAGE_ICON.is_file() else FAVICON),
        layout="wide",
        initial_sidebar_state="auto",
    )


def guard(page) -> None:
    """Run a page and keep a Python traceback off the screen."""
    try:
        page()
    except FileNotFoundError:
        inject_css()
        st.error(t("app.model_missing"))
    except Exception:
        inject_css()
        st.error(t("app.page_failed"))


def ltr_run(text: str) -> str:
    """Keep a number, amount, date, or id in order inside Arabic text."""
    if ui_language() != "ar" or not text:
        return text
    return f"\u2066{text}\u2069"


def money(value: float) -> str:
    text = f"{float(value):,.2f}"
    if current_settings().get("amount_format") == "space":
        text = text.replace(",", " ").replace(".", ",")
    return ltr_run(f"{text} DZD")


def score_text(value: float) -> str:
    return ltr_run(f"{float(value):.4f}")


def _month_name(stamp: pd.Timestamp) -> str:
    return t(f"month.{int(stamp.month)}")


def format_day(value) -> str:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        return "—"
    fmt = current_settings().get("date_format", "day_mon")
    if fmt == "iso":
        shown = stamp.strftime("%Y-%m-%d")
    elif fmt == "dmy":
        shown = stamp.strftime("%d/%m/%Y")
    else:
        shown = f"{stamp.day} {_month_name(stamp)} {stamp.year}"
    return ltr_run(shown)


def format_when(value, seconds: bool = False) -> str:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        return "—"
    clock = stamp.strftime("%H:%M:%S" if seconds else "%H:%M")
    fmt = current_settings().get("date_format", "day_mon")
    if fmt == "iso":
        shown = f"{stamp.strftime('%Y-%m-%d')} {clock}"
    elif fmt == "dmy":
        shown = f"{stamp.strftime('%d/%m/%Y')} {clock}"
    else:
        shown = f"{stamp.day} {_month_name(stamp)} {stamp.year}, {clock}"
    return ltr_run(shown)


_SVG_NS = "htt" + "p://www.w3.org/2000/svg"


def _svg_uri(filename: str) -> str:
    raw = (ASSETS / filename).read_text(encoding="utf-8")
    if "xmlns=" not in raw:
        raw = raw.replace("<svg ", f'<svg xmlns="{_SVG_NS}" ', 1)
    encoded = "".join(
        char if char.isalnum() or char in "-_.~" else f"%{ord(char):02X}" for char in raw
    )
    return "data:image/svg+xml," + encoded


def _page_href(script: str) -> str:
    if script == "Home.py":
        return ""
    stem = Path(script).stem
    prefix, _, rest = stem.partition("_")
    if prefix.isdigit() and rest:
        stem = rest
    return stem


def _sidebar(page_id: str) -> None:
    show_demo = bool(st.session_state.get("show_demo_cases", True))
    open_reviews = len(visible_reviews(show_demo))
    rules = []
    for key, _label, icon_file, script in NAV:
        href = _page_href(script)
        uri = _svg_uri(icon_file)
        rules.append(
            f'[data-testid="stSidebar"] a[href="{href}"]::before '
            f'{{ background-image: url("{uri}"); }}'
        )
        if key == page_id:
            rules.append(
                f'[data-testid="stSidebar"] a[href="{href}"] '
                "{ background: #134E4A; color: #5EEAD4 !important; border-color: #14B8A6; }"
            )
    settings_href = "Settings"
    settings_uri = _svg_uri("nav_settings.svg")
    rules.append(
        f'[data-testid="stSidebar"] a[href="{settings_href}"]::before '
        f'{{ background-image: url("{settings_uri}"); }}'
    )
    if page_id == "settings":
        rules.append(
            f'[data-testid="stSidebar"] a[href="{settings_href}"] '
            "{ background: #134E4A; color: #5EEAD4 !important; border-color: #14B8A6; }"
        )
    if open_reviews:
        rules.append(
            '[data-testid="stSidebar"] a[href="Analyst_queue"]::after {'
            f'content: "{int(open_reviews)}"; margin-inline-start: auto; display: inline-flex; '
            "align-items: center; justify-content: center; min-width: 22px; height: 22px; "
            "padding: 0 8px; border-radius: 999px; background: #3F2E12; color: #FBBF24; "
            "font-weight: 700; font-size: 0.75rem; }"
        )
    with st.sidebar:
        logo = _svg_uri("logo.svg")
        st.markdown(
            f"<style>{''.join(rules)}</style>"
            f'<div class="side-head{" rtl-on" if ui_language() == "ar" else ""}">'
            f'<img class="side-logo" alt="" src="{logo}"/>'
            f'<div><div class="side-brand">{escape(t("app.name"))}</div>'
            f'<div class="side-sub">{escape(t("app.sub"))}</div></div></div>'
            '<div class="side-gap"></div>',
            unsafe_allow_html=True,
        )
        for _key, label_key, _icon_file, script in NAV:
            st.page_link(script, label=t(label_key), width="stretch")
        st.markdown(
            '<div class="offline-card"><strong>'
            f'{escape(t("app.offline.title"))}</strong>'
            f'{escape(t("app.offline.local"))}<br>{escape(t("app.offline.calls"))}</div>',
            unsafe_allow_html=True,
        )
        st.page_link("pages/9_Settings.py", label=t("nav.settings"), width="stretch")


def explain_question() -> str:
    return t("explain.question")


def decision_context(record: dict) -> dict:
    """Score, decision, reasons, and rules for the assistant. No other files."""
    payment = record.get("payment") if isinstance(record.get("payment"), dict) else {}
    amount = record.get("amount_dzd", payment.get("amount_dzd", 0.0))
    try:
        amount_value = float(amount or 0.0)
    except (TypeError, ValueError):
        amount_value = 0.0
    try:
        score_value = float(record.get("score") or 0.0)
    except (TypeError, ValueError):
        score_value = 0.0
    return {
        "score": score_value,
        "decision": str(record.get("decision") or ""),
        "reasons": list(record.get("reasons") or []),
        "rules_fired": list(record.get("rules_fired") or []),
        "transaction_id": str(record.get("transaction_id") or payment.get("transaction_id") or ""),
        "payer_id": str(record.get("payer_id") or payment.get("payer_id") or ""),
        "amount_dzd": amount_value,
    }


def open_explanation(record: dict) -> None:
    """Open the Assistant with this decision and the explain question."""
    st.session_state["assistant_pending"] = {
        "question": explain_question(),
        "decision_context": decision_context(record),
    }
    st.switch_page("pages/8_Assistant.py")


def shell(page_id: str, title: str, subtitle: str) -> dict:
    """Sidebar, one-line page header, and the cached model runtime."""
    ensure_settings()
    inject_css()
    with st.spinner(t("app.loading")):
        bundle = runtime()
    _sidebar(page_id)
    st.markdown(
        f'<div class="page-head{" rtl-on" if ui_language() == "ar" else ""}">'
        '<div class="page-head-text">'
        f'<div class="page-title">{escape(title)}</div>'
        f'<div class="page-sub">{escape(subtitle)}</div>'
        "</div>"
        '<div class="pills">'
        f'<span class="pill synth">{escape(t("app.synthetic"))}</span>'
        f'<span class="pill mono">{escape(t("app.model_pill", version=bundle["version"]))}</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="app-footer">{escape(t("app.footer", version=bundle["version"]))}</div>',
        unsafe_allow_html=True,
    )
    return bundle


def section_title(title: str) -> None:
    st.markdown(f'<div class="card-title">{escape(title)}</div>', unsafe_allow_html=True)


def reason_bar_html(reasons: list) -> str:
    """Horizontal bars for SHAP contributions. Rule sentences stay as text."""
    parsed: list[tuple[str, float | None]] = []
    for item in reasons or []:
        text = reason_text(item).strip()
        if text:
            parsed.append((text, reason_contribution(item)))
    if not parsed:
        return ""
    magnitudes = [value for _, value in parsed if value is not None]
    scale = max(magnitudes) if magnitudes else 1.0
    rows = []
    for text, contribution in parsed:
        bar = ""
        if contribution is not None and scale > 0:
            width = max(8.0, min(100.0, 100.0 * contribution / scale))
            bar = (
                '<div class="reason-track">'
                f'<div class="reason-fill" style="width:{width:.1f}%"></div>'
                "</div>"
            )
        rows.append(
            '<div class="reason-item">'
            f'<div class="reason-label">{escape(text)}</div>'
            f"{bar}"
            "</div>"
        )
    return f'<div class="reason-list">{"".join(rows)}</div>'


def reason_bars(reasons: list) -> None:
    html = reason_bar_html(reasons)
    if not html:
        st.caption(t("app.no_reason"))
        return
    st.markdown(html, unsafe_allow_html=True)


def reason_chips(reasons: list, tone: str = "amber") -> None:
    if not reasons:
        st.caption(t("app.no_reason"))
        return
    chips = "".join(
        f'<span class="chip {tone}">{escape(reason_text(text))}</span>' for text in reasons
    )
    st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)


def score_gauge(score: float, review_threshold: float, block_threshold: float) -> None:
    """Zones on the 0.90–1.00 window. Cutoffs come from the saved thresholds."""
    score_c = min(1.0, max(0.0, float(score)))
    review_c = min(1.0, max(0.0, float(review_threshold)))
    block_c = min(1.0, max(review_c, float(block_threshold)))
    window = 0.90
    span = 1.0 - window

    def _zoom(value: float) -> float:
        return min(100.0, max(0.0, (value - window) / span * 100))

    marker = 0.0 if score_c < window else _zoom(score_c)
    note = t("gauge.low") if score_c < window else ""
    st.markdown(
        '<div class="track">'
        f'<div class="seg-ok" style="width:{_zoom(review_c):.2f}%"></div>'
        f'<div class="seg-mid" style="width:{max(0.0, _zoom(block_c) - _zoom(review_c)):.2f}%"></div>'
        f'<div class="seg-bad" style="width:{max(0.0, 100 - _zoom(block_c)):.2f}%"></div>'
        f'<div class="needle" style="left:{marker:.2f}%"></div>'
        "</div>"
        '<div class="tick-row">'
        '<span class="end" style="left:0">0.90</span>'
        f'<span class="mark" style="left:{_zoom(review_c):.2f}%">{escape(t("gauge.review", value=f"{review_c:.3f}"))}</span>'
        f'<span class="mark" style="left:{_zoom(block_c):.2f}%">{escape(t("gauge.block", value=f"{block_c:.3f}"))}</span>'
        '<span class="end" style="right:0">1.00</span>'
        "</div>"
        + (f'<div class="gauge-note">{escape(note)}</div>' if note else ""),
        unsafe_allow_html=True,
    )


def show_decision(result: dict) -> None:
    decision = str(result["decision"])
    model_decision = str(result["model_decision"])
    color = DECISION_COLOR.get(decision, "#94A3B8")
    meaning = t(f"decision.{decision}.mean")
    if meaning == f"decision.{decision}.mean":
        meaning = DECISION_MEANING.get(decision, "")
    rules = result["rules_fired"] or []
    rule_names = ", ".join(str(rule["name"]) for rule in rules) if rules else t("app.none")
    word = t(f"decision.{decision}.word")
    if word == f"decision.{decision}.word":
        word = decision.upper()
    with st.container(border=True):
        st.markdown(
            f'<span class="tone-{escape(decision)}"></span>'
            f'<div class="tone-strip" style="background:{color}"></div>',
            unsafe_allow_html=True,
        )
        left, middle, right = st.columns([1.15, 1.35, 1.2], vertical_alignment="center")
        with left:
            icon_col, word_col = st.columns([0.35, 0.65], vertical_alignment="center")
            with icon_col:
                st.image(str(icon_path(decision)), width=56)
            with word_col:
                st.markdown(
                    f'<div class="decision-word" style="color:{color}">{escape(word)}</div>'
                    f'<div class="decision-mean">{escape(meaning)}</div>',
                    unsafe_allow_html=True,
                )
        with middle:
            st.markdown(
                f'<div class="fraud-score-label">{escape(t("card.score"))}</div>'
                f'<div class="fraud-score-value">{score_text(result["score"])}</div>',
                unsafe_allow_html=True,
            )
            used = result["thresholds_used"]
            score_gauge(result["score"], used["review_threshold"], used["block_threshold"])
            latency = result.get("latency_ms")
            if latency is not None:
                st.markdown(
                    f'<div class="gauge-note">{escape(t("card.scored_in", ms=f"{float(latency):.0f}"))}</div>',
                    unsafe_allow_html=True,
                )
        with right:
            st.markdown(
                f'<div class="fraud-score-label">{escape(t("card.why"))}</div>',
                unsafe_allow_html=True,
            )
            reason_bars(result["reasons"])
            st.markdown(
                '<div class="why-line">'
                f'<strong>{escape(t("card.rules"))}</strong> {escape(rule_names)}'
                f' · <strong>{escape(t("card.model"))}</strong> {escape(decision_label(model_decision))}'
                f' · <strong>{escape(t("card.final"))}</strong> {escape(decision_label(decision))}'
                "</div>",
                unsafe_allow_html=True,
            )


@st.cache_resource
def evaluation() -> dict:
    """Saved test reports. Read only; nothing is rescored."""
    final = config.PROJECT_ROOT / "models" / "test_metrics_final.json"
    fallback = config.PROJECT_ROOT / "models" / "test_metrics_v2.json"
    current = json.loads((final if final.is_file() else fallback).read_text(encoding="utf-8"))
    previous = json.loads((config.PROJECT_ROOT / "models" / "test_metrics_v1.json").read_text(encoding="utf-8"))
    current["v1_pr_auc"] = float(previous["model_alone"]["pr_auc"])
    return current


@st.cache_resource
def test_curve() -> dict:
    """Saved test precision-recall curve. Read only; nothing is rescored."""
    path = config.PROJECT_ROOT / "models" / "test_curve_v2.json"
    return json.loads(path.read_text(encoding="utf-8"))


def payer_snapshot(bundle: dict, payer_id: str, before: pd.Timestamp) -> dict:
    """Past-only profile for the payer card. Does not score the payment."""
    empty = pd.DataFrame(columns=["date", "amount", "merchant", "category"])
    indexes = bundle["payer_index"].get(payer_id, [])
    if not indexes:
        return {
            "known": False,
            "home": None,
            "median_amount": None,
            "usual_device": None,
            "n_payments": 0,
            "n_shops": 0,
            "recent": empty,
        }
    past = bundle["raw"].iloc[indexes]
    past = past.loc[past["timestamp"] < before]
    if past.empty:
        return {
            "known": True,
            "home": payer_home(bundle, payer_id),
            "median_amount": None,
            "usual_device": None,
            "n_payments": 0,
            "n_shops": 0,
            "recent": empty,
        }
    devices = [device for device in past["device_id"].tolist() if isinstance(device, str) and device]
    os_values = past["device_os"].tolist() if "device_os" in past.columns else []
    systems = [system for system in os_values if isinstance(system, str) and system]
    usual = Counter(devices).most_common(1)[0][0] if devices else "missing"
    if systems and devices:
        usual = f"{usual} · {Counter(systems).most_common(1)[0][0]}"
    recent = past.sort_values("timestamp").tail(10).iloc[::-1]
    table = pd.DataFrame(
        {
            "date": [format_when(stamp) for stamp in recent["timestamp"]],
            "amount": [money(value) for value in recent["amount_dzd"]],
            "merchant": recent["merchant_id"].astype(str).tolist(),
            "category": recent["merchant_category"].astype(str).tolist(),
        }
    )
    return {
        "known": True,
        "home": payer_home(bundle, payer_id),
        "median_amount": float(past["amount_dzd"].median()),
        "usual_device": usual,
        "n_payments": int(len(past)),
        "n_shops": int(past["merchant_id"].nunique()),
        "recent": table,
    }


def page_header(title: str, icon_name: str) -> None:
    icon_col, title_col = st.columns([1, 12])
    with icon_col:
        st.image(str(icon_path(icon_name)), width=48)
    with title_col:
        st.header(title)


def synthetic_banner() -> None:
    st.markdown(
        '<div style="background:#fff3cd;color:#6b5200;padding:12px 16px;'
        'border-radius:8px;font-weight:700;margin-bottom:12px;">'
        f"{escape(t('app.synthetic_banner'))}"
        "</div>",
        unsafe_allow_html=True,
    )


def decision_badge(decision: str) -> None:
    color = DECISION_COLOR.get(decision, "#333333")
    icon_col, text_col = st.columns([1, 8])
    with icon_col:
        st.image(str(icon_path(decision)), width=72)
    with text_col:
        st.markdown(
            f'<div style="background:{color};color:#ffffff;padding:18px 20px;'
            f'border-radius:10px;font-size:32px;font-weight:700;">'
            f"{decision.upper()}</div>",
            unsafe_allow_html=True,
        )


def simulated_tag() -> None:
    st.markdown(
        f'<span class="pill synth">{escape(t("app.simulated"))}</span>',
        unsafe_allow_html=True,
    )


def _indexes(raw: pd.DataFrame) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    payer_index: dict[str, list[int]] = {}
    merchant_index: dict[str, list[int]] = {}
    for i, (payer_id, merchant_id) in enumerate(zip(raw["payer_id"], raw["merchant_id"])):
        payer_index.setdefault(payer_id, []).append(i)
        merchant_index.setdefault(merchant_id, []).append(i)
    return payer_index, merchant_index


@st.cache_resource
def runtime() -> dict:
    """Load the saved model, thresholds, rules, and payment history once."""
    model, preprocess = load_model()
    _load_artifacts()
    version = config.MODEL_VERSION_TXT.read_text(encoding="utf-8").strip()
    raw = pd.read_csv(
        config.RAW_TRANSACTIONS_CSV,
        parse_dates=["timestamp", "merchant_registration_date"],
    )
    raw["day"] = _day_index(raw["timestamp"])
    raw = raw.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    payer_index, merchant_index = _indexes(raw)
    if payer_index:
        default_payer = max(payer_index, key=lambda pid: len(payer_index[pid]))
        usual_merchants = Counter(
            raw.iloc[payer_index[default_payer]]["merchant_id"].astype(str)
        )
        default_merchant = usual_merchants.most_common(1)[0][0]
    else:
        default_payer = ""
        default_merchant = ""
    return {
        "model": model,
        "preprocess": preprocess,
        "version": version,
        "thresholds": json.loads(config.THRESHOLDS_JSON.read_text(encoding="utf-8")),
        "severities": load_rule_severities(),
        "raw": raw,
        "payer_index": payer_index,
        "merchant_index": merchant_index,
        "last_ts": raw["timestamp"].max(),
        "payers": sorted(payer_index),
        "merchants": sorted(merchant_index),
        "default_payer": default_payer,
        "default_merchant": default_merchant,
        "wilayas": sorted(WILAYA_CENTROIDS),
    }


def history_before(bundle: dict, payer_id: str, merchant_id: str, when: pd.Timestamp) -> pd.DataFrame:
    """Earlier payments for this payer or merchant.

    ``score_payment`` only reads those rows, so the score matches passing
    the entire earlier log and stays well under a second.
    """
    raw: pd.DataFrame = bundle["raw"]
    indexes = bundle["payer_index"].get(payer_id, []) + bundle["merchant_index"].get(merchant_id, [])
    if not indexes:
        return raw.iloc[0:0]
    history = raw.iloc[indexes]
    history = history.loc[history["timestamp"] < when]
    return history.drop_duplicates(subset=["transaction_id"])


def payer_home(bundle: dict, payer_id: str) -> str | None:
    indexes = bundle["payer_index"].get(payer_id) or []
    if not indexes:
        return None
    return str(bundle["raw"].iloc[indexes[0]]["payer_home_wilaya"])


def merchant_fields(bundle: dict, merchant_id: str) -> tuple[str, str, object]:
    row = bundle["raw"].iloc[bundle["merchant_index"][merchant_id][0]]
    return str(row["merchant_category"]), str(row["merchant_wilaya"]), row["merchant_registration_date"]


def choose_device(bundle: dict, payer_id: str, choice: str) -> str | None:
    if choice == "missing":
        return None
    indexes = bundle["payer_index"].get(payer_id, [])
    seen: list[str] = []
    if indexes:
        for device in bundle["raw"].iloc[indexes]["device_id"].tolist():
            if isinstance(device, str) and device:
                seen.append(device)
    if choice == "usual":
        if not seen:
            return "D_APP_USUAL"
        return Counter(seen).most_common(1)[0][0]
    candidate = "D_APP_NEW"
    taken = set(seen)
    n = 1
    while candidate in taken:
        n += 1
        candidate = f"D_APP_NEW_{n}"
    return candidate


def choose_coordinates(home_wilaya: str, choice: str) -> tuple[float, float] | None:
    if choice == "missing":
        return None
    if choice == "home wilaya":
        return WILAYA_CENTROIDS[home_wilaya]
    for name, pair in WILAYA_CENTROIDS.items():
        if name != home_wilaya:
            return pair
    return None


def recent_payments(bundle: dict, payer_id: str, before: pd.Timestamp, n: int = 10) -> pd.DataFrame:
    raw: pd.DataFrame = bundle["raw"]
    past = raw.loc[(raw["payer_id"] == payer_id) & (raw["timestamp"] < before)]
    return past.loc[:, list(_RECENT_COLUMNS)].tail(n)
