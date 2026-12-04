"""
dashboard.py - Phase 4: interactive infant health risk dashboard (Streamlit)
Run from the project folder (after `python bnk_pipeline.py`):
    streamlit run dashboard.py
Works fully offline on a local machine / municipal server: no web fonts and no external calls.
Colours are set in .streamlit/config.toml; the cards, ward tiles and tabs are styled by the CSS below.
"""
import html
import os
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bnk_pipeline as bp  # noqa: E402
import officer_tools as ot  # noqa: E402

st.set_page_config(page_title="Budhanilkantha Infant Health Risk", page_icon="🍼", layout="wide")

# Schematic tile layout (NOT a geographic map): (column, row) of each ward tile. Put a ward GeoJSON at
# data/wards.geojson (property "ward_no") to replace it with a real boundary map.
SCHEMATIC_POS = {1: (0, 3), 2: (1, 3), 3: (2, 3), 13: (3, 3), 4: (0, 2), 5: (1, 2), 6: (2, 2),
                 7: (3, 2), 8: (0, 1), 9: (1, 1), 10: (2, 1), 11: (3, 1), 12: (1.5, 0)}
DECISION_LOG = bp.OUT_DIR / "decision_log.csv"

# ---------------------------------------------------------------- design: colours, font, CSS
INK, MUTED, FAINT, LINE, BRAND = "#101828", "#475467", "#667085", "#E4E7EC", "#0B6E79"
TIER_STYLE = {   # solid = tile/bar colour, soft = pale background, text = readable text on soft
    "High": dict(solid="#D92D20", light="#F04438", soft="#FEF3F2", text="#B42318", on="#FFFFFF"),
    "Medium": dict(solid="#F79009", light="#FDB022", soft="#FFFAEB", text="#B54708", on="#3B2300"),
    "Low": dict(solid="#079455", light="#17B26A", soft="#ECFDF3", text="#067647", on="#FFFFFF"),
}
# Traffic-light status (thesis design rules 1-2): red = High risk; amber = Medium risk OR any indicator alert
# (a ward with an alert is never green); green = Low risk and no alert. Opaque mode uses the risk tier only.
STATUS_STYLE = {"red": TIER_STYLE["High"], "amber": TIER_STYLE["Medium"], "green": TIER_STYLE["Low"]}
STATUS_OF_TIER = {"High": "red", "Medium": "amber", "Low": "green"}
RAISES, LOWERS = "#D92D20", "#1570EF"      # red raises risk, blue lowers it (readable with colour blindness)
CATEGORY_COLORS = ["#0B6E79", "#F79009", "#7A5AF8", "#1570EF", "#EE46BC", "#98A2B3"]
FONT = '"Source Sans Pro", "Source Sans 3", "Segoe UI", "Noto Sans Devanagari", "Nirmala UI", sans-serif'
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}

CSS = """<style>
.block-container, [data-testid="stMainBlockContainer"] {padding-top: 1.3rem; padding-bottom: 2.5rem; max-width: 1480px;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #ECF7F6 0%, #F8FAFC 55%); border-right: 1px solid #E4E7EC;}
:is(.stTabs, [data-testid="stTabs"]) [role="tablist"] {gap: 6px; background: #E6ECF2; padding: 6px; border-radius: 14px; border: none !important;
  box-shadow: none !important; overflow-x: auto; width: fit-content; max-width: 100%; margin-bottom: 6px; flex-wrap: wrap;}
:is(.stTabs, [data-testid="stTabs"]) [role="tab"] {height: auto !important; padding: 9px 16px !important; margin: 0 !important; border-radius: 10px;
  background: transparent; white-space: nowrap; border: none !important;}
:is(.stTabs, [data-testid="stTabs"]) [role="tab"] p {font-size: 15px; font-weight: 600; color: #475467;}
:is(.stTabs, [data-testid="stTabs"]) [role="tab"]:hover {background: rgba(255,255,255,.55);}
:is(.stTabs, [data-testid="stTabs"]) [role="tab"][aria-selected="true"] {background: #FFFFFF; box-shadow: 0 1px 3px rgba(16,24,40,.16);}
:is(.stTabs, [data-testid="stTabs"]) [role="tab"][aria-selected="true"] p {color: #0B4F6C;}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"], :is(.stTabs, [data-testid="stTabs"]) .react-aria-SelectionIndicator {display: none !important;}
[data-testid="stPlotlyChart"] {background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 16px; padding: 6px 8px; box-shadow: 0 1px 2px rgba(16,24,40,.05);}
[data-testid="stDataFrame"] {border-radius: 12px; overflow: hidden;}
[data-testid="stForm"] {background: #FFFFFF; border-radius: 16px;}
[data-testid="stFileUploaderDropzone"] {border-radius: 14px;}
.bnk {color: #101828; line-height: 1.45;}
.bnk-hero {position: relative; overflow: hidden; border-radius: 22px; padding: 24px 28px 20px; color: #FFFFFF; margin: 0 0 18px;
  background: radial-gradient(circle at 88% 12%, rgba(255,255,255,.20) 0, rgba(255,255,255,0) 38%), linear-gradient(118deg, #0B3B5C 0%, #0B6E79 55%, #13A38B 100%);
  box-shadow: 0 14px 30px -16px rgba(11,59,92,.65);}
.bnk-hero:after {content: ""; position: absolute; right: -70px; bottom: -110px; width: 320px; height: 320px; border-radius: 50%; background: rgba(255,255,255,.07);}
.bnk-hero-row {display: flex; gap: 18px; align-items: center; position: relative; z-index: 1;}
.bnk-hero-icon {flex: none; width: 64px; height: 64px; border-radius: 18px; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
  display: flex; align-items: center; justify-content: center; font-size: 34px;}
.bnk-eyebrow {font-size: 13px; letter-spacing: .07em; text-transform: uppercase; opacity: .85; font-weight: 700;}
.bnk-title {font-size: 31px; line-height: 1.12; font-weight: 800; margin: 3px 0 4px;}
.bnk-sub {font-size: 16px; opacity: .93;}
.bnk-chips {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; position: relative; z-index: 1;}
.bnk-chip {display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px; border-radius: 999px; font-size: 13.5px; font-weight: 600;
  background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);}
.bnk-chip.warn {background: #FEF0C7; color: #7A2E0E; border-color: #FEDF89;}
.bnk-kpis {display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px; margin: 2px 0 18px;}
.bnk-kpi {position: relative; overflow: hidden; background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 16px; padding: 15px 16px 14px 20px;
  box-shadow: 0 1px 2px rgba(16,24,40,.05);}
.bnk-kpi:before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--accent);}
.bnk-kpi-top {display: flex; align-items: center; justify-content: space-between; gap: 8px;}
.bnk-kpi-label {font-size: 14px; color: #475467; font-weight: 600;}
.bnk-kpi-icon {flex: none; width: 34px; height: 34px; border-radius: 10px; background: var(--soft); display: flex; align-items: center; justify-content: center; font-size: 17px;}
.bnk-kpi-value {font-size: clamp(26px, 2.4vw, 36px); font-weight: 800; line-height: 1.1; margin-top: 4px; color: #101828;}
.bnk-kpi-sub {font-size: 13px; color: #667085; margin-top: 3px;}
.bnk-delta {display: inline-block; margin-top: 7px; font-size: 12px; font-weight: 700; padding: 2px 9px; border-radius: 999px;}
.bnk-panel {background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 18px; padding: 16px 18px 14px; box-shadow: 0 1px 2px rgba(16,24,40,.05); margin-bottom: 14px;}
.bnk-h {margin: 2px 0 12px;}
.bnk-h-title {font-size: 19px; font-weight: 750; color: #101828;}
.bnk-h-sub {font-size: 13.5px; color: #667085; margin-top: 1px;}
.bnk-map {display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 10px;}
.bnk-tile {position: relative; border-radius: 14px; padding: 11px 12px 10px; min-height: 92px; cursor: default;
  box-shadow: inset 0 -3px 0 rgba(0,0,0,.13), 0 2px 6px rgba(16,24,40,.10); transition: transform .15s ease, box-shadow .15s ease;}
.bnk-tile:hover {transform: translateY(-2px); box-shadow: inset 0 -3px 0 rgba(0,0,0,.13), 0 8px 18px rgba(16,24,40,.18);}
.bnk-tile-ward {font-size: 13px; font-weight: 700; opacity: .95;}
.bnk-tile-pct {font-size: 27px; font-weight: 800; line-height: 1.1; margin-top: 3px;}
.bnk-tile-tier {font-size: 12.5px; font-weight: 600; opacity: .92;}
.bnk-tile-alert {position: absolute; top: 8px; right: 8px; background: #FFFFFF; color: #B42318; font-size: 12px; font-weight: 800; border-radius: 999px;
  padding: 1px 7px; box-shadow: 0 1px 3px rgba(0,0,0,.25);}
.bnk-legend {display: flex; flex-wrap: wrap; gap: 6px 16px; margin-top: 14px; font-size: 13px; color: #475467;}
.bnk-dot {display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 6px; vertical-align: -1px;}
.bnk-note {font-size: 12.5px; color: #667085; margin-top: 8px;}
.bnk-rank {display: flex; flex-direction: column; gap: 7px; max-height: 512px; overflow-y: auto; padding-right: 4px;}
.bnk-rank-row {display: grid; grid-template-columns: 32px minmax(0, 1fr) 96px; gap: 12px; align-items: center; padding: 9px 12px; border: 1px solid #EAECF0; border-radius: 12px; background: #FFFFFF;}
.bnk-rank-no {width: 30px; height: 30px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 14px;}
.bnk-rank-name {font-weight: 700; font-size: 15px; color: #101828;}
.bnk-rank-fac {font-size: 12.5px; color: #667085; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.bnk-rank-driver {font-size: 12.5px; color: #475467; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.bnk-rank-driver b {color: #344054; font-weight: 650;}
.bnk-rank-pct {font-weight: 800; font-size: 18px; text-align: right;}
.bnk-bar {height: 7px; background: #F2F4F7; border-radius: 99px; overflow: hidden; margin-top: 4px;}
.bnk-bar span {display: block; height: 100%; border-radius: 99px;}
.bnk-pill {display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 12px; font-weight: 700; margin-left: 7px; vertical-align: 1px;}
.bnk-tag {display: inline-block; padding: 1px 7px; border-radius: 6px; font-size: 11.5px; font-weight: 700; margin-left: 5px; background: #FEE4E2; color: #B42318; vertical-align: 1px;}
.bnk-callout {display: flex; gap: 12px; align-items: flex-start; padding: 12px 16px; border-radius: 14px; font-size: 14.5px; margin: 4px 0 12px;}
.bnk-callout.warn {background: #FFFAEB; border: 1px solid #FEDF89; color: #7A2E0E;}
.bnk-callout.info {background: #EFF8FF; border: 1px solid #B2DDFF; color: #194185;}
.bnk-profile {display: grid; grid-template-columns: auto auto minmax(0, 1fr); gap: 22px; align-items: center; background: #FFFFFF; border: 1px solid #E4E7EC;
  border-top: 5px solid var(--c); border-radius: 18px; padding: 18px 22px; box-shadow: 0 1px 2px rgba(16,24,40,.05); margin: 6px 0 16px;}
.bnk-light {display: flex; flex-direction: column; gap: 7px; background: #1D2939; padding: 9px; border-radius: 16px;}
.bnk-light span {width: 24px; height: 24px; border-radius: 50%; opacity: .18;}
.bnk-light span.on {opacity: 1; box-shadow: 0 0 14px 3px var(--glow);}
.bnk-ring {width: 116px; height: 116px; border-radius: 50%; display: flex; align-items: center; justify-content: center;}
.bnk-ring-inner {width: 90px; height: 90px; border-radius: 50%; background: #FFFFFF; display: flex; flex-direction: column; align-items: center; justify-content: center;}
.bnk-ring-val {font-size: 28px; font-weight: 800; line-height: 1;}
.bnk-ring-lab {font-size: 11.5px; color: #667085; margin-top: 3px;}
.bnk-prof-ward {font-size: 24px; font-weight: 800; color: #101828;}
.bnk-prof-fac {font-size: 14px; color: #667085;}
.bnk-prof-sent {font-size: 16px; color: #344054; margin-top: 8px;}
.bnk-facts {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px;}
.bnk-fact {background: #F2F4F7; border-radius: 10px; padding: 6px 11px; font-size: 13px; color: #475467;}
.bnk-fact b {color: #101828;}
.bnk-list {display: flex; flex-direction: column; gap: 8px; margin-bottom: 16px;}
.bnk-item {display: flex; gap: 12px; align-items: flex-start; padding: 11px 14px; border-radius: 12px; background: #FFFFFF; border: 1px solid #EAECF0;
  font-size: 15px; line-height: 1.45; color: #1D2939;}
.bnk-item .ic {flex: none; width: 26px; height: 26px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 13px;}
.bnk-item.up .ic {background: #FEE4E2; color: #B42318;}
.bnk-item.down .ic {background: #D1E9FF; color: #175CD3;}
.bnk-item.alert {background: #FEF3F2; border-color: #FECDCA;}
.bnk-item.alert .ic {background: #D92D20; color: #FFFFFF;}
.bnk-item.act .ic {background: #0B6E79; color: #FFFFFF; border-radius: 50%;}
.bnk-sec {font-size: 18px; font-weight: 750; color: #101828; margin: 4px 0 10px;}
.bnk-steps {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 16px;}
.bnk-step {background: #FFFFFF; border: 1px solid #EAECF0; border-radius: 14px; padding: 14px 15px;}
.bnk-step-no {display: inline-flex; width: 28px; height: 28px; border-radius: 50%; background: #0B6E79; color: #FFFFFF; align-items: center; justify-content: center; font-size: 14px; font-weight: 800; margin-bottom: 8px;}
.bnk-step-title {font-weight: 700; font-size: 15px; color: #101828;}
.bnk-step-text {font-size: 13.5px; color: #475467; margin-top: 2px;}
.bnk-models {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 16px;}
.bnk-model {background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 16px; padding: 14px 16px;}
.bnk-model.main {border: 2px solid #0B6E79; background: linear-gradient(180deg, #F0FBF9 0%, #FFFFFF 70%);}
.bnk-model-name {font-weight: 700; font-size: 15px; color: #101828;}
.bnk-model-badge {display: inline-block; font-size: 11px; font-weight: 700; color: #FFFFFF; background: #0B6E79; border-radius: 999px; padding: 1px 8px; margin-left: 6px; vertical-align: 1px;}
.bnk-model-auc {font-size: 30px; font-weight: 800; color: #101828; line-height: 1.15; margin-top: 6px;}
.bnk-model-ci {font-size: 12.5px; color: #667085;}
.bnk-model-row {display: flex; justify-content: space-between; font-size: 13px; color: #475467; border-top: 1px dashed #EAECF0; padding-top: 5px; margin-top: 5px;}
.bnk-verdict {display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 12px; align-items: center; padding: 10px 14px; border: 1px solid #EAECF0; border-radius: 12px;
  background: #FFFFFF; margin-bottom: 8px; font-size: 14px; color: #344054;}
.bnk-verdict small {color: #667085;}
.bnk-brand {display: flex; gap: 12px; align-items: center; margin: 2px 0 12px;}
.bnk-brand-logo {flex: none; width: 46px; height: 46px; border-radius: 14px; background: linear-gradient(135deg, #0B3B5C, #13A38B); display: flex; align-items: center;
  justify-content: center; font-size: 24px; box-shadow: 0 6px 14px -6px rgba(11,59,92,.7);}
.bnk-brand-name {font-weight: 800; font-size: 17px; color: #101828; line-height: 1.15;}
.bnk-brand-sub {font-size: 12.5px; color: #667085;}
.bnk-synth {background: #FFFAEB; border: 1px solid #FEDF89; color: #93370D; border-radius: 12px; padding: 9px 12px; font-size: 13px; font-weight: 600; margin-bottom: 8px;}
.bnk-side-card {background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 12px; padding: 10px 12px; font-size: 12.5px; color: #475467; line-height: 1.55; margin-top: 10px;}
.bnk-side-card .t {font-weight: 700; color: #101828; font-size: 13px; margin-bottom: 4px;}
.bnk-foot {margin-top: 26px; padding: 13px 18px; border-radius: 14px; background: #EEF2F6; color: #475467; font-size: 13px; display: flex; gap: 10px; align-items: center;}
.bnk-panel {container-type: inline-size;}
.bnk-tile-ward, .bnk-tile-pct, .bnk-tile-tier {white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.bnk-tile-ward .ls {display: none;}
.bnk-nw {white-space: nowrap;}
@container (max-width: 430px) {
  .bnk-map {gap: 6px;}
  .bnk-tile {padding: 8px 7px 7px; min-height: 68px; border-radius: 10px;}
  .bnk-tile-ward {font-size: 11.5px;}
  .bnk-tile-pct {font-size: 19px;}
  .bnk-tile-tier {font-size: 10.5px;}
  .bnk-tile-alert {top: 4px; right: 4px; font-size: 10px; padding: 0 5px;}
  .bnk-rank-row {grid-template-columns: 26px minmax(0, 1fr) 60px; gap: 8px; padding: 8px 9px;}
  .bnk-rank-no {width: 26px; height: 26px; font-size: 12.5px;}
  .bnk-rank-pct {font-size: 16px;}
}
@container (max-width: 360px) {
  .bnk-tile-tier {display: none;}
  .bnk-tile-pct {font-size: 16px;}
  .bnk-tile-ward .lf {display: none;}
  .bnk-tile-ward .ls {display: inline;}
  .bnk-tile-alert {top: -6px; right: -6px; padding: 0 4px; font-size: 10px;}
  .bnk-tile-alert .n {display: none;}
}
.bnk-kpis.four {grid-template-columns: repeat(4, minmax(0, 1fr));}
.bnk-acts {display: flex; flex-direction: column; gap: 10px; margin-bottom: 14px;}
.bnk-act {display: grid; grid-template-columns: 30px minmax(0, 1fr); gap: 12px; padding: 12px 14px; border-radius: 14px; background: #FFFFFF;
  border: 1px solid #EAECF0; box-shadow: 0 1px 2px rgba(16,24,40,.04);}
.bnk-act.urgent {background: #FFFBFA; border-color: #FECDCA; box-shadow: inset 4px 0 0 #D92D20;}
.bnk-act-no {width: 30px; height: 30px; border-radius: 50%; background: #0B6E79; color: #FFFFFF; display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: 14px;}
.bnk-act.urgent .bnk-act-no {background: #D92D20;}
.bnk-act-title {font-weight: 750; font-size: 15.5px; color: #101828;}
.bnk-act-detail {font-size: 14px; color: #344054; margin-top: 3px; line-height: 1.5;}
.bnk-act-meta {display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px;}
.bnk-act-meta span {background: #F2F4F7; color: #344054; border-radius: 8px; padding: 3px 9px; font-size: 12.5px;}
.bnk-act-meta span.chk {background: #ECFDF3; color: #067647;}
.bnk-act-meta b {font-weight: 700;}
.bnk-wplan {background: #FFFFFF; border: 1px solid #E4E7EC; border-top: 5px solid var(--c); border-radius: 16px; padding: 14px 16px 6px; margin-bottom: 14px;
  box-shadow: 0 1px 2px rgba(16,24,40,.05);}
.bnk-wplan-h {display: flex; justify-content: space-between; gap: 10px; align-items: baseline; flex-wrap: wrap; margin-bottom: 8px;}
.bnk-wplan-h .n {font-size: 18px; font-weight: 800; color: #101828;}
.bnk-wplan-h .f {font-size: 13px; color: #667085;}
.bnk-wplan-h .r {font-size: 13px; color: #475467; font-weight: 600;}
.bnk-role {background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 16px; padding: 12px 16px; margin-bottom: 12px;}
.bnk-role-h {font-weight: 800; font-size: 16px; color: #0B4F6C; margin-bottom: 6px;}
.bnk-role-row {display: grid; grid-template-columns: 74px minmax(0, 1fr) 190px; gap: 10px; padding: 7px 0; border-top: 1px dashed #EAECF0; font-size: 14px; color: #344054;}
.bnk-role-row:first-of-type {border-top: none;}
.bnk-summary {background: linear-gradient(90deg, #F0FBF9, #FFFFFF); border: 1px solid #B9E6DE; border-radius: 14px; padding: 12px 16px; font-size: 15px;
  color: #134E48; margin: 0 0 14px;}
.bnk-fu {display: grid; grid-template-columns: 70px minmax(0, 1.3fr) minmax(0, 1.3fr) 90px 90px 110px; gap: 10px; align-items: center; padding: 8px 12px;
  border-bottom: 1px solid #EAECF0; font-size: 13.5px; color: #344054; background: #FFFFFF;}
.bnk-fu.h {font-weight: 700; color: #475467; background: #F9FAFB; border-radius: 12px 12px 0 0;}
.bnk-whatif {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 6px 0 4px;}
.bnk-whatif > div {background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 14px; padding: 12px 14px;}
.bnk-whatif .l {font-size: 13px; color: #667085; font-weight: 600;}
.bnk-whatif .v {font-size: 26px; font-weight: 800; color: #101828; line-height: 1.15;}
@media (max-width: 900px) {
  .bnk-role-row {grid-template-columns: 60px minmax(0, 1fr);}
  .bnk-role-row .w {grid-column: 2;}
  .bnk-fu {grid-template-columns: 50px minmax(0, 1fr) 70px 70px 90px;}
  .bnk-fu .ind {display: none;}
  .bnk-whatif {grid-template-columns: minmax(0, 1fr);}
  .bnk-kpis.four {grid-template-columns: repeat(2, minmax(0, 1fr));}
}
@media (max-width: 1150px) {
  .bnk-kpis {grid-template-columns: repeat(2, minmax(0, 1fr));}
  .bnk-steps, .bnk-models {grid-template-columns: repeat(2, minmax(0, 1fr));}
  .bnk-profile {grid-template-columns: auto minmax(0, 1fr);}
  .bnk-light {display: none;}
}
@media (max-width: 640px) {
  .bnk-hero {padding: 18px 18px 16px; border-radius: 18px;}
  .bnk-hero-icon {display: none;}
  .bnk-title {font-size: 23px;}
  .bnk-sub {font-size: 14.5px;}
  .bnk-kpi-value {font-size: 28px;}
  .bnk-steps, .bnk-models {grid-template-columns: minmax(0, 1fr);}
  .bnk-profile {grid-template-columns: minmax(0, 1fr); justify-items: start;}
}
</style>"""


# ---------------------------------------------------------------- helpers
def stretch(fn, *args, **kwargs):
    """Full-width rendering across Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:  # noqa: BLE001  (older Streamlit)
        return fn(*args, use_container_width=True, **kwargs)


def show_html(markup: str, where=None):
    """Render our own HTML (cards, tiles). Every value from data files is escaped with esc() first."""
    (where or st).markdown(markup, unsafe_allow_html=True)


def esc(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return html.escape(str(x))


def L(en: str, ne: str) -> str:
    """English or Nepali text, following the language switch."""
    return ne if NP else en


def num(x) -> str:
    return bp.npd(x) if NP else str(x)


def pct(p, digits=0) -> str:
    return num(f"{100 * float(p):.{digits}f}") + "%"


def tier_style(tier) -> dict:
    return TIER_STYLE.get(str(tier), TIER_STYLE["Low"])


def status_style(status) -> dict:
    return STATUS_STYLE.get(str(status), STATUS_STYLE["green"])


def status_word(status) -> str:
    return {"red": L("Act this month", "यो महिना काम गर्नुहोस्"),
            "amber": L("Check closely", "नजिकबाट जाँच गर्नुहोस्"),
            "green": L("Routine", "नियमित अनुगमन")}.get(str(status), str(status))


def status_short(status) -> str:
    """Short status words for the small ward tiles."""
    return {"red": L("Act this month", "यो महिना काम"), "amber": L("Check closely", "नजिकबाट जाँच"),
            "green": L("Routine", "नियमित")}.get(str(status), str(status))


def status_hint(status, alerts_on=True) -> str:
    return {"red": L("high risk", "उच्च जोखिम"),
            "amber": (L("medium risk, or an indicator alert", "मध्यम जोखिम, वा चेतावनी संकेत") if alerts_on
                      else L("medium risk", "मध्यम जोखिम")),
            "green": (L("low risk and no alert", "कम जोखिम, चेतावनी छैन") if alerts_on else L("low risk", "कम जोखिम"))}[status]


def effective_status(df, alerts_on) -> pd.Series:
    """Status shown to users. Opaque mode hides alerts, so it shows the risk tier only."""
    from_tier = df.risk_tier.map(STATUS_OF_TIER).fillna("green")
    if not alerts_on:
        return from_tier
    if "status" in df.columns:
        return df["status"].where(df["status"].isin(list(STATUS_STYLE)), from_tier)
    return from_tier.where(~((from_tier == "green") & (df.n_alerts > 0)), "amber")


def style_fig(fig, height, title=None, legend=False, top=None):
    """One consistent look for every chart."""
    fig.update_layout(height=height, template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      margin=dict(l=10, r=16, t=top if top is not None else (58 if title else 14), b=10),
                      font=dict(family=FONT, size=13, color=MUTED), showlegend=legend,
                      hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font=dict(family=FONT, size=13, color=INK)))
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, xanchor="left", y=0.98, yanchor="top",
                                     font=dict(family=FONT, size=16, color=INK)))
    fig.update_xaxes(gridcolor="#F2F4F7", zerolinecolor="#D0D5DD", linecolor=LINE, tickfont=dict(color=FAINT))
    fig.update_yaxes(gridcolor="#F2F4F7", zerolinecolor="#D0D5DD", linecolor=LINE, tickfont=dict(color=FAINT))
    return fig


def show_fig(fig, key):
    stretch(st.plotly_chart, fig, key=key, config=PLOT_CONFIG, theme=None)


def section(title, sub="", where=None):
    show_html(f'<div class="bnk bnk-h"><div class="bnk-h-title">{title}</div>'
              + (f'<div class="bnk-h-sub">{sub}</div>' if sub else "") + "</div>", where)


@st.cache_resource(show_spinner=False)
def load_bundle(mtime: float):
    return joblib.load(bp.BUNDLE_FILE)


@st.cache_data(show_spinner=False)
def load_outputs(mtime: float):
    preds = pd.read_csv(bp.OUT_DIR / "predictions.csv")
    shap = pd.read_csv(bp.OUT_DIR / "shap_values.csv")
    for c in TEXT_COLS:
        if c in preds.columns:
            preds[c] = preds[c].fillna("")
    fp, cp = bp.OUT_DIR / "features.csv", bp.OUT_DIR / "clean_panel.csv"
    feats = pd.read_csv(fp) if fp.exists() else pd.DataFrame(columns=["ward_no", "t"])
    counts = ot.officer_counts(pd.read_csv(cp)) if cp.exists() else pd.DataFrame(columns=["ward_no", "t"])
    return preds, shap, feats, counts


def upload_extras(res: dict):
    """Feature rows and officer counts for the uploaded ward-months only."""
    keys = set(zip(res["predictions"].ward_no.astype(int), res["predictions"].t.astype(int)))
    c = ot.officer_counts(res["clean"])
    c = c[[(a, b) in keys for a, b in zip(c.ward_no.astype(int), c.t.astype(int))]]
    return res["features"].reset_index(drop=True), c.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_saved_uploads(signature: tuple, mtime: float):
    """Months saved from the Upload page (data/uploaded_months) - scored again at start-up."""
    files = sorted(bp.UPLOAD_DIR.glob("*.csv")) if bp.UPLOAD_DIR.exists() else []
    if not files:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    res = bp.score_new_data([bp.read_csv_any(f) for f in files], joblib.load(bp.BUNDLE_FILE))
    return (res["predictions"], res["shap"]) + upload_extras(res)


def stack(*frames) -> pd.DataFrame:
    """Combine stored, saved and just-uploaded rows; the latest copy of a ward-month wins."""
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return pd.DataFrame(columns=["ward_no", "t"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(["ward_no", "t"], keep="last")


TEXT_COLS = ("indicator_alerts", "top_driver", "lowering_risk", "explanation", "actions", "reasons_en", "reasons_np",
             "actions_np", "lowering_risk_np", "alerts_np", "top_driver_np", "health_facility_np")
TIER_NP = {"High": "उच्च जोखिम", "Medium": "मध्यम जोखिम", "Low": "कम जोखिम"}


def read_out(name):
    p = bp.OUT_DIR / name
    return pd.read_csv(p) if p.exists() else None


def period_label(df_row) -> str:
    return f"{df_row.period_bs}  |  {df_row.month_bs}, FY {df_row.fiscal_year}  (~{df_row.approx_gregorian})"


def driver_shap(shap_row: pd.Series, feats) -> pd.Series:
    d = {}
    for f in feats:
        k = bp.DRIVER_OF.get(f, f)
        d[k] = d.get(k, 0.0) + float(shap_row[f])
    return pd.Series(d).sort_values()


def split_items(text) -> list:
    return [x.strip() for x in str(text or "").split(" || ") if x.strip()]


# ---------------------------------------------------------------- page pieces
def colour_key(alerts_on) -> str:
    return "".join(f'<div><span class="bnk-dot" style="background:{STATUS_STYLE[s]["solid"]}"></span>'
                   f'<b>{status_word(s)}</b> – {status_hint(s, alerts_on)}</div>' for s in ("red", "amber", "green"))


def kpi_card(label, value, sub, icon, accent, soft, delta=""):
    return (f'<div class="bnk-kpi" style="--accent:{accent};--soft:{soft}"><div class="bnk-kpi-top">'
            f'<span class="bnk-kpi-label">{label}</span><span class="bnk-kpi-icon">{icon}</span></div>'
            f'<div class="bnk-kpi-value">{value}</div><div class="bnk-kpi-sub">{sub}</div>{delta}</div>')


def delta_chip(now, before, up_is_bad=True):
    if before is None:
        return ""
    d = int(now) - int(before)
    if d == 0:
        return f'<span class="bnk-delta" style="background:#F2F4F7;color:#475467">= {L("same as last month", "गत महिना जत्तिकै")}</span>'
    bad = (d > 0) == up_is_bad
    bg, fg = ("#FEE4E2", "#B42318") if bad else ("#DCFAE6", "#067647")
    return (f'<span class="bnk-delta" style="background:{bg};color:{fg}">{"▲" if d > 0 else "▼"} {num(abs(d))} '
            f'{L("vs last month", "गत महिनाको तुलनामा")}</span>')


def ward_list(df) -> str:
    if df.empty:
        return L("none", "छैन")
    return L("Wards ", "वडा ") + " · ".join(num(int(w)) for w in df.ward_no)


def tile_map_html(df, show_alerts) -> str:
    tiles = []
    for r in df.itertuples():
        w = int(r.ward_no)
        x, y = SCHEMATIC_POS.get(w, (0, 0))
        col, row = int(round(x * 2)) + 1, int(round(3 - y)) + 1
        s = status_style(r.status_eff)
        n = int(r.n_alerts) if show_alerts else 0
        badge = f'<span class="bnk-tile-alert">⚠<span class="n"> {num(n)}</span></span>' if n else ""
        tip = (f"{L('Ward', 'वडा')} {num(w)} – {r.fac_disp} | {status_word(r.status_eff)} | "
               f"{pct(r.risk_probability)}, {L('model risk', 'मोडेलको जोखिम')}: {r.tier_disp}")
        if n:
            tip += f" | {r.alerts_disp}"
        tiles.append(f'<div class="bnk-tile" title="{esc(tip)}" style="grid-column:{col} / span 2;grid-row:{row};'
                     f'background:linear-gradient(150deg,{s["light"]} 0%,{s["solid"]} 72%);color:{s["on"]}">{badge}'
                     f'<div class="bnk-tile-ward"><span class="lf">{L("Ward", "वडा")} {num(w)}</span><span class="ls">#{num(w)}</span></div>'
                     f'<div class="bnk-tile-pct">{pct(r.risk_probability)}</div>'
                     f'<div class="bnk-tile-tier">{status_short(r.status_eff)}</div></div>')
    return '<div class="bnk-map">' + "".join(tiles) + "</div>"


def map_legend(show_alerts) -> str:
    items = [f'<span><span class="bnk-dot" style="background:{STATUS_STYLE[s]["solid"]}"></span>'
             f'<b>{status_word(s)}</b> – {status_hint(s, show_alerts)}</span>' for s in ("red", "amber", "green")]
    if show_alerts:
        items.append(f'<span><b>⚠</b> {L("= indicator alert (the ward is never green)", "= चेतावनी संकेत (वडा कहिल्यै हरियो हुँदैन)")}</span>')
    return '<div class="bnk-legend">' + "".join(items) + "</div>"


WARDS_GEOJSON = Path(os.environ.get("BNK_WARDS_GEOJSON", str(bp.DATA_DIR / "wards.geojson")))   # env var: tests only
OUTLINE_GEOJSON = bp.DATA_DIR / "municipality_outline.geojson"


@st.cache_data(show_spinner=False)
def load_geo(path: str, mtime: float):
    """Ward boundaries (made by tools/make_ward_map.py) and the official municipality outline."""
    import json
    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = {}
    for f in gj["features"]:
        pr = f["properties"]
        w = int(pr["ward_no"])
        if "label_lon" in pr:
            labels[w] = (float(pr["label_lon"]), float(pr["label_lat"]))
        else:     # files not made by the converter: mean of the outer ring
            geom = f["geometry"]
            ring = geom["coordinates"][0] if geom["type"] == "Polygon" else max(geom["coordinates"], key=len)[0]
            labels[w] = (sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring))
    outline, credits = [], [gj.get("attribution", "")]
    if OUTLINE_GEOJSON.exists():
        og = json.loads(OUTLINE_GEOJSON.read_text(encoding="utf-8"))
        for f in og["features"]:
            g = f["geometry"]
            polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            outline += [p[0] for p in polys]
        credits.append(og.get("attribution", "").split(", http")[0])
    return gj, labels, outline, " · ".join(c for c in credits if c)


def geo_map(df, show_alerts):
    """Real ward boundary map when data/wards.geojson exists; otherwise None (the tile layout is used).
    Colours follow the traffic-light status (never green with an alert), like the tiles. Drawn as plain shapes
    (not Plotly's geo maps, which download a world map from the internet), so it works offline."""
    if not WARDS_GEOJSON.exists():
        return None, ""
    try:
        gj, labels, outline, credit = load_geo(str(WARDS_GEOJSON), WARDS_GEOJSON.stat().st_mtime)
        lat0 = np.radians(np.mean([y for _, y in labels.values()]))
        kx = float(np.cos(lat0))                          # equal-area-looking local projection: x = lon * cos(lat)
        geoms = {int(f["properties"]["ward_no"]): f["geometry"] for f in gj["features"]}
        fig = go.Figure()
        for r in df.itertuples():
            w = int(r.ward_no)
            if w not in geoms:
                continue
            g = geoms[w]
            polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            s_ = status_style(r.status_eff)
            tip = (f"<b>{L('Ward', 'वडा')} {num(w)}</b> – {esc(r.fac_disp)}<br>{status_word(r.status_eff)} · {pct(r.risk_probability)}"
                   f"<br>{L('Model risk tier', 'मोडेलको जोखिम स्तर')}: {esc(r.tier_disp)}")
            if show_alerts:
                tip += f"<br>{L('Alerts', 'चेतावनी')}: {esc(r.alerts_disp) or L('none', 'छैन')}"
            xs, ys = [], []
            for poly in polys:
                xs += [p[0] * kx for p in poly[0]] + [None]
                ys += [p[1] for p in poly[0]] + [None]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=s_["solid"], hoveron="fills",
                                     line=dict(color="#FFFFFF", width=1.6), text=tip, hoverinfo="text", showlegend=False))
        for ring in outline:
            fig.add_trace(go.Scatter(x=[p[0] * kx for p in ring], y=[p[1] for p in ring], mode="lines",
                                     line=dict(color="#1D2939", width=2.2), hoverinfo="skip", showlegend=False))
        lab = df[df.ward_no.astype(int).isin(list(labels))]
        fig.add_trace(go.Scatter(
            x=[labels[int(w)][0] * kx for w in lab.ward_no], y=[labels[int(w)][1] for w in lab.ward_no], mode="text",
            text=[f"<b>{num(int(r.ward_no))}{' ⚠' if (show_alerts and r.n_alerts > 0) else ''}</b><br>{pct(r.risk_probability)}"
                  for r in lab.itertuples()],
            textfont=dict(size=12.5, color=[status_style(x)["on"] for x in lab.status_eff], family=FONT),
            hoverinfo="skip", showlegend=False))
        style_fig(fig, 560)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
        fig.update_layout(margin=dict(l=4, r=4, t=6, b=4), dragmode=False, hovermode="closest")
        return fig, credit
    except Exception as e:  # noqa: BLE001
        st.caption(f"Boundary map failed ({type(e).__name__}); showing the tile layout.")
        return None, ""


def ranking_html(df, show_expl) -> str:
    maxp = max(float(df.risk_probability.max()), 1e-9)
    rows = []
    for i, r in enumerate(df.itertuples(), 1):
        s = status_style(r.status_eff)
        alert = f'<span class="bnk-tag">⚠ {num(int(r.n_alerts))}</span>' if (show_expl and r.n_alerts > 0) else ""
        driver = (f'<div class="bnk-rank-driver">{L("Main driver", "मुख्य कारण")}: <b>{esc(r.driver_disp)}</b></div>'
                  if (show_expl and r.driver_disp) else "")
        rows.append(f'<div class="bnk-rank-row"><div class="bnk-rank-no" style="background:{s["soft"]};color:{s["text"]}">{num(i)}</div>'
                    f'<div style="min-width:0"><div class="bnk-rank-name"><span class="bnk-nw">{L("Ward", "वडा")} {num(int(r.ward_no))}</span>'
                    f'<span class="bnk-pill" style="background:{s["soft"]};color:{s["text"]}">{status_word(r.status_eff)}</span>{alert}</div>'
                    f'<div class="bnk-rank-fac">{esc(r.fac_disp)}</div>{driver}</div>'
                    f'<div><div class="bnk-rank-pct" style="color:{s["text"]}">{pct(r.risk_probability)}</div>'
                    f'<div class="bnk-bar"><span style="width:{100 * r.risk_probability / maxp:.0f}%;background:{s["solid"]}"></span></div></div></div>')
    return '<div class="bnk-rank">' + "".join(rows) + "</div>"


def items_html(items, kind, icon) -> str:
    return ('<div class="bnk bnk-list">' + "".join(f'<div class="bnk-item {kind}"><span class="ic">{ic}</span><div>{esc(t)}</div></div>'
            for t, ic in zip(items, icon if isinstance(icon, list) else [icon] * len(items))) + "</div>")


def tx(item, field) -> str:
    """English or Nepali text of an action field."""
    return item[f"{field}_{'np' if NP else 'en'}"]


def actions_html(items) -> str:
    out = []
    for k, it in enumerate(items, 1):
        urgent = f'<span class="bnk-tag">⚠ {L("urgent", "तुरुन्त")}</span>' if it["urgent"] else ""
        out.append(f'<div class="bnk-act{" urgent" if it["urgent"] else ""}"><div class="bnk-act-no">{num(k)}</div><div>'
                   f'<div class="bnk-act-title">{it["icon"]} {esc(tx(it, "title"))}{urgent}</div>'
                   f'<div class="bnk-act-detail">{esc(tx(it, "detail"))}</div><div class="bnk-act-meta">'
                   f'<span>👤 <b>{L("Who", "कसले")}:</b> {esc(tx(it, "who"))}</span>'
                   f'<span>🗓️ <b>{L("By when", "कहिलेसम्म")}:</b> {esc(tx(it, "when"))}</span>'
                   f'<span class="chk">🎯 <b>{L("Check next month", "अर्को महिना जाँच्ने")}:</b> {esc(tx(it, "check"))}</span>'
                   "</div></div></div>")
    return '<div class="bnk bnk-acts">' + "".join(out) + "</div>"


REF_PLAN = bp.REF_COLS + ["anc4_to_anc1_ratio_6m"]


def build_plan(t, frame) -> dict:
    """Action list for every ward in `frame` (prediction rows for month t)."""
    if frame is None or not len(frame):
        return {}
    f_t, c_t, s_t = (d[d.t == t] for d in (feats_all, counts_all, shap_all))
    refs = f_t[[c for c in REF_PLAN if c in f_t.columns]].median(numeric_only=True).to_dict() if len(f_t) else {}
    f_t, c_t, s_t = (d.drop_duplicates("ward_no").set_index("ward_no") for d in (f_t, c_t, s_t))
    plan = {}
    for rec in frame.to_dict("records"):
        w = int(rec["ward_no"])
        row = {**(f_t.loc[w].to_dict() if w in f_t.index else {}), **rec}
        cnt = c_t.loc[w].to_dict() if w in c_t.index else {}
        up = ot.drivers_up(s_t.loc[w], FEATS) if w in s_t.index else []
        plan[w] = ot.ward_actions(row, cnt, refs, up)
    return plan


def values_at(t) -> dict:
    """ward -> indicator values (features + officer counts) for month t, for the follow-up table."""
    f = feats_all[feats_all.t == t].drop_duplicates("ward_no")
    c = counts_all[counts_all.t == t].drop_duplicates("ward_no")
    m = f.merge(c, on=["ward_no", "t"], how="outer", suffixes=("", "_c"))
    return {int(r["ward_no"]): r for r in m.to_dict("records")}


def ward_info(r, items) -> dict:
    return {"ward_no": int(r.ward_no), "facility": r.fac_disp, "status": status_word(r.status_eff),
            "status_colour": status_style(r.status_eff)["solid"], "risk": pct(r.risk_probability),
            "reasons": split_items(r.reasons_disp), "items": items}


def is_routine(items) -> bool:
    return all(it["key"] == "Routine" for it in items)


# ---------------------------------------------------------------- start
show_html(CSS)

if not bp.BUNDLE_FILE.exists():
    show_html('<div class="bnk-hero"><div class="bnk-hero-row"><div class="bnk-hero-icon">🍼</div><div>'
              '<div class="bnk-eyebrow">Budhanilkantha Municipality</div>'
              '<div class="bnk-title">Infant Health Risk Dashboard</div>'
              '<div class="bnk-sub">No trained model yet - one click below sets everything up.</div></div></div></div>')
    st.warning("No trained model found. Run `python bnk_pipeline.py` in a terminal, or press the button below "
               "(takes about 1 minute).")
    if st.button("Run the pipeline now", key="run_pipeline_btn", type="primary"):
        with st.spinner("Training models and computing SHAP explanations ..."):
            bp.run_pipeline(n_boot=300)
        st.cache_data.clear(); st.cache_resource.clear()
        st.rerun()
    st.stop()

mtime = bp.BUNDLE_FILE.stat().st_mtime
bundle = load_bundle(mtime)
base_preds, base_shap, base_feats, base_counts = load_outputs(mtime)
FEATS = bundle["features"]
if "up_preds" not in st.session_state:
    st.session_state.up_preds = pd.DataFrame()
    st.session_state.up_shap = pd.DataFrame()
    st.session_state.up_checks = None
if "up_feats" not in st.session_state:
    st.session_state.up_feats = pd.DataFrame()
    st.session_state.up_counts = pd.DataFrame()

sig = tuple((f.name, f.stat().st_mtime) for f in sorted(bp.UPLOAD_DIR.glob("*.csv"))) if bp.UPLOAD_DIR.exists() else ()
saved_preds, saved_shap, saved_feats, saved_counts = load_saved_uploads(sig, mtime)
preds = pd.concat([base_preds, saved_preds, st.session_state.up_preds], ignore_index=True)
for c in TEXT_COLS:
    if c in preds.columns:
        preds[c] = preds[c].fillna("")
preds = preds.drop_duplicates(["ward_no", "t"], keep="last").sort_values(["t", "ward_no"])
shap_all = pd.concat([base_shap, saved_shap, st.session_state.up_shap], ignore_index=True)
shap_all = shap_all.drop_duplicates(["ward_no", "t"], keep="last")
feats_all = stack(base_feats, saved_feats, st.session_state.up_feats)
counts_all = stack(base_counts, saved_counts, st.session_state.up_counts)

# ---------------------------------------------------------------- sidebar
show_html('<div class="bnk bnk-brand"><div class="bnk-brand-logo">🍼</div><div>'
          '<div class="bnk-brand-name">Infant Health Risk</div>'
          '<div class="bnk-brand-sub">शिशु स्वास्थ्य जोखिम · Budhanilkantha</div></div></div>', st.sidebar)
if bundle.get("synthetic"):
    show_html('<div class="bnk bnk-synth">🧪 SYNTHETIC DATA – for development and testing only</div>', st.sidebar)
lang = st.sidebar.radio("Language / भाषा", ["English", "नेपाली"], key="lang", horizontal=True)
NP = lang == "नेपाली"
mode = st.sidebar.radio("Explanation mode", ["SHAP explanations", "Opaque (risk score only)"], key="mode",
                        help="Opaque mode hides explanations, alerts and actions - use it for the H2 comparison study.")
show_expl = mode == "SHAP explanations"
periods = preds[["t", "period_bs", "month_bs", "fiscal_year", "approx_gregorian"]].drop_duplicates("t").sort_values("t", ascending=False)
labels = {r.t: period_label(r) for r in periods.itertuples()}
label_to_t = {v: k for k, v in labels.items()}
sel_label = st.sidebar.selectbox(L("Reporting month", "प्रतिवेदन महिना"), list(label_to_t.keys()), key="period")
sel_t = label_to_t[sel_label]
show_html('<div class="bnk bnk-side-card"><div class="t">' + L("How to read the colours", "रङको अर्थ") + "</div>"
          + colour_key(show_expl) + "</div>", st.sidebar)
show_html(f'<div class="bnk bnk-side-card"><div class="t">{L("About the model", "मोडेलबारे")}</div>'
          f'XGBoost ({esc(bundle["feature_mode"])} features, {len(FEATS)})<br>Trained: {esc(bundle["created"])}<br>'
          f'High risk if probability ≥ {bundle["tau"]:.0%}; Medium ≥ {bundle["tau_medium"]:.0%}<br>'
          f'Outcome: weighted infant adverse events in the next 3 months ≥ {bundle["label_threshold"]:.0f} per 1,000 infants</div>',
          st.sidebar)

cur = preds[preds.t == sel_t].sort_values("risk_probability", ascending=False).reset_index(drop=True)
prev = preds[preds.t == sel_t - 1]
# language-dependent display columns
cur["fac_disp"] = cur["health_facility_np"] if NP else cur["health_facility"]
cur["tier_disp"] = cur.risk_tier.map(TIER_NP) if NP else cur.risk_tier
cur["alerts_disp"] = cur["alerts_np"] if NP else cur["indicator_alerts"]
cur["driver_disp"] = cur["top_driver_np"] if NP else cur["top_driver"]
cur["actions_disp"] = cur["actions_np"] if NP else cur["actions"]
cur["reasons_disp"] = cur["reasons_np"] if NP else cur["reasons_en"]
cur["lowering_disp"] = cur["lowering_risk_np"] if NP else cur["lowering_risk"]
cur["status_eff"] = effective_status(cur, show_expl)
prev_status = effective_status(prev, show_expl) if len(prev) else pd.Series(dtype=str)
wards = sorted(cur.ward_no.astype(int).unique())
# officer action plan (hidden in opaque mode, like the explanations it is built from)
plan_cur = build_plan(sel_t, cur) if show_expl else {}
plan_prev = build_plan(sel_t - 1, prev) if (show_expl and len(prev)) else {}
month_txt = f"{cur.month_bs.iat[0]} {str(cur.period_bs.iat[0]).split('-')[0]} (FY {cur.fiscal_year.iat[0]})"
if NP:
    month_txt = f"{bp.FY_MONTHS_NP[int(cur.month_no_fy.iat[0]) - 1]} {bp.npd(str(cur.period_bs.iat[0]).split('-')[0])} (आ.व. {bp.npd(cur.fiscal_year.iat[0])})"

# ---------------------------------------------------------------- header
c0 = cur.iloc[0]
year = str(c0.period_bs).split("-")[0]
month_name = (bp.FY_MONTHS_NP[int(c0.month_no_fy) - 1] if NP and 1 <= int(c0.month_no_fy) <= 12 else c0.month_bs)
chips = [f'📅 {esc(month_name)} {num(year)} · FY {num(c0.fiscal_year)}',
         L("🔭 Forecast for the next 3 months", "🔭 आगामी ३ महिनाको पूर्वानुमान"),
         L(f"🏘️ {len(cur)} wards", f"🏘️ {num(len(cur))} वडा")]
if not show_expl:
    chips.append(L("🙈 Opaque mode: risk score only", "🙈 अपारदर्शी मोड: जोखिम अंक मात्र"))
chip_html = "".join(f'<span class="bnk-chip">{c}</span>' for c in chips)
if bundle.get("synthetic"):
    chip_html += f'<span class="bnk-chip warn">🧪 {L("Synthetic data – testing only", "कृत्रिम तथ्यांक – परीक्षणका लागि मात्र")}</span>'
show_html('<div class="bnk-hero"><div class="bnk-hero-row"><div class="bnk-hero-icon">🍼</div><div>'
          f'<div class="bnk-eyebrow">{L("Budhanilkantha Municipality · ward-level early warning", "बुढानीलकण्ठ नगरपालिका · वडा स्तरीय पूर्वसूचना")}</div>'
          f'<div class="bnk-title">{L("Infant Health Risk Dashboard", "शिशु स्वास्थ्य जोखिम ड्यासबोर्ड")}</div>'
          f'<div class="bnk-sub">{L("Which wards need extra infant health follow-up in the next 3 months – and why.", "आगामी ३ महिनामा कुन वडामा शिशु स्वास्थ्यमा थप ध्यान चाहिन्छ – र किन।")}</div>'
          f'</div></div><div class="bnk-chips">{chip_html}</div></div>')

tab_map, tab_ward, tab_plan, tab_reach, tab_up, tab_perf, tab_log = st.tabs([
    L("🗺️ Ward risk map", "🗺️ वडा जोखिम नक्सा"), L("🔍 Ward explanation", "🔍 वडाको विवरण"),
    L("✅ Action plan", "✅ कार्ययोजना"), L("🧭 Outreach planner", "🧭 घरभेट योजना"),
    L("⬆️ Upload monthly HMIS", "⬆️ मासिक HMIS अपलोड"), L("📊 Model performance & fairness", "📊 मोडेलको कार्यक्षमता"),
    L("📝 Decision log (H2)", "📝 निर्णय अभिलेख (H2)")])

# ---------------------------------------------------------------- TAB 1 map + ranking
with tab_map:
    groups = {s_: cur[cur.status_eff == s_] for s_ in ("red", "amber", "green")}
    prev_n = {s_: (int((prev_status == s_).sum()) if len(prev) else None) for s_ in groups}
    with_alerts = cur[cur.n_alerts > 0]
    top = cur.iloc[0]
    cards = [kpi_card(f'{status_word(s_)} <span style="font-weight:500;color:#667085">({L("wards", "वडा")})</span>',
                      num(len(groups[s_])), ward_list(groups[s_]), icon, STATUS_STYLE[s_]["solid"], STATUS_STYLE[s_]["soft"],
                      delta_chip(len(groups[s_]), prev_n[s_], up_is_bad=(s_ != "green")))
             for s_, icon in (("red", "🔴"), ("amber", "🟠"), ("green", "🟢"))]
    cards += [
             kpi_card(L("Wards with indicator alerts", "चेतावनी संकेत भएका वडा"),
                      num(len(with_alerts)) if show_expl else L("hidden", "लुकाइएको"),
                      ward_list(with_alerts) if show_expl else L("opaque mode", "अपारदर्शी मोड"), "⚠️", "#7A5AF8", "#F4F3FF"),
             kpi_card(L("Highest risk this month", "यो महिना सबैभन्दा बढी जोखिम"),
                      f'{L("Ward", "वडा")} {num(int(top.ward_no))}', f'{pct(top.risk_probability)} · {status_word(top.status_eff)}', "📍",
                      BRAND, "#E6F4F1")]
    show_html('<div class="bnk bnk-kpis">' + "".join(cards) + "</div>")

    left, right = st.columns([1.08, 1], gap="medium")
    with left:
        fig, credit = geo_map(cur, show_expl)
        if fig is not None:
            show_html('<div class="bnk bnk-panel" style="padding-bottom:4px"><div class="bnk-h"><div class="bnk-h-title">'
                      + L("Ward risk map", "वडा जोखिम नक्सा") + '</div><div class="bnk-h-sub">'
                      + L("Colour = what to do · number = ward and chance of a high infant adverse-event burden in the next 3 months",
                          "रङ = के गर्ने · अंक = वडा र आगामी ३ महिनामा शिशु बिरामी धेरै हुने सम्भावना") + "</div></div></div>")
            show_fig(fig, "map_chart")
            show_html('<div class="bnk">' + map_legend(show_expl) + f'<div class="bnk-note">{esc(credit)}</div></div>')
        else:
            show_html('<div class="bnk bnk-panel"><div class="bnk-h"><div class="bnk-h-title">' + L("Ward risk map", "वडा जोखिम नक्सा")
                      + '</div><div class="bnk-h-sub">' + L("Colour = what to do · number = chance of a high infant adverse-event burden in the next 3 months",
                                                           "रङ = के गर्ने · अंक = आगामी ३ महिनामा शिशु बिरामी धेरै हुने सम्भावना")
                      + "</div></div>" + tile_map_html(cur, show_expl) + map_legend(show_expl)
                      + '<div class="bnk-note">' + L("Schematic ward layout (not to scale). For the real boundary map, see README section 5. Hover over a ward for details.",
                                                    "वडाको सांकेतिक स्थान (नापअनुसार होइन)। वास्तविक सिमाना नक्साका लागि README खण्ड ५ हेर्नुहोस्। विवरणका लागि वडामाथि माउस राख्नुहोस्।")
                      + "</div></div>")
    with right:
        show_html('<div class="bnk bnk-panel"><div class="bnk-h"><div class="bnk-h-title">' + L("Priority ranking", "प्राथमिकता क्रम")
                  + '</div><div class="bnk-h-sub">' + L("Highest risk first – start follow-up at the top", "सबैभन्दा बढी जोखिम माथि – माथिबाट फलो-अप सुरु गर्नुहोस्")
                  + "</div></div>" + ranking_html(cur, show_expl) + "</div>")
    if show_expl:
        missed = cur[(cur.risk_tier == "Low") & (cur.n_alerts > 0)]
        if len(missed):
            if NP:
                msg = ("मोडेलले <b>कम जोखिम</b> देखाए पनि चेतावनी संकेत आएका वडा — कृपया हेर्नुहोस्: "
                       + "; ".join(f"वडा {bp.npd(int(r.ward_no))} ({esc(r.alerts_np)})" for r in missed.itertuples()))
            else:
                msg = ("Model says <b>Low</b> but indicator alerts fired – please review: "
                       + "; ".join(f"Ward {int(r.ward_no)} ({esc(r.indicator_alerts)})" for r in missed.itertuples()))
            show_html(f'<div class="bnk bnk-callout warn"><span>⚠️</span><div>{msg}</div></div>')
    rc = L("Risk (%)", "जोखिम (%)")
    tbl = pd.DataFrame({L("Rank", "क्रम"): np.arange(1, len(cur) + 1), L("Ward", "वडा"): cur.ward_no,
                        L("Facility", "स्वास्थ्य संस्था"): cur.fac_disp, rc: (100 * cur.risk_probability).round(1),
                        L("Status", "अवस्था"): [status_word(x) for x in cur.status_eff], L("Model risk tier", "मोडेलको जोखिम स्तर"): cur.tier_disp})
    if show_expl:
        tbl[L("Alerts", "चेतावनी")] = cur.alerts_disp.replace("", "-")
        tbl[L("Main driver", "मुख्य कारण")] = cur.driver_disp.replace("", "-")
        tbl[L("First action", "पहिलो काम")] = [tx(plan_cur[int(w_)][0], "title") if plan_cur.get(int(w_)) else "-" for w_ in cur.ward_no]
    with st.expander(L("📋 Full table with the first action for each ward", "📋 हरेक वडाको पहिलो कामसहितको पूरा तालिका")):
        stretch(st.dataframe, tbl, hide_index=True, key="rank_table",
                column_config={rc: st.column_config.ProgressColumn(rc, min_value=0, max_value=100, format="%.0f%%")})
    st.download_button(L("⬇️ Download this month's ranking (CSV)", "⬇️ यो महिनाको प्राथमिकता सूची डाउनलोड (CSV)"),
                       tbl.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"ward_risk_ranking_{cur.period_bs.iat[0]}.csv", mime="text/csv", key="dl_rank")

# ---------------------------------------------------------------- TAB 2 ward explanation
with tab_ward:
    ward_labels = {f"Ward {x} - {cur.loc[cur.ward_no == x, 'fac_disp'].iat[0]}": x for x in wards}
    top_label = next(k for k, v in ward_labels.items() if v == int(cur.ward_no.iat[0]))
    w_label = st.selectbox(L("Choose a ward", "वडा छान्नुहोस्"), list(ward_labels.keys()),
                           index=list(ward_labels.keys()).index(top_label), key="ward_sel")
    w = ward_labels[w_label]
    r = cur[cur.ward_no == w].iloc[0]
    s = status_style(r.status_eff)
    rank = int(cur.index[cur.ward_no == w][0]) + 1
    lights = "".join(f'<span class="{"on" if k == r.status_eff else ""}" style="background:{STATUS_STYLE[k]["solid"]};--glow:{STATUS_STYLE[k]["light"]}"></span>'
                     for k in ("red", "amber", "green"))
    hidden = L("hidden", "लुकाइएको")
    facts = [(L("Priority rank", "प्राथमिकता क्रम"), f"{num(rank)} / {num(len(cur))}"),
             (L("Model risk tier", "मोडेलको जोखिम स्तर"), esc(r.tier_disp)),
             (L("Indicator alerts", "चेतावनी संकेत"), num(int(r.n_alerts)) if show_expl else hidden),
             (L("Main driver", "मुख्य कारण"), esc(r.driver_disp or "-") if show_expl else hidden)]
    sentence = (f"आगामी ३ महिनामा यस वडामा शिशु बिरामी धेरै हुने सम्भावना <b>{pct(r.risk_probability)}</b> छ।"
                if NP else f"<b>{pct(r.risk_probability)}</b> chance of a high infant adverse-event burden in the next 3 months.")
    if r.status_eff == "amber" and r.risk_tier == "Low":
        sentence += " " + L("The model rates it Low, but an indicator alert fired – so it is amber: <b>check closely</b>.",
                            "मोडेलले कम जोखिम देखाए पनि चेतावनी संकेत आएकाले यो पहेँलो छ: <b>नजिकबाट जाँच गर्नुहोस्</b>।")
    show_html(f'<div class="bnk bnk-profile" style="--c:{s["solid"]}"><div class="bnk-light">{lights}</div>'
              f'<div class="bnk-ring" style="background:conic-gradient({s["solid"]} {min(100.0, 100 * r.risk_probability):.1f}%, #EEF2F6 0)">'
              f'<div class="bnk-ring-inner"><div class="bnk-ring-val" style="color:{s["text"]}">{pct(r.risk_probability)}</div>'
              f'<div class="bnk-ring-lab">{L("risk", "जोखिम")}</div></div></div>'
              f'<div><div class="bnk-prof-ward">{L("Ward", "वडा")} {num(w)}<span class="bnk-pill" style="background:{s["soft"]};color:{s["text"]}">'
              f'{status_word(r.status_eff)}</span></div><div class="bnk-prof-fac">{esc(r.fac_disp)}</div>'
              f'<div class="bnk-prof-sent">{sentence}</div><div class="bnk-facts">'
              + "".join(f'<span class="bnk-fact">{k}: <b>{v}</b></span>' for k, v in facts) + "</div></div></div>")
    if show_expl:
        a, b = st.columns([1.08, 1], gap="medium")
        with a:
            show_html(f'<div class="bnk bnk-sec">{L("Why this ward?", "यो वडा किन?")}</div>')
            reasons = split_items(r.reasons_disp) or [L("No factor is raising risk above the municipal baseline.",
                                                       "जोखिम बढाउने कुनै कारण छैन।")]
            show_html(items_html(reasons, "up", "▲"))
            if r.lowering_disp:
                show_html(f'<div class="bnk bnk-sec" style="font-size:15px">{L("Lowering risk", "जोखिम घटाउने")}</div>'
                          + items_html(split_items(r.lowering_disp), "down", "▼"))
            if r.alerts_disp:
                show_html(f'<div class="bnk bnk-sec" style="font-size:15px">{L("Indicator alerts", "चेतावनी संकेत")}</div>'
                          + items_html([x.strip() for x in str(r.alerts_disp).split(";") if x.strip()], "alert", "!"))
            show_html(f'<div class="bnk bnk-sec">{L("What to do (priority order)", "के गर्ने? (प्राथमिकताको क्रममा)")}</div>'
                      + actions_html(plan_cur.get(int(w), [])))
            brief = ot.plan_html(L(f"Ward {w} – infant health action plan", f"वडा {bp.npd(w)} – शिशु स्वास्थ्य कार्ययोजना"),
                                 f"{L('Budhanilkantha Municipality', 'बुढानीलकण्ठ नगरपालिका')} · {month_txt}",
                                 [ward_info(r, plan_cur.get(int(w), []))], NP, bool(bundle.get("synthetic")))
            st.download_button(L("🖨️ Download this ward's action sheet (print or save as PDF)", "🖨️ यो वडाको कार्यपत्र डाउनलोड (छाप्न वा PDF)"),
                               brief.encode("utf-8"), file_name=f"ward_{w}_action_sheet_{cur.period_bs.iat[0]}.html",
                               mime="text/html", key="dl_ward_brief")
        with b:
            srow = shap_all[(shap_all.ward_no == w) & (shap_all.t == sel_t)]
            if len(srow):
                ds = driver_shap(srow.iloc[0], FEATS)
                names = [bp.DRIVER_NP.get(k, k) for k in ds.index] if NP else list(ds.index)
                lim = max(float(np.abs(ds.values).max()) * 1.5, 0.1)
                fig = go.Figure(go.Bar(x=ds.values, y=names, orientation="h", cliponaxis=False,
                                       marker=dict(color=[RAISES if v > 0 else LOWERS for v in ds.values], cornerradius=5),
                                       text=[f"{v:+.2f}" for v in ds.values], textposition="outside",
                                       textfont=dict(size=12, color=MUTED), hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
                fig.add_annotation(x=lim, y=1.0, xref="x", yref="paper", yanchor="bottom", xanchor="right", showarrow=False,
                                   text=f"<b>{L('raises risk', 'जोखिम बढाउँछ')} →</b>", font=dict(color=RAISES, size=13))
                fig.add_annotation(x=-lim, y=1.0, xref="x", yref="paper", yanchor="bottom", xanchor="left", showarrow=False,
                                   text=f"<b>← {L('lowers risk', 'जोखिम घटाउँछ')}</b>", font=dict(color=LOWERS, size=13))
                style_fig(fig, 470, L("What pushes this ward's risk up or down", "यो वडाको जोखिम के ले बढाउँछ वा घटाउँछ"), top=78)
                fig.update_layout(margin=dict(r=30))
                fig.update_xaxes(range=[-lim, lim], zerolinecolor="#98A2B3", zerolinewidth=1.5,
                                 title=dict(text=L("SHAP contribution (log-odds)", "SHAP योगदान (log-odds)"), font=dict(size=12)))
                fig.update_yaxes(tickfont=dict(size=13, color=INK))
                show_fig(fig, "shap_bar")
    else:
        show_html(f'<div class="bnk bnk-callout info"><span>🙈</span><div>{L("Opaque mode: explanations, alerts and actions are hidden.", "अपारदर्शी मोड: कारण, चेतावनी र कामहरू लुकाइएका छन्।")}</div></div>')

    fr_w = feats_all[(feats_all.ward_no == w) & (feats_all.t == sel_t)]
    if show_expl and len(fr_w):
        fr_w = fr_w.iloc[0]
        with st.expander(L("🧪 What-if: how would this ward's risk change if an indicator changed?",
                           "🧪 के भए के हुन्छ: कुनै सूचक बदलिए यो वडाको जोखिम कति हुन्छ?")):
            st.caption(L("Move a slider to see how the MODEL's risk responds. This shows what the model reacts to – it is not proof "
                         "that changing the indicator in real life would change outcomes. Longer averages (6 and 12 months) stay fixed.",
                         "स्लाइडर सार्दा मोडेलको जोखिम कसरी बदलिन्छ हेर्नुहोस्। यसले मोडेलले केलाई महत्त्व दिन्छ भन्ने देखाउँछ – वास्तविक "
                         "जीवनमा सूचक बदल्दा नतिजा बदलिन्छ भन्ने प्रमाण होइन। ६ र १२ महिनाका औसत उस्तै राखिन्छन्।"))

            def _v(col, scale, lo, hi, step, default):
                """Slider start value: the ward's own value, rounded to the slider step."""
                x = pd.to_numeric(pd.Series([fr_w.get(col, np.nan)]), errors="coerce").iat[0]
                x = default if pd.isna(x) else x * scale
                return float(np.clip(round(round(x / step) * step, 4), lo, hi))

            kp = f"{w}_{sel_t}"
            vdr = pd.to_numeric(pd.Series([fr_w.get("vaccine_default_rate", np.nan)]), errors="coerce").iat[0]
            d_anc = -_v("maternal_attendance_decline_index", 100, -50, 90, 1, 0)
            d_pen = float(np.clip(round(100 * (1 - vdr)) if pd.notna(vdr) else 100, 20, 200))
            d_mr1 = _v("mr1_completion_rate", 100, 0, 200, 1, 100)
            d_lbw = _v("lbw_proportion_3m", 100, 0, 40, 0.1, 0)
            ill_hi = float(max(300, 5 * round(1.5 * _v("lag_adverse_rate_3m", 1, 0, 1e6, 1, 0) / 5)))
            d_ill = _v("lag_adverse_rate_3m", 1, 0, ill_hi, 1, 0)
            g1, g2, g3 = st.columns(3)
            v_anc = g1.slider(L("ANC visits compared with usual (%)", "सामान्यको तुलनामा गर्भवती जाँच (%)"), -90.0, 50.0, d_anc, 1.0, format="%+.0f%%", key=f"wi_anc_{kp}")
            v_pen = g2.slider(L("Penta-2 as % of Penta-1", "पेन्टा दोस्रो, पहिलोको %"), 20.0, 200.0, d_pen, 1.0, format="%.0f%%", key=f"wi_pen_{kp}")
            v_mr1 = g3.slider(L("MR1 as % of Penta-3 six months earlier", "६ महिनाअघिको पेन्टा तेस्रोको तुलनामा MR1 (%)"), 0.0, 200.0, d_mr1, 1.0, format="%.0f%%", key=f"wi_mr1_{kp}")
            g4, g5, g6 = st.columns(3)
            v_lbw = g4.slider(L("Low-birth-weight share, last 3 months (%)", "कम तौलका शिशु, पछिल्लो ३ महिना (%)"), 0.0, 40.0, d_lbw, 0.1, format="%.1f%%", key=f"wi_lbw_{kp}")
            v_ill = g5.slider(L("Recent infant illness (per 1,000 infants)", "हालैका शिशु बिरामी (प्रति १,००० शिशु)"), 0.0, ill_hi, d_ill, 1.0, format="%.0f", key=f"wi_ill_{kp}")
            changes = {}
            if v_anc != d_anc:
                changes["maternal_attendance_decline_index"] = -v_anc / 100
            if v_pen != d_pen:
                changes["vaccine_default_rate"] = 1 - v_pen / 100
            if v_mr1 != d_mr1:
                changes["mr1_completion_rate"] = v_mr1 / 100
            if v_lbw != d_lbw:
                changes["lbw_proportion_3m"] = v_lbw / 100
            if v_ill != d_ill:
                changes["lag_adverse_rate_3m"] = v_ill
            wi = ot.what_if(fr_w, bundle, changes)
            tier_w = {"High": L("High", "उच्च"), "Medium": L("Medium", "मध्यम"), "Low": L("Low", "कम")}
            dpp = 100 * (wi["p_after"] - wi["p_before"])
            colr = RAISES if dpp > 0.05 else (LOWERS if dpp < -0.05 else MUTED)
            show_html(f'<div class="bnk bnk-whatif"><div><div class="l">{L("Risk now", "अहिलेको जोखिम")}</div><div class="v">{pct(wi["p_before"])}</div>'
                      f'<div class="l">{tier_w[wi["tier_before"]]}</div></div>'
                      f'<div><div class="l">{L("Risk with your changes", "तपाईंको परिवर्तनपछि जोखिम")}</div><div class="v" style="color:{colr}">{pct(wi["p_after"])}</div>'
                      f'<div class="l">{tier_w[wi["tier_after"]]} · {num(f"{dpp:+.1f}")} {L("points", "बिन्दु")}</div></div>'
                      f'<div><div class="l">{L("Indicator alerts with your changes", "परिवर्तनपछि चेतावनी संकेत")}</div>'
                      f'<div class="v">{num(len(wi["alerts_after"]))}</div><div class="l">'
                      + esc("; ".join(bp.ALERT_NP.get(a_, a_) if NP else a_ for a_ in wi["alerts_after"]) or L("none", "छैन"))
                      + "</div></div></div>")
            if g6.button(L("↺ Reset sliders", "↺ स्लाइडर पहिलेजस्तै"), key="wi_reset"):
                for k_ in [k_ for k_ in st.session_state.keys() if str(k_).startswith("wi_") and str(k_) != "wi_reset"]:
                    del st.session_state[k_]
                st.rerun()

    hist = preds[preds.ward_no == w].sort_values("t")
    tau, tau_m = float(bundle["tau"]), float(bundle["tau_medium"])
    ymax = max(tau * 1.6, float(hist.risk_probability.max()) * 1.12)
    fig = go.Figure()
    for y0, y1, t in [(0, tau_m, "Low"), (tau_m, tau, "Medium"), (tau, ymax, "High")]:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=TIER_STYLE[t]["soft"], opacity=1, line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=hist.period_bs, y=hist.risk_probability, mode="lines", name=L("risk", "जोखिम"),
                             line=dict(color="#0B4F6C", width=2.4), hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
    sel = hist[hist.t == sel_t]
    fig.add_trace(go.Scatter(x=sel.period_bs, y=sel.risk_probability, mode="markers", name=L("selected month", "छानिएको महिना"),
                             marker=dict(size=14, color=s["solid"], line=dict(color="#FFFFFF", width=2.5)),
                             hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
    fig.add_hline(y=tau, line_dash="dot", line_color=TIER_STYLE["High"]["solid"], line_width=1.3,
                  annotation_text=L("High-risk threshold", "उच्च जोखिमको सीमा"), annotation_position="top left",
                  annotation_font=dict(color=TIER_STYLE["High"]["text"], size=12))
    style_fig(fig, 320, L(f"Ward {w}: risk month by month", f"वडा {bp.npd(w)}: महिनैपिच्छे जोखिम"))
    fig.update_yaxes(range=[0, ymax], tickformat=".0%")
    fig.update_xaxes(nticks=14, showgrid=False)
    show_fig(fig, "risk_hist")
    st.caption(L("Historical risk uses the deployment model trained on all labelled months (context only). "
                 "Unbiased performance is on the Model performance tab.",
                 "पुरानो जोखिम सबै महिनामा तालिम दिइएको मोडेलबाट (सन्दर्भका लागि मात्र)। निष्पक्ष कार्यक्षमता 'मोडेलको कार्यक्षमता' ट्याबमा।"))
    if show_expl:
        show_html(f'<div class="bnk bnk-sec" style="margin-top:8px">{L("Key indicators for this ward", "यस वडाका मुख्य सूचक")}</div>')
        indicators = [
            ("maternal_attendance_decline_index", L("ANC attendance decline", "गर्भवती जाँचमा कमी"), "#7A5AF8", 0.35,
             lambda v: num(f"{100 * v:+.0f}") + "%"),
            ("lbw_proportion_3m", L("Low birth weight (3 months)", "कम तौलका शिशु (३ महिना)"), "#F79009", 0.18,
             lambda v: pct(v, 1)),
            ("mr1_completion_rate", L("MR1 completion (9 months)", "दादुरा-रुबेला पहिलो मात्रा"), "#1570EF", 0.45,
             lambda v: pct(v)),
            ("lag_adverse_rate_3m", L("Recent infant illness (per 1,000)", "हालैका शिशु बिरामी (प्रति १,०००)"), "#D92D20", None,
             lambda v: num(f"{v:.0f}"))]
        grid = st.columns(4)
        for (c, lab, colr, thr, fmt), col in zip(indicators, grid):
            if c not in hist.columns:
                continue
            y = pd.to_numeric(hist[c], errors="coerce")
            now = pd.to_numeric(pd.Series([r.get(c, np.nan)]), errors="coerce").iat[0]
            lo, hi = y.quantile(0.02), y.quantile(0.98)
            if thr is not None:
                lo, hi = min(lo, thr), max(hi, thr)
            pad = (hi - lo) * 0.12 if hi > lo else 0.1
            f2 = go.Figure(go.Scatter(x=hist.period_bs, y=y, mode="lines", line=dict(width=2, color=colr), fill="tozeroy",
                                      fillcolor="rgba(16,24,40,0.04)", hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
            if thr is not None:
                f2.add_hline(y=thr, line_dash="dot", line_color="#98A2B3", line_width=1,
                             annotation_text=L("alert level", "चेतावनी सीमा"), annotation_position="top left",
                             annotation_font=dict(size=10, color=FAINT))
            value = fmt(now) if pd.notna(now) else L("n/a", "उपलब्ध छैन")
            style_fig(f2, 196, top=70)
            f2.add_annotation(x=0, y=1, xref="paper", yref="paper", xanchor="left", yanchor="bottom", yshift=34,
                              showarrow=False, text=lab, font=dict(size=13, color=MUTED))
            f2.add_annotation(x=0, y=1, xref="paper", yref="paper", xanchor="left", yanchor="bottom", yshift=4,
                              showarrow=False, text=f"<b>{value}</b>", font=dict(size=23, color=INK))
            f2.update_xaxes(visible=False)
            f2.update_yaxes(range=[lo - pad, hi + pad], showticklabels=False, showgrid=False, zeroline=False)
            with col:
                show_fig(f2, f"trend_{c}")

# ---------------------------------------------------------------- TAB 3 action plan
HIDDEN_MSG = ("Opaque mode: the action plan is built from the explanations and alerts, so it is hidden.",
              "अपारदर्शी मोड: कार्ययोजना कारण र चेतावनीबाट बन्ने भएकाले लुकाइएको छ।")
with tab_plan:
    section(L(f"Monthly action plan – {month_txt}", f"मासिक कार्ययोजना – {month_txt}"),
            L("What each ward should do, who does it, by when, and what to check next month. Urgent items come from indicator "
              "alerts; the rest come from the reasons behind the risk, only where the ward's own counts show a problem.",
              "हरेक वडामा के गर्ने, कसले, कहिलेसम्म र अर्को महिना के जाँच्ने। तुरुन्त गर्नुपर्ने काम चेतावनी संकेतबाट आउँछन्; अरू काम "
              "जोखिमका कारणबाट, वडाको आफ्नै तथ्यांकमा समस्या देखिएमा मात्र।"))
    if not show_expl:
        show_html(f'<div class="bnk bnk-callout info"><span>🙈</span><div>{L(*HIDDEN_MSG)}</div></div>')
    else:
        order = [int(x) for x in cur.ward_no]
        act_w = [w_ for w_ in order if not is_routine(plan_cur.get(w_, []))]
        n_urgent = sum(it["urgent"] for w_ in order for it in plan_cur.get(w_, []))
        n_visits = sum(it["visits"] for w_ in order for it in plan_cur.get(w_, []))
        n_sess = sum(it["sessions"] for w_ in order for it in plan_cur.get(w_, []))
        rep_now = counts_all[counts_all.t == sel_t]
        n_rep = int((rep_now.report_missing == 0).sum()) if "report_missing" in rep_now.columns and len(rep_now) else len(cur)
        missing_w = sorted(int(x) for x in rep_now.loc[rep_now.report_missing == 1, "ward_no"]) if n_rep < len(cur) else []
        cards = [kpi_card(L("Wards needing action", "काम गर्नुपर्ने वडा"), num(len(act_w)),
                          (L("Wards ", "वडा ") + " · ".join(num(x) for x in act_w)) if act_w else L("none", "छैन"), "📌", BRAND, "#E6F4F1"),
                 kpi_card(L("Urgent actions", "तुरुन्त गर्नुपर्ने काम"), num(n_urgent), L("from alerts and death reviews", "चेतावनी र मृत्यु समीक्षाबाट"),
                          "⚠️", TIER_STYLE["High"]["solid"], TIER_STYLE["High"]["soft"]),
                 kpi_card(L("Home visits needed", "आवश्यक घरभेट"), num(f"{n_visits:,}"),
                          L("estimate · see Outreach planner", "अनुमान · घरभेट योजना हेर्नुहोस्"), "🏠", "#7A5AF8", "#F4F3FF"),
                 kpi_card(L("Extra sessions", "थप सत्र"), num(n_sess),
                          L(f"immunisation / outreach, where at least {ot.SESSION_MIN} infants wait",
                            f"खोप / आउटरिच, कम्तीमा {bp.npd(ot.SESSION_MIN)} शिशु बाँकी भए"),
                          "💉", "#1570EF", "#EFF8FF"),
                 kpi_card(L("Reports received", "प्राप्त प्रतिवेदन"), f"{num(n_rep)} / {num(len(cur))}",
                          (L("missing: ward ", "छुटेको: वडा ") + ", ".join(num(x) for x in missing_w)) if missing_w else L("all received", "सबै प्राप्त"),
                          "📄", "#475467", "#F2F4F7")]
        show_html('<div class="bnk bnk-kpis">' + "".join(cards) + "</div>")
        routine_w = [w_ for w_ in order if w_ not in act_w]
        if NP:
            summ = (f"यो महिना {bp.npd(len(act_w))} वडामा काम गर्नुपर्छ" + (f" (वडा {', '.join(bp.npd(x) for x in act_w)})" if act_w else "")
                    + f"; {bp.npd(n_urgent)} वटा तुरुन्त गर्नुपर्ने काम। करिब {bp.npd(n_visits)} घरभेट र {bp.npd(n_sess)} थप सत्र आवश्यक। "
                    f"{bp.npd(n_rep)}/{bp.npd(len(cur))} प्रतिवेदन प्राप्त।")
        else:
            summ = (f"This month {len(act_w)} ward(s) need action" + (f" (wards {', '.join(map(str, act_w))})" if act_w else "")
                    + f"; {n_urgent} urgent action(s). About {n_visits:,} home visits and {n_sess} extra session(s) are needed. "
                    f"{n_rep} of {len(cur)} monthly reports received.")
        show_html(f'<div class="bnk bnk-summary">📝 <b>{L("Summary for the meeting minutes", "बैठकको माइन्युटका लागि सारांश")}:</b> {esc(summ)}</div>')
        infos = [ward_info(r_, plan_cur.get(int(r_.ward_no), [])) for r_ in cur.itertuples()]
        prev_vals, now_vals = values_at(sel_t - 1), values_at(sel_t)
        fu = ot.follow_up({w_: plan_prev[w_] for w_ in plan_prev if not is_routine(plan_prev[w_])}, prev_vals, now_vals) if plan_prev else None
        d1, d2 = st.columns(2)
        d1.download_button(L("🖨️ Download the printable action plan (all wards)", "🖨️ छाप्न मिल्ने कार्ययोजना डाउनलोड (सबै वडा)"),
                           ot.plan_html(L("Monthly infant health action plan", "मासिक शिशु स्वास्थ्य कार्ययोजना"),
                                        f"{L('Budhanilkantha Municipality', 'बुढानीलकण्ठ नगरपालिका')} · {month_txt} · "
                                        f"{L('forecast for the next 3 months', 'आगामी ३ महिनाको पूर्वानुमान')}",
                                        infos, NP, bool(bundle.get("synthetic")), fu, summ).encode("utf-8"),
                           file_name=f"action_plan_{cur.period_bs.iat[0]}.html", mime="text/html", key="dl_plan_html", type="primary")
        d2.download_button(L("⬇️ Download the action list (CSV, opens in Excel)", "⬇️ कामको सूची डाउनलोड (CSV, Excel मा खुल्छ)"),
                           ot.plan_table(infos, NP).to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"action_list_{cur.period_bs.iat[0]}.csv", mime="text/csv", key="dl_plan_csv")
        view = st.radio(L("View", "हेर्ने तरिका"), [L("By ward", "वडाअनुसार"), L("By responsible person", "जिम्मेवार व्यक्तिअनुसार")],
                        horizontal=True, key="plan_view")
        if view == L("By ward", "वडाअनुसार"):
            cols = st.columns(2, gap="medium")
            for i, r_ in enumerate(r_ for r_ in cur.itertuples() if int(r_.ward_no) in act_w):
                s_ = status_style(r_.status_eff)
                with cols[i % 2]:
                    show_html(f'<div class="bnk bnk-wplan" style="--c:{s_["solid"]}"><div class="bnk-wplan-h"><div><span class="n">'
                              f'{L("Ward", "वडा")} {num(int(r_.ward_no))}</span><span class="bnk-pill" style="background:{s_["soft"]};color:{s_["text"]}">'
                              f'{status_word(r_.status_eff)}</span><div class="f">{esc(r_.fac_disp)}</div></div>'
                              f'<div class="r">{L("risk", "जोखिम")} {pct(r_.risk_probability)}</div></div>'
                              + actions_html(plan_cur.get(int(r_.ward_no), [])) + "</div>")
            if routine_w:
                show_html(f'<div class="bnk bnk-callout info"><span>✅</span><div><b>{L("Routine monitoring only", "नियमित अनुगमन मात्र")}:</b> '
                          + L("wards ", "वडा ") + ", ".join(num(x) for x in routine_w) + "</div></div>")
        else:
            by_role = {}
            for w_ in act_w:
                for it in plan_cur.get(w_, []):
                    for role in tx(it, "who").split(" + "):
                        by_role.setdefault(role, []).append((w_, it))
            for role, lst in sorted(by_role.items(), key=lambda kv: -len(kv[1])):
                rows_ = "".join(f'<div class="bnk-role-row"><div><b>{L("Ward", "वडा")} {num(w_)}</b></div><div>{"⚠ " if it["urgent"] else ""}'
                                f'{it["icon"]} {esc(tx(it, "title"))}</div><div class="w">🗓️ {esc(tx(it, "when"))}</div></div>' for w_, it in lst)
                show_html(f'<div class="bnk bnk-role"><div class="bnk-role-h">👤 {esc(role)} · {num(len(lst))}</div>{rows_}</div>')
        section(L("Follow-up: did last month's actions move the indicators?", "फलो-अप: गत महिनाका कामपछि सूचक सुध्रिए?"),
                L("Each row is an action from last month's plan and the indicator it aimed at. Three-month figures overlap, so expect "
                  "gradual change. A change does not prove the action caused it.",
                  "हरेक पङ्क्ति गत महिनाको कार्ययोजनाको एउटा काम र त्यसले लक्ष्य गरेको सूचक हो। ३ महिनाका तथ्यांक खप्टिने भएकाले परिवर्तन "
                  "बिस्तारै देखिन्छ। परिवर्तन भयो भन्दैमा कामले नै गराएको प्रमाण होइन।"))
        if fu is None or not len(fu):
            show_html(f'<div class="bnk bnk-callout info"><span>ℹ️</span><div>{L("No previous month with actions to follow up.", "फलो-अप गर्नुपर्ने गत महिनाको काम छैन।")}</div></div>')
        else:
            word = {"better": ("✅ " + L("better", "सुधार"), "#DCFAE6", "#067647"), "same": ("➖ " + L("no change", "उस्तै"), "#F2F4F7", "#475467"),
                    "worse": ("⚠ " + L("worse", "बिग्रियो"), "#FEE4E2", "#B42318"), "n/a": (L("n/a", "उपलब्ध छैन"), "#F2F4F7", "#667085")}
            head = (f'<div class="bnk-fu h"><div>{L("Ward", "वडा")}</div><div>{L("Last month’s action", "गत महिनाको काम")}</div>'
                    f'<div class="ind">{L("Indicator", "सूचक")}</div><div>{L("Last month", "गत महिना")}</div><div>{L("Now", "अहिले")}</div>'
                    f'<div>{L("Result", "नतिजा")}</div></div>')
            body = "".join(f'<div class="bnk-fu"><div><b>{num(int(x.ward_no))}</b></div><div>{esc(x.action_np if NP else x.action_en)}</div>'
                           f'<div class="ind">{esc(x.indicator_np if NP else x.indicator_en)}</div><div>{ot.fmt_value(x.before, x.format, NP)}</div>'
                           f'<div><b>{ot.fmt_value(x.now, x.format, NP)}</b></div><div><span class="bnk-pill" style="margin:0;background:{word[x.verdict][1]};'
                           f'color:{word[x.verdict][2]}">{word[x.verdict][0]}</span></div></div>' for x in fu.itertuples())
            show_html('<div class="bnk" style="border:1px solid #E4E7EC;border-radius:12px;overflow:hidden;margin-bottom:12px">' + head + body + "</div>")
        with st.expander(L("ℹ️ How the plan is made", "ℹ️ कार्ययोजना कसरी बन्छ")):
            st.markdown(L(
                "1. **Indicator alerts first** – each alert gives an urgent action (illness cluster, missing report, ANC drop, low birth "
                "weight, MR1, Penta). A death reported this month always gets a death review.\n"
                "2. **Then the reasons behind the risk** (SHAP drivers), largest first – but only when the ward's own HMIS counts show a "
                "concrete problem, e.g. infants who missed a dose. The model can rate a driver as risk-raising for reasons a field team "
                "cannot act on (such as high recorded coverage in a well-served ward); those give no action.\n"
                "3. **Then structural actions** – support for poor families and seasonal stock.\n"
                "4. **Numbers are estimates** from routine counts (e.g. Penta-1 minus Penta-2 doses), not name lists. Use the registers "
                "to find the actual infants. One infant can appear in more than one estimate.\n"
                "5. Wards with low risk and no alert get **routine monitoring**.",
                "१. **पहिले चेतावनी संकेत** – हरेक चेतावनीले एउटा तुरुन्त काम दिन्छ। यो महिना मृत्यु दर्ता भएमा सधैँ मृत्यु समीक्षा।\n"
                "२. **त्यसपछि जोखिमका कारण** (SHAP), ठूलोदेखि – तर वडाको आफ्नै HMIS तथ्यांकमा ठोस समस्या (जस्तै खोप छुटेका शिशु) देखिएमा मात्र।\n"
                "३. **त्यसपछि संरचनागत काम** – कमजोर आर्थिक अवस्थाका परिवारलाई सहयोग र मौसमी औषधि मौज्दात।\n"
                "४. **संख्या अनुमान हुन्** (जस्तै पेन्टा पहिलो घटाउ दोस्रो), नामसहितको सूची होइन। वास्तविक शिशु रजिष्टरबाट खोज्नुहोस्।\n"
                "५. कम जोखिम र चेतावनी नभएका वडामा **नियमित अनुगमन**।"))

# ---------------------------------------------------------------- TAB 4 outreach planner
with tab_reach:
    section(L("Outreach planner – share this month's home visits and extra sessions", "घरभेट योजना – यो महिनाका घरभेट र थप सत्र बाँडफाँट"),
            L("Enter what is available. The planner shares it across wards using the action plan's estimates of need.",
              "उपलब्ध स्रोत लेख्नुहोस्। कार्ययोजनाको आवश्यकता अनुमानअनुसार वडाहरूमा बाँडिन्छ।"))
    if not show_expl:
        show_html(f'<div class="bnk bnk-callout info"><span>🙈</span><div>{L(*HIDDEN_MSG)}</div></div>')
    else:
        i1, i2, i3, i4 = st.columns([1, 1, 1, 1.3])
        n_fchv = i1.number_input(L("FCHVs available", "उपलब्ध स्वयंसेविका"), 0, 2000, 105, 1, key="plan_fchv",
                                 help=L("Municipal total; change it if some are unavailable.", "नगरपालिकाको जम्मा संख्या; कोही उपलब्ध नभए घटाउनुहोस्।"))
        per = i2.number_input(L("Extra home visits per FCHV this month", "हरेक स्वयंसेविकाले यो महिना गर्न सक्ने थप घरभेट"), 0, 50, 2, 1, key="plan_each")
        n_s = i3.number_input(L("Extra immunisation / outreach sessions", "थप खोप / आउटरिच सत्र"), 0, 50, 2, 1, key="plan_sessions")
        meth = i4.radio(L("How to share", "बाँड्ने तरिका"), [L("Highest priority first", "उच्च प्राथमिकतालाई पहिले"), L("In proportion to need", "आवश्यकताको अनुपातमा")],
                        key="plan_method")
        need = pd.DataFrame([{"ward_no": int(r_.ward_no), "status": r_.status_eff, "risk_probability": float(r_.risk_probability),
                              "visits_needed": sum(it["visits"] for it in plan_cur.get(int(r_.ward_no), [])),
                              "visits_urgent": sum(it["visits"] for it in plan_cur.get(int(r_.ward_no), []) if it["urgent"]),
                              "sessions_needed": sum(it["sessions"] for it in plan_cur.get(int(r_.ward_no), []))} for r_ in cur.itertuples()])
        avail = int(n_fchv) * int(per)
        al = ot.plan_outreach(need, avail, int(n_s), "priority" if meth == L("Highest priority first", "उच्च प्राथमिकतालाई पहिले") else "proportional")
        tot_need, tot_al = int(al.visits_needed.sum()), int(al.visits_allocated.sum())
        full = int(((al.visits_needed > 0) & (al.visits_uncovered == 0)).sum())
        with_need = int((al.visits_needed > 0).sum())
        show_html('<div class="bnk bnk-kpis four">' + "".join([
            kpi_card(L("Home visits needed", "आवश्यक घरभेट"), num(f"{tot_need:,}"), L("estimate from the action plan", "कार्ययोजनाबाट अनुमान"), "🏠", "#7A5AF8", "#F4F3FF"),
            kpi_card(L("Home visits available", "उपलब्ध घरभेट"), num(f"{avail:,}"), f"{num(int(n_fchv))} × {num(int(per))}", "👩‍⚕️", BRAND, "#E6F4F1"),
            kpi_card(L("Need covered", "पूरा हुने आवश्यकता"), pct(tot_al / tot_need) if tot_need else "–",
                     L(f"{full} of {with_need} wards fully covered", f"{bp.npd(with_need)} मध्ये {bp.npd(full)} वडा पूरै"), "🎯",
                     TIER_STYLE["Low"]["solid"], TIER_STYLE["Low"]["soft"]),
            kpi_card(L("Extra sessions given", "दिइएका थप सत्र"), f"{num(int(al.sessions_allocated.sum()))} / {num(int(al.sessions_needed.sum()))}",
                     L("allocated / suggested", "दिइएको / सुझाव"), "💉", "#1570EF", "#EFF8FF")]) + "</div>")
        if tot_need > avail:
            short = al[al.visits_uncovered > 0]
            show_html(f'<div class="bnk bnk-callout warn"><span>⚠️</span><div>'
                      + L(f"Not enough visits: {tot_need - avail:,} needed visits are not covered (wards "
                          f"{', '.join(map(str, short.ward_no))}). Ask the ward offices or partners for help, or move routine visits.",
                          f"घरभेट पुगेन: {bp.npd(tot_need - avail)} आवश्यक घरभेट बाँकी (वडा {', '.join(bp.npd(x) for x in short.ward_no)})। "
                          "वडा कार्यालय वा साझेदारसँग सहयोग माग्नुहोस्, वा नियमित घरभेट सार्नुहोस्।") + "</div></div>")
        shown = al[al.visits_needed > 0]
        if len(shown):
            names = [f'{L("Ward", "वडा")} {num(int(x))}' for x in shown.ward_no]
            fig = go.Figure([
                go.Bar(y=names, x=shown.visits_needed, orientation="h", name=L("needed", "आवश्यक"), marker_color="#E4E7EC", marker_cornerradius=5,
                       hovertemplate="%{y}: %{x} " + L("needed", "आवश्यक") + "<extra></extra>"),
                go.Bar(y=names, x=shown.visits_allocated, orientation="h", name=L("allocated", "दिइएको"), marker_cornerradius=5,
                       marker_color=[status_style(x)["solid"] for x in shown.status], text=[num(int(v)) for v in shown.visits_allocated],
                       textposition="outside", hovertemplate="%{y}: %{x} " + L("allocated", "दिइएको") + "<extra></extra>")])
            style_fig(fig, max(260, 46 * len(shown) + 90), L("Home visits per ward", "वडाअनुसार घरभेट"), legend=True)
            fig.update_layout(barmode="overlay", bargap=0.35, legend=dict(orientation="h", y=-0.12, x=0))
            fig.update_xaxes(range=[0, max(1.0, float(shown.visits_needed.max())) * 1.15])
            fig.update_yaxes(autorange="reversed", tickfont=dict(size=13, color=INK))
            show_fig(fig, "reach_bars")
        tbl2 = pd.DataFrame({L("Priority", "प्राथमिकता"): al.priority, L("Ward", "वडा"): al.ward_no,
                             L("Status", "अवस्था"): [status_word(x) for x in al.status], L("Risk (%)", "जोखिम (%)"): (100 * al.risk_probability).round(1),
                             L("Visits needed", "आवश्यक घरभेट"): al.visits_needed, L("Visits allocated", "दिइएको घरभेट"): al.visits_allocated,
                             L("Not covered", "बाँकी"): al.visits_uncovered, L("Extra sessions", "थप सत्र"): al.sessions_allocated})
        stretch(st.dataframe, tbl2, hide_index=True, key="reach_table")
        st.download_button(L("⬇️ Download the allocation (CSV)", "⬇️ बाँडफाँट डाउनलोड (CSV)"), tbl2.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"outreach_allocation_{cur.period_bs.iat[0]}.csv", mime="text/csv", key="dl_alloc")
        st.caption(L("Visits for urgent actions (indicator alerts) always come first, in every ward. The rest: 'Highest priority first' serves "
                     "red wards, then amber, then green (higher risk first) until visits run out; 'In proportion to need' gives every ward "
                     "with a need a share. Extra sessions go in priority order. Estimates can overlap (one infant may have missed two doses).",
                     "तुरुन्त गर्नुपर्ने कामका घरभेट (चेतावनी संकेत) सबै वडामा पहिले दिइन्छ। बाँकी: 'उच्च प्राथमिकतालाई पहिले' मा रातो, "
                     "पहेँलो, अनि हरियो वडा (बढी जोखिम पहिले) घरभेट नसकिउन्जेल; 'आवश्यकताको अनुपातमा' मा आवश्यकता भएका सबै वडाले केही "
                     "पाउँछन्। थप सत्र प्राथमिकताक्रममा। अनुमान खप्टिन सक्छन्।"))

# ---------------------------------------------------------------- TAB 5 upload
with tab_up:
    section(L("Upload a monthly HMIS export", "मासिक HMIS फाइल अपलोड गर्नुहोस्"),
            L("The file stays on this computer – nothing is uploaded to the internet.", "फाइल यही कम्प्युटरमा रहन्छ – इन्टरनेटमा पठाइँदैन।"))
    steps = [(L("Get the template", "नमुना लिनुहोस्"), L("Download the empty CSV template below.", "तलको खाली CSV नमुना डाउनलोड गर्नुहोस्।")),
             (L("Fill in the month", "महिनाको तथ्यांक भर्नुहोस्"), L("One CSV per ward, or one CSV with all wards.", "हरेक वडाको एउटा, वा सबै वडाको एउटै CSV।")),
             (L("Process", "प्रशोधन गर्नुहोस्"), L("Choose the file(s) and press Process.", "फाइल छानेर Process थिच्नुहोस्।")),
             (L("Save", "सुरक्षित गर्नुहोस्"), L("Keep the new months in the history.", "नयाँ महिना इतिहासमा राख्नुहोस्।"))]
    show_html('<div class="bnk bnk-steps">' + "".join(
        f'<div class="bnk-step"><div class="bnk-step-no">{num(i)}</div><div class="bnk-step-title">{t}</div><div class="bnk-step-text">{d}</div></div>'
        for i, (t, d) in enumerate(steps, 1)) + "</div>")
    st.markdown("Use the same column format as `data/raw_hmis_by_ward/Ward_XX_raw_hmis.csv`. The file is combined with "
                "the stored history, cleaned (Nepali digits, duplicates, outliers, missing reports) and scored with the "
                "trained model.")
    tmpl_file = sorted(bp.RAW_DIR.glob("*.csv"))[0]
    st.download_button(L("⬇️ Download an empty template (CSV)", "⬇️ खाली नमुना डाउनलोड (CSV)"),
                       ",".join(bp.read_csv_any(tmpl_file).columns).encode("utf-8-sig") + b"\n",
                       file_name="HMIS_upload_template.csv", mime="text/csv", key="dl_tmpl")
    files = st.file_uploader(L("Choose CSV file(s)", "CSV फाइल छान्नुहोस्"), type="csv", accept_multiple_files=True, key="uploader")
    demo_dir = bp.DATA_DIR / "demo_uploads"
    cA, cB = st.columns(2)
    run_up = cA.button(L("▶️ Process uploaded file(s)", "▶️ अपलोड गरिएको फाइल प्रशोधन"), type="primary", disabled=not files,
                       key="process_btn")
    run_demo = cB.button(L("🧪 Try the demo files (Shrawan + Bhadra 2083)", "🧪 नमुना फाइल चलाउनुहोस् (साउन + भदौ २०८३)"),
                         disabled=not demo_dir.exists(), key="demo_btn")
    frames = None
    if run_up and files:
        frames = [bp.read_csv_any(f) for f in files]
    elif run_demo:
        frames = [bp.read_csv_any(f) for f in sorted(demo_dir.glob("*.csv"))]
    if frames is not None:
        msgs = bp.validate_upload(frames, bundle["census"])
        st.session_state.up_msgs = msgs
        if any(m["level"] == "error" for m in msgs):
            frames = None
            st.session_state.up_frames = None
    if frames is not None:
        st.session_state.up_frames = frames
        try:
            with st.spinner("Cleaning, engineering features and scoring ..."):
                res = bp.score_new_data(frames, bundle)
            for c in TEXT_COLS:
                if c in res["predictions"].columns:
                    res["predictions"][c] = res["predictions"][c].fillna("")
            st.session_state.up_preds = pd.concat([st.session_state.up_preds, res["predictions"]], ignore_index=True)
            st.session_state.up_shap = pd.concat([st.session_state.up_shap, res["shap"]], ignore_index=True)
            uf, uc = upload_extras(res)
            st.session_state.up_feats = pd.concat([st.session_state.up_feats, uf], ignore_index=True)
            st.session_state.up_counts = pd.concat([st.session_state.up_counts, uc], ignore_index=True)
            st.session_state.up_checks = res["checks"]
            st.success("Upload processed. Choose the new reporting month in the sidebar to see it on the map.")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not process the upload: {e}")
    for m in st.session_state.get("up_msgs", []):
        text = m["np"] if NP else m["en"]
        {"error": st.error, "warning": st.warning}.get(m["level"], st.info)(text)
    if st.session_state.get("up_frames") is not None and len(st.session_state.up_preds):
        if st.button("💾 सुरक्षित गर्नुहोस् (इतिहासमा राख्नुहोस्)" if NP else "💾 Save these months to the history (keep after closing)",
                     key="save_up", type="primary"):
            path = bp.save_upload(st.session_state.up_frames)
            st.session_state.up_frames = None
            st.cache_data.clear()
            st.success(("सुरक्षित भयो: " if NP else "Saved: ") + path.name)
    if st.session_state.up_checks:
        show_html(f'<div class="bnk bnk-sec" style="font-size:15px">{L("Last upload – data-quality checks", "पछिल्लो अपलोड – तथ्यांक गुणस्तर जाँच")}</div>')
        stretch(st.dataframe, pd.DataFrame([st.session_state.up_checks]).T.rename(columns={0: "value"}).astype(str), key="up_checks")
    if len(st.session_state.up_preds):
        up = st.session_state.up_preds.sort_values(["t", "risk_probability"], ascending=[True, False])
        show = up[["period_bs", "ward_no", "health_facility", "risk_probability", "risk_tier"]
                  + (["indicator_alerts", "top_driver"] if show_expl else [])].copy()
        show["risk_probability"] = (100 * show.risk_probability).round(1)
        stretch(st.dataframe, show, hide_index=True, key="up_table",
                column_config={"risk_probability": st.column_config.ProgressColumn("risk (%)", min_value=0, max_value=100,
                                                                                   format="%.0f%%")})
        st.download_button("⬇️ Download scored upload (CSV)", up.to_csv(index=False).encode("utf-8-sig"),
                           file_name="scored_upload.csv", mime="text/csv", key="dl_up")
        if st.button("🗑️ Clear uploaded months", key="clear_up"):
            st.session_state.up_preds = pd.DataFrame(); st.session_state.up_shap = pd.DataFrame()
            st.session_state.up_feats = pd.DataFrame(); st.session_state.up_counts = pd.DataFrame()
            st.session_state.up_checks = None
            st.session_state.up_msgs = []
            st.session_state.up_frames = None
            st.rerun()

# ---------------------------------------------------------------- TAB 6 performance
with tab_perf:
    section("Hold-out test performance (FY 2080/81 – 2082/83)",
            "How well each model ranked wards in years it never saw during training. AUC: 0.5 = guessing, 1.0 = perfect.")
    tm = read_out("test_metrics.csv")
    if tm is not None:
        order = ["XGBoost", "Random Forest", "Logistic Regression", "Random baseline"]
        tm = tm.assign(_o=tm.model.map({m: i for i, m in enumerate(order)}).fillna(9)).sort_values("_o")
        cards = []
        for m in tm.itertuples():
            main = m.model == "XGBoost"
            rows = [("Weighted F1", getattr(m, "weighted_f1", np.nan)), ("Sensitivity", getattr(m, "sensitivity", np.nan)),
                    ("Specificity", getattr(m, "specificity", np.nan)), ("Brier score", getattr(m, "brier", np.nan))]
            cards.append(f'<div class="bnk-model{" main" if main else ""}"><div class="bnk-model-name">{esc(m.model)}'
                         + ('<span class="bnk-model-badge">used in this dashboard</span>' if main else "")
                         + f'</div><div class="bnk-model-auc">{m.auc_roc:.3f}</div>'
                         f'<div class="bnk-model-ci">AUC-ROC · 95% CI {getattr(m, "auc_roc_ci_low", np.nan):.3f}–{getattr(m, "auc_roc_ci_high", np.nan):.3f}</div>'
                         + "".join(f'<div class="bnk-model-row"><span>{k}</span><b>{v:.3f}</b></div>' for k, v in rows) + "</div>")
        show_html('<div class="bnk bnk-models">' + "".join(cards) + "</div>")
        c1, c2 = st.columns([1.15, 1], gap="medium")
        with c1:
            d = tm.iloc[::-1]
            fig = go.Figure(go.Scatter(
                x=d.auc_roc, y=d.model, mode="markers",
                error_x=dict(type="data", symmetric=False, array=d.auc_roc_ci_high - d.auc_roc,
                             arrayminus=d.auc_roc - d.auc_roc_ci_low, color="#98A2B3", thickness=2.5, width=7),
                marker=dict(size=15, color=[BRAND if x == "XGBoost" else "#667085" for x in d.model], line=dict(color="#FFFFFF", width=2)),
                hovertemplate="%{y}: AUC %{x:.3f}<extra></extra>"))
            fig.add_vline(x=0.5, line_dash="dot", line_color="#98A2B3", annotation_text="guessing (0.5)",
                          annotation_position="top right", annotation_font=dict(size=11, color=FAINT))
            style_fig(fig, 330, "AUC-ROC with 95% confidence intervals")
            fig.update_xaxes(range=[0.38, 0.92], dtick=0.1, tickformat=".1f")
            fig.update_yaxes(tickfont=dict(size=13, color=INK))
            show_fig(fig, "auc_ci")
        with c2:
            h1 = read_out("h1_comparison.csv")
            if h1 is not None:
                show_html('<div class="bnk bnk-sec" style="font-size:16px">H1 – XGBoost against each comparator</div>')
                out = []
                for v in h1.itertuples():
                    verdict = str(v.verdict)
                    bg, fg = (("#DCFAE6", "#067647") if "better" in verdict.lower() else
                              ("#FEE4E2", "#B42318") if "worse" in verdict.lower() else ("#F2F4F7", "#475467"))
                    out.append(f'<div class="bnk-verdict"><div><b>{esc(v.comparison.replace("XGBoost - ", "vs "))}</b> · {esc(v.metric)}<br>'
                               f'<small>difference {v.mean_difference:+.3f} [{v.ci95_low:+.3f}, {v.ci95_high:+.3f}]</small></div>'
                               f'<span class="bnk-pill" style="background:{bg};color:{fg}">{esc(verdict)}</span></div>')
                show_html('<div class="bnk">' + "".join(out) + "</div>")
    c3, c4 = st.columns(2, gap="medium")
    rq1 = read_out("rq1_category_shap_share.csv")
    if rq1 is not None:
        with c3:
            fig = go.Figure(go.Pie(labels=rq1.category, values=rq1.share_of_total_shap, hole=0.62, sort=False,
                                   marker=dict(colors=CATEGORY_COLORS[:len(rq1)], line=dict(color="#FFFFFF", width=2)),
                                   texttemplate="%{percent:.0%}", textfont=dict(size=13), insidetextorientation="horizontal",
                                   hovertemplate="%{label}: %{percent:.1%}<extra></extra>"))
            fig.add_annotation(text="<b>RQ1</b><br>share of all<br>explanations", showarrow=False, font=dict(size=13, color=MUTED))
            style_fig(fig, 380, "RQ1 – which kinds of data drive the predictions", legend=True)
            fig.update_layout(legend=dict(orientation="h", x=0, y=-0.08, font=dict(size=12)))
            show_fig(fig, "rq1_donut")
    rq2 = read_out("rq2_fairness_by_vulnerability_group.csv")
    if rq2 is not None and {"false_negative_rate", "false_positive_rate"} <= set(rq2.columns):
        with c4:
            g = rq2.assign(_o=rq2.group.str.split().str[0].map({"High": 0, "Mid": 1, "Low": 2}).fillna(9)).sort_values("_o")
            fig = go.Figure([
                go.Bar(name="Missed high-risk (false-negative rate)", x=g.group, y=g.false_negative_rate, marker_color=RAISES,
                       marker_cornerradius=5, text=[f"{v:.0%}" for v in g.false_negative_rate], textposition="outside"),
                go.Bar(name="False alarms (false-positive rate)", x=g.group, y=g.false_positive_rate, marker_color="#F79009",
                       marker_cornerradius=5, text=[f"{v:.0%}" for v in g.false_positive_rate], textposition="outside")])
            style_fig(fig, 380, "RQ2 – errors by economic-vulnerability group", legend=True)
            fig.update_layout(barmode="group", bargap=0.35, legend=dict(orientation="h", y=-0.14, x=0, font=dict(size=12)))
            fig.update_yaxes(tickformat=".0%", range=[0, 1.12])
            show_fig(fig, "rq2_bars")
    figs = [("roc_curves.png", "ROC curves"), ("calibration.png", "Calibration"),
            ("shap_global_bar.png", "Global SHAP importance"), ("rq1_category_share.png", "RQ1 category contribution"),
            ("shap_summary_beeswarm.png", "SHAP summary (beeswarm)")]
    avail = [(f, t) for f, t in figs if (bp.FIG_DIR / f).exists()]
    if avail:
        with st.expander("🖼️ Detailed figures (ROC curves, calibration, global SHAP)"):
            for i in range(0, len(avail), 2):
                cc = st.columns(2)
                for (f, t), col in zip(avail[i:i + 2], cc):
                    with col:
                        st.image(str(bp.FIG_DIR / f), caption=t)
    for name, title in [("test_metrics.csv", "All test metrics"),
                        ("h1_comparison.csv", "H1 – XGBoost vs baselines (95% month-block bootstrap CI of the difference)"),
                        ("rq1_category_shap_share.csv", "RQ1 – SHAP share by variable category"),
                        ("rq2_fairness_by_vulnerability_group.csv", "RQ2 – fairness by economic-vulnerability group"),
                        ("rq2_fairness_by_ward.csv", "RQ2 – fairness by ward"),
                        ("logistic_coefficients.csv", "Logistic Regression baseline – standardised coefficients"),
                        ("data_quality_report.csv", "Phase 1 – data-quality report")]:
        d = read_out(name)
        if d is not None:
            with st.expander("📄 " + title):
                stretch(st.dataframe, d.round(3), hide_index=True, key=f"tbl_{name}")

# ---------------------------------------------------------------- TAB 7 decision log
with tab_log:
    section("Record an allocation decision (for the H2 evaluation)",
            "Officers record which wards they would prioritise this week. Compare decisions made in 'SHAP explanations' "
            "mode with 'Opaque' mode (and with unaided manual analysis).")
    with st.form("decision_form", clear_on_submit=True):
        f1, f2 = st.columns(2)
        who = f1.text_input("Participant ID / role (no names)", key="who")
        conf = f2.slider("Confidence in this decision (1 = low, 5 = high)", 1, 5, 3, key="conf")
        chosen = st.multiselect("Wards to prioritise for FCHV outreach this week", wards, key="chosen")
        used = st.multiselect("Information used", ["Risk score / tier", "SHAP explanation", "Indicator alerts",
                                                   "Recommended actions", "Action plan / outreach planner",
                                                   "Own local knowledge"], key="used")
        why = st.text_area("Justification", key="why")
        ok = st.form_submit_button("Save decision", type="primary")
    if ok:
        rec = pd.DataFrame([{"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "participant": who,
                             "mode": mode, "reporting_month": cur.period_bs.iat[0],
                             "wards_prioritised": ";".join(map(str, chosen)), "confidence": conf,
                             "information_used": ";".join(used), "justification": why,
                             "model_top3": ";".join(map(str, cur.ward_no.head(3).astype(int)))}])
        bp.OUT_DIR.mkdir(exist_ok=True)
        rec.to_csv(DECISION_LOG, mode="a", header=not DECISION_LOG.exists(), index=False, encoding="utf-8")
        st.success("Decision saved to outputs/decision_log.csv")
    if DECISION_LOG.exists():
        log_df = pd.read_csv(DECISION_LOG)
        show_html(f'<div class="bnk bnk-sec" style="font-size:15px">Saved decisions ({len(log_df)})</div>')
        stretch(st.dataframe, log_df, hide_index=True, key="log_tbl")
        st.download_button("⬇️ Download decision log", log_df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="decision_log.csv", mime="text/csv", key="dl_log")

show_html('<div class="bnk bnk-foot"><span>ℹ️</span><div>'
          + L("Decision support only – predictions are probabilistic estimates from historical HMIS patterns, not verdicts. "
              "Always combine them with local knowledge. Data stay on this computer.",
              "निर्णयमा सहयोगका लागि मात्र – अनुमानहरू पुरानो HMIS तथ्यांकमा आधारित सम्भावना हुन्, अन्तिम निर्णय होइनन्। "
              "सधैँ स्थानीय जानकारीसँग मिलाएर हेर्नुहोस्। तथ्यांक यही कम्प्युटरमा रहन्छ।") + "</div></div>")
