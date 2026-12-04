#!/usr/bin/env python3
"""
bnk_pipeline.py - Infant health risk prediction pipeline, Budhanilkantha Municipality
====================================================================================
Scope: INFANTS (0-11 months). Every input describes infants or the pregnancies and births of the
infant cohort; vaccination uses only doses given in the first year (BCG, Penta1-3, OPV1-3, MR1).

Implements Phases 1-3 of the research proposal and saves everything the Streamlit
dashboard (Phase 4, dashboard.py) needs.

  Phase 1  Load the 13 ward HMIS exports -> clean (Nepali digits, duplicates, outliers,
           missing reports, denominator errors) -> engineer the proposal's features
           -> build the short-term infant health risk target.
  Phase 2  Train and compare: Random baseline, Logistic Regression, Random Forest,
           XGBoost. Time-series cross-validation (expanding window, purged so no label
           window overlaps the validation period). Hold-out test = last 3 fiscal years.
           Weighted F1, AUC-ROC, PR-AUC, Brier, calibration, month-block bootstrap CIs.
  Phase 3  SHAP (exact TreeSHAP from XGBoost), RQ1 variable-category contributions,
           RQ2 fairness audit by economic-vulnerability group and by ward,
           plain-language explanations and priority-ranked action prompts.

Run from the project folder:
    python bnk_pipeline.py                 # full feature set
    python bnk_pipeline.py --features core # proposal-core features only (ablation for RQ1)
    python bnk_pipeline.py --n-boot 200    # faster bootstrap
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ======================================================================================
# CONFIGURATION
# ======================================================================================
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw_hmis_by_ward"
CENSUS_FILE = DATA_DIR / "ward_census_proxies.csv"
GT_FILE = DATA_DIR / "synthetic_validation" / "ground_truth.csv"   # synthetic data only
UPLOAD_DIR = DATA_DIR / "uploaded_months"     # months saved from the dashboard (kept between sessions)
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
BUNDLE_FILE = OUT_DIR / "model_bundle.joblib"

ID_COLS = ["ward_no", "health_facility", "fiscal_year", "month_no_fy", "month_bs",
           "period_bs", "approx_gregorian"]
DENOM_COLS = ["target_expected_pregnancies", "target_expected_live_births", "target_under1"]
VACC_COLS = ["bcg_0_11m", "penta1_0_11m", "penta2_0_11m", "penta3_0_11m", "opv1_0_11m",
             "opv2_0_11m", "opv3_0_11m", "measles_mr1_0_11m"]   # infant doses only (before age 1)
ANC_COLS = ["anc1_any_visit", "anc4_protocol", "anc8_protocol"]
BIRTH_COLS = ["institutional_deliveries_hf", "births_reported", "births_weighed",
              "lbw_births_under_2500g", "neonatal_deaths", "postneonatal_deaths"]
OUTCOME_COLS = ["infant_ari_cases", "infant_pneumonia_psbi_cases", "infant_diarrhoea_cases",
                "infant_new_underweight_cases"]
COUNT_COLS = VACC_COLS + ANC_COLS + BIRTH_COLS + OUTCOME_COLS
CENSUS_COLS = ["population_density_per_sqkm", "piped_water_access_pct", "improved_sanitation_pct",
               "income_band_low_pct", "income_band_middle_pct", "income_band_high_pct",
               "economic_vulnerability_score"]

FY_MONTHS = ["Shrawan", "Bhadra", "Asoj", "Kartik", "Mangsir", "Poush", "Magh", "Falgun",
             "Chaitra", "Baisakh", "Jestha", "Asar"]
BS_MONTH_NO = [4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3]
WINTER_MONTHS = {5, 6, 7}           # Mangsir, Poush, Magh (fiscal month numbers)
MONSOON_MONTHS = {11, 12, 1, 2}     # Jestha, Asar, Shrawan, Bhadra

HORIZON = 3                  # predict the next 3 months
LABEL_PERCENTILE = 78        # high-risk threshold = 78th percentile of training years
TRAIN_END_FY = None          # None = automatic: test on the last 3 COMPLETE fiscal years, train on all earlier
                             # years (with the current data: train FY 2070/71-2079/80, test 2080/81-2082/83)
N_CV_FOLDS = 5               # validation years = the last 5 training years
EVS_CUTS = (-0.5, 0.5)       # Low / Mid / High economic vulnerability groups
RANDOM_STATE = 42
SEVERITY = {"infant_ari_cases": 0.2, "infant_pneumonia_psbi_cases": 1.0,
            "infant_diarrhoea_cases": 0.4, "infant_new_underweight_cases": 1.0,
            "neonatal_deaths": 3.0, "postneonatal_deaths": 3.0}

FEATURE_GROUPS = {
    "Vaccination": ["vaccine_default_rate", "vaccine_default_rate_6m", "dropout_penta1_penta3_6m",
                    "mr1_completion_rate", "antigen_coverage_gap_penta3", "antigen_coverage_gap_mr1"],
    "Maternal care": ["maternal_attendance_decline_index", "anc4_to_anc1_ratio_6m"],
    "Birth weight": ["lbw_proportion_monthly", "lbw_proportion_3m", "lbw_proportion_12m"],
    "Economic vulnerability": ["economic_vulnerability_score", "population_density_per_sqkm",
                               "piped_water_access_pct", "improved_sanitation_pct",
                               "income_band_low_pct"],
    "Context (season & recent history)": ["month_sin", "month_cos", "is_winter", "is_monsoon",
                                          "lag_adverse_rate_3m", "report_missing_12m"],
}
CORE_GROUPS = ["Vaccination", "Maternal care", "Birth weight", "Economic vulnerability"]

# Plain-language "drivers" (features explained together) and their action prompts
DRIVER_OF = {
    "maternal_attendance_decline_index": "ANC attendance", "anc4_to_anc1_ratio_6m": "ANC attendance",
    "lbw_proportion_monthly": "Low birth weight", "lbw_proportion_3m": "Low birth weight",
    "lbw_proportion_12m": "Low birth weight",
    "vaccine_default_rate": "Penta follow-up", "vaccine_default_rate_6m": "Penta follow-up",
    "dropout_penta1_penta3_6m": "Penta follow-up",
    "mr1_completion_rate": "Measles (MR1) follow-up",
    "antigen_coverage_gap_penta3": "Vaccination coverage", "antigen_coverage_gap_mr1": "Vaccination coverage",
    "economic_vulnerability_score": "Economic vulnerability", "population_density_per_sqkm": "Economic vulnerability",
    "piped_water_access_pct": "Economic vulnerability", "improved_sanitation_pct": "Economic vulnerability",
    "income_band_low_pct": "Economic vulnerability",
    "month_sin": "Season", "month_cos": "Season", "is_winter": "Season", "is_monsoon": "Season",
    "lag_adverse_rate_3m": "Recent infant illness", "report_missing_12m": "Data gaps",
}
ACTIONS = {
    "ANC attendance": "Ask FCHVs to list pregnant women who missed ANC in the last 3 months and visit them this week; check ANC clinic days and staffing.",
    "Low birth weight": "Prioritise newborns under 2.5 kg for PNC home visits and growth monitoring; reinforce thermal care and breastfeeding counselling.",
    "Penta follow-up": "Run defaulter tracing from the EPI register for Penta-2/3 this week and send FCHV reminders before the next session.",
    "Measles (MR1) follow-up": "Trace infants aged 9-11 months who received Penta-3 but not MR1; remind families through FCHVs and consider an extra EPI session.",
    "Vaccination coverage": "Compare the EPI register with the ward birth list to find unvaccinated infants; check whether families use private clinics (not captured in HMIS).",
    "Economic vulnerability": "Coordinate with the ward office on support for low-income and migrant households (nutrition allowance, transport to services).",
    "Season": "Prepare for the seasonal peak: check amoxicillin, ORS and zinc stock and run danger-sign counselling in mothers' groups.",
    "Recent infant illness": "Review recent infant pneumonia, diarrhoea and underweight cases; schedule follow-up visits and look for clusters.",
    "Data gaps": "Follow up with the facility to submit missing HMIS reports - missing data makes this estimate less certain.",
}
TIER_COLORS = {"High": "#C0392B", "Medium": "#E67E22", "Low": "#27AE60"}
ALERT_NP = {
    "ANC attendance down >= 35%": "गर्भवती जाँच ३५% वा बढीले घट्यो",
    "Infant illness >= 2.5x this ward's usual level": "शिशु बिरामी यो वडाको सामान्यभन्दा २.५ गुणा बढी",
    "MR1 completion < 45%": "दादुरा-रुबेला पहिलो मात्रा (९ महिना) ४५% भन्दा कम",
    "LBW proportion >= 18% (quarter)": "कम तौलका शिशु १८% वा बढी (३ महिना)",
    "Penta-2 < 55% of Penta-1": "पेन्टा दोस्रो मात्रा पहिलोको ५५% भन्दा कम",
    "Monthly report missing": "यो महिनाको प्रतिवेदन आएन"}
# Transparent indicator alerts (safety net against automation complacency, RQ2). They fire
# regardless of the model's risk score, because tree models cannot extrapolate to unseen extremes.
# Minimum counts stop small-number noise (e.g. 1 LBW baby among 6 births) from firing alerts.
ALERT_RULES = {
    "ANC attendance down >= 35%": lambda r, ref: (r.get("maternal_attendance_decline_index", np.nan) >= 0.35)
        and (r.get("n_anc_baseline", 0) >= 6),
    "Infant illness >= 2.5x this ward's usual level": lambda r, ref: (r.get("lag_adverse_rate_3m", np.nan) >= 60)
        and (r.get("lag_adverse_rate_3m", np.nan) >= 2.5 * r.get("adverse_rate_ward_baseline", np.inf)),
    "MR1 completion < 45%": lambda r, ref: (r.get("mr1_completion_rate", np.nan) < 0.45)
        and (r.get("n_penta3_lag6_3m", 0) >= 12),
    "LBW proportion >= 18% (quarter)": lambda r, ref: (r.get("lbw_proportion_3m", np.nan) >= 0.18)
        and (r.get("n_weighed_3m", 0) >= 20),
    "Penta-2 < 55% of Penta-1": lambda r, ref: (r.get("vaccine_default_rate", np.nan) >= 0.45)
        and (r.get("n_penta1_3m", 0) >= 15),
    "Monthly report missing": lambda r, ref: r.get("report_missing", 0) == 1,
}
DEV_TABLE = str.maketrans("०१२३४५६७८९", "0123456789")

# ---------------- Nepali (नेपाली) text for ward officers. Please have a native speaker review wording.
EN_TO_NP_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")
FY_MONTHS_NP = ["साउन", "भदौ", "असोज", "कात्तिक", "मंसिर", "पुस", "माघ", "फागुन", "चैत", "वैशाख", "जेठ", "असार"]
DRIVER_NP = {
    "ANC attendance": "गर्भवती जाँच", "Low birth weight": "कम तौलको जन्म", "Penta follow-up": "पेन्टा खोप निरन्तरता",
    "Measles (MR1) follow-up": "दादुरा-रुबेला पहिलो मात्रा", "Vaccination coverage": "खोप दर",
    "Economic vulnerability": "आर्थिक अवस्था", "Season": "मौसम", "Recent infant illness": "हालैका शिशु बिरामी",
    "Data gaps": "तथ्यांक नपुगेको"}
ACTIONS_NP = {
    "ANC attendance": "पछिल्लो ३ महिनामा गर्भवती जाँच छुटाएका महिलाहरूको सूची बनाई यो हप्ता महिला स्वास्थ्य स्वयंसेविकाबाट घरभेट गराउनुहोस्; गर्भवती जाँच हुने दिन र कर्मचारी पुगेको छ कि जाँच्नुहोस्।",
    "Low birth weight": "२.५ के.जी. भन्दा कम तौलका नवजात शिशुलाई सुत्केरी पछिको घरभेट र वृद्धि अनुगमनमा प्राथमिकता दिनुहोस्; शिशुलाई न्यानो राख्ने र स्तनपानबारे परामर्श दिनुहोस्।",
    "Penta follow-up": "खोप रजिष्टरबाट पेन्टा दोस्रो/तेस्रो मात्रा छुटेका बच्चा खोज्नुहोस् र अर्को खोप सत्र अघि स्वयंसेविकामार्फत अभिभावकलाई सम्झाउनुहोस्।",
    "Measles (MR1) follow-up": "पेन्टा तेस्रो मात्रा लगाएका तर ९–११ महिनामा दादुरा-रुबेला पहिलो मात्रा (MR1) नलगाएका शिशु खोज्नुहोस्; स्वयंसेविकामार्फत परिवारलाई सम्झाउनुहोस् र थप खोप सत्र चलाउने विचार गर्नुहोस्।",
    "Vaccination coverage": "खोप रजिष्टर र वडाको जन्म सूची दाँजेर खोप नलगाएका शिशु पत्ता लगाउनुहोस्; परिवारले निजी क्लिनिकमा खोप लगाएका छन् कि सोध्नुहोस्।",
    "Economic vulnerability": "न्यून आय र बसाइँ सरेर आएका परिवारलाई सहयोग (पोषण भत्ता, सेवासम्म पुग्ने यातायात) का लागि वडा कार्यालयसँग समन्वय गर्नुहोस्।",
    "Season": "मौसमी जोखिमको तयारी गर्नुहोस्: एमोक्सिसिलिन, जीवनजल (ओ.आर.एस.) र जिंकको मौज्दात जाँच्नुहोस् र आमा समूहमा खतराका लक्षणबारे सिकाउनुहोस्।",
    "Recent infant illness": "हालैका शिशु निमोनिया, झाडापखाला र कम तौलका घटना हेर्नुहोस्; फलो-अप घरभेट तय गर्नुहोस् र एकै टोलमा धेरै घटना भएका छन् कि हेर्नुहोस्।",
    "Data gaps": "छुटेका HMIS प्रतिवेदन पठाउन स्वास्थ्य संस्थालाई अनुरोध गर्नुहोस् — तथ्यांक नहुँदा यो अनुमान कम भरपर्दो हुन्छ।"}
ROUTINE_EN = "Routine monitoring - no extra action needed this month."
ROUTINE_NP = "नियमित अनुगमन गर्नुहोस् — यो महिना थप काम आवश्यक छैन।"
REVIEW_EN = "Review the alerts with the facility in-charge."
REVIEW_NP = "चेतावनी संकेतहरू स्वास्थ्य संस्था प्रमुखसँग छलफल गर्नुहोस्।"


def npd(x) -> str:
    """Write a number with Nepali digits."""
    return str(x).translate(EN_TO_NP_DIGITS)


def _pct_np(v, digits=0):
    return "उपलब्ध छैन" if v is None or pd.isna(v) else npd(f"{100 * v:.{digits}f}") + "%"


def log(msg: str) -> None:
    """ASCII-only console output (safe on Windows consoles)."""
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


# ======================================================================================
# PHASE 1a - LOADING
# ======================================================================================
def read_csv_any(source) -> pd.DataFrame:
    """Read a CSV as text (keeps messy cells intact); strips Excel BOM and spaces in headers."""
    df = pd.read_csv(source, dtype=str, encoding="utf-8-sig")
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def load_raw(raw_dir: Path = RAW_DIR, upload_dir: Path = UPLOAD_DIR, include_uploads: bool = True) -> pd.DataFrame:
    """Historical ward files first, then months saved from the dashboard (these override duplicates)."""
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}. Put the Ward_XX_raw_hmis.csv files there.")
    if include_uploads and Path(upload_dir).exists():
        files += sorted(Path(upload_dir).glob("*.csv"))
    frames = []
    for f in files:
        d = read_csv_any(f)
        d["_source"] = f.name
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    raw["_order"] = np.arange(len(raw))
    return raw


def load_census(path: Path = CENSUS_FILE) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"Census file not found: {path}")
    c = read_csv_any(path)
    c["ward_no"] = pd.to_numeric(c["ward_no"], errors="coerce").astype(int)
    for col in CENSUS_COLS + ["population_2082_83"]:
        if col in c.columns:
            c[col] = pd.to_numeric(c[col], errors="coerce")
    if "health_facility_np" not in c.columns:
        c["health_facility_np"] = c.get("health_facility", "")
    missing = [col for col in CENSUS_COLS if col not in c.columns]
    if missing:
        raise ValueError(f"Census file is missing columns: {missing}")
    return c


def validate_columns(raw: pd.DataFrame) -> list[str]:
    need = ["ward_no", "fiscal_year", "month_no_fy"]
    miss = [c for c in need if c not in raw.columns]
    if miss:
        raise ValueError(f"Uploaded/raw data is missing required columns: {miss}")
    added = []
    for c in COUNT_COLS + DENOM_COLS + ["reporting_status", "health_facility"]:
        if c not in raw.columns:
            raw[c] = np.nan
            added.append(c)
    return added


def period_fields(t: pd.Series) -> pd.DataFrame:
    """Rebuild consistent calendar fields from the absolute month index t = fy_start*12 + (month-1)."""
    t = t.astype(int)
    fy = t // 12
    m = t % 12 + 1
    bs_month = m.map(lambda k: BS_MONTH_NO[k - 1])
    bs_year = np.where(m <= 9, fy, fy + 1)
    g = bs_month + 3
    gy = np.where(g > 12, bs_year - 56, bs_year - 57)
    g = np.where(g > 12, g - 12, g)
    return pd.DataFrame({
        "fy_start": fy.values,
        "fiscal_year": [f"{a}/{(a + 1) % 100:02d}" for a in fy],
        "month_no_fy": m.values,
        "month_bs": [FY_MONTHS[k - 1] for k in m],
        "period_bs": [f"{a}-{b:02d}" for a, b in zip(bs_year, bs_month)],
        "approx_gregorian": [f"{a}-{b:02d}" for a, b in zip(gy, g)],
    }, index=t.index)


# ======================================================================================
# PHASE 1b - CLEANING
# ======================================================================================
def _to_number(s: pd.Series):
    txt = s.astype(str).str.strip()
    dev = txt.str.contains("[०-९]", regex=True, na=False)
    txt = txt.str.translate(DEV_TABLE).replace({"nan": np.nan, "None": np.nan, "": np.nan, "-": np.nan, "NA": np.nan})
    return pd.to_numeric(txt, errors="coerce"), dev


def clean_hmis(raw: pd.DataFrame):
    """Return (clean panel, data-quality report). Imputation uses PAST values only (no leakage)."""
    df = raw.copy()
    if "_order" not in df.columns:
        df["_order"] = np.arange(len(df))
    validate_columns(df)
    df["ward_no"] = pd.to_numeric(df["ward_no"], errors="coerce")
    df["month_no_fy"] = pd.to_numeric(df["month_no_fy"], errors="coerce")
    df["fy_start"] = pd.to_numeric(df["fiscal_year"].astype(str).str[:4], errors="coerce")
    df = df.dropna(subset=["ward_no", "month_no_fy", "fy_start"])
    df = df[(df.month_no_fy >= 1) & (df.month_no_fy <= 12)].copy()
    df["ward_no"] = df["ward_no"].astype(int)
    df["t"] = (df["fy_start"] * 12 + df["month_no_fy"] - 1).astype(int)

    q = {}
    def bump(key, ward_series):
        for w, n in ward_series.items():
            q.setdefault(int(w), {}).setdefault(key, 0)
            q[int(w)][key] += int(n)
    bump("rows_in_export", df.groupby("ward_no").size())

    # 1. Nepali (Devanagari) digits and text -> numbers
    dev_total = pd.Series(0, index=df.index)
    for c in COUNT_COLS + DENOM_COLS:
        num, dev = _to_number(df[c])
        df[c] = num
        dev_total += dev.astype(int)
    bump("nepali_digit_cells_fixed", dev_total.groupby(df.ward_no).sum())

    # 2. Duplicate re-submissions: keep the LAST submission of each ward-month
    df = df.sort_values("_order")
    dup = df.duplicated(["ward_no", "t"], keep="last")
    bump("duplicates_removed", dup.groupby(df.ward_no).sum())
    df = df[~dup]

    # 3. Complete monthly grid per ward (absent months become missing reports)
    frames = []
    for w, sub in df.groupby("ward_no"):
        full = pd.DataFrame({"t": np.arange(sub.t.min(), sub.t.max() + 1)})
        sub = full.merge(sub, on="t", how="left")
        sub["ward_no"] = w
        bump("absent_months_added", pd.Series({w: int(sub["_order"].isna().sum())}))
        frames.append(sub)
    df = pd.concat(frames, ignore_index=True)
    df[["fy_start", "fiscal_year", "month_no_fy", "month_bs", "period_bs", "approx_gregorian"]] = period_fields(df["t"])

    status = df["reporting_status"].astype(str).str.lower().str.strip()
    all_blank = df[COUNT_COLS].isna().all(axis=1)
    df["report_missing"] = ((status == "not_reported") | all_blank).astype(int)
    bump("missing_reports", df.groupby("ward_no").report_missing.sum())

    # 4. Negative values are impossible for counts
    neg_total = pd.Series(0, index=df.index)
    for c in COUNT_COLS:
        neg = df[c] < 0
        neg_total += neg.astype(int)
        df.loc[neg, c] = np.nan
    bump("negative_values_removed", neg_total.groupby(df.ward_no).sum())

    # 5. Denominator errors (e.g. one facility's target copied to two wards)
    df, rep = _repair_denominators(df)
    bump("denominator_values_repaired", rep)

    # 6. Outliers (implausible monthly counts) and 7. past-only imputation
    df = df.sort_values(["ward_no", "t"]).reset_index(drop=True)
    df["cells_imputed"] = 0
    df["outliers_removed"] = 0
    for w, idx in df.groupby("ward_no").groups.items():
        idx = list(idx)
        for c in COUNT_COLS:
            x = df.loc[idx, c].astype(float)
            if x.notna().sum() == 0:
                continue                      # structurally absent (e.g. no birthing centre)
            first = x.first_valid_index()
            after = pd.Series(np.array(idx) >= first, index=idx)
            med = x.shift(1).rolling(12, min_periods=4).median()
            out = (x > 4 * med) & (x > med + 20)
            x[out] = np.nan
            need = x.isna() & after
            fill = x.shift(1).rolling(3, min_periods=1).mean()
            xf = x.copy()
            xf[need] = fill[need]
            xf[after] = xf[after].ffill()
            df.loc[idx, c] = np.round(xf)
            df.loc[idx, "outliers_removed"] += out.astype(int).values
            df.loc[idx, "cells_imputed"] += (need & xf.notna()).astype(int).values
    bump("outliers_removed", df.groupby("ward_no").outliers_removed.sum())
    bump("cells_imputed", df.groupby("ward_no").cells_imputed.sum())

    # Facility name: most recent non-blank name per ward
    if "health_facility" in df.columns:
        latest = (df.dropna(subset=["health_facility"]).sort_values("t")
                  .groupby("ward_no").health_facility.last())
        df["health_facility"] = df.ward_no.map(latest)

    quality = pd.DataFrame(q).T.fillna(0).astype(int)
    quality.index.name = "ward_no"
    quality = quality.reset_index().sort_values("ward_no")
    tot = quality.drop(columns="ward_no").sum().astype(object)   # object: the ward cell holds the text "TOTAL"
    tot["ward_no"] = "TOTAL"
    quality = pd.concat([quality, pd.DataFrame([tot])], ignore_index=True)
    keep = ["t", "fy_start"] + ID_COLS + DENOM_COLS + COUNT_COLS + ["report_missing", "cells_imputed", "outliers_removed"]
    return df[[c for c in keep if c in df.columns]], quality


def _repair_denominators(df: pd.DataFrame):
    """Flag fiscal years whose target jumps >30% from the previous year; rebuild them from the
    previous year x the ward's typical growth. Returns (df, repaired-count per ward)."""
    repaired = {}
    for w, idx in df.groupby("ward_no").groups.items():
        n_rep = 0
        sub = df.loc[idx]
        for col in DENOM_COLS:
            fyv = sub.groupby("fy_start")[col].median().dropna()
            if len(fyv) < 2:
                df.loc[idx, col] = df.loc[idx, col].ffill().bfill()
                continue
            ratios = (fyv / fyv.shift(1)).dropna()
            ok = ratios[(ratios > 0.77) & (ratios < 1.3)]
            growth = float(ok.median()) if len(ok) else 1.03
            fixed = fyv.copy()
            for i in range(1, len(fyv)):
                r = fyv.iloc[i] / fixed.iloc[i - 1]
                if not (0.77 < r < 1.3):
                    fixed.iloc[i] = round(fixed.iloc[i - 1] * growth)
            changed = fixed.index[fixed.values != fyv.values]
            for fy in changed:
                m = (df.ward_no == w) & (df.fy_start == fy)
                n_rep += int(m.sum())
                df.loc[m, col] = fixed[fy]
            mapped = df.loc[idx, "fy_start"].map(fixed)
            df.loc[idx, col] = df.loc[idx, col].fillna(mapped).ffill().bfill()
        repaired[w] = n_rep
    return df, pd.Series(repaired)


def resolve_train_end(clean: pd.DataFrame, train_end_fy: int | None = TRAIN_END_FY) -> int:
    """Last training fiscal year. Automatic = last complete fiscal year minus 3 (so the hold-out test
    is always the latest 3 complete years and the municipality never has to edit code to retrain)."""
    if train_end_fy is not None:
        return int(train_end_fy)
    months = clean.groupby("fy_start").month_no_fy.nunique()
    complete = sorted(months[months == 12].index)
    if len(complete) < 6:
        raise ValueError("At least 6 complete fiscal years of HMIS data are needed to train and test the model.")
    return int(complete[-1]) - 3


def cv_val_fys(train_end_fy: int) -> list[int]:
    return list(range(train_end_fy - N_CV_FOLDS + 1, train_end_fy + 1))


# ======================================================================================
# PHASE 1c - FEATURE ENGINEERING + TARGET
# ======================================================================================
def build_features(clean: pd.DataFrame, census: pd.DataFrame, label_threshold: float | None = None,
                   train_end_fy: int | None = TRAIN_END_FY, label_percentile: float = LABEL_PERCENTILE,
                   severity: dict | None = None):
    severity = SEVERITY if severity is None else severity
    train_end_fy = resolve_train_end(clean, train_end_fy)
    df = clean.merge(census[["ward_no"] + CENSUS_COLS], on="ward_no", how="left")
    df = df.sort_values(["ward_no", "t"]).reset_index(drop=True)
    g = df.groupby("ward_no", sort=False)

    def rsum(col, w, shift=0):
        return g[col].transform(lambda s: s.shift(shift).rolling(w, min_periods=w).sum())

    def sdiv(a, b):
        b = pd.Series(b, index=df.index).astype(float)
        return pd.Series(a, index=df.index).astype(float) / b.where(b > 0)

    F = df[["ward_no", "health_facility", "t", "fy_start", "fiscal_year", "month_no_fy", "month_bs",
            "period_bs", "approx_gregorian", "report_missing", "cells_imputed"]].copy()
    # Context
    F["month_sin"] = np.sin(2 * np.pi * df.month_no_fy / 12).round(4)
    F["month_cos"] = np.cos(2 * np.pi * df.month_no_fy / 12).round(4)
    F["is_winter"] = df.month_no_fy.isin(WINTER_MONTHS).astype(int)
    F["is_monsoon"] = df.month_no_fy.isin(MONSOON_MONTHS).astype(int)
    # Vaccination (proposal: Vaccine Default Rate, Antigen Coverage Gap)
    F["vaccine_default_rate"] = 1 - sdiv(rsum("penta2_0_11m", 3), rsum("penta1_0_11m", 3, 1))
    F["vaccine_default_rate_6m"] = 1 - sdiv(rsum("penta2_0_11m", 6), rsum("penta1_0_11m", 6, 1))
    F["dropout_penta1_penta3_6m"] = 1 - sdiv(rsum("penta3_0_11m", 6), rsum("penta1_0_11m", 6, 2))
    # MR1 (9 months) against Penta-3 given ~6 months earlier: measles follow-through within infancy
    F["mr1_completion_rate"] = sdiv(rsum("measles_mr1_0_11m", 3), rsum("penta3_0_11m", 3, 6))
    for short, col in (("penta3", "penta3_0_11m"), ("mr1", "measles_mr1_0_11m")):
        n12 = rsum(col, 12)
        cov = sdiv(n12, df.target_under1)
        tmp = pd.DataFrame({"t": df.t, "n": n12, "d": df.target_under1.where(n12.notna())})
        agg = tmp.groupby("t")[["n", "d"]].sum(min_count=1)
        muni = agg["n"] / agg["d"].where(agg["d"] > 0)
        F[f"antigen_coverage_gap_{short}"] = 100 * (cov - df.t.map(muni))
    # Maternal care (proposal: Maternal Attendance Decline Index vs 6-month rolling baseline)
    df["_anc"] = df[["anc1_any_visit", "anc4_protocol"]].sum(axis=1, min_count=1)
    g = df.groupby("ward_no", sort=False)
    recent = g["_anc"].transform(lambda s: s.rolling(3, min_periods=3).mean())
    base = g["_anc"].transform(lambda s: s.shift(3).rolling(6, min_periods=6).mean())
    F["maternal_attendance_decline_index"] = sdiv(base - recent, base)
    F["anc4_to_anc1_ratio_6m"] = sdiv(rsum("anc4_protocol", 6), rsum("anc1_any_visit", 6))
    # Birth weight (proposal: per-ward monthly LBW proportion)
    F["lbw_proportion_monthly"] = sdiv(df.lbw_births_under_2500g, df.births_weighed)
    F["lbw_proportion_3m"] = sdiv(rsum("lbw_births_under_2500g", 3), rsum("births_weighed", 3))
    F["lbw_proportion_12m"] = sdiv(rsum("lbw_births_under_2500g", 12), rsum("births_weighed", 12))
    # Economic vulnerability (proposal: census-based Economic Vulnerability Score)
    for c in CENSUS_COLS:
        F[c] = df[c]
    # Outcome index (severity-weighted infant adverse events)
    adv = sum(w * df[c] for c, w in severity.items())
    df["_adv"] = adv
    g = df.groupby("ward_no", sort=False)
    per1000 = 1000 / df.target_under1.where(df.target_under1 > 0)
    F["lag_adverse_rate_3m"] = g["_adv"].transform(lambda s: s.rolling(3, min_periods=3).sum()) * per1000
    F["report_missing_12m"] = g["report_missing"].transform(lambda s: s.rolling(12, min_periods=1).sum())
    # helper counts / baselines for the indicator alerts (NOT model features)
    F["adverse_rate_ward_baseline"] = F.groupby("ward_no")["lag_adverse_rate_3m"].transform(
        lambda s: s.shift(3).rolling(12, min_periods=6).mean())
    F["n_anc_baseline"] = base
    F["n_penta3_lag6_3m"] = rsum("penta3_0_11m", 3, 6)
    F["n_weighed_3m"] = rsum("births_weighed", 3)
    F["n_penta1_3m"] = rsum("penta1_0_11m", 3, 1)
    # TARGET: adverse events in the NEXT 3 months (t+1..t+3) per 1,000 infants
    fut = sum(g["_adv"].shift(-k) for k in range(1, HORIZON + 1))
    fut_missing = sum(g["report_missing"].shift(-k) for k in range(1, HORIZON + 1))
    F["adverse_rate_next3m"] = (fut * per1000).where(fut_missing < 2)
    if label_threshold is None:
        tr = (F.fy_start <= train_end_fy) & F.adverse_rate_next3m.notna()
        label_threshold = float(np.round(np.percentile(F.loc[tr, "adverse_rate_next3m"], label_percentile), 2))
    F["y_high_risk_next3m"] = np.where(F.adverse_rate_next3m.isna(), np.nan,
                                       (F.adverse_rate_next3m >= label_threshold).astype(float))
    num = [c for c in F.columns if F[c].dtype.kind == "f"]
    F[num] = F[num].round(4)
    return F, label_threshold


def feature_list(mode: str = "full") -> list[str]:
    groups = FEATURE_GROUPS if mode == "full" else {k: v for k, v in FEATURE_GROUPS.items() if k in CORE_GROUPS}
    return [f for fs in groups.values() for f in fs]


def feature_group(feature: str) -> str:
    for grp, fs in FEATURE_GROUPS.items():
        if feature in fs:
            return grp
    return "Other"


# ======================================================================================
# PHASE 2 - MODELS, TIME-SERIES CV, EVALUATION
# ======================================================================================
GRIDS = {
    "Random baseline": [{}],
    "Logistic Regression": [{"C": c} for c in (0.05, 0.2, 1.0)],
    "Random Forest": [{"max_depth": d, "min_samples_leaf": l} for d in (None, 6) for l in (5, 15)],
    "XGBoost": [{"max_depth": d, "learning_rate": lr} for d in (2, 3, 4) for lr in (0.03, 0.1)],
}


def make_model(name: str, params: dict):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "Random baseline":
        return DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)
    if name == "Logistic Regression":
        return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("scale", StandardScaler()),
                         ("model", LogisticRegression(C=params["C"], max_iter=5000))])
    if name == "Random Forest":
        return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("model", RandomForestClassifier(n_estimators=400, max_depth=params["max_depth"],
                                                          min_samples_leaf=params["min_samples_leaf"],
                                                          random_state=RANDOM_STATE, n_jobs=-1))])
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=params["max_depth"],
                             learning_rate=params["learning_rate"], subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=3, reg_lambda=1.0, eval_metric="logloss",
                             random_state=RANDOM_STATE, n_jobs=4)
    raise ValueError(name)


def predict_proba(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X.astype(float))[:, 1]


def best_threshold(y, p) -> float:
    """Prevalence-matched decision threshold: flag the same share of ward-months as were
    historically high-risk in the out-of-fold CV predictions (matches outreach capacity and is
    robust to folds with unusual prevalence such as the COVID year)."""
    y, p = np.asarray(y), np.asarray(p)
    if len(np.unique(p)) <= 2:          # random baseline outputs only 0/1
        return 0.5
    return float(np.quantile(p, 1 - y.mean()))


def score(y, p, tau) -> dict:
    from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                                 f1_score, roc_auc_score)
    y = np.asarray(y).astype(int)
    yhat = (p >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    two = len(np.unique(y)) == 2
    return {"auc_roc": roc_auc_score(y, p) if two else np.nan,
            "pr_auc": average_precision_score(y, p) if two else np.nan,
            "weighted_f1": f1_score(y, yhat, average="weighted", zero_division=0),
            "f1_high_risk": f1_score(y, yhat, zero_division=0),
            "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
            "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
            "precision": tp / (tp + fp) if (tp + fp) else np.nan,
            "brier": brier_score_loss(y, p), "flag_rate": yhat.mean()}


def split_masks(F: pd.DataFrame, train_end_fy: int):
    lab = F.y_high_risk_next3m.notna()
    last_train_t = (train_end_fy + 1) * 12 - 1
    train = lab & (F.t <= last_train_t - HORIZON)       # purge: label window must end inside training
    test = lab & (F.fy_start > train_end_fy)
    return train, test


def cv_folds(F, train_mask, val_fys):
    for vfy in val_fys:
        vs, ve = vfy * 12, vfy * 12 + 11
        tr = train_mask & (F.t <= vs - 1 - HORIZON)
        va = train_mask & (F.t >= vs) & (F.t <= ve)
        if tr.sum() > 50 and va.sum() > 10:
            yield vfy, tr, va


def tune_and_cv(F, feats, train_mask, val_fys):
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows, best = [], {}
    y_all = F.y_high_risk_next3m
    for name, grid in GRIDS.items():
        best_auc, best_params, best_oof = -1, None, None
        for params in grid:
            aucs, oof = [], []
            for vfy, tr, va in cv_folds(F, train_mask, val_fys):
                m = make_model(name, params)
                m.fit(F.loc[tr, feats].astype(float), y_all[tr].astype(int))
                p = predict_proba(m, F.loc[va, feats])
                yv = y_all[va].astype(int).values
                auc = roc_auc_score(yv, p) if len(np.unique(yv)) == 2 else np.nan
                aucs.append(auc)
                oof.append(pd.DataFrame({"y": yv, "p": p}))
                rows.append({"model": name, "params": json.dumps(params), "validation_fy": f"{vfy}/{(vfy + 1) % 100:02d}",
                             "n_train": int(tr.sum()), "n_val": int(va.sum()), "auc_roc": auc,
                             "pr_auc": average_precision_score(yv, p) if len(np.unique(yv)) == 2 else np.nan})
            mean_auc = np.nanmean(aucs)
            if mean_auc > best_auc:
                best_auc, best_params, best_oof = mean_auc, params, pd.concat(oof)
        tau = best_threshold(best_oof.y.values, best_oof.p.values)
        best[name] = {"params": best_params, "cv_auc_mean": best_auc, "tau": tau}
        log(f"  {name:20s} best params {best_params}  mean CV AUC {best_auc:.3f}  threshold {tau:.3f}")
    return pd.DataFrame(rows), best


def block_bootstrap(test_df, y, probs: dict, taus: dict, n_boot: int, seed: int = RANDOM_STATE):
    """Resample whole months (keeps within-month correlation between wards)."""
    from sklearn.metrics import f1_score, roc_auc_score
    rng = np.random.default_rng(seed)
    months = np.unique(test_df.t.values)
    by_month = {m: np.where(test_df.t.values == m)[0] for m in months}
    rec = {n: {"auc": [], "wf1": []} for n in probs}
    diffs = {"XGBoost - Logistic Regression": {"auc": [], "wf1": []},
             "XGBoost - Random baseline": {"auc": [], "wf1": []},
             "XGBoost - Random Forest": {"auc": [], "wf1": []}}
    y = np.asarray(y).astype(int)
    for _ in range(n_boot):
        ii = np.concatenate([by_month[m] for m in rng.choice(months, len(months), replace=True)])
        yb = y[ii]
        if yb.min() == yb.max():
            continue
        cur = {}
        for n, p in probs.items():
            a = roc_auc_score(yb, p[ii])
            f = f1_score(yb, (p[ii] >= taus[n]).astype(int), average="weighted", zero_division=0)
            rec[n]["auc"].append(a); rec[n]["wf1"].append(f); cur[n] = (a, f)
        for key in diffs:
            a, b = key.split(" - ")
            diffs[key]["auc"].append(cur[a][0] - cur[b][0])
            diffs[key]["wf1"].append(cur[a][1] - cur[b][1])
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)
    return ({n: {k: ci(v) for k, v in d.items()} for n, d in rec.items()},
            {n: {k: (np.mean(v), *ci(v)) for k, v in d.items()} for n, d in diffs.items()})


def h1_verdict(lo, hi) -> str:
    if np.isnan(lo):
        return "Not estimable"
    if lo > 0:
        return "XGBoost significantly better"
    if hi < 0:
        return "XGBoost significantly WORSE"
    return "No significant difference"


# ======================================================================================
# PHASE 3 - SHAP, EXPLANATIONS, FAIRNESS
# ======================================================================================
def xgb_shap(model, X: pd.DataFrame):
    """Exact TreeSHAP values from XGBoost itself (log-odds scale). No 'shap' package needed."""
    import xgboost as xgb
    dm = xgb.DMatrix(X.astype(float), missing=np.nan)
    contrib = model.get_booster().predict(dm, pred_contribs=True)
    return contrib[:, :-1], contrib[:, -1]


def _pct(v, digits=0):
    return "n/a" if v is None or pd.isna(v) else f"{100 * v:.{digits}f}%"


def driver_sentence(driver: str, row: pd.Series, ref: pd.Series) -> str:
    g = lambda c: row.get(c, np.nan)
    r = lambda c: ref.get(c, np.nan) if ref is not None else np.nan
    if driver == "ANC attendance":
        v = g("maternal_attendance_decline_index")
        if pd.notna(v) and v > 0:
            return f"Maternal clinic (ANC) attendance fell {_pct(v)} over the last 3 months compared with the previous 6 months."
        if pd.notna(v):
            return f"ANC attendance changed by {_pct(-v)} vs the 6-month baseline; 4th-visit completion is {_pct(g('anc4_to_anc1_ratio_6m'))} of first visits."
        return "ANC attendance data are incomplete for this ward."
    if driver == "Low birth weight":
        return (f"Low-birth-weight proportion in the past quarter is {_pct(g('lbw_proportion_3m'), 1)} "
                f"(typical ward: {_pct(r('lbw_proportion_3m'), 1)}).")
    if driver == "Penta follow-up":
        v = g("vaccine_default_rate")
        if pd.isna(v):
            return "Penta follow-up data are incomplete."
        ratio = 1 - v
        if ratio < 1:
            return f"Only {_pct(ratio)} of expected Penta-2 doses were recorded after Penta-1 in the last 3 months."
        return f"Penta-2 doses recorded at {_pct(ratio)} of Penta-1 doses (no sign of Penta drop-out)."
    if driver == "Measles (MR1) follow-up":
        v, typ = g("mr1_completion_rate"), r("mr1_completion_rate")
        note = " (values above 100% reflect catch-up doses and infants from other wards)" if pd.notna(typ) and typ > 1 else ""
        return (f"Measles-rubella first doses (MR1, at 9 months) equal {_pct(v)} of the Penta-3 doses given 6 months earlier "
                f"(typical ward: {_pct(typ)}){note}.")
    if driver == "Vaccination coverage":
        v = g("antigen_coverage_gap_penta3")
        if pd.isna(v):
            return "Vaccination coverage data are incomplete."
        return f"Penta-3 coverage over 12 months is {abs(v):.0f} percentage points {'below' if v < 0 else 'above'} the municipal average."
    if driver == "Economic vulnerability":
        v = g("economic_vulnerability_score")
        return (f"The ward has {'higher' if v > 0 else 'lower'}-than-average economic vulnerability "
                f"(score {v:+.2f}; {g('income_band_low_pct'):.0f}% low-income households).")
    if driver == "Season":
        m = int(g("month_no_fy"))
        nxt = {((m + k - 1) % 12) + 1 for k in range(1, HORIZON + 1)}
        if nxt & WINTER_MONTHS:
            return "The next 3 months include the winter peak for infant pneumonia and respiratory infections."
        if nxt & MONSOON_MONTHS:
            return "The next 3 months include the monsoon peak for infant diarrhoea."
        return "The seasonal pattern for the coming months affects expected infant illness."
    if driver == "Recent infant illness":
        return (f"Recent infant illness/undernutrition: {g('lag_adverse_rate_3m'):.0f} weighted events per 1,000 infants "
                f"in the last 3 months (typical ward: {r('lag_adverse_rate_3m'):.0f}).")
    if driver == "Data gaps":
        return f"{int(g('report_missing_12m'))} monthly report(s) missing in the last 12 months - the estimate is less certain."
    return driver


def driver_sentence_np(driver: str, row: pd.Series, ref) -> str:
    g = lambda c: row.get(c, np.nan)
    r = lambda c: ref.get(c, np.nan) if ref is not None else np.nan
    if driver == "ANC attendance":
        v = g("maternal_attendance_decline_index")
        if pd.notna(v) and v > 0:
            return f"पछिल्लो ३ महिनामा गर्भवती जाँचमा आउने संख्या अघिल्लो ६ महिनाको तुलनामा {_pct_np(v)} ले घटेको छ।"
        if pd.notna(v):
            return f"गर्भवती जाँच नियमित छैन: पहिलो जाँच गरेकामध्ये {_pct_np(g('anc4_to_anc1_ratio_6m'))} ले मात्र चौथो जाँच पूरा गरेका छन्।"
        return "यो वडाको गर्भवती जाँचको तथ्यांक अपूरो छ।"
    if driver == "Low birth weight":
        return (f"पछिल्लो ३ महिनामा जन्मेका शिशुमध्ये {_pct_np(g('lbw_proportion_3m'), 1)} कम तौल (२.५ के.जी. भन्दा कम) का छन् "
                f"(सामान्य वडामा {_pct_np(r('lbw_proportion_3m'), 1)})।")
    if driver == "Penta follow-up":
        v = g("vaccine_default_rate")
        if pd.isna(v):
            return "पेन्टा खोपको तथ्यांक अपूरो छ।"
        if 1 - v < 1:
            return f"पेन्टा पहिलो मात्रा लिएका बच्चामध्ये {_pct_np(1 - v)} ले मात्र दोस्रो मात्रा लिएको देखिन्छ।"
        return "पेन्टा खोपमा बच्चा छुटेको देखिँदैन।"
    if driver == "Measles (MR1) follow-up":
        return (f"६ महिनाअघि पेन्टा तेस्रो मात्रा लगाएका शिशुको तुलनामा ९ महिनाको दादुरा-रुबेला पहिलो मात्रा (MR1) "
                f"{_pct_np(g('mr1_completion_rate'))} मात्र लागेको छ (सामान्य वडामा {_pct_np(r('mr1_completion_rate'))})।")
    if driver == "Vaccination coverage":
        v = g("antigen_coverage_gap_penta3")
        if pd.isna(v):
            return "खोप दरको तथ्यांक अपूरो छ।"
        return f"पेन्टा तेस्रो मात्राको खोप दर नगरपालिकाको औसतभन्दा {npd(f'{abs(v):.0f}')} प्रतिशत-बिन्दु {'कम' if v < 0 else 'बढी'} छ।"
    if driver == "Economic vulnerability":
        v = g("economic_vulnerability_score")
        more = "धेरै" if v > 0 else "कम"
        low_inc = npd(f"{g('income_band_low_pct'):.0f}")
        return f"यो वडामा आर्थिक रूपमा कमजोर परिवार {more} छन् ({low_inc}% न्यून आय भएका घरपरिवार)।"
    if driver == "Season":
        m = int(g("month_no_fy"))
        nxt = {((m + k - 1) % 12) + 1 for k in range(1, HORIZON + 1)}
        if nxt & WINTER_MONTHS:
            return "आउँदा ३ महिना जाडोको समय हो — शिशुमा निमोनिया र श्वासप्रश्वासका रोग बढ्ने समय।"
        if nxt & MONSOON_MONTHS:
            return "आउँदा ३ महिना बर्खाको समय हो — शिशुमा झाडापखाला बढ्ने समय।"
        return "आउँदा महिनाहरूको मौसमले शिशु बिरामी हुने सम्भावनामा असर गर्छ।"
    if driver == "Recent infant illness":
        cur_v = npd(f"{g('lag_adverse_rate_3m'):.0f}")
        typ_v = npd(f"{r('lag_adverse_rate_3m'):.0f}")
        return f"पछिल्लो ३ महिनामा शिशुमा बिरामी र कुपोषणका घटना प्रति १,००० शिशुमा {cur_v} (सामान्य वडामा {typ_v})।"
    if driver == "Data gaps":
        return f"पछिल्लो १२ महिनामा {npd(int(g('report_missing_12m')))} महिनाको प्रतिवेदन आएको छैन — यो अनुमान कम भरपर्दो छ।"
    return DRIVER_NP.get(driver, driver)


REF_COLS = ["lbw_proportion_3m", "mr1_completion_rate", "lag_adverse_rate_3m"]


def period_refs(F: pd.DataFrame) -> pd.DataFrame:
    """'Typical ward' reference values per month (median across wards)."""
    return F.groupby("t")[REF_COLS].median()


def predict_and_explain(F: pd.DataFrame, bundle: dict, refs: pd.DataFrame | None = None):
    """Risk probability, tier, plain-language explanation and ranked actions for every row of F."""
    feats = bundle["features"]
    X = F[feats].astype(float)
    p = predict_proba(bundle["model"], X)
    sv, base = xgb_shap(bundle["model"], X)
    refs = period_refs(F) if refs is None else refs
    drivers = sorted({DRIVER_OF.get(f, f) for f in feats})
    dmat = pd.DataFrame(0.0, index=F.index, columns=drivers)
    for j, f in enumerate(feats):
        dmat[DRIVER_OF.get(f, f)] += sv[:, j]
    out = F[["ward_no", "health_facility", "t", "fiscal_year", "month_no_fy", "month_bs", "period_bs",
             "approx_gregorian"]].copy()
    out["risk_probability"] = np.round(p, 4)
    tau, tau_med = bundle["tau"], bundle["tau_medium"]
    out["risk_tier"] = np.where(p >= tau, "High", np.where(p >= tau_med, "Medium", "Low"))
    rec = {k: [] for k in ("top_driver", "explanation", "lowering_risk", "actions", "indicator_alerts",
                           "reasons_en", "reasons_np", "actions_np", "lowering_risk_np", "alerts_np", "top_driver_np")}
    for i in F.index:
        row = F.loc[i]
        ref = refs.loc[row.t] if row.t in refs.index else None
        refd = ref.to_dict() if ref is not None else {}
        fired = [k for k, rule in ALERT_RULES.items() if bool(rule(row, refd))]
        d = dmat.loc[i].sort_values(ascending=False)
        up = [k for k, v in d.items() if v > 0][:3]
        down = [k for k, v in d.sort_values().items() if v < 0][:1]
        en = [driver_sentence(k, row, ref) for k in up]
        npl = [driver_sentence_np(k, row, ref) for k in up]
        act_needed = out.loc[i, "risk_tier"] != "Low" or bool(fired)
        rec["top_driver"].append(up[0] if up else "")
        rec["top_driver_np"].append(DRIVER_NP.get(up[0], up[0]) if up else "")
        rec["explanation"].append(" ".join(f"({n + 1}) {x}" for n, x in enumerate(en))
                                  or "No factor is raising risk above the municipal baseline.")
        rec["reasons_en"].append(" || ".join(en))
        rec["reasons_np"].append(" || ".join(npl))
        rec["lowering_risk"].append(driver_sentence(down[0], row, ref) if down else "")
        rec["lowering_risk_np"].append(driver_sentence_np(down[0], row, ref) if down else "")
        rec["actions"].append((" || ".join(ACTIONS[k] for k in up) or REVIEW_EN) if act_needed else ROUTINE_EN)
        rec["actions_np"].append((" || ".join(ACTIONS_NP[k] for k in up) or REVIEW_NP) if act_needed else ROUTINE_NP)
        rec["indicator_alerts"].append("; ".join(fired))
        rec["alerts_np"].append("; ".join(ALERT_NP.get(k, k) for k in fired))
    for k, v in rec.items():
        out[k] = v
    out["n_alerts"] = [0 if not a_ else a_.count(";") + 1 for a_ in rec["indicator_alerts"]]
    # Simple 3-colour status for non-technical users: Low-risk wards WITH alerts become amber
    out["status"] = np.where(out.risk_tier == "High", "red",
                             np.where((out.risk_tier == "Medium") | (out.n_alerts > 0), "amber", "green"))
    if "census" in bundle and "health_facility_np" in bundle["census"].columns:
        out["health_facility_np"] = out.ward_no.map(bundle["census"].set_index("ward_no").health_facility_np)
    else:
        out["health_facility_np"] = out["health_facility"]
    for c in ["maternal_attendance_decline_index", "lbw_proportion_3m", "mr1_completion_rate",
              "vaccine_default_rate", "antigen_coverage_gap_penta3", "lag_adverse_rate_3m",
              "economic_vulnerability_score", "report_missing", "adverse_rate_next3m", "y_high_risk_next3m"]:
        if c in F.columns:
            out[c] = F[c].values
    shap_df = pd.concat([F[["ward_no", "t", "period_bs"]].reset_index(drop=True),
                         pd.DataFrame(sv, columns=feats), pd.Series(base, name="base_value")], axis=1)
    return out, shap_df


def evs_group(evs: pd.Series) -> pd.Series:
    return pd.cut(evs, [-np.inf, EVS_CUTS[0], EVS_CUTS[1], np.inf],
                  labels=["Low vulnerability", "Mid vulnerability", "High vulnerability"]).astype(str)


def fairness_tables(test: pd.DataFrame, p: np.ndarray, tau: float):
    d = test[["ward_no", "period_bs", "economic_vulnerability_score", "y_high_risk_next3m"]].copy()
    d["p"] = p
    d["flag"] = (p >= tau).astype(int)
    d["evs_group"] = evs_group(d.economic_vulnerability_score)
    has_gt = GT_FILE.exists()
    if has_gt:
        gt = pd.read_csv(GT_FILE, usecols=["ward_no", "period_bs", "true_high_risk_next3m"])
        d = d.merge(gt, on=["ward_no", "period_bs"], how="left")

    def summarise(gd):
        y = gd.y_high_risk_next3m.astype(int)
        res = {"rows": len(gd), "observed_prevalence": y.mean(), "flag_rate": gd.flag.mean(),
               "mean_predicted_risk": gd.p.mean(),
               "sensitivity_TPR": gd.flag[y == 1].mean() if (y == 1).any() else np.nan,
               "false_negative_rate": 1 - gd.flag[y == 1].mean() if (y == 1).any() else np.nan,
               "false_positive_rate": gd.flag[y == 0].mean() if (y == 0).any() else np.nan,
               "precision_PPV": y[gd.flag == 1].mean() if gd.flag.any() else np.nan}
        if has_gt and gd.true_high_risk_next3m.notna().any():
            yt = gd.true_high_risk_next3m
            res.update({"TRUE_prevalence (synthetic only)": yt.mean(),
                        "FNR_vs_TRUE (synthetic only)": 1 - gd.flag[yt == 1].mean() if (yt == 1).any() else np.nan,
                        "label_agreement_HMIS_vs_TRUE": (yt == y).mean()})
        return res

    by_group = pd.DataFrame([{"group": k, **summarise(v)} for k, v in d.groupby("evs_group")]).round(3)
    by_ward = pd.DataFrame([{"ward_no": k, **summarise(v)} for k, v in d.groupby("ward_no")]).round(3)
    return by_group, by_ward


def score_new_data(upload_frames: list, bundle: dict, raw_dir: Path = RAW_DIR) -> dict:
    """Used by the dashboard upload page: append uploaded monthly HMIS rows to the stored history,
    clean + engineer features with the SAME label threshold, and predict/explain the uploaded months."""
    hist = load_raw(raw_dir)
    new = pd.concat(upload_frames, ignore_index=True)
    new.columns = [str(c).strip().lstrip("\ufeff") for c in new.columns]
    added = validate_columns(new)
    new["_source"] = "upload"
    checks = {"rows_uploaded": len(new)}
    for c in COUNT_COLS:
        checks.setdefault("nepali_digit_cells", 0)
        checks["nepali_digit_cells"] += int(new[c].astype(str).str.contains("[०-९]", regex=True, na=False).sum())
    checks["reports_marked_not_reported"] = int((new["reporting_status"].astype(str).str.lower() == "not_reported").sum())
    checks["columns_missing_filled_blank"] = ", ".join(added) if added else "none"
    combined = pd.concat([hist, new], ignore_index=True)
    combined["_order"] = np.arange(len(combined))       # uploads come last -> override duplicates
    clean, quality = clean_hmis(combined)
    F, _ = build_features(clean, bundle["census"], label_threshold=bundle["label_threshold"],
                          train_end_fy=bundle["train_end_fy"])
    w = pd.to_numeric(new["ward_no"], errors="coerce")
    t = pd.to_numeric(new["fiscal_year"].astype(str).str[:4], errors="coerce") * 12 + pd.to_numeric(new["month_no_fy"], errors="coerce") - 1
    keys = set(zip(w.dropna().astype(int), t.dropna().astype(int)))
    if not keys:
        raise ValueError("No valid ward_no / fiscal_year / month_no_fy rows found in the upload.")
    mask = pd.Series([(a, b) in keys for a, b in zip(F.ward_no, F.t)], index=F.index)
    preds, shap_df = predict_and_explain(F.loc[mask], bundle, refs=period_refs(F))
    up_q = clean.loc[pd.Series([(a, b) in keys for a, b in zip(clean.ward_no, clean.t)], index=clean.index)]
    checks["cells_imputed_in_uploaded_months"] = int(up_q.cells_imputed.sum())
    checks["outliers_removed_in_uploaded_months"] = int(up_q.outliers_removed.sum())
    # "clean" (whole cleaned history + upload) lets the dashboard size the officer action plan (officer_tools.py)
    return {"predictions": preds.reset_index(drop=True), "shap": shap_df, "checks": checks, "features": F.loc[mask],
            "clean": clean}


def _msg(level, en, np_):
    return {"level": level, "en": en, "np": np_}


def validate_upload(frames: list, census: pd.DataFrame | None = None) -> list[dict]:
    """Plain-language checks on an uploaded monthly file (English + Nepali).
    level 'error' = must be fixed before saving; 'warning' = saved but please check; 'info' = fixed automatically."""
    msgs = []
    if not frames or all(len(f) == 0 for f in frames):
        return [_msg("error", "The file is empty.", "फाइल खाली छ।")]
    up = pd.concat(frames, ignore_index=True)
    up.columns = [str(c).strip().lstrip("\ufeff") for c in up.columns]
    need = ["ward_no", "fiscal_year", "month_no_fy"]
    miss = [c for c in need if c not in up.columns]
    if miss:
        return [_msg("error", f"Required column(s) missing: {', '.join(miss)}. Please use the template.",
                     f"आवश्यक कोलम छैन: {', '.join(miss)}। कृपया नमुना (template) फाइल प्रयोग गर्नुहोस्।")]
    valid_wards = set(census.ward_no) if census is not None else set(range(1, 14))
    w = pd.to_numeric(up.ward_no.astype(str).str.translate(DEV_TABLE), errors="coerce")
    bad_w = up.loc[w.isna() | ~w.isin(valid_wards), "ward_no"].astype(str).unique().tolist()
    if bad_w:
        msgs.append(_msg("error", f"Ward number not recognised: {', '.join(bad_w)} (must be 1-{max(valid_wards)}).",
                         f"वडा नम्बर मिलेन: {', '.join(bad_w)} (१ देखि {npd(max(valid_wards))} सम्म हुनुपर्छ)।"))
    m = pd.to_numeric(up.month_no_fy.astype(str).str.translate(DEV_TABLE), errors="coerce")
    if (m.isna() | ~m.between(1, 12)).any():
        msgs.append(_msg("error", "month_no_fy must be 1-12 (1 = Shrawan ... 12 = Asar).",
                         "month_no_fy १ देखि १२ सम्म हुनुपर्छ (१ = साउन ... १२ = असार)।"))
    fy_ok = up.fiscal_year.astype(str).str.translate(DEV_TABLE).str.match(r"^\d{4}/\d{2}$").fillna(False).astype(bool)
    if not fy_ok.all():
        msgs.append(_msg("error", "fiscal_year must look like 2083/84.", "आर्थिक वर्ष २०८३/८४ जस्तो लेख्नुहोस् (2083/84)।"))
    if any(x["level"] == "error" for x in msgs):
        return msgs
    up["_w"], up["_m"] = w.astype(int), m.astype(int)
    up["_fy"] = up.fiscal_year.astype(str).str.translate(DEV_TABLE).str[:4].astype(int)
    missing_cols = [c for c in COUNT_COLS + DENOM_COLS if c not in up.columns]
    if missing_cols:
        msgs.append(_msg("warning", f"{len(missing_cols)} data column(s) missing - treated as blank: {', '.join(missing_cols[:6])}"
                         + (" ..." if len(missing_cols) > 6 else ""),
                         f"{npd(len(missing_cols))} वटा तथ्यांक कोलम छैनन् — खाली मानिनेछ।"))
    dup = up.duplicated(["_w", "_fy", "_m"], keep="last")
    if dup.any():
        msgs.append(_msg("warning", f"{int(dup.sum())} ward-month(s) appear twice - the last row is used.",
                         f"{npd(int(dup.sum()))} वटा वडा-महिना दुई पटक छन् — पछिल्लो पङ्क्ति प्रयोग हुनेछ।"))
    n_dev, n_text, n_neg = 0, 0, 0
    for c in [c for c in COUNT_COLS + DENOM_COLS if c in up.columns]:
        txt = up[c].astype(str).str.strip()
        n_dev += int(txt.str.contains("[०-९]", regex=True, na=False).sum())
        num = pd.to_numeric(txt.str.translate(DEV_TABLE), errors="coerce")
        blank = up[c].isna() | txt.isin(["", "nan", "None", "-", "NA"])   # pandas 3 keeps blanks as missing
        n_text += int((num.isna() & ~blank).sum())
        n_neg += int((num < 0).sum())
    if n_dev:
        msgs.append(_msg("info", f"{n_dev} number(s) written in Nepali digits were converted automatically.",
                         f"नेपाली अंकमा लेखिएका {npd(n_dev)} वटा संख्या स्वतः परिवर्तन गरियो।"))
    if n_text:
        msgs.append(_msg("warning", f"{n_text} cell(s) contain text instead of a number - treated as blank.",
                         f"{npd(n_text)} वटा कोठामा संख्याको सट्टा अक्षर छ — खाली मानिनेछ।"))
    if n_neg:
        msgs.append(_msg("warning", f"{n_neg} negative number(s) found - removed.",
                         f"{npd(n_neg)} वटा ऋणात्मक संख्या भेटियो — हटाइयो।"))
    try:
        hist = load_raw()
        hw = pd.to_numeric(hist.ward_no, errors="coerce")
        ht = pd.to_numeric(hist.fiscal_year.astype(str).str[:4], errors="coerce") * 12 + pd.to_numeric(hist.month_no_fy, errors="coerce") - 1
        existing = set(zip(hw.dropna().astype(int), ht.dropna().astype(int)))
        keys = set(zip(up._w, up._fy * 12 + up._m - 1))
        overlap = keys & existing
        if overlap:
            msgs.append(_msg("warning", f"{len(overlap)} ward-month(s) already exist in the history and will be REPLACED by this upload.",
                             f"{npd(len(overlap))} वटा वडा-महिनाको तथ्यांक पहिले नै छ — यो फाइलले पुरानोलाई बदल्नेछ।"))
    except FileNotFoundError:
        pass
    for (fy, mm), g in up.groupby(["_fy", "_m"]):
        lack = sorted(valid_wards - set(g._w))
        if lack:
            msgs.append(_msg("warning", f"{FY_MONTHS[mm - 1]} {fy}/{(fy + 1) % 100:02d}: no data for ward(s) {', '.join(map(str, lack))}.",
                             f"{FY_MONTHS_NP[mm - 1]} {npd(fy)}/{npd(f'{(fy + 1) % 100:02d}')}: वडा {', '.join(npd(x) for x in lack)} को तथ्यांक छैन।"))
    nr = int((up.get("reporting_status", pd.Series(dtype=str)).astype(str).str.lower() == "not_reported").sum())
    if nr:
        msgs.append(_msg("info", f"{nr} ward(s) marked 'not_reported' - values will be estimated from earlier months.",
                         f"{npd(nr)} वटा वडाको प्रतिवेदन आएको छैन — अघिल्ला महिनाबाट अनुमान गरिनेछ।"))
    if not msgs:
        msgs.append(_msg("info", "No problems found.", "कुनै समस्या भेटिएन।"))
    return msgs


def save_upload(frames: list, upload_dir: Path = UPLOAD_DIR) -> Path:
    """Keep an uploaded month permanently (used next time the dashboard opens and when retraining)."""
    up = pd.concat(frames, ignore_index=True)
    up.columns = [str(c).strip().lstrip("\ufeff") for c in up.columns]
    upload_dir.mkdir(parents=True, exist_ok=True)
    periods = sorted(up.get("period_bs", pd.Series(["unknown"])).astype(str).unique())
    tag = periods[0] if len(periods) == 1 else f"{periods[0]}_to_{periods[-1]}"
    path = upload_dir / f"upload_{tag}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
    up.to_csv(path, index=False, encoding="utf-8-sig")
    return path


# ======================================================================================
# FIGURES
# ======================================================================================
def make_figures(results, probs, y_test, taus, shap_global, cat_share, cal_table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    colors = {"Random baseline": "#999999", "Logistic Regression": "#1f77b4",
              "Random Forest": "#2ca02c", "XGBoost": "#d62728"}
    # ROC
    fig, ax = plt.subplots(figsize=(6, 5))
    for n, p in probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        auc = results.loc[results.model == n, "auc_roc"].iat[0]
        ax.plot(fpr, tpr, label=f"{n} (AUC {auc:.2f})", color=colors[n])
    ax.plot([0, 1], [0, 1], ls=":", color="black", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC - hold-out test (FY 2080/81-2082/83)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG_DIR / "roc_curves.png", dpi=150); plt.close(fig)
    # Calibration
    fig, ax = plt.subplots(figsize=(6, 5))
    for n in ["Logistic Regression", "Random Forest", "XGBoost"]:
        c = cal_table[cal_table.model == n]
        ax.plot(c.mean_predicted, c.observed_rate, marker="o", label=n, color=colors[n])
    ax.plot([0, 1], [0, 1], ls=":", color="black", lw=0.8)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed high-risk rate", title="Calibration (test set)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG_DIR / "calibration.png", dpi=150); plt.close(fig)
    # SHAP global bar
    top = shap_global.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.feature, top.mean_abs_shap, color="#d62728")
    ax.set(xlabel="Mean |SHAP value| (log-odds)", title="XGBoost global feature importance (test set)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "shap_global_bar.png", dpi=150); plt.close(fig)
    # RQ1 category share
    fig, ax = plt.subplots(figsize=(7, 4))
    cs = cat_share.iloc[::-1]
    ax.barh(cs.category, 100 * cs.share_of_total_shap, color="#1f3a5f")
    ax.set(xlabel="% of total mean |SHAP|", title="RQ1: contribution by variable category")
    fig.tight_layout(); fig.savefig(FIG_DIR / "rq1_category_share.png", dpi=150); plt.close(fig)


def shap_summary_plot(sv, X):
    """Beeswarm via the optional 'shap' package; silently skipped if unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
        shap.summary_plot(sv, X, show=False, max_display=15)
        plt.tight_layout(); plt.savefig(FIG_DIR / "shap_summary_beeswarm.png", dpi=150); plt.close("all")
        return True
    except Exception as e:  # noqa: BLE001
        log(f"  (optional beeswarm figure skipped: {type(e).__name__} - install requirements-optional.txt to draw it)")
        return False


# ======================================================================================
# MAIN PIPELINE
# ======================================================================================
def run_pipeline(feature_mode: str = "full", n_boot: int = 1000, train_end_fy: int | None = TRAIN_END_FY) -> dict:
    import joblib
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    log("=" * 78)
    log("PHASE 1 - load, clean, engineer features")
    raw = load_raw()
    census = load_census()
    log(f"  loaded {len(raw)} rows from {raw['_source'].nunique()} ward files")
    clean, quality = clean_hmis(raw)
    clean.to_csv(OUT_DIR / "clean_panel.csv", index=False)
    quality.to_csv(OUT_DIR / "data_quality_report.csv", index=False)
    tq = quality[quality.ward_no == "TOTAL"].iloc[0]
    log(f"  cleaning: {tq.duplicates_removed} duplicates, {tq.nepali_digit_cells_fixed} Nepali-digit cells, "
        f"{tq.outliers_removed} outliers, {tq.missing_reports} missing reports, "
        f"{tq.cells_imputed} cells imputed, {tq.denominator_values_repaired} denominator values repaired")
    train_end_fy = resolve_train_end(clean, train_end_fy)
    log(f"  split: train FY <= {train_end_fy}/{(train_end_fy + 1) % 100:02d}, test = the 3 following fiscal years")
    F, label_thr = build_features(clean, census, train_end_fy=train_end_fy)
    F.to_csv(OUT_DIR / "features.csv", index=False)
    feats = feature_list(feature_mode)
    train_mask, test_mask = split_masks(F, train_end_fy)
    log(f"  label: high risk if adverse_rate_next3m >= {label_thr} per 1,000 infants")
    log(f"  features ({feature_mode}): {len(feats)} | train rows {int(train_mask.sum())} "
        f"(high-risk {F.loc[train_mask, 'y_high_risk_next3m'].mean():.1%}) | test rows {int(test_mask.sum())} "
        f"(high-risk {F.loc[test_mask, 'y_high_risk_next3m'].mean():.1%})")

    log("PHASE 2 - time-series cross-validation and hyper-parameter selection")
    cv_df, best = tune_and_cv(F, feats, train_mask, cv_val_fys(train_end_fy))
    cv_df.to_csv(OUT_DIR / "cv_results.csv", index=False)

    Xtr, ytr = F.loc[train_mask, feats].astype(float), F.loc[train_mask, "y_high_risk_next3m"].astype(int)
    Xte, yte = F.loc[test_mask, feats].astype(float), F.loc[test_mask, "y_high_risk_next3m"].astype(int)
    models, probs, taus, rows = {}, {}, {}, []
    for name in GRIDS:
        m = make_model(name, best[name]["params"])
        m.fit(Xtr, ytr)
        models[name], probs[name], taus[name] = m, predict_proba(m, Xte), best[name]["tau"]
        rows.append({"model": name, "params": json.dumps(best[name]["params"]),
                     "cv_auc_mean": best[name]["cv_auc_mean"], "decision_threshold": taus[name],
                     **score(yte, probs[name], taus[name])})
    results = pd.DataFrame(rows)
    log(f"  bootstrap ({n_boot} month-block resamples) for confidence intervals ...")
    cis, diffs = block_bootstrap(F.loc[test_mask], yte.values, probs, taus, n_boot)
    for k in ("auc", "wf1"):
        col = "auc_roc" if k == "auc" else "weighted_f1"
        results[f"{col}_ci_low"] = results.model.map(lambda n: cis[n][k][0])
        results[f"{col}_ci_high"] = results.model.map(lambda n: cis[n][k][1])
    results = results.round(4)
    results.to_csv(OUT_DIR / "test_metrics.csv", index=False)
    h1 = []
    for comp, d in diffs.items():
        for k, lab in (("auc", "AUC-ROC"), ("wf1", "weighted F1")):
            mean, lo, hi = d[k]
            h1.append({"comparison": comp, "metric": lab, "mean_difference": mean, "ci95_low": lo,
                       "ci95_high": hi, "verdict": h1_verdict(lo, hi)})
    h1 = pd.DataFrame(h1).round(4)
    h1.to_csv(OUT_DIR / "h1_comparison.csv", index=False)

    cal = []
    bins = np.linspace(0, 1, 11)
    for n in ["Logistic Regression", "Random Forest", "XGBoost"]:
        b = np.clip(np.digitize(probs[n], bins) - 1, 0, 9)
        for k in range(10):
            mk = b == k
            if mk.sum() >= 5:
                cal.append({"model": n, "bin": f"{bins[k]:.1f}-{bins[k + 1]:.1f}", "n": int(mk.sum()),
                            "mean_predicted": probs[n][mk].mean(), "observed_rate": yte.values[mk].mean()})
    cal = pd.DataFrame(cal).round(4)
    cal.to_csv(OUT_DIR / "calibration_table.csv", index=False)
    lr = models["Logistic Regression"]
    pd.DataFrame({"feature": feats, "standardised_coefficient": lr.named_steps["model"].coef_[0]}) \
        .assign(odds_ratio_per_SD=lambda d: np.exp(d.standardised_coefficient)) \
        .sort_values("standardised_coefficient", key=abs, ascending=False).round(4) \
        .to_csv(OUT_DIR / "logistic_coefficients.csv", index=False)

    log("PHASE 3 - SHAP explanations, RQ1 category contributions, RQ2 fairness")
    sv_test, _ = xgb_shap(models["XGBoost"], Xte)
    shap_global = pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(sv_test).mean(0)})
    shap_global["category"] = shap_global.feature.map(feature_group)
    shap_global["share"] = shap_global.mean_abs_shap / shap_global.mean_abs_shap.sum()
    shap_global = shap_global.sort_values("mean_abs_shap", ascending=False).round(4)
    shap_global.to_csv(OUT_DIR / "shap_global_importance.csv", index=False)
    cat_share = (shap_global.groupby("category").mean_abs_shap.sum() / shap_global.mean_abs_shap.sum()) \
        .sort_values(ascending=False).rename("share_of_total_shap").reset_index().round(4)
    cat_share.to_csv(OUT_DIR / "rq1_category_shap_share.csv", index=False)
    fair_g, fair_w = fairness_tables(F.loc[test_mask], probs["XGBoost"], taus["XGBoost"])
    fair_g.to_csv(OUT_DIR / "rq2_fairness_by_vulnerability_group.csv", index=False)
    fair_w.to_csv(OUT_DIR / "rq2_fairness_by_ward.csv", index=False)
    make_figures(results, probs, yte.values, taus, shap_global, cat_share, cal)
    shap_summary_plot(sv_test, Xte)

    log("PHASE 4 prep - deployment model (all labelled months) and dashboard files")
    all_lab = F.y_high_risk_next3m.notna()
    deploy = make_model("XGBoost", best["XGBoost"]["params"])
    deploy.fit(F.loc[all_lab, feats].astype(float), F.loc[all_lab, "y_high_risk_next3m"].astype(int))
    bundle = {"model": deploy, "features": feats, "feature_mode": feature_mode,
              "tau": taus["XGBoost"], "tau_medium": 0.5 * taus["XGBoost"], "label_threshold": label_thr,
              "train_end_fy": train_end_fy, "census": census, "synthetic": GT_FILE.exists(),
              "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
              "xgb_params": best["XGBoost"]["params"]}
    joblib.dump(bundle, BUNDLE_FILE)
    preds, shap_all = predict_and_explain(F, bundle)
    preds.to_csv(OUT_DIR / "predictions.csv", index=False)
    shap_all.to_csv(OUT_DIR / "shap_values.csv", index=False)

    # Human-readable summary
    x = results.set_index("model")
    lines = ["BUDHANILKANTHA INFANT HEALTH RISK - RUN SUMMARY",
             f"Run: {bundle['created']} | features: {feature_mode} ({len(feats)}) | synthetic data: {bundle['synthetic']}",
             f"Label: high risk if weighted adverse events next 3 months >= {label_thr} per 1,000 infants",
             f"Train FY <= {train_end_fy}/{(train_end_fy + 1) % 100:02d} ({int(train_mask.sum())} rows); "
             f"test FY {train_end_fy + 1}/{(train_end_fy + 2) % 100:02d} onwards ({int(test_mask.sum())} rows)", "",
             "TEST METRICS (95% CI from month-block bootstrap)"]
    for n in x.index:
        lines.append(f"  {n:20s} AUC {x.loc[n, 'auc_roc']:.3f} [{x.loc[n, 'auc_roc_ci_low']:.3f}-{x.loc[n, 'auc_roc_ci_high']:.3f}]"
                     f"  weighted-F1 {x.loc[n, 'weighted_f1']:.3f} [{x.loc[n, 'weighted_f1_ci_low']:.3f}-{x.loc[n, 'weighted_f1_ci_high']:.3f}]"
                     f"  Brier {x.loc[n, 'brier']:.3f}")
    lines += ["", "H1 (XGBoost vs baselines):"]
    for _, r in h1.iterrows():
        lines.append(f"  {r.comparison:32s} {r.metric:12s} diff {r.mean_difference:+.3f} "
                     f"[{r.ci95_low:+.3f}, {r.ci95_high:+.3f}] -> {r.verdict}")
    lines += ["", "RQ1 - SHAP share by variable category (XGBoost, test set):"]
    lines += [f"  {r.category:36s} {100 * r.share_of_total_shap:5.1f}%" for _, r in cat_share.iterrows()]
    lines += ["", "RQ2 - XGBoost by economic-vulnerability group (test set):"]
    for _, r in fair_g.iterrows():
        extra = f" | FNR vs TRUE {r['FNR_vs_TRUE (synthetic only)']:.2f}" if "FNR_vs_TRUE (synthetic only)" in r else ""
        lines.append(f"  {r.group:20s} prevalence {r.observed_prevalence:.2f}  flag rate {r.flag_rate:.2f}  "
                     f"FNR {r.false_negative_rate:.2f}  FPR {r.false_positive_rate:.2f}{extra}")
    lines += ["", f"Finished in {time.time() - t0:.0f} s. Outputs in: {OUT_DIR}",
              "Next: streamlit run dashboard.py"]
    (OUT_DIR / "run_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    log("=" * 78)
    for ln in lines:
        log(ln)
    return {"results": results, "h1": h1, "cat_share": cat_share, "fair_group": fair_g}


def main():
    ap = argparse.ArgumentParser(description="Budhanilkantha infant health risk pipeline")
    ap.add_argument("--features", choices=["full", "core"], default="full",
                    help="full = all features; core = proposal's four variable categories only")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for CIs")
    ap.add_argument("--train-end-fy", type=int, default=None,
                    help="last training FY start year, e.g. 2079 (default: automatic)")
    a = ap.parse_args()
    run_pipeline(a.features, a.n_boot, a.train_end_fy)


if __name__ == "__main__":
    main()
