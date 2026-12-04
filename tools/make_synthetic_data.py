#!/usr/bin/env python3
"""
make_synthetic_data.py - SYNTHETIC monthly HMIS data for Budhanilkantha Municipality (13 wards)
=================================================================================================
Thesis: Explainable ML dashboard for infant health risk prediction (B. Baruwal, MSc DSCI, Coventry).

SCOPE: INFANTS ONLY (0-11 months)
  Every exported variable counts infants (BCG, Penta1-3, OPV1-3 and MR1 doses given in the first year;
  births, low birth weight, growth monitoring 0-11 months; infant ARI, pneumonia/PSBI, diarrhoea and
  underweight; neonatal and post-neonatal deaths) or describes the care of the pregnancies that produce
  each ward's infant cohort (ANC visits, institutional deliveries), which the proposal names as a
  predictor of infant risk. Doses after the first birthday (MR2, JE, TCV), maternal supplements and
  programme statistics are NOT simulated. Denominators: expected live births and infants under one.

WHAT THIS IS
  A knowledge-driven data-generating process (DGP). It does NOT learn from real records (there are
  none yet); it simulates them from three kinds of knowledge, every number tagged in PARAMS below:
     DECK        real Budhanilkantha figures from the FY 2080/81-2082/83 annual review decks
                 (targets, immunisation, ANC, GM, deliveries, MSS, FCHVs) -> scale + calibration targets
     LIT [n]     effect sizes, rates and data-quality patterns from the literature review report
                 (n = reference number in that report)
     ASSUMPTION  modelling choices where neither source gives a number (state + test them in the thesis)
  Same approach as Synthea (Walonoski et al., 2018, JAMIA); report it with the ADEMP framework
  (Morris, White & Crowther, 2019, Statistics in Medicine). See SYNTHETIC_DATA_METHODOLOGY.md.

THREE LAYERS
  1. TRUE process      a latent ward-month infant risk driven by economic vulnerability, vaccine
                       default, ANC attendance decline, low birth weight, COVID-19, FCHV density and
                       facility quality -> births, vaccine doses, ANC visits, illness, deaths.
  2. OBSERVATION       what public HMIS actually records: capture rates solved per ward-year so the
                       totals reproduce the decks; private-sector leakage; catchment inflow; the
                       dose-order recording gradient (negative dropout); 2081/82 dip.
  3. CORRUPTION        missing reports, blanks, x10 outliers, Nepali digits, duplicate re-submissions,
                       old VDC facility names, a copied denominator (as seen in the Mahankal deck).

OUTPUT (same format the project pipeline reads)
  <out>/raw_hmis_by_ward/Ward_01_raw_hmis.csv ... Ward_13_raw_hmis.csv
  <out>/ward_census_proxies.csv
  <out>/synthetic_validation/ground_truth.csv          (answer key - never a model input)
  <out>/synthetic_validation/synthetic_data_parameters.csv  (every parameter + its basis -> thesis appendix)
  <out>/synthetic_validation/calibration_check.csv      (synthetic vs real deck values)
  <out>/synthetic_validation/ward_generator_settings.csv
  <out>/chorus_pilot/chorus_pilot_households.csv       (household pilot, Wards 4 & 7)

RUN
  python make_synthetic_data.py                    -> ./synthetic_data_output  (seed 2083 = project data)
  python make_synthetic_data.py --out data         -> overwrite the project's data folder
  python make_synthetic_data.py --seed 7 --out alt -> a different random realisation (robustness check)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# ======================================================================================
# PARAMETER TABLE  -  name: (value, basis, explanation)
# Changing a value here changes the data; keep the seed fixed to compare scenarios.
# ======================================================================================
PARAMS = {
    # --- births & seasonality
    'births_seasonal_amp':      (.06, 'ASSUMPTION', 'Births vary +/-6% across the year'),
    # --- ANC (maternal care) attendance process
    'anc1_true':                (.95, 'LIT [12],[13]', 'True share of pregnant women with >=1 ANC visit (high in urban Kathmandu Valley)'),
    'anc4_true':                (.82, 'LIT [12],[13]', 'True share completing 4 ANC visits'),
    'anc8_start':               (.12, 'DECK', '8-contact ANC uptake in FY 2078/79; ramps up (municipal ANC8: 364 -> 459 -> 798)'),
    'anc8_ramp':                (.06, 'DECK', 'Annual increase in 8-contact ANC uptake'),
    'anc_episode_prob':         (.040, 'ASSUMPTION', 'Monthly chance a ward starts an ANC attendance decline episode'),
    'anc_episode_months':       ((3, 8), 'ASSUMPTION', 'Episode length 3-7 months (numpy upper bound exclusive)'),
    'anc_episode_depth':        ((.15, .38), 'ASSUMPTION', 'Attendance drop 15-38% (proposal example: 23% decline)'),
    'anc_ar_rho':               (.6, 'ASSUMPTION', 'Month-to-month persistence of ANC noise'),
    'anc_ar_sd':                (.035, 'ASSUMPTION', 'Size of ANC monthly noise'),
    'vulnerability_boost':      (.5, 'LIT [2],[13],[21]', 'Disruptions are more frequent in economically vulnerable wards (equity gradient)'),
    # --- vaccination
    'penta1_uptake':            (.96, 'LIT [15],[25] + DECK', 'True Penta-1 uptake among resident infants'),
    'penta1_evs_slope':         (.015, 'LIT [21]', 'Lower uptake per SD of economic vulnerability'),
    'bcg_uptake':               (.97, 'LIT [25]', 'True BCG uptake (Kathmandu slum study: BCG 95%)'),
    'default_base':             (.045, 'LIT [15],[60] adapted', 'Baseline Penta-1 -> Penta-3 default propensity'),
    'default_evs_slope':        (.010, 'LIT [21],[24]', 'Extra default per SD of economic vulnerability'),
    'default_ar_rho':           (.75, 'ASSUMPTION', 'Persistence of default fluctuations'),
    'default_ar_sd':            (.015, 'ASSUMPTION', 'Size of default fluctuations'),
    'default_surge_prob':       (.025, 'ASSUMPTION', 'Monthly chance of a default surge (FCHV vacancy, outreach disruption)'),
    'surge_if_anc_episode':     (.15, 'ASSUMPTION', 'Surges are likelier during ANC decline episodes (shared disruption)'),
    'default_surge_months':     ((2, 6), 'ASSUMPTION', 'Surge length 2-5 months'),
    'default_surge_size':       ((.10, .25), 'LIT [60]', 'Surge adds 10-25 points of default (defaulting 5-23% along the schedule)'),
    'default_share_10wk':       (.5, 'LIT [60]', 'Share of full default reached by the 10-week dose'),
    'default_share_9m':         (1.4, 'LIT [60]', 'Default multiplier at 9 months (MR1) - defaulting accumulates along the infant schedule'),
    'delay_base':               (.12, 'LIT [16]', 'Share of doses given 1-2 months late (timely vs crude coverage gap)'),
    'delay_evs':                (.05, 'LIT [16],[25]', 'Extra delay per SD of vulnerability'),
    'delay_covid':              (.5, 'ASSUMPTION', 'Extra delay at full COVID-19 disruption'),
    'delay_share_1m':           (.7, 'ASSUMPTION', 'Of delayed doses, share 1 month late'),
    'delay_share_2m':           (.3, 'ASSUMPTION', 'Of delayed doses, share 2 months late'),
    'stockout_prob':            (.012, 'ASSUMPTION', 'Monthly chance of a vaccine stock-out'),
    'stockout_days':            ((5, 26), 'ASSUMPTION', 'Stock-out length 5-25 days'),
    'stockout_default_bump':    (.06, 'ASSUMPTION', 'Extra default during a stock-out'),
    'covid_default_bump':       (.10, 'ASSUMPTION', 'Extra default at full COVID-19 disruption'),
    # --- low birth weight
    'lbw_base':                 (.108, 'LIT [70],[116] + ASSUMPTION', 'Baseline LBW proportion (~11%; LMIC range 10-15%)'),
    'lbw_evs_slope':            (.010, 'LIT [8],[73]', 'Extra LBW per SD of economic vulnerability'),
    'lbw_ar_rho':               (.8, 'ASSUMPTION', 'Persistence of LBW fluctuations'),
    'lbw_ar_sd':                (.012, 'ASSUMPTION', 'Size of LBW fluctuations'),
    'lbw_secular_decline':      (.0015, 'ASSUMPTION', 'LBW falls 0.15 points per year'),
    'covid_lbw_bump':           (.01, 'ASSUMPTION', 'Extra LBW at full COVID-19 disruption'),
    # --- infant outcomes (target components), per resident infant per month
    'rate_ari':                 (.06, 'ASSUMPTION', 'Infant ARI (no pneumonia) episodes'),
    'rate_pneumonia_psbi':      (.006, 'ASSUMPTION + LIT [7]', 'Pneumonia / possible serious bacterial infection (sepsis leading cause, ref [7])'),
    'rate_diarrhoea':           (.025, 'ASSUMPTION', 'Infant diarrhoea episodes'),
    'rate_underweight':         (.025, 'DECK (pattern)', 'New underweight among GM registrations (decks: 0-5%)'),
    'gm_registration_share':    (.9, 'ASSUMPTION', 'Share of births reaching growth monitoring'),
    'nmr':                      (.013, 'LIT [2] adapted', 'Neonatal mortality 13/1,000 (national 21/1,000; urban setting lower)'),
    'pnmr':                     (.006, 'LIT [1] adapted', 'Post-neonatal infant mortality 6/1,000'),
    'elast_ari':                (.5, 'ASSUMPTION', 'How strongly ARI follows the latent risk'),
    'elast_diarrhoea':          (.8, 'ASSUMPTION', 'How strongly diarrhoea follows the latent risk'),
    'elast_underweight':        (.9, 'ASSUMPTION', 'How strongly underweight follows the latent risk'),
    # --- observation (what public HMIS records)
    'capture_backcast_growth':  (.025, 'ASSUMPTION', 'Public-sector capture 2.5%/yr higher in earlier years (private sector grew)'),
    'capture_noise_vdc_era':    (.10, 'LIT [32]', 'Year-to-year capture noise before federalisation (FY <= 2073/74)'),
    'capture_noise_later':      (.06, 'ASSUMPTION', 'Year-to-year capture noise after federalisation'),
    'capture_backcast_growth_anc': (.02, 'ASSUMPTION', 'Same, for ANC / GM indicators'),
    'capture_noise_anc':        (.08, 'ASSUMPTION', 'Year-to-year noise for ANC / GM capture'),
    'anc4_capture_rel':         (.55, 'DECK', 'ANC4 recorded relative to ANC1 in wards without a deck (deck ratios 0.22-0.75)'),
    'covid_service_drop':       (.5, 'ASSUMPTION', 'Services/care-seeking halved at full COVID-19 disruption'),
    'covid_gm_drop':            (.6, 'ASSUMPTION', 'Growth monitoring drop at full COVID-19 disruption'),
    'covid_birth_reporting_drop': (.3, 'ASSUMPTION', 'Birth notification drop at full COVID-19 disruption'),
    'weighed_share_start':      (.82, 'ASSUMPTION', 'Share of reported births with a recorded weight in FY 2070/71'),
    'weighed_share_trend':      (.012, 'ASSUMPTION', 'Annual increase in weighed share (capped at 97%)'),
    'lbw_reporting_noise':      (.08, 'ASSUMPTION', 'Reporting noise on LBW'),
    'fairness_trap_evs_penalty': (.30, 'DESIGN for RQ2 + LIT [97],[99]', 'Morbidity in vulnerable wards is under-recorded (care-seeking gap)'),
    'care_seeking_ari':         (.45, 'ASSUMPTION', 'Share of infant ARI episodes reaching a public facility'),
    'care_seeking_pneumonia':   (.75, 'ASSUMPTION', 'Share of pneumonia/PSBI episodes reaching a public facility'),
    'care_seeking_diarrhoea':   (.50, 'ASSUMPTION', 'Share of diarrhoea episodes reaching a public facility'),
    'death_capture':            (.55, 'ASSUMPTION + LIT [6]', 'Share of infant deaths recorded (over half of neonatal deaths occur at home, ref [6])'),
    'death_capture_evs':        (.2, 'ASSUMPTION', 'Lower death recording in vulnerable wards'),
    # --- corruption (data-quality problems)
    'missing_vdc_era':          (.10, 'LIT [32] + ASSUMPTION', 'Missing monthly reports, FY 2070/71-2073/74 (VDC era)'),
    'missing_2074_77':          (.05, 'ASSUMPTION', 'Missing reports, FY 2074/75-2076/77'),
    'missing_2077_80':          (.025, 'LIT [33]', 'Missing reports, FY 2077/78-2079/80'),
    'missing_recent':           (.004, 'LIT [33] + DECK', 'Missing reports from FY 2080/81 (DHIS2 98-100%; decks show 100%)'),
    'missing_evs_boost':        (.5, 'ASSUMPTION', 'More missing reports in vulnerable wards'),
    'missing_no_facility_mult': (1.3, 'ASSUMPTION', 'Ward 4 (no own facility) misses more reports'),
    'missing_covid':            (.10, 'ASSUMPTION', 'Extra missing reports at full COVID-19 disruption'),
    'late_report_share':        (.05, 'LIT [33]', 'Late reports (DHIS2 timeliness 94-96%)'),
    'facility_name_case_noise': (.02, 'ASSUMPTION', 'Rows with facility name in upper case'),
    'blank_cell_early':         (.025, 'ASSUMPTION', 'Blank cells, FY <= 2076/77'),
    'blank_cell_recent':        (.006, 'ASSUMPTION', 'Blank cells, later years'),
    'outlier_rate':             (.0035, 'LIT [32],[27],[28]', 'Cells with a typing error (district over-reporting 31-155%, ref [32])'),
    'outlier_x10_share':        (.7, 'ASSUMPTION', 'Typing errors that add an extra digit (x10); rest +100'),
    'nepali_digit_early':       (.005, 'DECK (pattern)', 'Cells typed in Nepali digits, FY <= 2076/77 (decks use Preeti/Devanagari digits)'),
    'nepali_digit_recent':      (.002, 'DECK (pattern)', 'Cells typed in Nepali digits, later years'),
    'duplicate_rate':           (.005, 'ASSUMPTION', 'Re-submitted duplicate monthly reports'),
}
PR = {k: v[0] for k, v in PARAMS.items()}

# ----------------------------------------------------------------------------------
# 0. CALENDAR  (Nepali fiscal year: Shrawan .. Asar)
# ----------------------------------------------------------------------------------
FY0, N_FY = 2070, 13                      # FY 2070/71 .. 2082/83
T = N_FY * 12                             # 156 months
BURN = 18                                 # burn-in months for cohort lags
FY_MONTHS = ['Shrawan', 'Bhadra', 'Asoj', 'Kartik', 'Mangsir', 'Poush',
             'Magh', 'Falgun', 'Chaitra', 'Baisakh', 'Jestha', 'Asar']
BS_MONTH_NO = [4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3]
TRAIN_LAST_F = 9                          # thresholds fixed on FY 2070/71-2079/80 only


def fy_label(f):
    y = FY0 + f
    return f"{y}/{(y + 1) % 100:02d}"


def calendar():
    rows = []
    for f in range(N_FY):
        for m in range(12):
            bsm = BS_MONTH_NO[m]
            bsy = FY0 + f if m < 9 else FY0 + f + 1
            g, gy = bsm + 3, bsy - 57
            if g > 12:
                g, gy = g - 12, bsy - 56
            rows.append(dict(t=f * 12 + m, f=f, fiscal_year=fy_label(f), month_no_fy=m + 1,
                             month_bs=FY_MONTHS[m], bs_year=bsy, bs_month=bsm,
                             period_bs=f"{bsy}-{bsm:02d}", approx_gregorian=f"{gy}-{g:02d}"))
    return pd.DataFrame(rows)


# COVID-19 disruption intensity (0-1). Lockdown from Chaitra 2076 (24 Mar 2020);
# second-wave prohibitory orders from Baisakh 2078 (late Apr 2021).
COVID = {80: .8, 81: 1., 82: .9, 83: .6, 84: .4, 85: .3, 86: .2, 87: .15,
         93: .7, 94: .8, 95: .4, 96: .15}
# Approximate NIP introduction months (t index) -> structurally missing before.
# APPROXIMATE: verify against FWD/NIP schedule history before citing.
INTRO = {'anc8': 96, 'mss': 72}   # 8-contact ANC recording; MSS scores

# ----------------------------------------------------------------------------------
# 1. WARD CONFIGURATION
#    pop2082 for wards 1,2,8,9,13 = facility deck target populations (REAL);
#    others allocated so the 13 wards sum to the municipal target 188,538 (SYNTHETIC).
#    Census-style proxies are SYNTHETIC but ordered by settlement type.
#    MSS 2080/81-2082/83 are REAL (municipal deck slide 25); ward->facility mapping for
#    Khadka Bhadrakali (W6) and Kapan (W11) is an ASSUMPTION - verify.
# ----------------------------------------------------------------------------------
W = pd.DataFrame([
 # ward hf_name                                            settlement              pop2082 area  grow  fchv birth piped sanit lowinc migr rent femlit mss80 mss81 mss82 chorus anch epi  k_rel gam  anc_rel bcg_f kbirth h_morb
 (1,  'Basic Health Service Centre - Ward 1',             'Peri-urban/forest edge', 8558, 4.6, .025, 8,  0, 62, 95, 38, 22, 18, 78, 70, 69, 77,   0, 1, 2, np.nan, np.nan, np.nan, np.nan, .80, .45),
 (2,  'Chapali Bhadrakali Health Post',                   'Peri-urban',            12072, 3.4, .030, 8,  0, 70, 96, 33, 30, 28, 82, 72, 75, 85,   0, 1, 2, np.nan, np.nan, np.nan, np.nan, .75, .70),
 (3,  'Budhanilkantha Health Post (Birthing Centre)',     'Urban core',            15800, 2.6, .035, 9,  1, 82, 98, 22, 34, 35, 88, 97, 97, 97,   0, 0, 2, 1.60, .25, 1.50, 1.20, .70, .75),
 (4,  'No ward facility (served by neighbouring HFs)',    'Peri-urban',            13900, 2.9, .040, 6,  0, 66, 95, 36, 40, 38, 80, np.nan, np.nan, np.nan, 1, 0, 1, .35, .60, .30, .15, .70, .35),
 (5,  'Basic Health Service Centre - Ward 5',             'Peri-urban',            12600, 2.5, .035, 7,  0, 72, 96, 30, 33, 31, 84, 41, 55, 79,   0, 0, 1, .90, .40, .80, .30, .75, .60),
 (6,  'Khadka Bhadrakali Health Post',                    'Semi-rural',            11700, 3.6, .030, 7,  0, 60, 93, 37, 24, 20, 79, 85, 81, 75,   0, 0, 1, .85, .35, .80, .35, .82, .65),
 (7,  'Basic Health Service Centre - Ward 7',             'Semi-rural',             9800, 4.2, .025, 6,  0, 55, 91, 44, 26, 22, 74, 48, 59, 63,   1, 0, 2, .75, .40, .70, .30, .82, .55),
 (8,  'Mahankal Health Post (Wards 8-9)',                 'Urban dense',           10871, 1.4, .045, 6,  0, 78, 98, 27, 45, 48, 86, 71, 73, 74,   0, 1, 1, np.nan, np.nan, np.nan, np.nan, .55, .40),
 (9,  'Mahankal Health Post (Wards 8-9)',                 'Urban dense',           21083, 1.9, .050, 9,  0, 76, 98, 29, 52, 55, 85, 71, 73, 74,   0, 1, 1, np.nan, np.nan, np.nan, np.nan, .50, .40),
 (10, 'Budhanilkantha Municipal Hospital',                'Urban dense',           21500, 1.8, .045, 8,  1, 80, 98, 25, 46, 50, 87, np.nan, 36, 57, 0, 0, 1, 1.30, .45, 1.20, .90, .55, .70),
 (11, 'Kapan Health Post',                                'Urban dense',           22400, 1.7, .045, 8,  0, 81, 98, 24, 48, 52, 87, 88, 84, 84.75, 0, 0, 2, 1.25, .40, 1.00, .40, .55, .75),
 (12, 'Basic Health Service Centre - Ward 12',            'Urban dense/informal',  17329, 1.6, .045, 5,  0, 58, 92, 47, 50, 54, 72, 41, 42, 42,   0, 0, 1, .70, .55, .60, .25, .60, .55),
 (13, 'Chunikhel Health Post (Birthing Centre)',          'Semi-rural',            10925, 3.4, .025, 18, 1, 64, 94, 35, 20, 16, 80, 79, 88, 81,   0, 1, 3, np.nan, np.nan, np.nan, np.nan, .85, .85),
], columns=['ward_no', 'health_facility', 'settlement_type', 'pop_2082_83', 'area_sqkm_synthetic',
            'annual_growth', 'fchv_count', 'has_birthing_centre', 'piped_water_pct', 'improved_sanitation_pct',
            'low_income_hh_pct', 'migrant_hh_pct', 'rented_housing_pct', 'female_literacy_pct',
            'mss_2080_81', 'mss_2081_82', 'mss_2082_83', 'chorus_ii_pilot', 'deck_anchored', 'epi_clinics',
            'k_rel', 'gamma', 'anc_rel', 'bcg_f', 'k_birth', 'h_morb'])
NW = len(W)
MUNI = dict(pop=188538, u1=2271, elb=2280, preg=2686)

# ---- REAL anchors from the 2082/83 review decks (counts; % converted with the facility's
#      own denominator). Index = FY 2080/81, 2081/82, 2082/83. Mahankal split 8/9 by pop.
DECK = {
 1:  dict(penta1=[34, 16, 25], penta3=[47, 17, 38], mr1=[36, 24, 41], bcg=[10, 4, 4],
          anc1=[10.7, 7.1, 17.8], anc4=[32.0, 23.1, 17.8], anc8=[1.8, 8.9, 12.5], gm_new=[60, 20, 32]),
 2:  dict(penta1=[67.7, 56.4, 53], penta3=[81.8, 57.8, 74], mr1=[98.7, 69.1, 79],
          bcg=[18.3, 19.7, 17], anc1=[18.4, 35.1, 43.4], anc4=[10.0, 16.7, 30.1], anc8=[5.0, 13.4, 21.7],
          gm_new=[95.9, 84.6, 60.6]),
 '89': dict(penta1=[118, 104, 90], penta3=[168, 142, 106], mr1=[181, 177, 145],
            bcg=[14, 8, 9], anc1=[62.6, 57.5, 76.7], anc4=[13.7, 13.5, 57.5], anc8=[12.3, 8.2, 19.2],
            gm_new=[184, 146, 216]),
 13: dict(penta1=[120.5, 86.5, 155], penta3=[124.5, 104.8, 147], mr1=[155.9, 107.4, 163],
          bcg=[61.6, 40.6, 55], anc1=[97.7, 117.8, 133.3], anc4=[29.5, 31.0, 77.5],
          anc8=[34.1, 40.3, 83.7], gm_new=[241, 146.7, 178.2]),
}
MUNI_DECK = dict(  # municipal deck (Public Health Division). % rows converted later.
    penta1_pct=[60, 46, None], penta1=[None, None, 1442],
    penta3_pct=[74, 53, None], penta3=[None, None, 1679],
    mr1_pct=[82, 56, None], mr1=[None, None, 1840],
    bcg_pct=[35, 25, None], bcg=[None, None, 770],
    anc1=[1337, 1283, 1300], anc8=[364, 459, 798],
    gm_new=[1800, 1856, 1570], inst_deliv=[165, 142, 171])

# Antigen schedule: lag in months from birth, and 'order' for the capture gradient
# infant schedule only (doses given before the first birthday)
ANTIGENS = ['bcg', 'penta1', 'penta2', 'penta3', 'opv1', 'opv2', 'opv3', 'mr1']
LAG = dict(bcg=0, penta1=1, penta2=2, penta3=3, opv1=1, opv2=2, opv3=3, mr1=9)   # months after birth
ORDER = dict(penta1=0, penta2=.4, penta3=.65, opv1=0, opv2=.4, opv3=.65, mr1=.85)

SEASON_ARI = np.array([.85, .85, .9, 1., 1.25, 1.5, 1.5, 1.25, 1., .9, .85, .85]); SEASON_ARI /= SEASON_ARI.mean()
SEASON_DIA = np.array([1.5, 1.4, 1.1, .9, .7, .6, .6, .7, .9, 1.1, 1.4, 1.6]); SEASON_DIA /= SEASON_DIA.mean()
SEV_W = dict(ari=.2, pneu=1., diar=.4, uw=1., death=3.)   # severity weights for the outcome index

# TRUE effects in the latent risk index (exposed in ground truth for SHAP validation)
BETA = dict(evs=.25, default=.55, anc_decline=.60, lbw=.50, evs_x_ancdecline=.30, covid=.30,
            fchv=-.12, mss=-.10, ward_sd=.15, ar_rho=.70, ar_sd=.30)


def softplus(x):
    return np.log1p(np.exp(x))


def zscore(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / np.nanstd(x)


# ----------------------------------------------------------------------------------
# 2. STATIC WARD DERIVATIONS
# ----------------------------------------------------------------------------------
def ward_static(rng):
    s = W.copy()
    share = s.pop_2082_83 / MUNI['pop']
    s['target_u1_2082_83'] = np.round(MUNI['u1'] * share).astype(int)
    # Economic Vulnerability Score (weights loosely follow the wealth-inequality
    # decomposition in lit-review ref [21]: money/wealth & maternal education dominant)
    comp = (.15 * zscore(100 - s.piped_water_pct) + .10 * zscore(100 - s.improved_sanitation_pct)
            + .35 * zscore(s.low_income_hh_pct) + .15 * zscore(s.rented_housing_pct)
            + .25 * zscore(100 - s.female_literacy_pct))
    s['economic_vulnerability_score'] = np.round(zscore(comp), 3)
    s['pop_density_per_sqkm_synthetic'] = np.round(s.pop_2082_83 / s.area_sqkm_synthetic).astype(int)
    s['fchv_per_1000_infants'] = np.round(1000 * s.fchv_count / s.target_u1_2082_83, 2)
    s['u_ward'] = rng.normal(0, BETA['ward_sd'], NW)                   # unobserved ward effect
    s['data_source'] = np.where(s.deck_anchored == 1, 'Deck-anchored (FY80/81-82/83 calibrated)',
                                'Synthetic profile (scaled to municipal totals)')
    return s


def mss_series(s, rng):
    """MSS score by ward x FY (true quality, used in latent process); raw shows NaN pre-2076/77."""
    out = np.full((NW, N_FY), np.nan)
    for i, r in s.iterrows():
        real = [r.mss_2080_81, r.mss_2081_82, r.mss_2082_83]
        if np.all(np.isnan(real)):
            continue
        base = np.nanmean(real)
        for f in range(N_FY):
            if f >= 10:
                out[i, f] = real[f - 10] if not np.isnan(real[f - 10]) else np.nan
            else:
                first = next(v for v in real if not np.isnan(v))
                out[i, f] = np.clip(first - 2.0 * (10 - f) + rng.normal(0, 2), 30, 98)
        if r.ward_no == 10:                                   # municipal hospital from FY 2081/82
            out[i, :11] = np.nan
    return out


# ----------------------------------------------------------------------------------
# 3. TRUE PROCESS
# ----------------------------------------------------------------------------------
def true_process(s, mss, rng):
    TT = T + BURN
    tt = np.arange(TT) - BURN
    covid = np.array([COVID.get(t, 0.) for t in tt])
    evs = s.economic_vulnerability_score.values
    evs_pos = np.maximum(evs, 0)
    f_of = np.clip(tt // 12, 0, N_FY - 1)
    pop = np.array([[r.pop_2082_83 / (1 + r.annual_growth) ** (12 - f) for f in range(N_FY)] for _, r in s.iterrows()])
    elb = pop * MUNI['elb'] / MUNI['pop']
    u1 = np.round(pop * MUNI['u1'] / MUNI['pop'])
    preg = pop * MUNI['preg'] / MUNI['pop']
    mvec = np.array([(t % 12) for t in tt])
    # births
    bseason = 1 + PR['births_seasonal_amp'] * np.sin(2 * np.pi * (mvec - 3) / 12)
    births = rng.poisson(elb[:, f_of] / 12 * bseason)
    # ANC utilisation factor with decline episodes
    u = np.ones((NW, TT)); episode = np.zeros((NW, TT))
    for i in range(NW):
        x, k = 0., 0
        while k < TT:
            if rng.random() < PR['anc_episode_prob'] * (1 + PR['vulnerability_boost'] * evs_pos[i]):
                dur, depth = rng.integers(*PR['anc_episode_months']), rng.uniform(*PR['anc_episode_depth'])
                prof = np.r_[np.linspace(depth / 2, depth, 2), np.full(dur - 3, depth), [depth / 2]]
                episode[i, k:k + len(prof)] = prof[:TT - k]
                k += len(prof)
            else:
                k += 1
        for k in range(TT):
            x = PR['anc_ar_rho'] * x + rng.normal(0, PR['anc_ar_sd'])
            u[i, k] = (1 + x) * (1 - episode[i, k]) * (1 - PR['covid_service_drop'] * covid[k])
    # vaccine default propensity
    d = np.zeros((NW, TT)); stock = np.zeros((NW, TT))
    base_d = np.clip(PR['default_base'] + PR['default_evs_slope'] * evs, .015, .12)
    surge = np.zeros((NW, TT))   # default surges: FCHV vacancy / outreach disruption / migration wave
    for i in range(NW):
        k = 0
        while k < TT:
            if rng.random() < PR['default_surge_prob'] * (1 + PR['vulnerability_boost'] * evs_pos[i]) + PR['surge_if_anc_episode'] * episode[i, k]:
                dur, amp = rng.integers(*PR['default_surge_months']), rng.uniform(*PR['default_surge_size'])
                surge[i, k:k + dur] = amp; k += dur
            else:
                k += 1
    for i in range(NW):
        x = 0.
        for k in range(TT):
            x = PR['default_ar_rho'] * x + rng.normal(0, PR['default_ar_sd'])
            if rng.random() < PR['stockout_prob']:
                stock[i, k:k + 2] = rng.integers(*PR['stockout_days'], size=len(stock[i, k:k + 2]))
            d[i, k] = base_d[i] + x + PR['stockout_default_bump'] * (stock[i, k] > 0) + PR['covid_default_bump'] * covid[k] + surge[i, k]
    d = np.clip(d, .005, .45)
    # LBW proportion
    l = np.zeros((NW, TT)); base_l = PR['lbw_base'] + PR['lbw_evs_slope'] * evs
    for i in range(NW):
        x = 0.
        for k in range(TT):
            x = PR['lbw_ar_rho'] * x + rng.normal(0, PR['lbw_ar_sd'])
            l[i, k] = base_l[i] + PR['lbw_secular_decline'] * (6 - f_of[k]) + x + PR['covid_lbw_bump'] * covid[k]
    l = np.clip(l, .04, .25)
    # ANC decline (true) & rolling means
    def roll(a, w, lag=0):
        o = np.full_like(a, np.nan, dtype=float)
        for k in range(w - 1 + lag, a.shape[1]):
            o[:, k] = a[:, k - lag - w + 1:k - lag + 1].mean(1)
        return o
    anc_dec = 1 - roll(u, 3) / roll(u, 6, lag=3)
    dbar, lbar = roll(d, 3), roll(l, 3)
    fchv_z = zscore(s.fchv_per_1000_infants.values)
    mss_full = np.where(np.isnan(mss), np.nan, mss)
    mss_z_f = (mss_full - np.nanmean(mss_full)) / np.nanstd(mss_full)
    mss_z_f = np.where(np.isnan(mss_z_f), np.where(s.ward_no.values[:, None] == 4, -1., 0.), mss_z_f)
    mss_z = mss_z_f[:, f_of]
    ad = np.clip(np.nan_to_num(anc_dec) / .15, -1, 2.5)
    eps = np.zeros((NW, TT)); e = np.zeros(NW)
    for k in range(TT):
        e = BETA['ar_rho'] * e + rng.normal(0, BETA['ar_sd'], NW); eps[:, k] = e
    eta = (BETA['evs'] * evs[:, None]
           + BETA['default'] * np.tanh((np.nan_to_num(dbar, nan=.05) - .05) / .04)
           + BETA['anc_decline'] * ad
           + BETA['lbw'] * (softplus((np.nan_to_num(lbar, nan=.11) - .115) / .02) - softplus(0))
           + BETA['evs_x_ancdecline'] * evs_pos[:, None] * np.clip(ad, 0, 2.5)
           + BETA['covid'] * covid[None, :]
           + BETA['fchv'] * fchv_z[:, None] + BETA['mss'] * mss_z
           + s.u_ward.values[:, None] + eps)
    rr = np.exp(eta - eta[:, BURN:].mean())
    # true events (resident infants)
    N = u1[:, f_of]
    lam = dict(ari=N * PR['rate_ari'] * SEASON_ARI[mvec] * rr ** PR['elast_ari'],
               pneu=N * PR['rate_pneumonia_psbi'] * SEASON_ARI[mvec] * rr,
               diar=N * PR['rate_diarrhoea'] * SEASON_DIA[mvec] * rr ** PR['elast_diarrhoea'],
               uw=np.roll(births, 1, axis=1) * PR['gm_registration_share'] * np.clip(PR['rate_underweight'] * rr ** PR['elast_underweight'], 0, .25),
               nnd=births * PR['nmr'] * rr, pnd=births * PR['pnmr'] * rr)
    ev = {k: rng.poisson(v) for k, v in lam.items()}
    return dict(tt=tt, covid=covid, surge=surge, f_of=f_of, pop=pop, elb=elb, u1=u1, preg=preg, births=births,
                u=u, episode=episode, d=d, stock=stock, l=l, anc_dec=anc_dec, dbar=dbar, lbar=lbar,
                eta=eta, rr=rr, lam=lam, ev=ev, mvec=mvec)


def true_vaccination(s, P, rng):
    """Cohort convolution: true resident doses per ward-month by antigen."""
    TT = T + BURN; evs = s.economic_vulnerability_score.values
    B, d, cov = P['births'], P['d'], P['covid']
    doses = {}
    delay = np.clip(PR['delay_base'] + PR['delay_evs'] * evs[:, None] + PR['delay_covid'] * cov[None, :], .02, .9)
    c1 = np.clip(PR['penta1_uptake'] - PR['penta1_evs_slope'] * evs, .85, .99)[:, None]
    def cont(a, k):
        dk = d[:, k]
        h, m9 = PR['default_share_10wk'], PR['default_share_9m']
        base = {'penta1': 1, 'opv1': 1, 'penta2': 1 - h * dk, 'opv2': 1 - h * dk,
                'penta3': 1 - dk, 'opv3': 1 - dk, 'mr1': 1 - m9 * dk}[a]
        return c1[:, 0] * np.clip(base, 0, 1)
    for a in ANTIGENS:
        out = np.zeros((NW, TT))
        if a == 'bcg':
            out = B * PR['bcg_uptake']
        else:
            L = LAG[a]
            for k in range(L, TT):
                exp = B[:, k - L] * cont(a, k)
                for dl, frac in ((0, 1 - delay[:, k]), (1, PR['delay_share_1m'] * delay[:, k]), (2, PR['delay_share_2m'] * delay[:, k])):
                    if k + dl < TT:
                        out[:, k + dl] += exp * frac
        doses[a] = rng.poisson(out)
    return doses


# ----------------------------------------------------------------------------------
# 4. OBSERVATION LAYER (calibrated capture)
# ----------------------------------------------------------------------------------
def annual(a, f):  # sum over FY f (post burn-in indices)
    return a[:, BURN + f * 12: BURN + f * 12 + 12].sum(1)


def calibrate_kappa(s, P, doses, rng):
    """kappa[a][w,f] = observed/true multiplier. Anchored wards solved exactly from deck counts;
    other wards = scale_f,a * k_rel_w * (1 + gamma_w * order_a), scale solved from municipal totals."""
    wn = s.ward_no.values
    anch_idx = {1: [0], 2: [1], 13: [12], '89': [7, 8]}
    pop89 = s.pop_2082_83.values[[7, 8]]; sh89 = pop89 / pop89.sum()
    non = np.where(s.deck_anchored.values == 0)[0]
    u1_muni = P['u1'].sum(0)
    K = {}
    def deck_target(key, a, j):
        v = DECK[key][a][j]
        return np.array([v]) if key != '89' else v * sh89
    def muni_target(a, f):
        j = f - 10
        if a in ('penta1', 'penta3', 'mr1', 'bcg'):
            v = MUNI_DECK[a][j]
            return v if v is not None else MUNI_DECK[a + '_pct'][j] / 100 * u1_muni[f]
        return MUNI_DECK[a][j]
    calib = ['penta1', 'penta3', 'mr1', 'bcg']
    Kc = {a: np.full((NW, N_FY), np.nan) for a in calib}
    for a in calib:
        for f in (10, 11, 12):
            j = f - 10; tot_anch = 0.
            for key, idx in anch_idx.items():
                tr = annual(doses[a], f)[idx]
                tg = deck_target(key, a, j)
                Kc[a][idx, f] = tg / np.maximum(tr, 1)
                tot_anch += tg.sum()
            if a == 'bcg':
                rel = s.bcg_f.values[non]
            else:
                rel = s.k_rel.values[non] * (1 + s.gamma.values[non] * ORDER[a])
            tr_non = annual(doses[a], f)[non]
            scale = max(muni_target(a, f) - tot_anch, .15 * (rel * tr_non).sum()) / (rel * tr_non).sum()
            Kc[a][non, f] = scale * rel
    # back-cast to earlier FYs: mean of non-dip years, private-sector growth => higher public
    # capture earlier (+2.5%/yr), extra year-to-year noise in VDC era (f<=3)
    for a in calib:
        base = (Kc[a][:, 10] + Kc[a][:, 12]) / 2
        for f in range(10):
            noise = rng.lognormal(0, PR['capture_noise_vdc_era'] if f <= 3 else PR['capture_noise_later'], NW)
            Kc[a][:, f] = base * (1 + PR['capture_backcast_growth'] * (10 - f)) * noise
    # interpolate remaining antigens by schedule order
    p1, p3 = Kc['penta1'], Kc['penta3']
    K = dict(Kc)
    K.update(penta2=(p1 + p3) / 2, opv1=p1 * 1.01, opv2=(p1 + p3) / 2 * 1.01, opv3=p3 * 1.01)
    return K


def calibrate_simple(target_by_ward_f, true_by_ward_f, rel_non, muni_targets, s, rng, backcast=None):
    """Generic calibration for ANC / GM style indicators (anchored + municipal scale).
    With no ward-level anchors, the municipal scale is applied to ALL wards (rel_non = length-13)."""
    backcast = PR['capture_backcast_growth_anc'] if backcast is None else backcast
    Kx = np.full((NW, N_FY), np.nan)
    non = np.where(s.deck_anchored.values == 0)[0] if target_by_ward_f else np.arange(NW)
    for f in (10, 11, 12):
        tot = 0.
        for i, tg in target_by_ward_f.items():
            if tg[f - 10] is None:
                continue
            Kx[i, f] = tg[f - 10] / max(true_by_ward_f[i, f], 1); tot += tg[f - 10]
        tr = true_by_ward_f[non, f]
        if muni_targets is not None and muni_targets[f - 10] is not None:
            scale = max(muni_targets[f - 10] - tot, .15 * (rel_non * tr).sum()) / (rel_non * tr).sum()
        else:
            scale = np.nanmean(Kx[[0, 1, 7, 8, 12], f])
        Kx[non, f] = scale * rel_non
    for i in range(NW):
        if np.isnan(Kx[i, 10]):
            Kx[i, 10:] = np.nanmean(Kx[:, 10:], 0)
    for f in range(10):
        Kx[:, f] = (Kx[:, 10] + Kx[:, 12]) / 2 * (1 + backcast * (10 - f)) * rng.lognormal(0, PR['capture_noise_anc'], NW)
    return Kx


def monthly(Kx):
    """Interpolate a (ward x FY) capture matrix to (ward x month) between FY mid-points, so capture
    drifts gradually instead of stepping every Shrawan (steps create spurious 'declines')."""
    centers = np.arange(N_FY) * 12 + 5.5
    return np.stack([np.interp(np.arange(T), centers, Kx[i]) for i in range(Kx.shape[0])])


def observe(s, P, doses, mss, rng):
    TT = T + BURN; f_of = P['f_of']; evs = s.economic_vulnerability_score.values
    cov = P['covid']; k0 = BURN
    obs = {}
    # immunisation
    K = calibrate_kappa(s, P, doses, rng)
    for a in ANTIGENS:
        obs[a] = rng.poisson(doses[a][:, k0:] * monthly(K[a]))
    # ANC (true counts then calibrated capture)
    u = P['u']; preg = P['preg'][:, f_of]
    anc8_rate = np.clip(PR['anc8_start'] + PR['anc8_ramp'] * (f_of - 8), 0, .55)
    true_anc = dict(anc1=rng.poisson(preg / 12 * PR['anc1_true'] * u),
                    anc4=rng.poisson(preg / 12 * PR['anc4_true'] * np.roll(u, 3, 1)),
                    anc8=rng.poisson(preg / 12 * anc8_rate * np.roll(u, 5, 1)))
    tA = {k: np.stack([annual(v, f) for f in range(N_FY)], 1) for k, v in true_anc.items()}
    sh89 = s.pop_2082_83.values[[7, 8]] / s.pop_2082_83.values[[7, 8]].sum()
    def tg(ind):
        out = {0: DECK[1][ind], 1: DECK[2][ind], 12: DECK[13][ind]}
        out[7] = [v * sh89[0] for v in DECK['89'][ind]]; out[8] = [v * sh89[1] for v in DECK['89'][ind]]
        return out
    non = np.where(s.deck_anchored.values == 0)[0]
    rel = s.anc_rel.values[non]
    KA = dict(anc1=calibrate_simple(tg('anc1'), tA['anc1'], rel, MUNI_DECK['anc1'], s, rng),
              anc4=calibrate_simple(tg('anc4'), tA['anc4'], rel * PR['anc4_capture_rel'], None, s, rng),
              anc8=calibrate_simple(tg('anc8'), tA['anc8'], rel, MUNI_DECK['anc8'], s, rng))
    for k in true_anc:
        obs[k] = rng.poisson(true_anc[k][:, k0:] * monthly(KA[k]))
    # growth monitoring of infants (new registrations 0-11 months) + new underweight
    gm_true = rng.poisson(np.roll(P['births'], 1, 1) * PR['gm_registration_share'])
    tG = np.stack([annual(gm_true, f) for f in range(N_FY)], 1)
    KG = calibrate_simple(tg('gm_new'), tG, s.k_rel.values[non], MUNI_DECK['gm_new'], s, rng)
    obs['gm_new_0_11'] = rng.poisson(gm_true[:, k0:] * monthly(KG) * (1 - PR['covid_gm_drop'] * cov[None, k0:]))
    obs['gm_underweight_new_0_11'] = rng.poisson(P['ev']['uw'][:, k0:] * np.clip(monthly(KG), 0, 2.5) * (1 - PR['covid_gm_drop'] * cov[None, k0:]))
    # births reported via FCHV/HF registers + LBW
    kb = (s.k_birth.values[:, None] * (1 - PR['covid_birth_reporting_drop'] * cov[None, :]))[:, k0:]
    obs['births_reported'] = rng.poisson(P['births'][:, k0:] * kb)
    w_rate = np.clip(PR['weighed_share_start'] + PR['weighed_share_trend'] * f_of[k0:], PR['weighed_share_start'], .97)
    obs['births_weighed'] = rng.binomial(obs['births_reported'], np.broadcast_to(w_rate, obs['births_reported'].shape))
    obs['lbw_births'] = rng.binomial(obs['births_weighed'], np.clip(P['l'][:, k0:] * rng.lognormal(0, PR['lbw_reporting_noise'], P['l'][:, k0:].shape), .01, .5))
    # institutional deliveries at public birthing centres (W3, W10, W13)
    inst = np.zeros((NW, T))
    targ = {2: [150, 120, 132], 9: [0, 10, 22], 12: [15, 12, 17]}
    for i, v in targ.items():
        for f in range(N_FY):
            lvl = v[f - 10] if f >= 10 else (v[0] * (1 + .04 * (10 - f)) if i != 9 else 0)
            inst[i, f * 12:(f + 1) * 12] = rng.poisson(lvl / 12 * (1 - .5 * cov[k0 + f * 12:k0 + (f + 1) * 12]))
    inst[[i for i in range(NW) if i not in targ]] = np.nan
    obs['institutional_deliveries_hf'] = inst
    # IMNCI infant morbidity: capture h_morb * exp(-0.30*EVS) * care-seeking  (FAIRNESS TRAP)
    km = s.h_morb.values[:, None] * np.exp(-PR['fairness_trap_evs_penalty'] * evs[:, None]) * (1 - PR['covid_service_drop'] * cov[None, k0:])
    obs['imnci_ari_u1'] = rng.poisson(P['ev']['ari'][:, k0:] * km * PR['care_seeking_ari'])
    obs['imnci_pneumonia_psbi_u1'] = rng.poisson(P['ev']['pneu'][:, k0:] * km * PR['care_seeking_pneumonia'])
    obs['imnci_diarrhoea_u1'] = rng.poisson(P['ev']['diar'][:, k0:] * km * PR['care_seeking_diarrhoea'])
    pdth = np.clip(PR['death_capture'] * np.exp(-PR['death_capture_evs'] * evs), .2, .9)[:, None]
    obs['neonatal_deaths'] = rng.binomial(P['ev']['nnd'][:, k0:], np.broadcast_to(pdth, (NW, T)))
    obs['postneonatal_deaths'] = rng.binomial(P['ev']['pnd'][:, k0:], np.broadcast_to(pdth, (NW, T)))
    return obs, dict(K=K, KA=KA, KG=KG, km=km)


# ----------------------------------------------------------------------------------
# 5. ASSEMBLE CLEAN OBSERVED PANEL (pre-corruption) + TRUE PANEL
# ----------------------------------------------------------------------------------
COUNT_COLS = (['bcg', 'penta1', 'penta2', 'penta3', 'opv1', 'opv2', 'opv3', 'mr1',          # infant doses
               'anc1', 'anc4', 'anc8', 'institutional_deliveries_hf',                          # infant cohort: pregnancy & birth
               'births_reported', 'births_weighed', 'lbw_births',                              # births
               'gm_new_0_11', 'gm_underweight_new_0_11',                                       # growth monitoring 0-11 months
               'imnci_ari_u1', 'imnci_pneumonia_psbi_u1', 'imnci_diarrhoea_u1',                # infant illness
               'neonatal_deaths', 'postneonatal_deaths'])                                      # infant deaths
RENAME = dict(anc1='anc1_any_visit', anc4='anc4_protocol', anc8='anc8_protocol')
STRUCT = dict(anc8='anc8')


def assemble(s, cal, P, obs, mss):
    rows = []
    f_of = cal.f.values
    for i, r in s.iterrows():
        df = cal.copy()
        df.insert(0, 'ward_no', r.ward_no)
        df.insert(1, 'health_facility', r.health_facility)
        df['target_total_population'] = np.round(P['pop'][i, f_of]).astype(int)
        df['target_expected_pregnancies'] = np.round(P['preg'][i, f_of]).astype(int)
        df['target_expected_live_births'] = np.round(P['elb'][i, f_of]).astype(int)
        df['target_under1'] = P['u1'][i, f_of].astype(int)
        df['mss_score'] = mss[i, f_of]
        for c in COUNT_COLS:
            df[c] = obs[c][i].astype(float)
        rows.append(df)
    panel = pd.concat(rows, ignore_index=True)
    for c, key in STRUCT.items():
        panel.loc[panel.t < INTRO[key], c] = np.nan
    panel.loc[panel.t < INTRO['mss'], 'mss_score'] = np.nan
    return panel


# ----------------------------------------------------------------------------------
# 6. CORRUPTION LAYER -> RAW EXPORT
# ----------------------------------------------------------------------------------
DEV = str.maketrans('0123456789', '०१२३४५६७८९')
VDC_NAMES = {1: 'Budhanilkantha VDC - Sub HP (now Ward 1)', 2: 'Chapali Bhadrakali VDC HP',
             3: 'Budhanilkantha VDC HP', 4: 'Budhanilkantha VDC - outreach', 5: 'Budhanilkantha VDC - Sub HP',
             6: 'Khadka Bhadrakali VDC HP', 7: 'Chapali Bhadrakali VDC - Sub HP', 8: 'Mahankal VDC HP',
             9: 'Mahankal VDC HP', 10: 'Kapan VDC - PHC/ORC', 11: 'Kapan VDC HP', 12: 'Kapan VDC - Sub HP',
             13: 'Chunikhel VDC HP'}


def corrupt(panel, s, rng):
    raw = panel.copy()
    evs = s.set_index('ward_no').economic_vulnerability_score
    era = np.select([raw.f <= 3, raw.f <= 6, raw.f <= 9], [PR['missing_vdc_era'], PR['missing_2074_77'], PR['missing_2077_80']], PR['missing_recent'])
    p_miss = era * (1 + PR['missing_evs_boost'] * np.maximum(raw.ward_no.map(evs), 0)) * np.where(raw.ward_no == 4, PR['missing_no_facility_mult'], 1.)
    p_miss = p_miss + PR['missing_covid'] * raw.t.map(COVID).fillna(0)
    miss = rng.random(len(raw)) < p_miss
    raw['reporting_status'] = np.where(miss, 'not_reported', np.where(rng.random(len(raw)) < PR['late_report_share'], 'late', 'on_time'))
    svc = list(COUNT_COLS) + ['mss_score']
    raw.loc[miss, svc] = np.nan
    # Mahankal denominator error (HF-reported 232/274/233 used for BOTH wards, FY 2080/81-82/83)
    m = raw.ward_no.isin([8, 9]) & (raw.f >= 10)
    raw.loc[m, 'target_under1'] = 232; raw.loc[m, 'target_expected_pregnancies'] = 274
    raw.loc[m, 'target_expected_live_births'] = 233
    # VDC-era names & casing noise
    early = raw.f <= 3
    raw.loc[early, 'health_facility'] = raw.loc[early, 'ward_no'].map(VDC_NAMES)
    up = rng.random(len(raw)) < PR['facility_name_case_noise']
    raw.loc[up, 'health_facility'] = raw.loc[up, 'health_facility'].str.upper()
    num = list(COUNT_COLS)
    raw[num] = raw[num].astype(object)
    log = []
    for c in num:
        col = raw[c].to_numpy(copy=True)
        ok = np.array([isinstance(v, float) and not np.isnan(v) for v in col])
        f = raw.f.values
        blank = ok & (rng.random(len(col)) < np.where(f <= 6, PR['blank_cell_early'], PR['blank_cell_recent']))
        outl = ok & ~blank & (rng.random(len(col)) < PR['outlier_rate']) & (np.array([v if isinstance(v, float) else 0 for v in col]) > 0)
        devn = ok & ~blank & ~outl & (rng.random(len(col)) < np.where(f <= 6, PR['nepali_digit_early'], PR['nepali_digit_recent']))
        for j in np.where(blank)[0]:
            col[j] = np.nan
        for j in np.where(outl)[0]:
            orig = col[j]; col[j] = float(orig * 10 if rng.random() < PR['outlier_x10_share'] else orig + 100)
            log.append((int(raw.ward_no.iat[j]), raw.period_bs.iat[j], c, orig, col[j]))
        for j in np.where(devn)[0]:
            col[j] = str(int(col[j])).translate(DEV)
        raw[c] = col
    # duplicate (re-submitted) reports with small edits
    dup_idx = rng.choice(np.where(~miss)[0], size=int(PR['duplicate_rate'] * len(raw)), replace=False)
    dups = raw.iloc[dup_idx].copy()
    for c in ['penta1', 'anc1', 'imnci_ari_u1']:
        dups[c] = [v + rng.integers(-2, 3) if isinstance(v, float) and not np.isnan(v) else v for v in dups[c]]
    raw = pd.concat([raw, dups]).sort_values(['ward_no', 't'], kind='stable').reset_index(drop=True)
    raw.insert(0, 'export_row_no', np.arange(1, len(raw) + 1))
    return raw, pd.DataFrame(log, columns=['ward_no', 'period_bs', 'field', 'true_value', 'corrupted_value'])


# ----------------------------------------------------------------------------------
# 8. GROUND TRUTH
# ----------------------------------------------------------------------------------
def ground_truth(s, cal, P, ctx):
    k0 = BURN; rows = []
    lam = P['lam']; ev = P['ev']
    adv_lam = (SEV_W['ari'] * lam['ari'] + SEV_W['pneu'] * lam['pneu'] + SEV_W['diar'] * lam['diar']
               + SEV_W['uw'] * lam['uw'] + SEV_W['death'] * (lam['nnd'] + lam['pnd']))
    adv_ev = (SEV_W['ari'] * ev['ari'] + SEV_W['pneu'] * ev['pneu'] + SEV_W['diar'] * ev['diar']
              + SEV_W['uw'] * ev['uw'] + SEV_W['death'] * (ev['nnd'] + ev['pnd']))
    for i, r in s.iterrows():
        df = cal[['t', 'fiscal_year', 'month_bs', 'period_bs']].copy()
        df.insert(0, 'ward_no', r.ward_no)
        sl = slice(k0, k0 + T)
        u1 = P['u1'][i, P['f_of'][sl]]
        df['true_births'] = P['births'][i, sl]
        df['true_vaccine_default_propensity'] = np.round(P['d'][i, sl], 4)
        df['true_anc_utilisation_factor'] = np.round(P['u'][i, sl], 4)
        df['true_anc_decline'] = np.round(P['anc_dec'][i, sl], 4)
        df['true_anc_decline_episode_depth'] = np.round(P['episode'][i, sl], 3)
        df['true_lbw_proportion'] = np.round(P['l'][i, sl], 4)
        df['true_vaccine_stockout_days'] = P['stock'][i, sl]
        df['true_default_surge'] = np.round(P['surge'][i, sl], 3)
        df['latent_risk_index'] = np.round(P['eta'][i, sl], 4)
        df['true_relative_risk'] = np.round(P['rr'][i, sl], 4)
        e3 = pd.Series(adv_lam[i, sl]).iloc[::-1].shift(1).rolling(3).sum().iloc[::-1].values
        r3 = pd.Series(adv_ev[i, sl]).iloc[::-1].shift(1).rolling(3).sum().iloc[::-1].values
        df['true_expected_adverse_rate_next3m'] = np.round(1000 * e3 / u1, 2)
        df['true_realised_adverse_rate_next3m'] = np.round(1000 * r3 / u1, 2)
        df['capture_penta1_kappa'] = np.round(monthly(ctx['K']['penta1'])[i], 3)
        df['capture_anc1_kappa'] = np.round(monthly(ctx['KA']['anc1'])[i], 3)
        df['capture_morbidity_kappa'] = np.round(ctx['km'][i], 3)
        rows.append(df)
    gt = pd.concat(rows, ignore_index=True)
    tr = gt.t <= (TRAIN_LAST_F + 1) * 12 - 1
    thr = float(np.round(np.nanpercentile(gt.true_expected_adverse_rate_next3m[tr], 78), 1))
    gt['true_high_risk_next3m'] = np.where(gt.true_expected_adverse_rate_next3m.isna(), np.nan,
                                           (gt.true_expected_adverse_rate_next3m >= thr).astype(float))
    return gt, thr


# ----------------------------------------------------------------------------------
# 9. CHORUS-II STYLE HOUSEHOLD PILOT (Wards 4 & 7)  - literature-parameterised
# ----------------------------------------------------------------------------------
def chorus_pilot(s, rng):
    logit = lambda x: 1 / (1 + np.exp(-x))
    recs = []
    hh = 0
    for w in (4, 7):
        r = s.set_index('ward_no').loc[w]
        n = int(round(.55 * 3 * MUNI['elb'] * r.pop_2082_83 / MUNI['pop']))
        evs = r.economic_vulnerability_score
        for k in range(n):
            hh += 1
            f = 10 + k * 3 // n
            m = rng.integers(0, 12)
            inc = rng.choice(['low', 'middle', 'high'], p=np.array([.30 + .06 * evs, .45, .25 - .06 * evs]).clip(.05) / np.array([.30 + .06 * evs, .45, .25 - .06 * evs]).clip(.05).sum())
            caste = rng.choice(['Brahmin/Chhetri', 'Janajati (hill)', 'Newar', 'Dalit', 'Madhesi', 'Other'],
                               p=[.38, .32, .10, .09, .06, .05])
            # SES gradient: caste effects operate ONLY via correlation with income/education (design choice)
            if caste in ('Dalit', 'Madhesi') and inc == 'high' and rng.random() < .5:
                inc = 'middle'
            low = inc == 'low'
            edu = rng.choice(['none', 'basic', 'secondary', 'higher'],
                             p=[.12, .33, .40, .15] if low else ([.04, .22, .46, .28] if inc == 'middle' else [.01, .10, .44, .45]))
            literate = edu != 'none'
            mage = int(np.clip(rng.normal(26, 4.8), 16, 44))
            migrant = rng.random() < (.30 + .15 * low + .05 * (w == 4))
            rented = rng.random() < (.20 + .25 * migrant + .1 * low)
            piped = rng.random() < (r.piped_water_pct / 100 - .12 * low)
            toilet = rng.random() < (r.improved_sanitation_pct / 100 - .05 * low)
            anc = int(np.clip(rng.poisson(5.4 - 1.4 * low - .9 * (edu in ('none', 'basic')) - .4 * migrant), 0, 12))
            fchv_v = rng.random() < (.55 + .15 * (w == 7) - .1 * rented)
            # institutional delivery: +59%/ANC visit [12]; low income aOR 0.09 [12] attenuated to 0.20 (urban)
            p_inst = logit(3.6 + np.log(1.59) * (anc - 4) + np.log(.20) * low + np.log(.6) * (inc == 'middle'))
            inst = rng.random() < p_inst
            place = 'home' if not inst else ('private hospital' if rng.random() < (.65 if inc == 'high' else .40 if inc == 'middle' else .22) else 'public facility')
            preterm = rng.random() < logit(-2.55 + .40 * low + .5 * (mage < 20) + .4 * (anc < 4))
            ga = int(np.clip(rng.normal(34.5, 1.8) if preterm else rng.normal(39.2, 1.1), 28, 42))
            bw = int(np.clip(rng.normal(3130 - 110 * low - 80 * (anc < 4) - 120 * (mage < 20) - 90 * (edu == 'none')
                                        - (600 if preterm else 0), 390), 900, 4800))
            lbw = bw < 2500
            sex = rng.choice(['female', 'male'])
            # neonatal death: base NMR ~13/1000 (urban); LBW aOR 8.49 [4]; literate 0.68 [11]; home/no SBA aOR 2.26 [9]
            p_nnd = logit(np.log(.0055 / .9945) + np.log(8.49) * lbw + np.log(.68) * literate + np.log(2.26) * (place == 'home'))
            nnd = rng.random() < p_nnd
            p_pnd = logit(np.log(.0045 / .9955) + np.log(2.5) * lbw + np.log(.75) * literate + .4 * low)
            ind = nnd or (rng.random() < p_pnd)
            death_age = (rng.integers(0, 2) if rng.random() < .425 else rng.integers(2, 28)) if nnd else (rng.integers(28, 365) if ind else np.nan)
            # survey end = end of Asar 2083 -> infant age at survey end (days)
            age_end = int((12 * (12 - f) - m) * 30.4 + rng.integers(0, 30))
            alive = lambda d: (not ind) or (death_age > d)
            age_obs = min(age_end, 365)          # infancy only: follow-up stops at the first birthday
            def vac(due, p_recv, delay_mu):
                if age_obs < due or not alive(due):
                    return np.nan
                if rng.random() > p_recv:
                    return np.nan if age_end < due + 120 else -1
                a = int(due + rng.gamma(1.6, delay_mu))
                return a if a <= age_obs and alive(a) else (np.nan if a > age_end else -1)
            delay_mu = 9 + 6 * low + 5 * rented + 4 * (place == 'home')
            drop_or = 1 + .5 * low + .6 * rented + 1.0 * (place == 'home') + .4 * (edu == 'none')
            p1 = vac(42, .97 - .03 * low, delay_mu)
            p3 = vac(98, (.975 / drop_or ** .20) if (p1 == p1 and p1 > 0) else 0, delay_mu * 1.3)
            mr1 = vac(270, (.965 / drop_or ** .22) if (p3 == p3 and p3 > 0) else .4, delay_mu * 1.5)
            done12 = np.nan if age_end < 365 or not alive(365) else float((p3 == p3) and p3 > 0 and (mr1 == mr1) and 0 < mr1 <= 365)
            ebf = np.nan if age_end < 183 or not alive(183) else float(rng.random() < logit(-.15 - .3 * migrant + .25 * literate + .2 * fchv_v))
            psbi = float(rng.random() < logit(-2.8 + 1.0 * lbw + .4 * (place == 'home') + .3 * low))
            pneu = float(rng.random() < logit(-2.5 + .6 * lbw + .3 * low + .25 * rented)) if age_end > 60 else np.nan
            diar = float(rng.random() < logit(-1.2 + .35 * (not piped) + .3 * (not toilet) + .3 * low - .3 * (ebf == 1)))
            uw6 = np.nan if age_end < 183 or not alive(183) else float(rng.random() < logit(-2.9 + 1.1 * lbw + .5 * low - .4 * (ebf == 1)))
            pnc = int(np.clip(rng.poisson(2.0 + .6 * fchv_v - .5 * low + .4 * inst), 0, 4))
            recs.append(dict(household_id=f"HH{w:02d}-{hh:04d}", infant_id=f"INF{w:02d}-{hh:04d}", ward_no=w,
                             birth_fiscal_year=fy_label(f), birth_month_bs=FY_MONTHS[m], infant_sex=sex,
                             maternal_age=mage, maternal_education=edu, caste_ethnicity_SENSITIVE=caste,
                             household_income_band=inc, migrant_household=int(migrant), rented_housing=int(rented),
                             piped_water=int(piped), improved_toilet=int(toilet), anc_visits=anc,
                             fchv_visited_in_pregnancy=int(fchv_v), delivery_place=place, gestational_age_weeks=ga,
                             preterm=int(preterm), birth_weight_g=bw, low_birth_weight=int(lbw), pnc_contacts=pnc,
                             penta1_age_days=p1, penta3_age_days=p3, mr1_age_days=mr1,
                             penta3_timely=np.nan if p3 != p3 else float(0 < p3 <= 98 + 28),
                             infant_doses_complete_by_12m=done12, exclusive_bf_6m=ebf, psbi_episode=psbi,
                             pneumonia_episode=pneu, diarrhoea_episode=diar, underweight_at_6m=uw6,
                             neonatal_death=int(nnd), infant_death=int(ind), age_at_death_days=death_age,
                             infant_age_days_at_survey_end=age_end, followed_until_age_days=age_obs))
    df = pd.DataFrame(recs)
    return df


# ----------------------------------------------------------------------------------
# 11. CALIBRATION CHECK vs REAL DECKS (uses clean observed counts, pre-corruption)
# ----------------------------------------------------------------------------------
def calibration_check(clean_obs, s, P):
    rows = []
    ann = clean_obs[clean_obs.f >= 10].groupby(['ward_no', 'f'])
    def syn(wards, col, f):
        return float(clean_obs[(clean_obs.ward_no.isin(wards)) & (clean_obs.f == f)][col].sum())
    units = {1: ('Ward 1 (BHSC-1)', [1]), 2: ('Ward 2 (Chapali Bhadrakali HP)', [2]),
             '89': ('Wards 8+9 (Mahankal HP)', [8, 9]), 13: ('Ward 13 (Chunikhel HP)', [13])}
    src = {1: 'BHSC-1 deck', 2: 'Ward 2 deck', '89': 'Mahankal deck', 13: 'Chunikhel deck'}
    for key, (lab, wards) in units.items():
        for ind in ['penta1', 'penta3', 'mr1', 'bcg', 'anc1', 'anc4', 'anc8', 'gm_new']:
            col = ind if ind != 'gm_new' else 'gm_new_0_11'
            for j, f in enumerate((10, 11, 12)):
                rows.append(dict(unit=lab, indicator=ind, fiscal_year=fy_label(f), deck_value=round(DECK[key][ind][j], 1),
                                 synthetic_value=syn(wards, col, f), source=src[key]))
    u1m = P['u1'].sum(0)
    for ind in ['penta1', 'penta3', 'mr1', 'bcg', 'anc1', 'anc8', 'gm_new', 'inst_deliv']:
        col = dict(gm_new='gm_new_0_11', inst_deliv='institutional_deliveries_hf').get(ind, ind)
        for j, f in enumerate((10, 11, 12)):
            v = MUNI_DECK.get(ind, [None] * 3)[j]
            if v is None:
                v = MUNI_DECK[ind + '_pct'][j] / 100 * u1m[f]
            rows.append(dict(unit='Municipality (all wards)', indicator=ind, fiscal_year=fy_label(f),
                             deck_value=round(v, 1), synthetic_value=syn(list(range(1, 14)), col, f),
                             source='Municipal Public Health Division deck'))
    return pd.DataFrame(rows)



# ----------------------------------------------------------------------------------
# EXPORT IN THE PROJECT FORMAT
# ----------------------------------------------------------------------------------
EXPORT_ID = ['ward_no', 'health_facility', 'fiscal_year', 'month_no_fy', 'month_bs', 'period_bs', 'approx_gregorian']
EXPORT_MAP = {   # generator column -> project column (only the variables named in the proposal)
    'target_expected_pregnancies': 'target_expected_pregnancies', 'target_expected_live_births': 'target_expected_live_births',
    'target_under1': 'target_under1',
    'bcg': 'bcg_0_11m', 'penta1': 'penta1_0_11m', 'penta2': 'penta2_0_11m', 'penta3': 'penta3_0_11m',
    'opv1': 'opv1_0_11m', 'opv2': 'opv2_0_11m', 'opv3': 'opv3_0_11m', 'mr1': 'measles_mr1_0_11m',
    'anc1': 'anc1_any_visit', 'anc4': 'anc4_protocol', 'anc8': 'anc8_protocol',
    'institutional_deliveries_hf': 'institutional_deliveries_hf', 'births_reported': 'births_reported',
    'births_weighed': 'births_weighed', 'lbw_births': 'lbw_births_under_2500g',
    'neonatal_deaths': 'neonatal_deaths', 'postneonatal_deaths': 'postneonatal_deaths',
    'imnci_ari_u1': 'infant_ari_cases', 'imnci_pneumonia_psbi_u1': 'infant_pneumonia_psbi_cases',
    'imnci_diarrhoea_u1': 'infant_diarrhoea_cases', 'gm_underweight_new_0_11': 'infant_new_underweight_cases'}
FACILITY_NP = {1: 'आधारभूत स्वास्थ्य सेवा केन्द्र – वडा १', 2: 'चपली भद्रकाली स्वास्थ्य चौकी',
               3: 'बुढानीलकण्ठ स्वास्थ्य चौकी (प्रसूति केन्द्र)', 4: 'वडामा स्वास्थ्य संस्था छैन (छिमेकी संस्थाबाट सेवा)',
               5: 'आधारभूत स्वास्थ्य सेवा केन्द्र – वडा ५', 6: 'खड्का भद्रकाली स्वास्थ्य चौकी',
               7: 'आधारभूत स्वास्थ्य सेवा केन्द्र – वडा ७', 8: 'महांकाल स्वास्थ्य चौकी (वडा ८–९)',
               9: 'महांकाल स्वास्थ्य चौकी (वडा ८–९)', 10: 'बुढानीलकण्ठ नगर अस्पताल', 11: 'कपन स्वास्थ्य चौकी',
               12: 'आधारभूत स्वास्थ्य सेवा केन्द्र – वडा १२', 13: 'चुनिखेल स्वास्थ्य चौकी (प्रसूति केन्द्र)'}


# Population described by every exported column (infant scope check)
VARIABLE_SCOPE = {
    'target_expected_pregnancies': ('Pregnancies producing the infant cohort', 'Denominator for ANC only'),
    'target_expected_live_births': ('Infant cohort (live births)', 'Denominator'),
    'target_under1': ('Infants 0-11 months', 'Denominator'),
    'bcg_0_11m': ('Infants 0-11 months', 'Dose at birth'), 'penta1_0_11m': ('Infants 0-11 months', 'Dose at 6 weeks'),
    'penta2_0_11m': ('Infants 0-11 months', 'Dose at 10 weeks'), 'penta3_0_11m': ('Infants 0-11 months', 'Dose at 14 weeks'),
    'opv1_0_11m': ('Infants 0-11 months', 'Dose at 6 weeks'), 'opv2_0_11m': ('Infants 0-11 months', 'Dose at 10 weeks'),
    'opv3_0_11m': ('Infants 0-11 months', 'Dose at 14 weeks'), 'measles_mr1_0_11m': ('Infants 0-11 months', 'Dose at 9 months'),
    'anc1_any_visit': ('Pregnancies producing the infant cohort', 'Prenatal care of the infants (proposal predictor)'),
    'anc4_protocol': ('Pregnancies producing the infant cohort', 'Prenatal care of the infants (proposal predictor)'),
    'anc8_protocol': ('Pregnancies producing the infant cohort', 'Prenatal care of the infants (proposal predictor)'),
    'institutional_deliveries_hf': ('Infant cohort (births)', 'Place of birth'),
    'births_reported': ('Infant cohort (births)', 'Births'), 'births_weighed': ('Infant cohort (births)', 'Births with weight'),
    'lbw_births_under_2500g': ('Infant cohort (births)', 'Birth weight < 2,500 g'),
    'neonatal_deaths': ('Infants 0-27 days', 'Outcome'), 'postneonatal_deaths': ('Infants 28 days-11 months', 'Outcome'),
    'infant_ari_cases': ('Infants 0-11 months', 'Outcome'), 'infant_pneumonia_psbi_cases': ('Infants 0-11 months', 'Outcome'),
    'infant_diarrhoea_cases': ('Infants 0-11 months', 'Outcome'), 'infant_new_underweight_cases': ('Infants 0-11 months', 'Outcome'),
}


def parameter_table():
    rows = [dict(group='Generator parameter', parameter=k, value=json.dumps(v[0]), basis=v[1], explanation=v[2])
            for k, v in PARAMS.items()]
    rows += [dict(group='True effect on latent risk', parameter=k, value=json.dumps(v), basis='DESIGN',
                  explanation='Coefficient in the latent infant-risk index (used to check SHAP recovery)') for k, v in BETA.items()]
    rows += [dict(group='Outcome severity weight', parameter=k, value=json.dumps(v), basis='ASSUMPTION',
                  explanation='Weight in the infant adverse-event index (target)') for k, v in SEV_W.items()]
    rows += [dict(group='Municipal target (FY 2082/83)', parameter=k, value=json.dumps(v), basis='DECK',
                  explanation='Municipal deck slide 7') for k, v in MUNI.items()]
    rows += [dict(group='COVID-19 intensity', parameter=f'month_index_{k}', value=json.dumps(v), basis='ASSUMPTION (public timeline)',
                  explanation='Lockdown Chaitra 2076; second wave Baisakh 2078') for k, v in COVID.items()]
    rows += [dict(group='Vaccine introduction (approx.)', parameter=k, value=json.dumps(v), basis='ASSUMPTION - verify',
                  explanation='Month index (0 = Shrawan 2070) before which the field is structurally blank') for k, v in INTRO.items()]
    for key, inds in DECK.items():
        for ind, vals in inds.items():
            rows.append(dict(group='Calibration anchor (ward deck)', parameter=f'ward_{key}_{ind}', value=json.dumps(vals),
                             basis='DECK', explanation='Counts for FY 2080/81, 2081/82, 2082/83'))
    for ind, vals in MUNI_DECK.items():
        rows.append(dict(group='Calibration anchor (municipal deck)', parameter=f'municipal_{ind}', value=json.dumps(vals),
                         basis='DECK', explanation='FY 2080/81, 2081/82, 2082/83 (None = given as % instead)'))
    return pd.DataFrame(rows)


def export_project(out, s, raw, gt, pilot, calib):
    out = Path(out)
    for sub in ('raw_hmis_by_ward', 'synthetic_validation', 'chorus_pilot'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for w in range(1, NW + 1):
        rw = raw[raw.ward_no == w][EXPORT_ID + list(EXPORT_MAP) + ['reporting_status']].rename(columns=EXPORT_MAP)
        rw.to_csv(out / 'raw_hmis_by_ward' / f'Ward_{w:02d}_raw_hmis.csv', index=False, encoding='utf-8-sig')
    exported = list(EXPORT_MAP.values())
    outside = [c for c in exported if c not in VARIABLE_SCOPE]
    if outside:
        raise ValueError(f"Columns outside the infant scope: {outside}")
    pd.DataFrame([dict(column=c, population=VARIABLE_SCOPE[c][0], role=VARIABLE_SCOPE[c][1]) for c in exported]) \
        .to_csv(out / 'synthetic_validation' / 'variable_scope.csv', index=False)
    hi_share = s.settlement_type.map(lambda t: .40 if t.startswith('Urban') else (.30 if t.startswith('Peri') else .25))
    low = s.low_income_hh_pct
    census = pd.DataFrame({
        'ward_no': s.ward_no, 'health_facility': s.health_facility, 'settlement_type': s.settlement_type,
        'population_2082_83': s.pop_2082_83, 'population_density_per_sqkm': s.pop_density_per_sqkm_synthetic,
        'piped_water_access_pct': s.piped_water_pct, 'improved_sanitation_pct': s.improved_sanitation_pct,
        'income_band_low_pct': low, 'income_band_middle_pct': np.round(100 - low - (100 - low) * hi_share, 1),
        'income_band_high_pct': np.round((100 - low) * hi_share, 1),
        'economic_vulnerability_score': s.economic_vulnerability_score,
        'health_facility_np': s.ward_no.map(FACILITY_NP)})
    census.to_csv(out / 'ward_census_proxies.csv', index=False, encoding='utf-8-sig')
    gt.to_csv(out / 'synthetic_validation' / 'ground_truth.csv', index=False)
    calib.to_csv(out / 'synthetic_validation' / 'calibration_check.csv', index=False)
    parameter_table().to_csv(out / 'synthetic_validation' / 'synthetic_data_parameters.csv', index=False, encoding='utf-8-sig')
    s[['ward_no', 'health_facility', 'deck_anchored', 'annual_growth', 'k_rel', 'gamma', 'anc_rel', 'bcg_f', 'k_birth',
       'h_morb', 'u_ward']].round(4).to_csv(out / 'synthetic_validation' / 'ward_generator_settings.csv', index=False)
    pilot.to_csv(out / 'chorus_pilot' / 'chorus_pilot_households.csv', index=False)
    (out / 'synthetic_validation' / 'README.txt').write_text(
        "SYNTHETIC DATA - generated by make_synthetic_data.py. Not real records.\n"
        "ground_truth.csv = answer key (true latent risk, true processes, HMIS capture rates). Never a model input;\n"
        "use it only to evaluate SHAP recovery, label bias and fairness. Delete this folder when you switch to real data.\n",
        encoding='utf-8')
    return census


def main(out, seed):
    rng = np.random.default_rng(seed)
    cal = calendar()
    s = ward_static(rng)                      # 1. wards + Economic Vulnerability Score
    mss = mss_series(s, rng)                  #    facility quality (MSS) by year
    P = true_process(s, mss, rng)             # 2. TRUE latent risk, births, ANC, default, LBW, outcomes
    doses = true_vaccination(s, P, rng)       #    TRUE vaccine doses (cohort-lagged by schedule)
    obs, ctx = observe(s, P, doses, mss, rng) # 3. what public HMIS records (calibrated to decks)
    clean_obs = assemble(s, cal, P, obs, mss) #    tidy monthly panel (before data-quality problems)
    raw, _ = corrupt(clean_obs, s, rng)       # 4. data-quality problems -> raw export
    gt, thr_true = ground_truth(s, cal, P, ctx)
    pilot = chorus_pilot(s, rng)              # 5. household pilot (Wards 4 & 7)
    calib = calibration_check(clean_obs, s, P)
    export_project(out, s, raw, gt, pilot, calib)
    err = (calib.synthetic_value - calib.deck_value).abs() / calib.deck_value
    muni = calib.unit.str.startswith('Municipality')
    print(f"Synthetic data written to: {Path(out).resolve()}")
    print(f"  raw rows {len(raw)} (13 wards x 156 months + {len(raw) - NW * T} duplicate re-submissions)")
    print(f"  missing reports {int((raw.reporting_status == 'not_reported').sum())} | household pilot {len(pilot)} infants")
    print(f"  calibration vs real decks: median error {err.median():.1%}, municipal mean error {err[muni].mean():.1%}, "
          f"{(err <= .2).mean():.0%} of cells within +/-20%")
    print(f"  parameters documented: {len(PARAMS)} (see synthetic_validation/synthetic_data_parameters.csv)")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Generate synthetic Budhanilkantha HMIS data')
    ap.add_argument('--out', default='synthetic_data_output', help='output folder (use "data" inside the project)')
    ap.add_argument('--seed', type=int, default=2083, help='random seed (2083 reproduces the project data)')
    a = ap.parse_args()
    main(a.out, a.seed)
