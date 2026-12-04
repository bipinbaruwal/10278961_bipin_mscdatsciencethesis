#!/usr/bin/env python3
"""
new_month_check.py - is the system still working when a NEW month of HMIS data arrives?

Two ways to use it (run from the project folder, after `python bnk_pipeline.py`):

  python tools/new_month_check.py
      Acceptance test on synthetic data. Builds a new month, Asoj 2083 (month 3 of FY 2083/84, the month
      after the two demo months), with test cases planted in it whose correct answers are written down
      BEFORE the system sees the file. Then it runs the file through the same steps as the dashboard's
      upload page (check -> clean -> features -> score -> explain -> alerts -> save -> reopen) and compares
      every result with the expected answer.

  python tools/new_month_check.py --file path/to/your_month.csv
      Health check on a REAL monthly export. Runs only the general checks (file accepted, every ward
      scored, results within range, alerts never shown green, explanations in English and Nepali,
      same result twice, speed). Nothing is saved and the history is not changed.

Results: printed as PASS/FAIL and written to outputs/new_month_check.csv (and, for the synthetic test,
outputs/new_month_predictions.csv). Exit code 0 = all passed.

Planted test cases in Asoj 2083 (synthetic test only):
  Ward 9  - monsoon outbreak continues (3rd month): infant illness x3 and ANC clinic visits stop (0 recorded)
            -> expect the ANC alert (3-month ANC average >= 35% below the previous 6 months) and the
               infant-illness alert; status never green
  Ward 8  - low-birth-weight spike: 7 of 10 weighed babies under 2.5 kg
            -> expect the low-birth-weight alert (3-month share >= 18%, >= 20 babies weighed)
  Ward 4  - monthly report not submitted -> expect the missing-report alert; ward still scored
  Ward 13 - data-entry problems: 3 Nepali-digit cells, 1 text cell, 1 extra-zero typing error
            -> expect digits converted, text treated as blank, the typing error removed as an outlier
  Ward 2  - sent twice; the second row corrects births_reported -> expect a duplicate warning, last row used
  plus a broken file (ward 15, month 13, wrong fiscal-year format) -> expect it to be refused in plain words
  and, for ALL 13 wards, the ANC, low-birth-weight and missing-report alerts are recalculated by hand from
  the cleaned counts and must agree with the system.

History of this test: the first version cut Ward 9's ANC visits by 45% against the same month LAST YEAR.
The ANC check failed - correctly: the alert compares the last 3 months with the ward's previous 6 months,
and Ward 9's small counts (3-12 visits a month) did not fall that far. The test, not the system, was wrong,
so the planted case now follows the rule's own definition and the hand-recalculation checks were added.
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bnk_pipeline as bp  # noqa: E402

TEST_DIR = ROOT / "data" / "test_month"
DEMO_DIR = ROOT / "data" / "demo_uploads"
NEW_MONTH_NO = 3                      # Asoj = month 3 of the fiscal year
TO_NEPALI = str.maketrans("0123456789", "०१२३४५६७८९")
ALERT_ANC = "ANC attendance down >= 35%"
ALERT_ILL = "Infant illness >= 2.5x this ward's usual level"
ALERT_LBW = "LBW proportion >= 18% (quarter)"
ALERT_MISSING = "Monthly report missing"
CORRECTED_BIRTHS = 9                  # Ward 2: value in the corrected (second) row
rows_out = []


def check(name, expected, ok, found):
    rows_out.append({"check": name, "expected": expected, "found": str(found), "result": "PASS" if ok else "FAIL"})
    bp.log(f"  {'PASS' if ok else 'FAIL'}  {name}  ->  {found}")


# ------------------------------------------------------------------ build the synthetic test month
def build_test_month():
    """Asoj 2083 for all 13 wards (same month last year, grown 3.5%, Poisson noise) + planted test cases."""
    rng = np.random.default_rng(2085)
    clean, _ = bp.clean_hmis(bp.load_raw(include_uploads=False))
    raw_cols = list(bp.read_csv_any(sorted(bp.RAW_DIR.glob("*.csv"))[0]).columns)
    last_fy = int(clean.fy_start.max())
    t_new = (last_fy + 1) * 12 + NEW_MONTH_NO - 1
    cal = bp.period_fields(pd.Series([t_new])).iloc[0]
    tmpl = clean[(clean.fy_start == last_fy) & (clean.month_no_fy == NEW_MONTH_NO)]
    med = clean[clean.fy_start == last_fy].groupby("ward_no")[bp.COUNT_COLS].median()
    rows, planted = [], {}
    for _, r in tmpl.iterrows():
        w = int(r.ward_no)
        row = {"ward_no": w, "health_facility": r.health_facility, "fiscal_year": cal.fiscal_year,
               "month_no_fy": NEW_MONTH_NO, "month_bs": cal.month_bs, "period_bs": cal.period_bs,
               "approx_gregorian": cal.approx_gregorian, "reporting_status": "on_time"}
        for c in bp.DENOM_COLS:
            row[c] = int(round(r[c] * 1.035))
        for c in bp.COUNT_COLS:
            row[c] = "" if pd.isna(r[c]) else int(rng.poisson(max(r[c], 0) * 1.035))
        if w == 9:      # outbreak continues + ANC still down (same scenario as the two demo months)
            for c in ("infant_diarrhoea_cases", "infant_pneumonia_psbi_cases"):
                row[c] = int(rng.poisson(max(r[c], 1) * 3.0 + 3))
            row["infant_new_underweight_cases"] = int(rng.poisson(max(r["infant_new_underweight_cases"], 1) * 2 + 1))
            row["anc1_any_visit"], row["anc4_protocol"] = 0, 0       # ANC clinic closed during the outbreak
        if w == 8:      # low-birth-weight spike
            row["births_reported"], row["births_weighed"], row["lbw_births_under_2500g"] = 10, 10, 7
        if w == 4:      # report not submitted
            row["reporting_status"] = "not_reported"
            for c in bp.COUNT_COLS:
                row[c] = ""
        if w == 13:     # data-entry problems
            for c in ("penta1_0_11m", "opv1_0_11m", "anc1_any_visit"):
                planted[c] = int(row[c]) if row[c] != "" else 0
                row[c] = str(planted[c]).translate(TO_NEPALI)
            row["infant_ari_cases"] = "nil"
            typo_col = max(("bcg_0_11m", "penta3_0_11m", "opv3_0_11m"), key=lambda c: med.loc[w, c])
            m = max(int(med.loc[w, typo_col]), 3)
            row[typo_col] = m * 10 + (m * 10 <= m + 20) * 30          # an extra zero (always an implausible jump)
        if w == 2:
            first = dict(row, births_reported=0)                     # wrong first submission ...
            rows.append(first)
            row["births_reported"] = CORRECTED_BIRTHS                 # ... corrected second submission
        rows.append(row)
    month = pd.DataFrame(rows)[raw_cols]
    bad = pd.DataFrame([dict(month.iloc[0])] * 3)                    # a broken file for the refusal test
    bad.loc[0, "ward_no"], bad.loc[1, "month_no_fy"], bad.loc[2, "fiscal_year"] = 15, 13, "2083-84"
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    name = TEST_DIR / f"HMIS_upload_{cal.period_bs}_{cal.month_bs}_FY{cal.fiscal_year.replace('/', '-')}.csv"
    month.to_csv(name, index=False, encoding="utf-8-sig")
    bad.to_csv(TEST_DIR / "broken_file_example.csv", index=False, encoding="utf-8-sig")
    return name, TEST_DIR / "broken_file_example.csv", cal, typo_col, planted


# ------------------------------------------------------------------ checks used by both modes
def general_checks(frames, bundle, label):
    msgs = bp.validate_upload(frames, bundle["census"])
    errors = [m["en"] for m in msgs if m["level"] == "error"]
    check("File accepted (no blocking problem)", "no error messages", not errors, "; ".join(errors) or "accepted")
    if errors:
        return None, msgs
    t0 = time.time()
    res = bp.score_new_data(frames, bundle)
    secs = time.time() - t0
    p = res["predictions"]
    up = pd.concat(frames, ignore_index=True)
    months = sorted(set(pd.to_numeric(up.fiscal_year.astype(str).str.translate(bp.DEV_TABLE).str[:4]) * 12
                        + pd.to_numeric(up.month_no_fy.astype(str).str.translate(bp.DEV_TABLE)) - 1))
    new = p[p.t == months[-1]]
    n_wards = len(bundle["census"])
    check(f"Every ward scored for {label}", f"{n_wards} wards", new.ward_no.nunique() == n_wards, f"{new.ward_no.nunique()} wards")
    inrange = new.risk_probability.between(0, 1).all() and new.risk_probability.notna().all()
    check("Risk probabilities valid", "all between 0 and 1", inrange,
          f"{new.risk_probability.min():.3f} to {new.risk_probability.max():.3f}")
    tier = np.where(new.risk_probability >= bundle["tau"], "High",
                    np.where(new.risk_probability >= bundle["tau_medium"], "Medium", "Low"))
    check("Risk tiers follow the thresholds", f"High >= {bundle['tau']:.0%}, Medium >= {bundle['tau_medium']:.0%}",
          (tier == new.risk_tier.values).all(), f"{int((tier == new.risk_tier.values).sum())}/{len(new)} match")
    bad_green = new[(new.n_alerts > 0) & (new.status == "green")]
    check("A ward with an alert is never green", "0 green wards with alerts", bad_green.empty,
          f"{len(bad_green)} green with alerts; {int((new.n_alerts > 0).sum())} ward(s) have alerts")
    text_ok = (new.actions.str.len() > 0).all() and (new.actions_np.str.len() > 0).all()
    check("Actions written in English and Nepali", "every ward", bool(text_ok), "present" if text_ok else "missing")
    res2 = bp.score_new_data(frames, bundle)
    same = np.allclose(res2["predictions"].sort_values(["t", "ward_no"]).risk_probability.values,
                       p.sort_values(["t", "ward_no"]).risk_probability.values)
    check("Same file scored twice gives the same result", "identical", same, "identical" if same else "different")
    check("Fast enough for monthly use", "under 60 seconds", secs < 60, f"{secs:.1f} s")
    return res, msgs


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="New-month check for the infant health risk system")
    ap.add_argument("--file", nargs="+", help="real monthly HMIS export(s) to check (nothing is saved)")
    a = ap.parse_args()
    if not bp.BUNDLE_FILE.exists():
        sys.exit("No trained model found. Run: python bnk_pipeline.py")
    bundle = joblib.load(bp.BUNDLE_FILE)
    bp.OUT_DIR.mkdir(exist_ok=True)

    if a.file:
        bp.log("NEW-MONTH HEALTH CHECK on: " + ", ".join(a.file))
        frames = [bp.read_csv_any(f) for f in a.file]
        general_checks(frames, bundle, "the uploaded month")
    else:
        if not bundle.get("synthetic"):
            sys.exit("This model was trained on real data. The planted test needs the synthetic data; "
                     "use: python tools/new_month_check.py --file your_month.csv")
        demo = sorted(DEMO_DIR.glob("*.csv"))
        if len(demo) < 2:
            sys.exit("Demo months missing. Run: python tools/make_demo_uploads.py")
        path, bad_path, cal, typo_col, planted = build_test_month()
        label = f"{cal.month_bs} {cal.period_bs[:4]} (FY {cal.fiscal_year})"
        bp.log(f"NEW-MONTH ACCEPTANCE TEST: {label}")
        bp.log(f"  test file: {path.relative_to(ROOT)}  (history: 13 ward files + the 2 saved demo months)")
        # the two demo months play the part of months saved in earlier months
        frames = [bp.read_csv_any(f) for f in demo] + [bp.read_csv_any(path)]
        bp.log("1) General checks")
        res, msgs = general_checks(frames, bundle, label)
        if res is None:
            sys.exit(1)
        p = res["predictions"]
        new = p[p.period_bs == cal.period_bs].set_index("ward_no")
        alerts = {w: str(a_) for w, a_ in new.indicator_alerts.items()}
        bp.log("2) Planted test cases (answers written before the run)")
        check("Ward 9: ANC drop raises the ANC alert", ALERT_ANC, ALERT_ANC in alerts[9], alerts[9] or "no alert")
        check("Ward 9: outbreak raises the infant-illness alert", ALERT_ILL, ALERT_ILL in alerts[9], alerts[9] or "no alert")
        check("Ward 9: status is amber or red", "amber/red", new.loc[9, "status"] in ("amber", "red"),
              f"{new.loc[9, 'status']} (model risk {new.loc[9, 'risk_probability']:.0%}, {new.loc[9, 'risk_tier']})")
        check("Ward 8: low-birth-weight spike raises the LBW alert", ALERT_LBW, ALERT_LBW in alerts[8], alerts[8] or "no alert")
        check("Ward 4: missing report raises the missing-report alert", ALERT_MISSING, ALERT_MISSING in alerts[4],
              alerts[4] or "no alert")
        check("Ward 4: still scored from earlier months", "a risk value", pd.notna(new.loc[4, "risk_probability"]),
              f"{new.loc[4, 'risk_probability']:.0%}")
        en = " | ".join(m["en"] for m in bp.validate_upload([bp.read_csv_any(path)], bundle["census"]))
        combined = pd.concat([bp.load_raw()] + [f.assign(_source="upload") for f in frames], ignore_index=True)
        combined["_order"] = np.arange(len(combined))
        clean, _ = bp.clean_hmis(combined)
        t_new = int(new.t.iloc[0])
        c13 = clean[(clean.ward_no == 13) & (clean.t == t_new)].iloc[0]
        conv = {c: c13[c] for c in planted}
        check("Ward 13: Nepali digits converted to numbers", "3 cells: " + ", ".join(f"{c}={v}" for c, v in planted.items()),
              "3 number(s) written in Nepali digits" in en and all(conv[c] == v for c, v in planted.items()),
              ", ".join(f"{c}={v:.0f}" for c, v in conv.items()))
        check("Ward 13: text in a number cell reported", "1 cell", "1 cell(s) contain text" in en,
              next((m for m in en.split(" | ") if "contain text" in m), "no message"))
        typed = int(bp.read_csv_any(path).query("ward_no == '13'")[typo_col].iat[0])
        check("Ward 13: extra-zero typing error removed", f"{typo_col} not {typed}",
              c13.outliers_removed >= 1 and c13[typo_col] != typed,
              f"outliers removed: {int(c13.outliers_removed)}; value used: {c13[typo_col]:.0f}")
        c2 = clean[(clean.ward_no == 2) & (clean.t == t_new)].iloc[0]
        check("Ward 2: duplicate reported, corrected row used", f"warning + births_reported = {CORRECTED_BIRTHS}",
              "appear twice" in en and c2.births_reported == CORRECTED_BIRTHS,
              f"births_reported = {c2.births_reported:.0f}; " + next((m for m in en.split(" | ") if "twice" in m), "no warning"))
        bp.log("3) Alert rules recalculated by hand for all 13 wards")
        win = lambda w_, c_, a_, b_: clean[(clean.ward_no == w_) & clean.t.between(t_new - a_, t_new - b_)][c_]
        exp_anc, exp_lbw, exp_miss = {}, {}, {}
        for w_ in new.index:
            anc = win(w_, "anc1_any_visit", 8, 0).values + win(w_, "anc4_protocol", 8, 0).values
            base, recent = anc[:6].mean(), anc[6:].mean()
            exp_anc[w_] = bool(base >= 6 and (base - recent) / base >= 0.35)
            weighed, lbw = win(w_, "births_weighed", 2, 0).sum(), win(w_, "lbw_births_under_2500g", 2, 0).sum()
            exp_lbw[w_] = bool(weighed >= 20 and lbw / weighed >= 0.18)
            exp_miss[w_] = bool(win(w_, "report_missing", 0, 0).iat[0] == 1)
        for name, alert, exp in (("ANC", ALERT_ANC, exp_anc), ("low-birth-weight", ALERT_LBW, exp_lbw),
                                 ("missing-report", ALERT_MISSING, exp_miss)):
            got = {w_: alert in alerts[w_] for w_ in new.index}
            agree = [w_ for w_ in new.index if got[w_] == exp[w_]]
            fired = [w_ for w_ in new.index if got[w_]]
            check(f"{name} alert agrees with a hand calculation", "13/13 wards agree", len(agree) == len(new),
                  f"{len(agree)}/{len(new)} agree; fired in ward(s) {', '.join(map(str, fired)) or 'none'}")
        bp.log("4) Saving and reopening")
        with tempfile.TemporaryDirectory() as tmp:
            saved = bp.save_upload(frames, upload_dir=Path(tmp))
            again = bp.score_new_data([bp.read_csv_any(saved)], bundle)["predictions"]
        again = again[again.period_bs == cal.period_bs].set_index("ward_no").risk_probability
        check("Saved month reopens with the same results", "identical",
              np.allclose(again.sort_index().values, new.risk_probability.sort_index().values), "identical")
        bp.log("5) Broken file")
        bad_msgs = [m["en"] for m in bp.validate_upload([bp.read_csv_any(bad_path)], bundle["census"]) if m["level"] == "error"]
        check("Broken file refused with plain messages", "ward 15, month 13 and year format reported",
              len(bad_msgs) == 3, " / ".join(bad_msgs))
        cols = ["period_bs", "ward_no", "health_facility", "risk_probability", "risk_tier", "status", "indicator_alerts",
                "top_driver", "actions"]
        new.reset_index()[cols].to_csv(bp.OUT_DIR / "new_month_predictions.csv", index=False, encoding="utf-8-sig")

    out = pd.DataFrame(rows_out)
    out.to_csv(bp.OUT_DIR / "new_month_check.csv", index=False, encoding="utf-8-sig")
    n_fail = int((out.result == "FAIL").sum())
    bp.log(f"{len(out) - n_fail} of {len(out)} checks passed. Report: outputs/new_month_check.csv")
    bp.log("ALL CHECKS PASSED" if n_fail == 0 else "SOME CHECKS FAILED - read the FAIL lines above")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
