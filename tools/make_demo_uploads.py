#!/usr/bin/env python3
"""
make_demo_uploads.py - creates NEW synthetic monthly HMIS exports for FY 2083/84
(Shrawan and Bhadra 2083) to test the dashboard's "Upload monthly HMIS" page.

Each new month copies the same month of last year for every ward (cleaned counts), grows it
3.5% and re-samples it with Poisson noise. Four scenarios are built in:
  * Ward 9  - monsoon diarrhoea/pneumonia rise + 45% drop in ANC attendance
  * Ward 12 - Penta-2/3 and MR1 default surge in infants (outreach disruption)
  * Ward 4  - Bhadra report not submitted (tests missing-report handling)
  * Ward 2  - one Nepali-digit cell and one x10 typing error (tests cleaning)

Run from the project folder:   python tools/make_demo_uploads.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bnk_pipeline as bp  # noqa: E402

OUT = ROOT / "data" / "demo_uploads"
rng = np.random.default_rng(2084)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clean, _ = bp.clean_hmis(bp.load_raw())
    raw_cols = list(bp.read_csv_any(sorted(bp.RAW_DIR.glob("*.csv"))[0]).columns)
    last_fy = int(clean.fy_start.max())
    new_fy = last_fy + 1
    for month in (1, 2):
        rows = []
        tmpl = clean[(clean.fy_start == last_fy) & (clean.month_no_fy == month)]
        t_new = new_fy * 12 + month - 1
        cal = bp.period_fields(pd.Series([t_new])).iloc[0]
        for _, r in tmpl.iterrows():
            w = int(r.ward_no)
            row = {"ward_no": w, "health_facility": r.health_facility, "fiscal_year": cal.fiscal_year,
                   "month_no_fy": month, "month_bs": cal.month_bs, "period_bs": cal.period_bs,
                   "approx_gregorian": cal.approx_gregorian, "reporting_status": "on_time"}
            for c in bp.DENOM_COLS:
                row[c] = int(round(r[c] * 1.035))
            for c in bp.COUNT_COLS:
                v = r[c]
                row[c] = "" if pd.isna(v) else int(rng.poisson(max(v, 0) * 1.035))
            if w == 9:   # monsoon outbreak + ANC drop
                for c in ("infant_diarrhoea_cases", "infant_pneumonia_psbi_cases"):
                    row[c] = int(rng.poisson(max(r[c], 1) * 3.0 + 3))
                row["infant_new_underweight_cases"] = int(rng.poisson(max(r["infant_new_underweight_cases"], 1) * 2 + 1))
                for c in ("anc1_any_visit", "anc4_protocol"):
                    row[c] = int(rng.poisson(max(r[c], 0) * 0.55))
            if w == 12:  # default surge
                for c, f in (("penta2_0_11m", .5), ("penta3_0_11m", .45), ("opv2_0_11m", .5),
                             ("opv3_0_11m", .45), ("measles_mr1_0_11m", .4)):
                    if row[c] != "":
                        row[c] = int(rng.poisson(row[c] * f))
            if w == 4 and month == 2:   # report not submitted
                row["reporting_status"] = "not_reported"
                for c in bp.COUNT_COLS:
                    row[c] = ""
            if w == 2 and month == 1:   # data-entry problems
                row["penta1_0_11m"] = str(row["penta1_0_11m"]).translate(str.maketrans("0123456789", "०१२३४५६७८९"))
                row["bcg_0_11m"] = int(row["bcg_0_11m"]) * 10 + 0 if row["bcg_0_11m"] != "" else ""
            rows.append(row)
        df = pd.DataFrame(rows)[raw_cols]
        name = OUT / f"HMIS_upload_{cal.period_bs}_{cal.month_bs}_FY{cal.fiscal_year.replace('/', '-')}.csv"
        df.to_csv(name, index=False, encoding="utf-8-sig")
        print(f"wrote {name.relative_to(ROOT)} ({len(df)} wards)")


if __name__ == "__main__":
    main()
