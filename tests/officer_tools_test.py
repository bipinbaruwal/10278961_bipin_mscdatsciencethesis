"""
officer_tools_test.py - checks the health-officer tools: the monthly action plan, last month's follow-up, the outreach
planner, the what-if simulator and the printable plan. Run from the project folder AFTER `python bnk_pipeline.py`:
    python tests/officer_tools_test.py

Part A uses every stored ward-month. Part B uses the planted new month (Asoj 2083, data/test_month) when the
synthetic data are present. Part C opens the dashboard pages (Streamlit AppTest, no browser needed).
"""
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bnk_pipeline as bp  # noqa: E402
import officer_tools as ot  # noqa: E402

N = {"pass": 0}
FIELDS = ("title", "detail", "who", "when", "check")


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        sys.exit(1)
    N["pass"] += 1


def plans(preds, F, C, shap, feats, t=None):
    """{(ward, t): actions} for every prediction row (or only month t)."""
    rows = preds if t is None else preds[preds.t == t]
    refs = F.groupby("t")[[c for c in bp.REF_COLS + ["anc4_to_anc1_ratio_6m"]]].median()
    Fi, Ci, Si = (d.drop_duplicates(["ward_no", "t"]).set_index(["ward_no", "t"]) for d in (F, C, shap))
    out = {}
    for rec in rows.to_dict("records"):
        k = (int(rec["ward_no"]), int(rec["t"]))
        row = {**(Fi.loc[k].to_dict() if k in Fi.index else {}), **rec}
        cnt = Ci.loc[k].to_dict() if k in Ci.index else {}
        ref = refs.loc[k[1]].to_dict() if k[1] in refs.index else {}
        up = ot.drivers_up(Si.loc[k], feats) if k in Si.index else []
        out[k] = ot.ward_actions(row, cnt, ref, up)
    return out


def main():
    bundle = joblib.load(bp.BUNDLE_FILE)
    feats = bundle["features"]
    preds = pd.read_csv(bp.OUT_DIR / "predictions.csv")
    preds["indicator_alerts"] = preds["indicator_alerts"].fillna("")
    shap = pd.read_csv(bp.OUT_DIR / "shap_values.csv")
    F = pd.read_csv(bp.OUT_DIR / "features.csv")
    clean = pd.read_csv(bp.OUT_DIR / "clean_panel.csv")
    C = ot.officer_counts(clean)

    print("A) Action plan on every stored ward-month")
    P = plans(preds, F, C, shap, feats)
    pr = preds.set_index(["ward_no", "t"])
    check(len(P) == len(preds), f"an action list for all {len(preds):,} ward-months")
    complete = all(it[f"{f}_{lang}"] and not re.search(r"\bnan\b|n/a|उपलब्ध छैन", it[f"{f}_{lang}"])
                   for items in P.values() for it in items for f in FIELDS for lang in ("en", "np"))
    check(complete and all(len(v) >= 1 for v in P.values()),
          "every action has what / who / by when / check-next-month in English and Nepali (no blanks, no 'nan')")
    zero = [it["detail_en"] for items in P.values() for it in items
            if re.search(r"\b(About|about|All|all) 0\b|up to about 0\b|\b0 infants? (had|who|did)", it["detail_en"] + " " + it["check_en"])]
    check(not zero, f"no action asks the team to act on a count of zero ({len(zero)} found)")
    bad_alert = []
    for k, items in P.items():
        alerts = ot.alerts_of(pr.loc[k])
        want = [ot.ALERT_KEY[a] for a in ot.ALERT_KEY if a in alerts][:ot.MAX_ITEMS]
        got = [it["key"] for it in items[:len(want)]]
        if got != want or not all(it["urgent"] for it in items[:len(want)]):
            bad_alert.append(k)
    n_alert = int((preds.indicator_alerts != "").sum())
    check(not bad_alert, f"every indicator alert gives its matching urgent action, listed first ({n_alert:,} ward-months with alerts)")
    routine_ok = all({it["key"] for it in items} <= {"Routine", "Death review"} and items[-1]["key"] == "Routine"
                     for k, items in P.items() if pr.loc[k, "risk_tier"] == "Low" and not ot.alerts_of(pr.loc[k]))
    check(routine_ok, "low risk with no alert -> routine monitoring only (plus a death review if a death was reported)")
    not_routine = all(not all(it["key"] in ("Routine", "Death review") for it in items)
                      for k, items in P.items() if pr.loc[k, "risk_tier"] != "Low")
    check(not_routine, "a Medium or High ward is never left with routine monitoring only")
    deaths = C.set_index(["ward_no", "t"]).deaths_this_month.fillna(0)
    d_ok = all(any(it["key"] == "Death review" for it in items) == (deaths.get(k, 0) > 0) for k, items in P.items()
               if len([it for it in items if it["urgent"]]) < ot.MAX_ITEMS)
    check(d_ok, "a death reported this month always gets a death review, and only then")

    # hand calculation for one ward-month with defaulters
    c2 = clean.sort_values(["ward_no", "t"])
    k = next(k for k in C.sort_values("penta2_defaulters_3m", ascending=False)[["ward_no", "t"]].itertuples(index=False))
    w, t = int(k.ward_no), int(k.t)
    s = c2[c2.ward_no == w].set_index("t")
    hand_pen = max(0, s.loc[t - 3:t - 1, "penta1_0_11m"].sum() - s.loc[t - 2:t, "penta2_0_11m"].sum())
    hand_mr1 = max(0, s.loc[t - 8:t - 6, "penta3_0_11m"].sum() - s.loc[t - 2:t, "measles_mr1_0_11m"].sum())
    hand_lbw = s.loc[t - 2:t, "lbw_births_under_2500g"].sum()
    got = C[(C.ward_no == w) & (C.t == t)].iloc[0]
    check(got.penta2_defaulters_3m == round(hand_pen) and got.mr1_missed_3m == round(hand_mr1) and got.lbw_babies_3m == hand_lbw,
          f"counts match a hand calculation (ward {w}, t={t}: {int(hand_pen)} Penta-2 defaulters, {int(hand_mr1)} without MR1, "
          f"{int(hand_lbw)} LBW babies)")

    print("A2) Follow-up, outreach planner, what-if, printable plan")
    item = lambda key: {"key": key, "title_en": key, "title_np": key}
    fu = ot.follow_up({1: [item("ANC attendance"), item("Recent infant illness"), item("Data gaps")]},
                      {1: {"anc_per_month_now": 5, "lag_adverse_rate_3m": 80, "report_missing": 1}},
                      {1: {"anc_per_month_now": 9, "lag_adverse_rate_3m": 120, "report_missing": 1}})
    check(list(fu.verdict) == ["better", "worse", "same"], "follow-up verdicts: more ANC = better, more illness = worse, still missing = no change")
    rng = np.random.default_rng(7)
    ok_cap, ok_order = True, True
    for _ in range(300):
        n = int(rng.integers(2, 14))
        vn = rng.integers(0, 60, n)
        need = pd.DataFrame({"ward_no": range(1, n + 1), "status": rng.choice(["red", "amber", "green"], n),
                             "risk_probability": rng.random(n), "visits_needed": vn,
                             "visits_urgent": (vn * rng.random(n) * rng.integers(0, 2, n)).round(), "sessions_needed": rng.integers(0, 2, n)})
        avail, sess = int(rng.integers(0, 400)), int(rng.integers(0, 4))
        for m in ("priority", "proportional"):
            a = ot.plan_outreach(need, avail, sess, m)
            ok_cap &= bool((a.visits_allocated <= a.visits_needed).all() and a.visits_allocated.sum() == min(avail, a.visits_needed.sum())
                           and (a.sessions_allocated <= a.sessions_needed).all() and a.sessions_allocated.sum() <= sess)
            urg_got = np.minimum(a.visits_allocated.values, a.visits_urgent.values)
            if a.visits_urgent.sum() <= avail:               # urgent visits are always served first
                ok_order &= bool((urg_got == a.visits_urgent.values).all())
            else:                                              # not enough even for urgent: nothing else is given
                ok_order &= bool((a.visits_allocated.values == urg_got).all())
            if m == "priority":
                rest_need = (a.visits_needed - a.visits_urgent).values
                rest_got = a.visits_allocated.values - urg_got
                unc = rest_got < rest_need
                first = int(np.argmax(unc)) if unc.any() else len(a)
                ok_order &= bool((rest_got[first + 1:] == 0).all())
    check(ok_cap, "outreach planner (600 random cases): never more than needed or available, and uses every visit it can")
    check(ok_order, "outreach planner: urgent visits first in every ward; then 'highest priority first' serves wards strictly in order")
    last = preds[preds.t == preds.t.max()]
    same = all(abs(ot.what_if(F[(F.ward_no == r.ward_no) & (F.t == r.t)].iloc[0], bundle, {})["p_before"] - r.risk_probability) < 1e-4
               for r in last.itertuples())
    check(same, "what-if with no change reproduces the stored risk for every ward")
    fr = F[(F.t == preds.t.max()) & (F.n_weighed_3m >= 20)].iloc[0]
    wi = ot.what_if(fr, bundle, {"lbw_proportion_3m": 0.30, "maternal_attendance_decline_index": 0.5})
    check(0 <= wi["p_after"] <= 1 and "LBW proportion >= 18% (quarter)" in wi["alerts_after"],
          "what-if recomputes the alerts (low birth weight set to 30% fires the LBW alert)")
    plan_last = plans(preds, F, C, shap, feats, int(preds.t.max()))
    wards = [{"ward_no": w, "facility": "<script>alert(1)</script>" if w == 1 else f"HP {w}", "status": "s",
              "status_colour": "#D92D20", "risk": "10%", "reasons": ["r"], "items": plan_last[(w, t)]} for (w, t) in plan_last]
    page = ot.plan_html("Plan", "Sub", wards, False, True, fu, "summary")
    page_np = ot.plan_html("योजना", "Sub", wards, True, True, fu, "सारांश")
    check(all(f"Ward {w['ward_no']} " in page for w in wards) and "<script>" not in page and "Approved by" in page
          and "स्वीकृत गर्ने" in page_np, "printable plan: every ward listed, text escaped, sign-off lines, Nepali version")
    tbl = ot.plan_table(wards)
    check(len(tbl) == sum(len(w["items"]) for w in wards) and {"who", "by_when", "check_next_month"} <= set(tbl.columns),
          "action list (CSV) has one row per action with who / by when / check")

    print("B) Planted new month (Asoj 2083)")
    tm = sorted((bp.DATA_DIR / "test_month").glob("HMIS_upload_*.csv"))
    demo = sorted((bp.DATA_DIR / "demo_uploads").glob("*.csv"))
    if bundle.get("synthetic") and tm and len(demo) >= 2:
        res = bp.score_new_data([bp.read_csv_any(f) for f in demo + tm], bundle)
        p = res["predictions"].copy()
        p["indicator_alerts"] = p["indicator_alerts"].fillna("")
        t_new = int(p.t.max())
        Cn = ot.officer_counts(res["clean"])
        Pn = plans(p, res["features"], Cn, res["shap"], feats, t_new)
        a9 = [it["key"] for it in Pn[(9, t_new)]]
        check(a9[:1] == ["Recent infant illness"] and Pn[(9, t_new)][0]["urgent"] and "ANC attendance" in a9,
              "Ward 9 (planted outbreak, ANC clinic closed): first action is the urgent illness-cluster check; ANC action present")
        check(Pn[(4, t_new)][0]["key"] == "Data gaps" and Pn[(4, t_new)][0]["urgent"],
              "Ward 4 (report not submitted): first action is to get the missing report")
        lbw8 = [it for it in Pn[(8, t_new)] if it["key"] == "Low birth weight"]
        check(bool(lbw8) and lbw8[0]["urgent"] and lbw8[0]["visits"] >= 14,
              f"Ward 8 (7 of 10 babies under 2.5 kg): urgent low-birth-weight action sized at {lbw8[0]['visits'] if lbw8 else 0} home visits")
    else:
        print("  SKIP  planted month not available (real data, or tools/new_month_check.py not run yet)")

    print("C) Dashboard pages (AppTest)")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=240).run()
    text = lambda a: " ".join(m.value for m in a.markdown)
    check(not at.exception and "Summary for the meeting minutes" in text(at) and "Check next month" in text(at),
          "Action plan page renders with the meeting summary and who / when / check for each action")
    at.radio(key="plan_view").set_value("By responsible person").run()
    check(not at.exception and "FCHVs" in text(at), "action plan 'by responsible person' view renders")
    at.number_input(key="plan_fchv").set_value(10).run()
    at.radio(key="plan_method").set_value("In proportion to need").run()
    check(not at.exception and "Not enough visits" in text(at), "outreach planner warns when visits run short (10 FCHVs, shared by need)")
    sl = next(s for s in at.slider if s.label.startswith("ANC visits compared"))
    sl.set_value(-80.0).run()
    check(not at.exception and "Risk with your changes" in text(at), "what-if simulator recomputes the risk after a slider move")
    at.radio(key="lang").set_value("नेपाली").run()
    check(not at.exception and "कार्ययोजना" in text(at) and "कसले" in text(at), "Nepali action plan renders")
    at.radio(key="lang").set_value("English").run()
    at.radio(key="mode").set_value("Opaque (risk score only)").run()
    check(not at.exception and "the action plan is built from the explanations" in text(at),
          "opaque mode hides the action plan and the planner (H2 comparison stays fair)")
    print(f"ALL {N['pass']} CHECKS PASSED")


if __name__ == "__main__":
    main()
