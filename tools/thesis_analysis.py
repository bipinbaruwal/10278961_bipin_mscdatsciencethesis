#!/usr/bin/env python3
"""
thesis_analysis.py - extra analyses reported in the thesis findings chapter.
Run from the project folder AFTER `python bnk_pipeline.py`:   python tools/thesis_analysis.py
Writes CSV files to outputs/thesis/.

  1. H2 test       - false-negative rate against the TRUE label (synthetic answer key) for the risk score
                     alone vs risk score + indicator alerts, by economic-vulnerability group
  2. Ablation      - proposal-core features vs full feature set (RQ1 marginal contribution)
  3. Sensitivity   - label threshold percentile (70/78/85) and severity weights
  4. Validity      - do observed features track the true quantities? Is the HMIS label biased?
  5. SHAP recovery - SHAP share by TRUE data-generating channel
  6. Alerts        - how often alerts fire; the Ward 9 demo outbreak
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bnk_pipeline as bp  # noqa: E402

OUT = bp.OUT_DIR / "thesis"
OUT.mkdir(parents=True, exist_ok=True)
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402


def load():
    raw = bp.load_raw(include_uploads=False)
    census = bp.load_census()
    clean, _ = bp.clean_hmis(raw)
    tm = pd.read_csv(bp.OUT_DIR / "test_metrics.csv").set_index("model")
    return clean, census, tm


def fit_predict(F, feats, name, params, train_end):
    tr, te = bp.split_masks(F, train_end)
    m = bp.make_model(name, params)
    m.fit(F.loc[tr, feats].astype(float), F.loc[tr, "y_high_risk_next3m"].astype(int))
    return tr, te, m, bp.predict_proba(m, F.loc[te, feats]), bp.predict_proba(m, F.loc[tr, feats])


def main():
    clean, census, tm = load()
    train_end = bp.resolve_train_end(clean)
    F, thr = bp.build_features(clean, census)
    feats = bp.feature_list("full")
    gt = pd.read_csv(bp.GT_FILE)
    xparams = json.loads(tm.loc["XGBoost", "params"]); xtau = tm.loc["XGBoost", "decision_threshold"]

    # ---------------- 1. H2: risk score alone vs + indicator alerts (vs TRUE label)
    tr, te, xgb, p_te, _ = fit_predict(F, feats, "XGBoost", xparams, train_end)
    T = F.loc[te].copy()
    T["p"], T["flag_model"] = p_te, (p_te >= xtau).astype(int)
    refs = bp.period_refs(F)
    T["n_alerts"] = [sum(bool(rule(r, refs.loc[r.t].to_dict())) for rule in bp.ALERT_RULES.values()) for _, r in T.iterrows()]
    T["flag_model_plus_alerts"] = ((T.flag_model == 1) | (T.n_alerts > 0)).astype(int)
    T = T.merge(gt[["ward_no", "period_bs", "true_high_risk_next3m"]], on=["ward_no", "period_bs"], how="left")
    T["group"] = bp.evs_group(T.economic_vulnerability_score)
    rows = []
    for grp, g in [("All wards", T)] + list(T.groupby("group")):
        yt = g.true_high_risk_next3m
        for k in ("flag_model", "flag_model_plus_alerts"):
            rows.append({"group": grp, "design": "Risk score only" if k == "flag_model" else "Risk score + indicator alerts",
                         "rows": len(g), "true_high_risk": int(yt.sum()),
                         "flag_rate": round(g[k].mean(), 3),
                         "FNR_vs_true": round(1 - g.loc[yt == 1, k].mean(), 3) if (yt == 1).any() else np.nan,
                         "precision_vs_true": round(yt[g[k] == 1].mean(), 3) if g[k].any() else np.nan,
                         "FNR_vs_HMIS_label": round(1 - g.loc[g.y_high_risk_next3m == 1, k].mean(), 3)})
    pd.DataFrame(rows).to_csv(OUT / "h2_alerts_test.csv", index=False)

    # ---------------- 2. Ablation (core vs full) - run the real pipeline in a temporary copy
    with tempfile.TemporaryDirectory() as tmp:
        proj = Path(tmp) / "p"
        shutil.copytree(ROOT, proj, ignore=shutil.ignore_patterns("outputs", "uploaded_months", "__pycache__", ".venv"))
        subprocess.run([sys.executable, "bnk_pipeline.py", "--features", "core", "--n-boot", "200"], cwd=proj,
                       check=True, capture_output=True)
        core = pd.read_csv(proj / "outputs" / "test_metrics.csv")
    full = pd.read_csv(bp.OUT_DIR / "test_metrics.csv")
    nf, nc = len(bp.feature_list("full")), len(bp.feature_list("core"))
    abl = pd.concat([full.assign(feature_set=f"Full ({nf} features)"), core.assign(feature_set=f"Proposal core ({nc} features)")])
    abl[["feature_set", "model", "auc_roc", "auc_roc_ci_low", "auc_roc_ci_high", "weighted_f1", "brier"]].round(3) \
        .to_csv(OUT / "ablation_core_vs_full.csv", index=False)

    # ---------------- 3. Sensitivity of the label definition (fixed tuned hyper-parameters)
    specs = [("78th percentile (main)", 78, None), ("70th percentile", 70, None), ("85th percentile", 85, None),
             ("Equal severity weights", 78, {k: 1.0 for k in bp.SEVERITY}),
             ("Deaths weighted x5", 78, {**bp.SEVERITY, "neonatal_deaths": 5.0, "postneonatal_deaths": 5.0})]
    sens = []
    for lab, pct, sev in specs:
        F2, thr2 = bp.build_features(clean, census, label_percentile=pct, severity=sev)
        for name in ("Logistic Regression", "Random Forest", "XGBoost"):
            prm = json.loads(tm.loc[name, "params"])
            tr2, te2, _, p2, ptr = fit_predict(F2, feats, name, prm, train_end)
            y2, ytr = F2.loc[te2, "y_high_risk_next3m"].astype(int), F2.loc[tr2, "y_high_risk_next3m"].astype(int)
            tau = np.quantile(ptr, 1 - ytr.mean())
            sens.append({"label_definition": lab, "threshold_per_1000": thr2, "test_prevalence": round(y2.mean(), 3),
                         "model": name, "auc_roc": round(roc_auc_score(y2, p2), 3),
                         "weighted_f1": round(f1_score(y2, (p2 >= tau).astype(int), average="weighted"), 3)})
    pd.DataFrame(sens).to_csv(OUT / "label_sensitivity.csv", index=False)

    # ---------------- 4. Validity of features and of the HMIS label
    D = F.merge(gt, on=["ward_no", "period_bs"], how="inner", suffixes=("", "_gt")).sort_values(["ward_no", "t"])
    g = D.groupby("ward_no")
    D["true_default_3m"] = g.true_vaccine_default_propensity.transform(lambda s: s.rolling(3).mean())
    D["true_default_6m"] = g.true_vaccine_default_propensity.transform(lambda s: s.rolling(6).mean())
    D["true_lbw_3m"] = g.true_lbw_proportion.transform(lambda s: s.rolling(3).mean())
    pairs = [("maternal_attendance_decline_index", "true_anc_decline", "Maternal Attendance Decline Index"),
             ("lbw_proportion_3m", "true_lbw_3m", "LBW proportion (3 months)"),
             ("vaccine_default_rate", "true_default_3m", "Vaccine Default Rate (3 months)"),
             ("vaccine_default_rate_6m", "true_default_6m", "Vaccine Default Rate (6 months)"),
             ("dropout_penta1_penta3_6m", "true_default_6m", "Penta1-Penta3 dropout (6 months)"),
             ("lag_adverse_rate_3m", "latent_risk_index", "Recent adverse-event rate"),
             ("antigen_coverage_gap_penta3", "capture_penta1_kappa", "Penta3 coverage gap vs HMIS capture rate")]
    val = []
    for a, b, lab in pairs:
        d = D[[a, b, "ward_no"]].dropna()
        within = d.groupby("ward_no").apply(lambda x: x[a].corr(x[b])).mean()
        val.append({"feature": lab, "true_quantity": b, "r_overall": round(d[a].corr(d[b]), 3),
                    "r_within_ward": round(within, 3), "n": len(d)})
    pd.DataFrame(val).to_csv(OUT / "feature_validity.csv", index=False)
    L = D[D.y_high_risk_next3m.notna() & D.true_high_risk_next3m.notna()].copy()
    L["group"] = bp.evs_group(L.economic_vulnerability_score)
    lv = []
    for grp, gg in [("All wards", L)] + list(L.groupby("group")):
        yt, yo = gg.true_high_risk_next3m, gg.y_high_risk_next3m
        lv.append({"group": grp, "rows": len(gg), "true_prevalence": round(yt.mean(), 3),
                   "HMIS_label_prevalence": round(yo.mean(), 3), "agreement": round((yt == yo).mean(), 3),
                   "HMIS_label_sensitivity": round(yo[yt == 1].mean(), 3),
                   "HMIS_label_precision": round(yt[yo == 1].mean(), 3) if (yo == 1).any() else np.nan})
    pd.DataFrame(lv).to_csv(OUT / "label_validity.csv", index=False)

    # ---------------- 5. SHAP recovery by true channel
    chan = {"economic_vulnerability_score": "True: economic vulnerability",
            "population_density_per_sqkm": "Census proxy of vulnerability", "piped_water_access_pct": "Census proxy of vulnerability",
            "improved_sanitation_pct": "Census proxy of vulnerability", "income_band_low_pct": "Census proxy of vulnerability",
            "maternal_attendance_decline_index": "True: ANC decline", "anc4_to_anc1_ratio_6m": "Recording pattern (no true effect)",
            "lbw_proportion_monthly": "True: low birth weight", "lbw_proportion_3m": "True: low birth weight",
            "lbw_proportion_12m": "True: low birth weight", "vaccine_default_rate": "True: vaccine default",
            "vaccine_default_rate_6m": "True: vaccine default", "dropout_penta1_penta3_6m": "True: vaccine default",
            "mr1_completion_rate": "True: vaccine default",
            "antigen_coverage_gap_penta3": "Recording pattern (no true effect)", "antigen_coverage_gap_mr1": "Recording pattern (no true effect)",

            "month_sin": "True: seasonality", "month_cos": "True: seasonality", "is_winter": "True: seasonality",
            "is_monsoon": "True: seasonality", "lag_adverse_rate_3m": "Persistence of risk (recent outcomes)",
            "report_missing_12m": "Data quality"}
    sg = pd.read_csv(bp.OUT_DIR / "shap_global_importance.csv")
    sg["true_channel"] = sg.feature.map(chan)
    sg.to_csv(OUT / "shap_by_feature_with_channel.csv", index=False)
    (sg.groupby("true_channel").share.sum().sort_values(ascending=False).round(3).reset_index()
       .to_csv(OUT / "shap_recovery_by_channel.csv", index=False))

    # ---------------- 6. Alerts and the demo upload
    pr = pd.read_csv(bp.OUT_DIR / "predictions.csv")
    rec = pr[pr.t >= (train_end + 1) * 12]
    rule_counts = pd.Series("; ".join(rec.indicator_alerts.fillna("")).split("; ")).replace("", np.nan).dropna().value_counts()
    al = pd.DataFrame({"measure": ["ward-months (test years)", "with >= 1 alert", "share with alert",
                                   "share with alert among model-Low", "share with alert among model-High"],
                       "value": [len(rec), int((rec.n_alerts > 0).sum()), round((rec.n_alerts > 0).mean(), 3),
                                 round((rec[rec.risk_tier == "Low"].n_alerts > 0).mean(), 3),
                                 round((rec[rec.risk_tier == "High"].n_alerts > 0).mean(), 3)]})
    al.to_csv(OUT / "alert_summary.csv", index=False)
    rule_counts.rename("count").to_csv(OUT / "alert_rule_counts.csv")
    b = joblib.load(bp.BUNDLE_FILE)
    demo = bp.score_new_data([bp.read_csv_any(f) for f in sorted((bp.DATA_DIR / "demo_uploads").glob("*.csv"))], b)
    demo["predictions"][["period_bs", "ward_no", "risk_probability", "risk_tier", "status", "indicator_alerts",
                         "top_driver", "reasons_en", "reasons_np", "actions", "actions_np"]].to_csv(OUT / "demo_upload_predictions.csv", index=False)
    pd.DataFrame([demo["checks"]]).to_csv(OUT / "demo_upload_checks.csv", index=False)
    print(f"Thesis analyses written to {OUT}")


if __name__ == "__main__":
    main()
