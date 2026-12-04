#!/usr/bin/env python3
"""
thesis_figures.py - all figures used in the thesis (PNG, 200 dpi) -> outputs/thesis/figures/
Run after bnk_pipeline.py, tools/multi_seed_check.py and tools/thesis_analysis.py.
Diagrams use Graphviz ('dot' must be installed); charts use matplotlib.
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bnk_pipeline as bp  # noqa: E402

T = bp.OUT_DIR / "thesis"
FIG = T / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAVY, RED, ORANGE, GREEN, GREY, BLUE = "#1F3A5F", "#C0392B", "#E67E22", "#27AE60", "#8C8C8C", "#2E86C1"
MODEL_COL = {"Random baseline": GREY, "Logistic Regression": BLUE, "Random Forest": GREEN, "XGBoost": RED}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 200, "savefig.dpi": 200})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


class Skip(Exception):
    """A figure could not be drawn because something it needs is missing (not a bug)."""


def dot(name, src):
    import shutil
    if shutil.which("dot") is None:
        raise Skip("Graphviz is not installed (only needed for the 3 box-and-arrow diagrams; "
                   "the thesis already contains them). Install from https://graphviz.org/download/ to redraw them.")
    p = FIG / f"{name}.dot"
    p.write_text(src, encoding="utf-8")
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(p), "-o", str(FIG / f"{name}.png")], check=True)
    p.unlink()


# ------------------------------------------------------------------ diagrams
def diagrams():
    dot("system_diagram", r'''digraph G { rankdir=TB; nodesep=0.3; ranksep=0.45; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, fillcolor="#EEF3F8", color="#1F3A5F", width=2.2];
      edge [color="#1F3A5F", fontname="Helvetica", fontsize=10];
      subgraph cluster_src { label="Data sources"; style="rounded,dashed"; color="#8C8C8C"; fontname="Helvetica-Bold"; fontsize=12;
        hmis [label="Monthly ward HMIS exports\n(13 wards)"]; census [label="Ward census proxies\n(CBS 2021)"];
        syn [label="Synthetic data generator\n(review decks + literature)", fillcolor="#FDEBD0"]; }
      subgraph cluster_sys { label="Decision-support system (local municipal server, works offline)"; style="rounded"; color="#1F3A5F"; fontname="Helvetica-Bold"; fontsize=12;
        clean [label="1  Clean & repair data"]; feat [label="2  Features &\n3-month risk target"]; model [label="3  Models\n(LR, RF, XGBoost)"];
        shap [label="4  SHAP explanations\n+ indicator alerts"]; dash [label="5  Streamlit dashboard\n(English and Nepali)", fillcolor="#D5F5E3"];
        {rank=same; clean; feat; model;} {rank=same; shap; dash;} }
      users [label="Municipal health officers,\nward chairs, FCHV supervisors", shape=ellipse, fillcolor="#FADBD8"];
      act [label="Weekly FCHV outreach\nand follow-up visits", shape=ellipse, fillcolor="#FADBD8"];
      hmis -> clean; census -> feat; syn -> clean [style=dashed, label=" until real data"];
      clean -> feat -> model; model -> shap -> dash; dash -> users [label=" risk map, reasons,\n actions, alerts"]; users -> act;
      act -> hmis [style=dashed, constraint=false, label=" next month's reports"]; users -> dash [style=dotted, label=" upload month"]; }''')
    dot("architecture", r'''digraph A { rankdir=TB; nodesep=0.35; ranksep=0.4; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, fillcolor="#EEF3F8", color="#1F3A5F"];
      edge [color="#555555", arrowsize=0.7];
      subgraph cluster_d { label="Data layer  (data/)"; fontname="Helvetica-Bold"; style=rounded; color="#8C8C8C";
        raw [label="raw_hmis_by_ward/\nWard_01..13_raw_hmis.csv"]; cen [label="ward_census_proxies.csv"]; up [label="uploaded_months/\n(saved uploads)"]; gt [label="synthetic_validation/\nground_truth.csv", fillcolor="#FDEBD0"]; }
      subgraph cluster_p { label="Processing layer  (bnk_pipeline.py)"; fontname="Helvetica-Bold"; style=rounded; color="#1F3A5F";
        load [label="load_raw / validate_upload"]; cl [label="clean_hmis\n(digits, duplicates, outliers,\nmissing reports, denominators)"];
        bf [label="build_features\n(VDR, MADI, LBW, EVS, coverage gap,\nseason, recent outcomes, target)"];
        cv [label="tune_and_cv + split_masks\n(expanding-window CV, purging)"]; ev [label="score, block_bootstrap,\nfairness_tables"];
        pe [label="predict_and_explain\n(TreeSHAP drivers, EN/NE text,\nalerts, traffic-light status)"]; }
      subgraph cluster_o { label="Output layer  (outputs/)"; fontname="Helvetica-Bold"; style=rounded; color="#8C8C8C";
        bun [label="model_bundle.joblib"]; pr [label="predictions.csv\nshap_values.csv"]; met [label="test_metrics, h1_comparison,\nrq1 / rq2 tables, figures"]; }
      subgraph cluster_u { label="Presentation layer  (dashboard.py)"; fontname="Helvetica-Bold"; style=rounded; color="#27AE60";
        t1 [label="Ward risk map\n& ranking", fillcolor="#D5F5E3"]; t2 [label="Ward explanation", fillcolor="#D5F5E3"]; t3 [label="Upload month", fillcolor="#D5F5E3"];
        t4 [label="Performance &\nfairness", fillcolor="#D5F5E3"]; t5 [label="Decision log (H2)", fillcolor="#D5F5E3"]; }
      raw -> load; up -> load; load -> cl -> bf; cen -> bf; bf -> cv -> ev; cv -> bun; bun -> pe; bf -> pe; pe -> pr; ev -> met; gt -> ev [style=dashed];
      pr -> t1; pr -> t2; met -> t4; t3 -> load [style=dashed, label=" new month", fontsize=9]; bun -> t3 [style=dotted]; t5 -> met [style=invis]; }''')
    dot("generator_layers", r'''digraph L { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#1F3A5F"];
      edge [color="#555555"];
      lit [label="Literature review\n(structure, effect sizes,\ndata-quality patterns)", fillcolor="#EEF3F8"];
      scope [label="Infant scope check\n(every column: infants 0-11 m\nor the infant cohort)", fillcolor="#D6EAF8"];
      deck [label="Review decks FY 2080/81-82/83\n(real totals, coverage,\nMSS, FCHVs)", fillcolor="#EEF3F8"];
      ass [label="Stated assumptions\n(51 of 83 parameters)", fillcolor="#F2F2F2"];
      L1 [label="Layer 1  TRUE process\nlatent ward-month risk ->\nbirths, doses, ANC, illness, deaths", fillcolor="#D5F5E3"];
      L2 [label="Layer 2  OBSERVATION\nHMIS capture solved per ward-year\nto reproduce deck totals", fillcolor="#FDEBD0"];
      L3 [label="Layer 3  CORRUPTION\nmissing reports, outliers, Nepali\ndigits, duplicates, denominator error", fillcolor="#FADBD8"];
      out [label="13 ward HMIS files\n+ census proxies", fillcolor="#EEF3F8"]; gtt [label="Answer key\n(ground_truth.csv)", fillcolor="#FDEBD0"];
      lit -> L1; ass -> L1; lit -> L2; deck -> L2 [label="calibration\ntargets", fontsize=9]; lit -> L3; L1 -> L2 -> L3 -> out; L1 -> gtt [style=dashed]; scope -> out [style=dotted]; }''')


def sprint_cycle():
    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.55, 1.6); ax.set_aspect("equal"); ax.axis("off")
    stages = [("Plan", "pick sprint goal from\nobjectives & risk register"), ("Build", "code + unit checks\n(Git commit per task)"),
              ("Test", "smoke test, metrics,\nvalidity vs ground truth"), ("Review", "supervisor check-in;\nmunicipal feedback"),
              ("Reflect", "diary entry (Gibbs);\nupdate plan & risks")]
    cols = [NAVY, BLUE, GREEN, ORANGE, RED]
    for i, ((s, d), c) in enumerate(zip(stages, cols)):
        ang = np.pi / 2 - i * 2 * np.pi / len(stages)
        x, y = np.cos(ang), np.sin(ang)
        ax.add_patch(plt.Circle((x, y), 0.36, color=c, alpha=0.93))
        ax.text(x, y + 0.07, s, ha="center", va="center", color="white", fontsize=12, fontweight="bold")
        ax.text(x, y - 0.12, d, ha="center", va="center", color="white", fontsize=6.6)
        a2 = ang - 2 * np.pi / len(stages)
        ax.annotate("", xy=(0.62 * np.cos(a2 + 0.42) * 1.25, 0.62 * np.sin(a2 + 0.42) * 1.25),
                    xytext=(0.62 * np.cos(ang - 0.42) * 1.25, 0.62 * np.sin(ang - 0.42) * 1.25),
                    arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.4, connectionstyle="arc3,rad=-0.25"))
    ax.text(0, 0.05, "2-week\nsprint", ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY)
    ax.text(0, -0.28, "8 sprints, 16 weeks", ha="center", va="center", fontsize=8.5, color="#333333")
    ax.text(0, -1.5, "Agile work cycle used for every sprint (S1-S8)", ha="center", fontsize=9, style="italic", color="#333333")
    save(fig, "sprint_cycle.png")


def gantt():
    plan = [("Literature review", 1, 2), ("HMIS data request & access", 1, 2), ("EDA & cleaning (real data)", 3, 4),
            ("Feature engineering", 5, 6), ("Model training & time-series CV", 7, 8), ("SHAP integration", 9, 10),
            ("Streamlit dashboard", 11, 12), ("Stakeholder evaluation (H2 user study)", 13, 14), ("Writing & submission", 15, 16)]
    actual = [("Literature review", 1, 3), ("HMIS data request & access", 1, 6), ("Synthetic data generator (new)", 5, 8),
              ("EDA & cleaning (real data)", 8, 9), ("Feature engineering", 8, 9), ("Model training & time-series CV", 9, 10),
              ("SHAP integration", 10, 11), ("Indicator alerts (new)", 11, 11), ("Streamlit dashboard", 11, 13),
              ("Stakeholder evaluation (H2 user study)", 13, 13), ("Robustness & sensitivity (new)", 13, 14),
              ("Infant-scope correction & re-analysis (new)", 15, 16), ("Writing & submission", 12, 16)]
    tasks = []
    for t in [p[0] for p in plan] + [a[0] for a in actual]:
        if t not in tasks:
            tasks.append(t)
    order = ["Literature review", "HMIS data request & access", "Synthetic data generator (new)", "EDA & cleaning (real data)",
             "Feature engineering", "Model training & time-series CV", "SHAP integration", "Indicator alerts (new)",
             "Streamlit dashboard", "Stakeholder evaluation (H2 user study)", "Robustness & sensitivity (new)",
             "Infant-scope correction & re-analysis (new)", "Writing & submission"]
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    for i, t in enumerate(order):
        y = len(order) - i
        for name, s, e in plan:
            if name == t:
                ax.barh(y + 0.18, e - s + 1, left=s - 0.5, height=0.32, color="#AEB6BF", edgecolor="white")
        for name, s, e in actual:
            if name == t:
                c = ORANGE if "(new)" in name else (RED if "H2" in name or "access" in name else NAVY)
                ax.barh(y - 0.18, e - s + 1, left=s - 0.5, height=0.32, color=c, edgecolor="white")
    ax.set_yticks(range(len(order), 0, -1)); ax.set_yticklabels(order, fontsize=8.5)
    ax.set_xticks(range(1, 17)); ax.set_xlim(0.4, 16.6); ax.set_xlabel("Project week")
    for s in range(0, 17, 2):
        ax.axvline(s + 0.5, color="#E5E5E5", lw=0.6, zorder=0)
    for k in range(8):
        ax.text(2 * k + 1.5, len(order) + 0.85, f"S{k + 1}", ha="center", fontsize=8, color="#555555")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#AEB6BF", label="Planned (proposal)"), Patch(color=NAVY, label="Actual"),
                       Patch(color=ORANGE, label="Actual - added task"), Patch(color=RED, label="Actual - blocked / replaced")],
              loc="lower left", fontsize=7.5, frameon=False, ncol=2)
    ax.set_title("Planned versus actual schedule (2-week sprints S1-S8)")
    save(fig, "gantt_plan_vs_actual.png")


def validation_scheme():
    fig, ax = plt.subplots(figsize=(9, 2.9))
    years = [f"{y}/{(y + 1) % 100:02d}" for y in range(2070, 2083)]
    for i, y in enumerate(years):
        ax.text(i + 0.5, 6.35, y, ha="center", fontsize=7, rotation=0)
    for k, vfy in enumerate(range(5, 10)):
        row = 5 - k
        ax.barh(row, vfy - 0.25, left=0, height=0.6, color=BLUE, alpha=.85)
        ax.barh(row, 0.25, left=vfy - 0.25, height=0.6, color="#D5D8DC")
        ax.barh(row, 1, left=vfy, height=0.6, color=ORANGE)
        ax.text(-0.15, row, f"CV fold {k + 1}", ha="right", va="center", fontsize=8)
    ax.barh(0, 9.75, left=0, height=0.6, color=NAVY); ax.barh(0, 0.25, left=9.75, height=0.6, color="#D5D8DC")
    ax.barh(0, 3, left=10, height=0.6, color=RED); ax.text(-0.15, 0, "Final test", ha="right", va="center", fontsize=8, fontweight="bold")
    ax.set_xlim(-1.6, 13.2); ax.set_ylim(-0.7, 6.8); ax.axis("off")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="CV training"), Patch(color=ORANGE, label="CV validation year"),
                       Patch(color="#D5D8DC", label="Purged 3-month gap"), Patch(color=NAVY, label="Final training (FY 2070/71-2079/80)"),
                       Patch(color=RED, label="Hold-out test (FY 2080/81-2082/83)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5, fontsize=7, frameon=False)
    save(fig, "validation_scheme.png")


# ------------------------------------------------------------------ data figures
def calibration_scatter():
    c = pd.read_csv(bp.DATA_DIR / "synthetic_validation" / "calibration_check.csv")
    c = c[(c.deck_value > 0) & (c.synthetic_value > 0)]
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for unit, g in c.groupby("unit"):
        ax.scatter(g.deck_value, g.synthetic_value, s=22, alpha=.8, label=unit.replace(" (all wards)", ""),
                   color=NAVY if unit.startswith("Muni") else None)
    lim = [1, c[["deck_value", "synthetic_value"]].max().max() * 1.5]
    ax.plot(lim, lim, color="black", lw=.8); ax.fill_between(lim, [l * .8 for l in lim], [l * 1.2 for l in lim], color="#BBBBBB", alpha=.3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Real value in review deck (count, log scale)")
    ax.set_ylabel("Synthetic value (count, log scale)"); ax.legend(fontsize=7, frameon=False)
    err = (c.synthetic_value - c.deck_value).abs() / c.deck_value
    ax.set_title(f"Synthetic vs real deck values ({len(c)} cells)\nmedian error {err.median():.1%}; grey band = +/-20%")
    save(fig, "calibration_vs_decks.png")


def data_quality():
    q = pd.read_csv(bp.OUT_DIR / "data_quality_report.csv")
    tot = q[q.ward_no.astype(str) == "TOTAL"].iloc[0]
    items = [("Duplicate reports removed", "duplicates_removed"), ("Nepali-digit cells converted", "nepali_digit_cells_fixed"),
             ("Outliers removed", "outliers_removed"), ("Missing monthly reports", "missing_reports"),
             ("Denominator values repaired", "denominator_values_repaired"), ("Cells imputed (past-only)", "cells_imputed")]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    vals = [int(tot[k]) for _, k in items]
    ax.barh([a for a, _ in items], vals, color=[NAVY, NAVY, RED, ORANGE, ORANGE, GREY])
    for i, v in enumerate(vals):
        ax.text(v * 1.08 if v > 0 else 1, i, f"{v:,}", va="center", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("Count (log scale)"); ax.set_title("Problems found and repaired by the cleaning stage (2,038 raw rows)")
    save(fig, "data_quality.png")


# ------------------------------------------------------------------ model figures
def refit():
    clean, _ = bp.clean_hmis(bp.load_raw(include_uploads=False))
    F, _ = bp.build_features(clean, bp.load_census())
    tm = pd.read_csv(bp.OUT_DIR / "test_metrics.csv").set_index("model")
    te_end = bp.resolve_train_end(clean)
    tr, te = bp.split_masks(F, te_end)
    feats = bp.feature_list("full")
    probs = {}
    for name in tm.index:
        m = bp.make_model(name, json.loads(tm.loc[name, "params"]))
        m.fit(F.loc[tr, feats].astype(float), F.loc[tr, "y_high_risk_next3m"].astype(int))
        probs[name] = bp.predict_proba(m, F.loc[te, feats])
    return F.loc[te, "y_high_risk_next3m"].astype(int).values, probs, tm


def roc_and_calibration():
    from sklearn.metrics import roc_curve
    y, probs, tm = refit()
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    for n, p in probs.items():
        f, t, _ = roc_curve(y, p)
        ax.plot(f, t, color=MODEL_COL[n], lw=1.8, label=f"{n} (AUC {tm.loc[n, 'auc_roc']:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="black", lw=.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("ROC curves, hold-out test (429 ward-months)")
    save(fig, "roc_curves.png")
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    bins = np.linspace(0, 1, 11)
    for n in ["Logistic Regression", "Random Forest", "XGBoost"]:
        b = np.clip(np.digitize(probs[n], bins) - 1, 0, 9)
        mp = [probs[n][b == k].mean() for k in range(10) if (b == k).sum() >= 5]
        ob = [y[b == k].mean() for k in range(10) if (b == k).sum() >= 5]
        ax.plot(mp, ob, "o-", color=MODEL_COL[n], label=f"{n} (Brier {tm.loc[n, 'brier']:.3f})", ms=4)
    ax.plot([0, 1], [0, 1], ":", color="black", lw=.8); ax.set_xlim(0, .8); ax.set_ylim(0, .8)
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed high-risk rate"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("Calibration on the hold-out test")
    save(fig, "calibration_curve.png")


def h1_forest():
    h = pd.read_csv(bp.OUT_DIR / "h1_comparison.csv")
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    labs = [f"{r.comparison}  [{r.metric}]" for r in h.itertuples()]
    for i, r in enumerate(h.itertuples()):
        c = GREEN if r.ci95_low > 0 else (RED if r.ci95_high < 0 else GREY)
        ax.plot([r.ci95_low, r.ci95_high], [i, i], color=c, lw=2.2); ax.plot(r.mean_difference, i, "o", color=c)
    ax.axvline(0, color="black", lw=.8); ax.axvline(.05, color=ORANGE, lw=.8, ls="--")
    ax.text(.055, 1.5, "H1 target +0.05", color=ORANGE, fontsize=7.5, va="center")
    ax.set_yticks(range(len(h))); ax.set_yticklabels(labs, fontsize=7.8); ax.invert_yaxis()
    ax.set_xlabel("Difference: XGBoost minus comparator (95% bootstrap CI)")
    ax.set_title("H1: XGBoost against each comparator")
    save(fig, "h1_forest.png")


def need(path, how):
    if not Path(path).exists():
        raise Skip(f"{Path(path).name} not found - run first: {how}")
    return path


def multi_seed():
    ms = pd.read_csv(need(bp.OUT_DIR / "multi_seed_robustness.csv", "python tools/multi_seed_check.py"))
    order = ["Random baseline", "Logistic Regression", "Random Forest", "XGBoost"]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for i, m in enumerate(order):
        g = ms[ms.model == m]
        ax.scatter(np.full(len(g), i) + np.linspace(-.12, .12, len(g)), g.auc_roc, color=MODEL_COL[m], s=30, zorder=3)
        ax.plot([i - .25, i + .25], [g.auc_roc.mean()] * 2, color="black", lw=2)
        ax.text(i + .3, g.auc_roc.mean(), f"{g.auc_roc.mean():.3f} +/- {g.auc_roc.std():.3f}", va="center", fontsize=7.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(order, fontsize=8.5); ax.set_ylabel("Test AUC-ROC"); ax.set_xlim(-.5, 4.1)
    ax.set_title("Robustness across five synthetic datasets (seeds 2083, 7, 11, 23, 42)")
    save(fig, "multi_seed_auc.png")


def label_sensitivity():
    s = pd.read_csv(need(T / "label_sensitivity.csv", "python tools/thesis_analysis.py"))
    specs = list(dict.fromkeys(s.label_definition))
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    w = .26
    for k, m in enumerate(["Logistic Regression", "Random Forest", "XGBoost"]):
        v = [s[(s.label_definition == sp) & (s.model == m)].auc_roc.iat[0] for sp in specs]
        ax.bar(np.arange(len(specs)) + (k - 1) * w, v, w, color=MODEL_COL[m], label=m)
    ax.set_xticks(range(len(specs))); ax.set_xticklabels([sp.replace(" (main)", "\n(main)") for sp in specs], fontsize=8)
    ax.set_ylim(.5, .9); ax.set_ylabel("Test AUC-ROC"); ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper left")
    ax.set_title("Sensitivity of results to the label definition")
    save(fig, "label_sensitivity.png")


def rq1_figures():
    ms = pd.read_csv(need(bp.OUT_DIR / "multi_seed_robustness.csv", "python tools/multi_seed_check.py"))
    x = ms[ms.model == "XGBoost"].filter(like="rq1_share")
    names = {"rq1_share_context": "Context (season &\nrecent history)", "rq1_share_vaccination": "Vaccination",
             "rq1_share_economic_vulnerability": "Economic\nvulnerability", "rq1_share_maternal_care": "Maternal care",
             "rq1_share_birth_weight": "Birth weight"}
    mean = x.mean().sort_values(); err = [mean - x.min()[mean.index], x.max()[mean.index] - mean]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.barh([names[c] for c in mean.index], 100 * mean, xerr=100 * np.array(err), color=NAVY, capsize=3)
    mx = x.max()[mean.index]
    for i, (v, top) in enumerate(zip(mean, mx)):
        ax.text(100 * top + 1.0, i, f"{100 * v:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, 100 * x.max().max() + 7)
    ax.set_xlabel("Share of total mean |SHAP| (%), mean and range over 5 datasets")
    ax.set_title("RQ1: contribution of each variable category (XGBoost)")
    save(fig, "rq1_category_share.png")
    sg = pd.read_csv(need(T / "shap_by_feature_with_channel.csv", "python tools/thesis_analysis.py")).head(15).iloc[::-1]
    col = [RED if str(c).startswith("Recording") else (GREY if not str(c).startswith("True") else NAVY) for c in sg.true_channel]
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    ax.barh(sg.feature, sg.mean_abs_shap, color=col)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=NAVY, label="Feature of a true driver"), Patch(color=GREY, label="Proxy / persistence / data quality"),
                       Patch(color=RED, label="Recording pattern - no true effect")], fontsize=7.5, frameon=False, loc="lower right")
    ax.set_xlabel("Mean |SHAP value| (log-odds), test set"); ax.set_title("Top 15 XGBoost features by SHAP importance")
    save(fig, "shap_top15.png")
    ch = pd.read_csv(need(T / "shap_recovery_by_channel.csv", "python tools/thesis_analysis.py")).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    cc = [RED if c.startswith("Recording") else (NAVY if c.startswith("True") else GREY) for c in ch.true_channel]
    ax.barh(ch.true_channel, 100 * ch.share, color=cc)
    for i, v in enumerate(ch.share):
        ax.text(100 * v + .4, i, f"{100 * v:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Share of total mean |SHAP| (%)"); ax.set_title("Where SHAP credit went, by true data-generating channel")
    save(fig, "shap_recovery.png")


def validity_figures():
    v = pd.read_csv(need(T / "feature_validity.csv", "python tools/thesis_analysis.py"))
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    y = np.arange(len(v))[::-1]
    ax.barh(y + .18, v.r_overall, .34, color=NAVY, label="Overall r")
    ax.barh(y - .18, v.r_within_ward, .34, color=ORANGE, label="Mean within-ward r")
    ax.set_yticks(y); ax.set_yticklabels(v.feature, fontsize=8); ax.axvline(0, color="black", lw=.7)
    ax.set_xlabel("Correlation with the true quantity (ground truth)")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
    ax.set_title("Do the engineered features measure what they claim?")
    save(fig, "feature_validity.png")
    lv = pd.read_csv(need(T / "label_validity.csv", "python tools/thesis_analysis.py"))
    lv = lv.set_index("group").loc[["Low vulnerability", "Mid vulnerability", "High vulnerability"]]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    xx = np.arange(3)
    ax.bar(xx - .18, 100 * lv.true_prevalence, .34, color=NAVY, label="True high-risk share")
    ax.bar(xx + .18, 100 * lv.HMIS_label_prevalence, .34, color=ORANGE, label="HMIS-observed label share")
    for i in range(3):
        ax.text(i - .18, 100 * lv.true_prevalence.iat[i] + 1, f"{100 * lv.true_prevalence.iat[i]:.1f}", ha="center", fontsize=8)
        ax.text(i + .18, 100 * lv.HMIS_label_prevalence.iat[i] + 1, f"{100 * lv.HMIS_label_prevalence.iat[i]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(lv.index); ax.set_ylabel("% of ward-months"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("HMIS-observed label vs true label by economic vulnerability")
    save(fig, "label_bias.png")


def h2_figure():
    h = pd.read_csv(need(T / "h2_alerts_test.csv", "python tools/thesis_analysis.py"))
    groups = ["Low vulnerability", "Mid vulnerability", "High vulnerability", "All wards"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, col, title in ((axs[0], "FNR_vs_true", "False-negative rate vs TRUE label"), (axs[1], "flag_rate", "Share of ward-months flagged")):
        for k, (d, c) in enumerate((("Risk score only", GREY), ("Risk score + indicator alerts", NAVY))):
            v = [h[(h.group == g) & (h.design == d)][col].iat[0] for g in groups]
            ax.bar(np.arange(4) + (k - .5) * .36, 100 * np.array(v), .36, color=c, label=d)
            for i, val in enumerate(v):
                ax.text(i + (k - .5) * .36, 100 * val + 1.5, f"{100 * val:.0f}", ha="center", fontsize=7.5)
        ax.set_xticks(range(4)); ax.set_xticklabels([g.replace(" vulnerability", "\nvulnerability") for g in groups], fontsize=8)
        ax.set_ylabel("%"); ax.set_title(title)
    axs[1].axhline(35, color=ORANGE, ls="--", lw=.9); axs[1].text(-.4, 36.5, "H2 cap 35%", color=ORANGE, fontsize=7.5)
    axs[0].legend(fontsize=7.5, frameon=False, loc="upper right")
    save(fig, "h2_alerts.png")


# ------------------------------------------------------------------ dashboard renderings
def dashboard_renderings():
    d = pd.read_csv(need(T / "demo_upload_predictions.csv", "python tools/thesis_analysis.py"))
    cur = d[d.period_bs == "2083-05"].copy()
    pos = {1: (0, 3), 2: (1, 3), 3: (2, 3), 13: (3, 3), 4: (0, 2), 5: (1, 2), 6: (2, 2), 7: (3, 2), 8: (0, 1), 9: (1, 1),
           10: (2, 1), 11: (3, 1), 12: (1.5, 0)}
    colors = {"red": RED, "amber": ORANGE, "green": GREEN}
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for r in cur.itertuples():
        x, y = pos[int(r.ward_no)]
        ax.add_patch(FancyBboxPatch((x - .42, y - .42), .84, .84, boxstyle="round,pad=0.02", color=colors[r.status]))
        ax.text(x, y + .12, f"W{int(r.ward_no)}", ha="center", color="white", fontsize=13, fontweight="bold")
        warn = " !" if isinstance(r.indicator_alerts, str) and r.indicator_alerts else ""
        ax.text(x, y - .17, f"{r.risk_probability:.0%}{warn}", ha="center", color="white", fontsize=10)
    ax.set_xlim(-.6, 3.6); ax.set_ylim(-.6, 3.6); ax.set_aspect("equal"); ax.axis("off")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=RED, label="Red - act this month (High)"), Patch(color=ORANGE, label="Amber - check closely (Medium or alert)"),
                       Patch(color=GREEN, label="Green - routine")], loc="upper center", bbox_to_anchor=(.5, 0), ncol=1, fontsize=8, frameon=False)
    ax.set_title("Ward risk map, Bhadra 2083 (uploaded demo month)\n'!' = indicator alert; schematic layout, not to scale", fontsize=10)
    save(fig, "dashboard_risk_map.png")
    # explanation card (English) for Ward 9 - height fitted to its content
    import textwrap
    r = d[(d.ward_no == 9) & (d.period_bs == "2083-05")].iloc[0]
    reasons = [x for x in str(r.reasons_en).split(" || ") if x]
    acts = [x for x in str(r.actions).split(" || ") if x][:3]
    lines = [("title", f"Ward 9 - Mahankal Health Post   |   risk {r.risk_probability:.0%} (model: {r.risk_tier})   |   status: {str(r.status).upper()}"),
             ("alert", "Indicator alert: " + str(r.indicator_alerts)), ("head", "Why this ward?")]
    for x in reasons:
        lines += [("text", ("- " if k == 0 else "  ") + ln) for k, ln in enumerate(textwrap.wrap(x, 110))]
    lines.append(("head", "What to do (priority order)"))
    for n, x in enumerate(acts, 1):
        lines += [("text", (f"{n}. " if k == 0 else "    ") + ln) for k, ln in enumerate(textwrap.wrap(x, 110))]
    h = 0.42 * len(lines) + 0.5
    fig, ax = plt.subplots(figsize=(8.2, h)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, len(lines) + 1)
    ax.add_patch(FancyBboxPatch((0, 0.2), 1, len(lines) + 0.6, boxstyle="round,pad=0.01", color="#FEF5E7"))
    style = {"title": dict(fontsize=10, fontweight="bold", color=NAVY), "alert": dict(fontsize=9, fontweight="bold", color=RED),
             "head": dict(fontsize=9.5, fontweight="bold"), "text": dict(fontsize=8.3)}
    for k, (kind, txt) in enumerate(lines):
        ax.text(0.02 if kind != "text" else 0.035, len(lines) - k, txt, va="center", **style[kind])
    save(fig, "dashboard_explanation_card.png")


def beeswarm_copy():
    src = bp.FIG_DIR / "shap_summary_beeswarm.png"
    if not src.exists():
        raise Skip("SHAP beeswarm needs the optional 'shap' package: python -m pip install -r requirements-optional.txt, "
                   "then run python bnk_pipeline.py again")
    (FIG / "shap_beeswarm.png").write_bytes(src.read_bytes())


if __name__ == "__main__":
    if not (bp.OUT_DIR / "test_metrics.csv").exists():
        sys.exit("No results yet. Run first:  python bnk_pipeline.py   (or simply:  python run_all.py)")
    steps = [diagrams, sprint_cycle, gantt, validation_scheme, calibration_scatter, data_quality,
             roc_and_calibration, h1_forest, multi_seed, label_sensitivity, rq1_figures, validity_figures,
             h2_figure, dashboard_renderings, beeswarm_copy]
    skipped = []
    for step in steps:
        try:
            step()
        except Skip as e:
            skipped.append((step.__name__, str(e)))
            plt.close("all")
    print(f"figures written to {FIG}: {len(list(FIG.glob('*.png')))}")
    for name, why in skipped:
        print(f"  skipped {name}: {why}")
