#!/usr/bin/env python3
"""
multi_seed_check.py - robustness of the results across several synthetic datasets.

One synthetic dataset is ONE random realisation. Model rankings can change between realisations,
so report results over several seeds (mean +/- SD), as simulation studies do (ADEMP, Morris et al. 2019).

For each seed this script: copies the project to a temporary folder, generates a new synthetic
dataset with make_synthetic_data.py, runs bnk_pipeline.py, and collects the test metrics.
Your real project folder is never modified.

Put this file and make_synthetic_data.py in the project's tools/ folder, then run from the project folder:
    python tools/multi_seed_check.py                       # seeds 2083 7 11 23 42  (~3 minutes)
    python tools/multi_seed_check.py --seeds 1 2 3 4 5 6 7 8 9 10
Result: outputs/multi_seed_robustness.csv and outputs/multi_seed_summary.txt
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

def _find_project() -> Path:
    """The project folder is the first folder (this file's folder or a parent) that holds bnk_pipeline.py."""
    here = Path(__file__).resolve().parent
    for cand in [here, *here.parents, Path.cwd(), *Path.cwd().parents]:
        if (cand / "bnk_pipeline.py").exists():
            return cand
    sys.exit("Cannot find the project folder (the one that contains bnk_pipeline.py).\n"
             "Put this file in the project's tools/ folder, then run from the project folder:\n"
             "    python tools/multi_seed_check.py")


ROOT = _find_project()
GENERATOR = ROOT / "tools" / "make_synthetic_data.py"


def run_seed(seed: int, n_boot: int) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        proj = Path(tmp) / "proj"
        shutil.copytree(ROOT, proj, ignore=shutil.ignore_patterns(
            "outputs", "uploaded_months", ".venv", "__pycache__", "*.pyc", ".git"))
        shutil.rmtree(proj / "data" / "raw_hmis_by_ward", ignore_errors=True)
        subprocess.run([sys.executable, str(GENERATOR), "--out", str(proj / "data"), "--seed", str(seed)],
                       check=True, capture_output=True, text=True)
        r = subprocess.run([sys.executable, "bnk_pipeline.py", "--n-boot", str(n_boot)], cwd=proj,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"pipeline failed for seed {seed}:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
        m = pd.read_csv(proj / "outputs" / "test_metrics.csv")
        cat = pd.read_csv(proj / "outputs" / "rq1_category_shap_share.csv")
        m["seed"] = seed
        for _, c in cat.iterrows():
            m[f"rq1_share_{c.category.split(' (')[0].lower().replace(' ', '_')}"] = c.share_of_total_shap
        return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[2083, 7, 11, 23, 42])
    ap.add_argument("--n-boot", type=int, default=50, help="bootstrap reps per run (CIs not needed here)")
    a = ap.parse_args()
    if not GENERATOR.exists():
        sys.exit(f"make_synthetic_data.py must be in the project's tools/ folder (looked for {GENERATOR})")
    rows = []
    for s in a.seeds:
        print(f"seed {s} ...", flush=True)
        rows.append(run_seed(s, a.n_boot))
    df = pd.concat(rows, ignore_index=True)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "multi_seed_robustness.csv", index=False)
    summ = df.groupby("model")[["auc_roc", "weighted_f1", "brier"]].agg(["mean", "std", "min", "max"]).round(3)
    piv = df.pivot(index="seed", columns="model", values="auc_roc")
    lines = [f"ROBUSTNESS ACROSS {len(a.seeds)} SYNTHETIC DATASETS (seeds {', '.join(map(str, a.seeds))})", "",
             summ.to_string(), "",
             f"XGBoost AUC > Logistic Regression AUC in {(piv['XGBoost'] > piv['Logistic Regression']).sum()} of {len(piv)} datasets",
             f"XGBoost AUC > Random Forest AUC in {(piv['XGBoost'] > piv['Random Forest']).sum()} of {len(piv)} datasets",
             f"Best model by AUC per dataset: {piv.drop(columns='Random baseline').idxmax(axis=1).value_counts().to_dict()}", "",
             "RQ1 category SHAP shares (XGBoost), mean over datasets:",
             df[df.model == "XGBoost"].filter(like="rq1_share").mean().round(3).to_string()]
    (out / "multi_seed_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
