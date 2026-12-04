#!/usr/bin/env python3
"""
run_all.py - run the whole project with ONE command, in the right order.

    python run_all.py              # check setup, run the pipeline, test the dashboard (about 1-2 minutes)
    python run_all.py --full       # also: 5-dataset robustness, thesis analyses, thesis figures and the
                                   #       new-month acceptance test (about 5-10 minutes)
    python run_all.py --dashboard  # finish by opening the dashboard in your browser
    python run_all.py --quick      # faster (fewer bootstrap resamples) - for trying things out

Run it from the project folder (the folder that contains this file). If anything goes wrong it stops,
says which step failed, and tells you how to fix it.
"""
import argparse
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MIN_PY = (3, 10)
PACKAGES = [("numpy", "numpy"), ("pandas", "pandas"), ("sklearn", "scikit-learn"), ("xgboost", "xgboost"),
            ("matplotlib", "matplotlib"), ("joblib", "joblib"), ("streamlit", "streamlit"), ("plotly", "plotly"),
            ("pyarrow", "pyarrow")]
# child processes print plain UTF-8 (safe on Windows consoles)
ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
T0 = time.time()


def say(msg=""):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def stop(problem, fix):
    say()
    say("=" * 70)
    say("STOPPED: " + problem)
    say("HOW TO FIX: " + fix)
    say("If it still fails, copy everything printed above and send it to your supervisor or helper.")
    say("=" * 70)
    sys.exit(1)


def check_setup():
    say(f"Python {sys.version.split()[0]} at {sys.executable}")
    if sys.version_info < MIN_PY:
        stop(f"Python {MIN_PY[0]}.{MIN_PY[1]} or newer is needed (you have {sys.version.split()[0]}).",
             "Install the latest Python from https://www.python.org/downloads/ (on Windows tick "
             "'Add python.exe to PATH'), then run this again.")
    if not (ROOT / "bnk_pipeline.py").exists():
        stop("run_all.py is not inside the project folder.", "Keep run_all.py next to bnk_pipeline.py.")
    missing = []
    for module, pip_name in PACKAGES:
        try:
            importlib.import_module(module)
        except Exception:  # noqa: BLE001 - any import failure means "not usable"
            missing.append(pip_name)
    if missing:
        stop("These libraries are missing or broken: " + ", ".join(missing),
             f'run:  "{sys.executable}" -m pip install -r requirements.txt   (then run this again)')
    import numpy, pandas, sklearn, xgboost, streamlit  # noqa: E401
    say(f"Libraries OK: numpy {numpy.__version__}, pandas {pandas.__version__}, scikit-learn {sklearn.__version__}, "
        f"xgboost {xgboost.__version__}, streamlit {streamlit.__version__}")
    if " " in str(ROOT) and os.name == "nt":
        say("Note: the folder path contains spaces. That is fine, but if Windows reports path errors, "
            "move the project to a short path such as C:\\bnk_project")


def run(step, label, script, *args, fix="See the error message above."):
    say()
    say(f"[{step}] {label}")
    say(f"    running: python {script} {' '.join(args)}".rstrip())
    t = time.time()
    r = subprocess.run([sys.executable, script, *args], cwd=ROOT, env=ENV)
    if r.returncode != 0:
        stop(f"step [{step}] '{label}' failed (exit code {r.returncode}).", fix)
    say(f"    done in {time.time() - t:.0f} s")


def main():
    ap = argparse.ArgumentParser(description="Run the Budhanilkantha infant health risk project")
    ap.add_argument("--full", action="store_true", help="also run robustness checks, thesis analyses and figures")
    ap.add_argument("--dashboard", action="store_true", help="open the dashboard at the end")
    ap.add_argument("--quick", action="store_true", help="fewer bootstrap resamples (faster, less precise CIs)")
    ap.add_argument("--regenerate-data", action="store_true", help="rebuild the synthetic data even if it exists")
    a = ap.parse_args()
    os.chdir(ROOT)

    say("BUDHANILKANTHA INFANT HEALTH RISK - RUN EVERYTHING")
    say("=" * 70)
    say("[1] Checking Python and libraries")
    check_setup()

    have_data = any((ROOT / "data" / "raw_hmis_by_ward").glob("*.csv"))
    if a.regenerate_data or not have_data:
        run(2, "Creating the synthetic infant data (13 wards x 156 months)", "tools/make_synthetic_data.py",
            "--out", "data", fix="Check that tools/make_synthetic_data.py exists and the data folder is writable.")
    else:
        say()
        say("[2] Synthetic infant data already present in data/raw_hmis_by_ward - kept as it is")

    run(3, "Cleaning data, training models, SHAP explanations (main results)", "bnk_pipeline.py",
        "--n-boot", "200" if a.quick else "1000",
        fix="Read the last lines of the error above. If it mentions a library, reinstall: "
            "python -m pip install --force-reinstall -r requirements.txt")

    if not any((ROOT / "data" / "demo_uploads").glob("*.csv")):
        run(4, "Creating the two demonstration upload months", "tools/make_demo_uploads.py")
    else:
        say()
        say("[4] Demonstration upload months already present - kept")

    run(5, "Testing every dashboard page automatically", "tests/smoke_test.py",
        fix="The results were produced, but a dashboard page failed. Try: python -m pip install -U streamlit")
    run("5b", "Testing the health-officer tools (action plan, outreach planner, what-if)", "tests/officer_tools_test.py",
        fix="Read the FAIL line above: it says which part of the action plan or planner did not behave as expected.")
    run("5c", "Testing the ward boundary map (converter and map page)", "tests/ward_map_test.py",
        fix="Read the FAIL line above. The real ward file is optional: without it the dashboard shows the ward tiles.")

    if a.full:
        run(6, "Robustness across five synthetic datasets (takes a few minutes)", "tools/multi_seed_check.py")
        run(7, "Extra thesis analyses (H2 test, ablation, sensitivity, validity)", "tools/thesis_analysis.py")
        run(8, "Thesis figures", "tools/thesis_figures.py")
        if (ROOT / "data" / "synthetic_validation").exists():      # planted test cases need the synthetic data
            run(9, "New-month acceptance test (Asoj 2083 with planted problems)", "tools/new_month_check.py",
                fix="Read the FAIL lines above: each says which check failed and what was expected.")

    say()
    say("=" * 70)
    say(f"ALL DONE in {(time.time() - T0) / 60:.1f} minutes.")
    say("Main results:      outputs/run_summary.txt")
    say("All result files:  outputs/   (figures in outputs/figures"
        + (" and outputs/thesis/figures)" if a.full else ")"))
    if not a.full:
        say("For every number and figure in the thesis, run:  python run_all.py --full")
    say("To open the dashboard:  python -m streamlit run dashboard.py")
    say("=" * 70)
    try:
        say()
        for line in (ROOT / "outputs" / "run_summary.txt").read_text(encoding="utf-8").splitlines()[:16]:
            say(line)
    except OSError:
        pass

    if a.dashboard:
        say()
        say("Opening the dashboard... (press Ctrl+C in this window to stop it)")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard.py"], cwd=ROOT, env=ENV)


if __name__ == "__main__":
    main()
