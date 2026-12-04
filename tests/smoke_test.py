"""
smoke_test.py - checks that the pipeline outputs exist and that every dashboard page runs
without errors (uses Streamlit's built-in AppTest, no browser needed).
Run from the project folder AFTER `python bnk_pipeline.py`:
    python tests/smoke_test.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bnk_pipeline as bp  # noqa: E402

REQUIRED = ["model_bundle.joblib", "predictions.csv", "shap_values.csv", "test_metrics.csv",
            "h1_comparison.csv", "rq1_category_shap_share.csv", "rq2_fairness_by_vulnerability_group.csv",
            "data_quality_report.csv", "features.csv", "run_summary.txt"]


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        sys.exit(1)


def main():
    print("1) Pipeline outputs")
    for f in REQUIRED:
        check((bp.OUT_DIR / f).exists(), f"outputs/{f}")

    print("2) Dashboard (AppTest)")
    from streamlit.testing.v1 import AppTest
    log = bp.OUT_DIR / "decision_log.csv"
    had_log = log.exists()
    at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=180).run()
    check(not at.exception, "default page renders (SHAP mode)")
    check(len(at.tabs) == 7, "seven tabs present")
    at.radio(key="mode").set_value("Opaque (risk score only)").run()
    check(not at.exception, "opaque mode renders")
    at.radio(key="mode").set_value("SHAP explanations").run()
    w9 = next(o for o in at.selectbox(key="ward_sel").options if o.startswith("Ward 9 "))
    at.selectbox(key="ward_sel").set_value(w9).run()
    check(not at.exception, "ward explanation page renders for Ward 9")
    if (bp.DATA_DIR / "demo_uploads").exists():
        at.button(key="demo_btn").click().run()
        check(not at.exception, "demo upload processed")
        opts = at.selectbox(key="period").options
        check(len(opts) >= 158, f"new months added to the period list ({len(opts)} months)")
        at.selectbox(key="period").set_value(at.selectbox(key="period").options[0]).run()
        check(not at.exception, "newest uploaded month renders on the map")
    at.radio(key="lang").set_value("नेपाली").run()
    check(not at.exception, "Nepali language view renders")
    w9 = next(o for o in at.selectbox(key="ward_sel").options if o.startswith("Ward 9 "))
    at.selectbox(key="ward_sel").set_value(w9).run()
    check(not at.exception and any("वडा" in m.value or "गर्भवती" in m.value or "शिशु" in m.value for m in at.markdown),
          "Nepali explanation text shown")
    if (bp.DATA_DIR / "demo_uploads").exists():
        saved_before = set(bp.UPLOAD_DIR.glob("*.csv")) if bp.UPLOAD_DIR.exists() else set()
        at.button(key="demo_btn").click().run()
        save = [b for b in at.button if b.key == "save_up"]
        check(len(save) == 1, "save-to-history button offered after a valid upload")
        save[0].click().run()
        new = (set(bp.UPLOAD_DIR.glob("*.csv")) if bp.UPLOAD_DIR.exists() else set()) - saved_before
        check(not at.exception and len(new) == 1, "upload saved to data/uploaded_months")
        at2 = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=180).run()
        check(not at2.exception and len(at2.selectbox(key="period").options) >= 158, "saved months reload after restart")
        for f in new:
            f.unlink()       # leave the project as it was
    at.radio(key="lang").set_value("English").run()
    at.multiselect(key="chosen").set_value([7, 12]).run()
    at.text_input(key="who").set_value("TEST-01").run()
    form_btns = [b for b in at.button if getattr(b, "label", "") == "Save decision"]
    if form_btns:
        form_btns[0].click().run()
        check(not at.exception, "decision form submits")
    if not had_log and log.exists():
        log.unlink()          # do not leave test entries behind
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
