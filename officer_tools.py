"""
officer_tools.py - turns the model's ranking into work a municipal health officer can hand out.

Decision support only. Nothing here changes the model or its risk scores. Every suggestion is a transparent rule
built from the ward's own HMIS counts, and every one says WHAT to do (with a number), WHO does it, BY WHEN and
WHAT TO CHECK next month, in English and Nepali.

    officer_counts(clean)          -> per ward-month counts used to size the work (defaulters, missed ANC visits, ...)
    ward_actions(row, cnt, ref, d) -> ordered action list for one ward-month (alerts first, then SHAP drivers)
    follow_up(...)                 -> did last month's targets move?
    plan_outreach(...)             -> share the available home visits / extra sessions across wards
    what_if(...)                   -> how the model's risk responds when the ward's indicators are changed
    plan_html(...)                 -> printable bilingual monthly action plan (open in a browser, print to PDF)
"""
from __future__ import annotations

import html
from datetime import date

import numpy as np
import pandas as pd

import bnk_pipeline as bp

ROLE = {
    "fchv": ("FCHVs", "महिला स्वास्थ्य स्वयंसेविका"),
    "incharge": ("Health facility in-charge", "स्वास्थ्य संस्था प्रमुख"),
    "anm": ("ANM / nursing staff", "अनमी / नर्सिङ कर्मचारी"),
    "epi": ("Immunisation focal person", "खोप फोकल व्यक्ति"),
    "hmis": ("HMIS focal person", "HMIS फोकल व्यक्ति"),
    "ward": ("Ward office", "वडा कार्यालय"),
    "phd": ("Public Health Division", "जनस्वास्थ्य महाशाखा"),
    "store": ("Storekeeper", "भण्डार जिम्मेवार"),
}
WHEN = {
    "48h": ("Within 48 hours", "४८ घण्टाभित्र"),
    "3d": ("Within 3 days", "३ दिनभित्र"),
    "week": ("This week", "यो हप्ता"),
    "2w": ("Within 2 weeks", "२ हप्ताभित्र"),
    "epi": ("Before the next immunisation session", "अर्को खोप सत्रअघि"),
    "month": ("This month", "यो महिना"),
    "meeting": ("At the next ward meeting", "अर्को वडा बैठकमा"),
    "next": ("By next month's report", "अर्को महिनाको प्रतिवेदनसम्म"),
}
# indicator alert -> the action it triggers (order = urgency)
ALERT_KEY = {
    "Monthly report missing": "Data gaps",                      # first get the data: every other figure is estimated
    "Infant illness >= 2.5x this ward's usual level": "Recent infant illness",
    "ANC attendance down >= 35%": "ANC attendance",
    "LBW proportion >= 18% (quarter)": "Low birth weight",
    "MR1 completion < 45%": "Measles (MR1) follow-up",
    "Penta-2 < 55% of Penta-1": "Penta follow-up",
}
assert set(ALERT_KEY) == set(bp.ALERT_RULES), "every indicator alert needs an action"
ICON = {"Recent infant illness": "🩺", "Data gaps": "📄", "ANC attendance": "🤰", "Low birth weight": "⚖️",
        "Measles (MR1) follow-up": "💉", "Penta follow-up": "💉", "Vaccination coverage": "📋",
        "Economic vulnerability": "🤝", "Season": "📦", "Routine": "✅", "Review": "🔎"}
SESSION_MIN = 10        # suggest an extra immunisation session when at least this many infants are waiting
MAX_ITEMS = 5


# ---------------------------------------------------------------- counts that size the work
def officer_counts(clean: pd.DataFrame) -> pd.DataFrame:
    """Per ward-month counts from the cleaned HMIS panel. These size the work; they are NOT model features."""
    df = clean.sort_values(["ward_no", "t"]).reset_index(drop=True).copy()
    for c in bp.COUNT_COLS + bp.DENOM_COLS + ["report_missing"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["_anc"] = df[["anc1_any_visit", "anc4_protocol"]].sum(axis=1, min_count=1)
    g = df.groupby("ward_no", sort=False)

    def rs(col, w, shift=0):
        return g[col].transform(lambda s: s.shift(shift).rolling(w, min_periods=w).sum())

    def pos(x):
        return x.clip(lower=0).round()

    out = df[["ward_no", "t"]].copy()
    out["anc_per_month_now"] = g["_anc"].transform(lambda s: s.rolling(3, min_periods=3).mean())
    out["anc_per_month_usual"] = g["_anc"].transform(lambda s: s.shift(3).rolling(6, min_periods=6).mean())
    out["anc_visits_missed_3m"] = pos(3 * (out.anc_per_month_usual - out.anc_per_month_now))
    out["penta2_defaulters_3m"] = pos(rs("penta1_0_11m", 3, 1) - rs("penta2_0_11m", 3))
    out["penta3_dropouts_6m"] = pos(rs("penta1_0_11m", 6, 2) - rs("penta3_0_11m", 6))
    out["mr1_missed_3m"] = pos(rs("penta3_0_11m", 3, 6) - rs("measles_mr1_0_11m", 3))
    out["penta3_gap_12m"] = pos(df.target_under1 - rs("penta3_0_11m", 12))
    out["births_weighed_3m"] = rs("births_weighed", 3)
    out["lbw_babies_3m"] = rs("lbw_births_under_2500g", 3)
    out["pneumonia_3m"] = rs("infant_pneumonia_psbi_cases", 3)
    out["diarrhoea_3m"] = rs("infant_diarrhoea_cases", 3)
    out["underweight_3m"] = rs("infant_new_underweight_cases", 3)
    out["infant_deaths_3m"] = rs("neonatal_deaths", 3) + rs("postneonatal_deaths", 3)
    # deaths are only counted from a submitted report (a missing month is filled in by the cleaning step)
    out["deaths_this_month"] = df[["neonatal_deaths", "postneonatal_deaths"]].sum(axis=1, min_count=1).where(df.report_missing != 1)
    # the coming 3 months one year ago (t-11..t-9): sizes seasonal stock
    out["pneumonia_same_season_last_year"] = rs("infant_pneumonia_psbi_cases", 3, 9)
    out["diarrhoea_same_season_last_year"] = rs("infant_diarrhoea_cases", 3, 9)
    out["infants"] = df.target_under1
    out["pregnancies"] = df.target_expected_pregnancies
    out["report_missing"] = df.report_missing.fillna(0).astype(int)
    out["reports_missing_12m"] = g["report_missing"].transform(lambda s: s.rolling(12, min_periods=1).sum())
    return out


# ---------------------------------------------------------------- formatting
def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and np.isnan(x)) and not pd.isna(x)


def _n(x, d=0):
    return f"{float(x):,.{d}f}" if _ok(x) else "n/a"


def _nn(x, d=0):
    return bp.npd(f"{float(x):,.{d}f}") if _ok(x) else "उपलब्ध छैन"


def _p(x, d=0):
    return f"{100 * float(x):.{d}f}%" if _ok(x) else "n/a"


def _pn(x, d=0):
    return bp.npd(f"{100 * float(x):.{d}f}") + "%" if _ok(x) else "उपलब्ध छैन"


def _pl(x, word, plural=None) -> str:
    """'1 infant', '3 infants'."""
    return f"{_n(x)} {word if _int(x) == 1 else (plural or word + 's')}"


def _int(x) -> int:
    return int(round(float(x))) if _ok(x) else 0


def _item(key, urgent, title, detail, who, when, check, visits=0, sessions=0):
    return {"key": key, "urgent": bool(urgent), "icon": ICON.get(key, "•"),
            "title_en": title[0], "title_np": title[1], "detail_en": detail[0], "detail_np": detail[1],
            "who_en": " + ".join(ROLE[k][0] for k in who), "who_np": " + ".join(ROLE[k][1] for k in who),
            "when_en": when[0], "when_np": when[1], "check_en": check[0], "check_np": check[1],
            "visits": max(0, _int(visits)), "sessions": max(0, _int(sessions))}


def _month_after(month_no_fy) -> tuple[str, str]:
    m = (int(month_no_fy) % 12)            # index of the next fiscal month (0-based)
    return bp.FY_MONTHS[m], bp.FY_MONTHS_NP[m]


# ---------------------------------------------------------------- one action per driver / alert
# Each builder returns None when the ward's own counts show no concrete problem for that driver (the model can rate a
# driver as risk-raising for reasons a field team cannot act on, e.g. high recorded coverage in a well-served ward).
# Alert-triggered actions (urgent=True) are always returned.
def _act_illness(row, cnt, ref, urgent):
    pn, dia, uw, dth = (cnt.get(k) for k in ("pneumonia_3m", "diarrhoea_3m", "underweight_3m", "infant_deaths_3m"))
    rate, base, typ = row.get("lag_adverse_rate_3m"), row.get("adverse_rate_ward_baseline"), ref.get("lag_adverse_rate_3m")
    visits = sum(_int(x) for x in (pn, dia, uw))
    if not urgent and (visits == 0 or not (_ok(rate) and _ok(typ) and rate > typ)):
        return None
    cases_en = f"{_n(pn)} pneumonia/PSBI, {_n(dia)} diarrhoea and {_n(uw)} new underweight infant case(s)"
    cases_np = f"{_nn(pn)} निमोनिया/PSBI, {_nn(dia)} झाडापखाला र {_nn(uw)} नयाँ कम तौलका शिशु"
    if urgent:
        ratio = rate / base if _ok(rate) and _ok(base) and base > 0 else np.nan
        target = 2.5 * base if _ok(base) else np.nan
        return _item("Recent infant illness", True,
                     ("Check a possible illness cluster", "बिरामी एकै ठाउँमा बढेको हो कि जाँच्नुहोस्"),
                     (f"Last 3 months: {cases_en} – {_n(ratio, 1)}× this ward's usual level. Verify the cases, see whether "
                      "they come from one tole or water source, and inform the Public Health Division.",
                      f"पछिल्लो ३ महिनामा {cases_np} – यो वडाको सामान्यभन्दा {_nn(ratio, 1)} गुणा। घटनाहरू पुष्टि गर्नुहोस्, एउटै टोल "
                      "वा पानीको स्रोतबाट आएका हुन् कि हेर्नुहोस्, र जनस्वास्थ्य महाशाखालाई खबर गर्नुहोस्।"),
                     ["incharge", "phd"], WHEN["48h"],
                     (f"Illness below {_n(target)} per 1,000 infants (now {_n(rate)}); every case followed up",
                      f"बिरामी दर प्रति १,००० शिशुमा {_nn(target)} भन्दा कम (अहिले {_nn(rate)}); हरेक बिरामीको फलो-अप"),
                     visits=visits, sessions=1)
    return _item("Recent infant illness", False,
                 ("Follow up recently sick infants", "हालै बिरामी भएका शिशुको फलो-अप"),
                 (f"Last 3 months: {cases_en} ({_n(rate)} weighted events per 1,000 infants; typical ward {_n(typ)}). "
                  "Make a follow-up home visit for each and note whether cases cluster in one tole.",
                  f"पछिल्लो ३ महिनामा {cases_np} (प्रति १,००० शिशुमा {_nn(rate)}; सामान्य वडामा {_nn(typ)})। हरेकलाई फलो-अप "
                  "घरभेट गर्नुहोस् र एउटै टोलमा धेरै छन् कि हेर्नुहोस्।"),
                 ["fchv", "incharge"], WHEN["week"],
                 (f"Every listed infant visited; illness rate lower than now ({_n(rate)} per 1,000)",
                  f"सूचीका सबै शिशुको घरभेट; बिरामी दर अहिलेभन्दा कम (प्रति १,००० मा {_nn(rate)})"),
                 visits=visits)


def _act_data(row, cnt, ref, urgent):
    m12 = cnt.get("reports_missing_12m", row.get("report_missing_12m"))
    if urgent:
        return _item("Data gaps", True, ("Get the missing monthly report", "छुटेको मासिक प्रतिवेदन मगाउनुहोस्"),
                     (f"This month's HMIS report has not arrived ({_n(m12)} missing in the last 12 months). Call the facility "
                      "today; until it arrives this ward's estimate is less certain.",
                      f"यो महिनाको HMIS प्रतिवेदन आएको छैन (पछिल्लो १२ महिनामा {_nn(m12)} वटा छुटेका)। आजै स्वास्थ्य संस्थामा फोन "
                      "गर्नुहोस्; प्रतिवेदन नआएसम्म यो वडाको अनुमान कम भरपर्दो हुन्छ।"),
                     ["hmis", "incharge"], WHEN["3d"],
                     ("Report received; next month's report on time", "प्रतिवेदन प्राप्त; अर्को महिनाको समयमै"))
    if _int(m12) < 1:
        return None
    return _item("Data gaps", False, ("Close reporting gaps", "प्रतिवेदन छुट्ने समस्या समाधान"),
                 (f"{_pl(m12, 'monthly report')} missing in the last 12 months. Agree a fixed reporting date with the facility "
                  "and enter the backlog.",
                  f"पछिल्लो १२ महिनामा {_nn(m12)} वटा मासिक प्रतिवेदन छुटेका छन्। स्वास्थ्य संस्थासँग प्रतिवेदन पठाउने निश्चित मिति "
                  "तय गर्नुहोस् र बाँकी तथ्यांक प्रविष्ट गर्नुहोस्।"),
                 ["hmis"], WHEN["month"], ("No month missing in the next report", "अर्को प्रतिवेदनमा कुनै महिना नछुटोस्"))


def _act_anc(row, cnt, ref, urgent):
    missed, now, usual = cnt.get("anc_visits_missed_3m"), cnt.get("anc_per_month_now"), cnt.get("anc_per_month_usual")
    ratio, typ = row.get("anc4_to_anc1_ratio_6m"), ref.get("anc4_to_anc1_ratio_6m")
    if _int(missed) > 0:
        en = (f"About {_pl(missed, 'ANC visit')} fewer than usual in the last 3 months ({_n(now)} a month now, {_n(usual)} usual). "
              "FCHVs list pregnant women who missed a visit and visit them; check ANC clinic days and staffing.")
        np_ = (f"पछिल्लो ३ महिनामा सामान्यभन्दा करिब {_nn(missed)} गर्भवती जाँच कम भए (अहिले महिनामा {_nn(now)}, सामान्यतया "
               f"{_nn(usual)})। स्वयंसेविकाले जाँच छुटाएका गर्भवती महिलाको सूची बनाई घरभेट गर्नुहोस्; जाँच हुने दिन र कर्मचारी पुगेको छ कि हेर्नुहोस्।")
        check = (f"About {_n(usual)} ANC visits a month again (now {_n(now)})",
                 f"महिनामा फेरि करिब {_nn(usual)} गर्भवती जाँच (अहिले {_nn(now)})")
    elif urgent or (_ok(ratio) and _ok(typ) and ratio < typ):
        en = (f"Only {_p(ratio)} of women who started ANC completed the 4th visit in the last 6 months (typical ward {_p(typ)}). "
              "FCHVs remind women of their next visit; check ANC clinic days and staffing.")
        np_ = (f"पछिल्लो ६ महिनामा पहिलो गर्भवती जाँच गरेकामध्ये {_pn(ratio)} ले मात्र चौथो जाँच पूरा गरे (सामान्य वडामा {_pn(typ)})। "
               "स्वयंसेविकाले अर्को जाँचको मिति सम्झाउनुहोस्; जाँच हुने दिन र कर्मचारी हेर्नुहोस्।")
        check = ("More women completing the 4th ANC visit", "चौथो गर्भवती जाँच पूरा गर्ने महिला बढून्")
    else:
        return None
    return _item("ANC attendance", urgent, ("Bring pregnant women back to ANC", "गर्भवती महिलालाई जाँचमा फर्काउनुहोस्"),
                 (en, np_), ["fchv", "anm"], WHEN["week"], check, visits=missed)


def _act_lbw(row, cnt, ref, urgent):
    lbw, wt = cnt.get("lbw_babies_3m"), cnt.get("births_weighed_3m")
    share, typ = row.get("lbw_proportion_3m"), ref.get("lbw_proportion_3m")
    if not urgent and (_int(lbw) < 1 or not (_ok(share) and _ok(typ) and share > typ)):
        return None
    return _item("Low birth weight", urgent, ("Extra care for low-birth-weight babies", "कम तौलका शिशुलाई थप हेरचाह"),
                 (f"{_n(lbw)} of {_n(wt)} babies weighed in the last 3 months were under 2.5 kg ({_p(share, 1)}; typical ward "
                  f"{_p(typ, 1)}). Give each priority postnatal home visits and growth monitoring, counsel on skin-to-skin "
                  "warmth and breastfeeding, and review nutrition counselling for current pregnancies.",
                  f"पछिल्लो ३ महिनामा तौलिएका {_nn(wt)} शिशुमध्ये {_nn(lbw)} जना २.५ के.जी. भन्दा कम थिए ({_pn(share, 1)}; सामान्य वडामा "
                  f"{_pn(typ, 1)})। हरेकलाई सुत्केरीपछिको घरभेट र वृद्धि अनुगमनमा प्राथमिकता दिनुहोस्, छालासँग छाला टाँसेर न्यानो राख्ने र "
                  "स्तनपानबारे परामर्श दिनुहोस्, र अहिलेका गर्भवतीको पोषण परामर्श पनि हेर्नुहोस्।"),
                 ["anm", "fchv"], WHEN["2w"],
                 (f"Each of the {_pl(lbw, 'baby', 'babies')} visited at least twice", f"{_nn(lbw)} जना शिशुलाई कम्तीमा दुई पटक घरभेट"),
                 visits=2 * _int(lbw))


def _act_penta(row, cnt, ref, urgent):
    d, d3 = _int(cnt.get("penta2_defaulters_3m")), _int(cnt.get("penta3_dropouts_6m"))
    if not urgent and d < 1 and d3 < 1:
        return None
    ratio = 1 - row.get("vaccine_default_rate") if _ok(row.get("vaccine_default_rate")) else np.nan
    parts_en, parts_np = [], []
    if d >= 1 or urgent:
        parts_en.append(f"About {_pl(d, 'infant')} had Penta-1 but no Penta-2 in the last 3 months (Penta-2 at {_p(ratio)} of Penta-1).")
        parts_np.append(f"पछिल्लो ३ महिनामा करिब {_nn(d)} शिशुले पेन्टा पहिलो मात्रा लिए तर दोस्रो लिएनन् (दोस्रो मात्रा पहिलोको {_pn(ratio)})।")
    if d3 >= 1:
        parts_en.append(f"{_pl(d3, 'infant')} did not complete Penta-3 within 6 months.")
        parts_np.append(f"{_nn(d3)} शिशुले ६ महिनाभित्र पेन्टा तेस्रो मात्रा पूरा गरेनन्।")
    n = max(d, d3)
    sess = 1 if n >= SESSION_MIN else 0
    return _item("Penta follow-up", urgent, ("Trace Penta defaulters", "पेन्टा खोप छुटेका बच्चा खोज्नुहोस्"),
                 (" ".join(parts_en) + " Make a defaulter list from the immunisation register and remind families through FCHVs.",
                  " ".join(parts_np) + " खोप रजिष्टरबाट छुटेका बच्चाको सूची बनाउनुहोस् र स्वयंसेविकामार्फत परिवारलाई सम्झाउनुहोस्।"),
                 ["epi", "fchv"], WHEN["epi"],
                 (f"All {_n(n)} traced: vaccinated, or the reason recorded", f"सबै {_nn(n)} जना खोजिए: खोप लगाइयो वा कारण लेखियो"),
                 visits=n, sessions=sess)


def _act_mr1(row, cnt, ref, urgent):
    m, rate, typ = cnt.get("mr1_missed_3m"), row.get("mr1_completion_rate"), ref.get("mr1_completion_rate")
    if not urgent and _int(m) < 1:
        return None
    sess = 1 if _int(m) >= SESSION_MIN else 0
    goal = (f"MR1 at least 45% of Penta-3 (now {_p(rate)}); all {_n(m)} traced",
            f"MR1 पेन्टा तेस्रोको कम्तीमा ४५% (अहिले {_pn(rate)}); सबै {_nn(m)} जना खोजिए") if _ok(rate) and rate < 0.45 else \
        (f"All {_pl(m, 'infant')} traced and vaccinated", f"सबै {_nn(m)} शिशु खोजेर खोप लगाइयो")
    return _item("Measles (MR1) follow-up", urgent, ("Catch up measles-rubella (MR1)", "दादुरा-रुबेला (MR1) छुटेका शिशुलाई खोप"),
                 (f"About {_pl(m, 'infant')} who had Penta-3 have not had MR1 at 9–11 months (MR1 at {_p(rate)} of Penta-3"
                  + (f"; typical ward {_p(typ)}" if _ok(typ) and typ <= 1 else "") + "). Trace them through FCHVs"
                  + (" and hold an extra immunisation session." if sess else "."),
                  f"पेन्टा तेस्रो मात्रा लगाएका करिब {_nn(m)} शिशुले ९–११ महिनामा दादुरा-रुबेला पहिलो मात्रा (MR1) लगाएका छैनन् (MR1 पेन्टा "
                  f"तेस्रोको {_pn(rate)}" + (f"; सामान्य वडामा {_pn(typ)}" if _ok(typ) and typ <= 1 else "") + ")। स्वयंसेविकामार्फत खोज्नुहोस्"
                  + (" र थप खोप सत्र चलाउनुहोस्।" if sess else "।")),
                 ["epi", "fchv"], WHEN["month"], goal, visits=m, sessions=sess)


def _act_coverage(row, cnt, ref, urgent):
    gap, n = row.get("antigen_coverage_gap_penta3"), cnt.get("penta3_gap_12m")
    if not (_ok(gap) and gap < 0 and _int(n) >= 1):
        return None
    return _item("Vaccination coverage", urgent, ("Find unvaccinated infants", "खोप नलगाएका शिशु पत्ता लगाउनुहोस्"),
                 (f"Penta-3 coverage over 12 months is {_n(abs(gap))} points below the municipal average; up to about "
                  f"{_pl(n, 'infant')} may be missing doses. Compare the immunisation register with the ward birth list, ask "
                  "families whether they used a private clinic (not counted in HMIS), then trace the infants confirmed missing.",
                  f"पछिल्लो १२ महिनाको पेन्टा तेस्रो मात्राको खोप दर नगरपालिकाको औसतभन्दा {_nn(abs(gap))} प्रतिशत-बिन्दु कम छ; करिब "
                  f"{_nn(n)} शिशुको खोप छुटेको हुन सक्छ। खोप रजिष्टर र वडाको जन्म सूची दाँज्नुहोस्, परिवारले निजी क्लिनिकमा खोप लगाएका हुन् "
                  "कि सोध्नुहोस् (HMIS मा गनिँदैन), अनि खोप छुटेको पक्का भएका शिशु खोज्नुहोस्।"),
                 ["epi", "ward"], WHEN["month"],
                 ("List of infants missing doses made and shared with FCHVs", "खोप छुटेका शिशुको सूची बनाई स्वयंसेविकालाई दिइयो"),
                 visits=0)       # desk work first (register vs birth list); visits follow once the list is confirmed


def _act_poverty(row, cnt, ref, urgent):
    low, evs = row.get("income_band_low_pct"), row.get("economic_vulnerability_score")
    if not (_ok(evs) and evs > 0):
        return None
    return _item("Economic vulnerability", urgent, ("Link poor families with support", "कमजोर आर्थिक अवस्थाका परिवारलाई सहयोगसँग जोड्नुहोस्"),
                 (f"{_n(low)}% of households in this ward are low-income. Ask the ward office to link families with infants to "
                  "available support (nutrition, transport to services, health insurance enrolment).",
                  f"यस वडामा {_nn(low)}% घरपरिवार न्यून आयका छन्। शिशु भएका परिवारलाई उपलब्ध सहयोग (पोषण, सेवासम्म पुग्ने यातायात, "
                  "स्वास्थ्य बीमा) सँग जोड्न वडा कार्यालयलाई अनुरोध गर्नुहोस्।"),
                 ["ward", "incharge"], WHEN["meeting"],
                 ("Number of families referred for support recorded", "सहयोगका लागि पठाइएका परिवारको संख्या लेखियो"))


def _act_season(row, cnt, ref, urgent):
    m = int(row.get("month_no_fy", 1))
    nxt = {((m + k - 1) % 12) + 1 for k in range(1, bp.HORIZON + 1)}
    nm_en, nm_np = _month_after(m)
    when = (f"Before {nm_en}", f"{nm_np} अघि")
    peak = ("winter" if nxt & bp.WINTER_MONTHS else "monsoon" if nxt & bp.MONSOON_MONTHS else None)
    if peak is None:
        return _item("Season", urgent, ("Check seasonal stock", "मौसमी औषधि मौज्दात जाँच"),
                     ("The coming season affects infant illness. Check stock of amoxicillin, ORS and zinc.",
                      "आउँदो मौसमले शिशु बिरामी हुनेमा असर गर्छ। एमोक्सिसिलिन, जीवनजल र जिंकको मौज्दात जाँच्नुहोस्।"),
                     ["incharge", "store"], when, ("Stock checked and recorded", "मौज्दात जाँचेर लेखियो"))
    winter = peak == "winter"
    ly = cnt.get("pneumonia_same_season_last_year" if winter else "diarrhoea_same_season_last_year")
    case_en = "infant pneumonia/PSBI case" if winter else "infant diarrhoea case"
    case_np = "शिशु निमोनिया/PSBI" if winter else "शिशु झाडापखाला"
    last_en = f" In the same months last year this ward recorded {_pl(ly, case_en)}." if _ok(ly) else ""
    last_np = f" गत वर्ष यिनै महिनामा यस वडामा {_nn(ly)} {case_np} दर्ता भएका थिए।" if _ok(ly) else ""
    if winter:
        title = ("Prepare for the winter pneumonia peak", "जाडोको निमोनियाको तयारी")
        detail = (f"The next 3 months are the winter peak.{last_en} Check stock of amoxicillin dispersible tablets and run "
                  "danger-sign sessions in mothers' groups.",
                  f"आउँदा ३ महिना जाडोको समय हो।{last_np} एमोक्सिसिलिन (घुलनशील चक्की) को मौज्दात जाँच्नुहोस् र आमा समूहमा खतराका "
                  "लक्षणबारे सिकाउनुहोस्।")
        check = ((f"Stock for at least {_pl(ly, 'case')}; mothers' group session held", f"कम्तीमा {_nn(ly)} बिरामीका लागि औषधि; आमा समूह बैठक भयो")
                 if _ok(ly) else ("Stock checked; mothers' group session held", "मौज्दात जाँचियो; आमा समूह बैठक भयो"))
    else:
        title = ("Prepare for the monsoon diarrhoea peak", "बर्खाको झाडापखालाको तयारी")
        detail = (f"The next 3 months are the monsoon peak.{last_en} Check ORS and zinc stock and promote safe water and "
                  "handwashing in mothers' groups.",
                  f"आउँदा ३ महिना बर्खाको समय हो।{last_np} जीवनजल (ORS) र जिंकको मौज्दात जाँच्नुहोस् र आमा समूहमा सुरक्षित पानी र हात "
                  "धुने बानीबारे सिकाउनुहोस्।")
        check = ((f"ORS and zinc for at least {_pl(ly, 'case')}; mothers' group session held",
                  f"कम्तीमा {_nn(ly)} बिरामीका लागि जीवनजल र जिंक; आमा समूह बैठक भयो")
                 if _ok(ly) else ("ORS and zinc stock checked; mothers' group session held", "जीवनजल र जिंक मौज्दात जाँचियो; आमा समूह बैठक भयो"))
    return _item("Season", urgent, title, detail, ["incharge", "store"], when, check)


BUILD = {"Recent infant illness": _act_illness, "Data gaps": _act_data, "ANC attendance": _act_anc,
         "Low birth weight": _act_lbw, "Penta follow-up": _act_penta, "Measles (MR1) follow-up": _act_mr1,
         "Vaccination coverage": _act_coverage, "Economic vulnerability": _act_poverty, "Season": _act_season}
STRUCTURAL = {"Economic vulnerability", "Season"}       # listed after the field actions


def death_review_item(n):
    return _item("Death review", True, ("Review the infant death(s) reported this month", "यो महिना दर्ता भएको शिशु मृत्युको समीक्षा"),
                 (f"{_pl(n, 'infant death')} reported this month. Review each with the facility and the family to find "
                  "avoidable causes.",
                  f"यो महिना {_nn(n)} शिशु मृत्यु दर्ता भएको छ। टाल्न सकिने कारण पत्ता लगाउन हरेक मृत्युको समीक्षा स्वास्थ्य संस्था र "
                  "परिवारसँग गर्नुहोस्।"),
                 ["incharge", "phd"], WHEN["2w"], ("Each death reviewed and findings recorded", "हरेक मृत्युको समीक्षा भई निष्कर्ष लेखियो"))


def routine_item():
    return _item("Routine", False, ("Routine monitoring", "नियमित अनुगमन"),
                 ("Low risk and no alert. Keep routine FCHV visits and immunisation sessions.",
                  "कम जोखिम, चेतावनी छैन। स्वयंसेविकाको नियमित घरभेट र खोप सत्र जारी राख्नुहोस्।"),
                 ["incharge"], WHEN["next"], ("Next month's report submitted on time", "अर्को महिनाको प्रतिवेदन समयमै"))


def review_item():
    return _item("Review", False, ("Review the ward with the facility", "स्वास्थ्य संस्थासँग वडाको समीक्षा"),
                 ("The model rates the risk as raised, but the ward's own counts show no single problem to act on. Discuss "
                  "recent events with the facility in-charge.",
                  "मोडेलले जोखिम बढेको देखाउँछ, तर वडाको आफ्नै तथ्यांकमा काम गर्नुपर्ने कुनै एउटा समस्या देखिँदैन। हालैका घटनाबारे "
                  "स्वास्थ्य संस्था प्रमुखसँग छलफल गर्नुहोस्।"),
                 ["incharge"], WHEN["week"], ("Review held and notes kept", "समीक्षा भयो र टिपोट राखियो"))


ICON["Death review"] = "🕯️"


def drivers_up(shap_row: pd.Series, feats) -> list[str]:
    """Plain-language drivers that RAISE risk, largest first (same rule as the explanation text)."""
    d = {}
    for f in feats:
        k = bp.DRIVER_OF.get(f, f)
        d[k] = d.get(k, 0.0) + float(shap_row[f])
    return [k for k, v in sorted(d.items(), key=lambda kv: -kv[1]) if v > 0][:3]


def alerts_of(row) -> list[str]:
    a = row.get("indicator_alerts", "")
    if not _ok(a) or not isinstance(a, str):
        return []
    return [x.strip() for x in a.split(";") if x.strip()]


def ward_actions(row: dict, cnt: dict, ref: dict, up_drivers: list[str], max_items: int = MAX_ITEMS) -> list[dict]:
    """Ordered actions for one ward-month:
    1) one urgent action per indicator alert (most urgent first) and a death review if a death was reported this month;
    2) field actions for the SHAP drivers that raise risk, when the ward's counts show a concrete problem;
    3) structural actions (support for poor families, seasonal stock).
    Low risk with no alert -> routine monitoring (plus any death review)."""
    alerts = alerts_of(row)
    deaths = _int(cnt.get("deaths_this_month"))
    extra = [death_review_item(deaths)] if deaths > 0 else []
    if row.get("risk_tier") == "Low" and not alerts:
        return extra + [routine_item()]
    urgent = [BUILD[ALERT_KEY[a]](row, cnt, ref, True) for a in ALERT_KEY if a in alerts]
    done = {it["key"] for it in urgent}
    field, structural = [], []
    for d in up_drivers:
        if d in BUILD and d not in done:
            it = BUILD[d](row, cnt, ref, False)
            if it is not None:
                (structural if d in STRUCTURAL else field).append(it)
                done.add(d)
    if not (urgent or field or structural):
        return extra + [review_item()]
    return (urgent + extra + field + structural)[:max_items]


# ---------------------------------------------------------------- follow-up of last month's plan
FOLLOW = {   # action -> (value, label EN, label NP, higher is better, format, change smaller than this = "no change")
    "ANC attendance": ("anc_per_month_now", "ANC visits per month", "महिनामा गर्भवती जाँच", True, "n", 0.5),
    "Low birth weight": ("lbw_proportion_3m", "Low-birth-weight share (3 months)", "कम तौलका शिशु (३ महिना)", False, "p", 0.01),
    "Penta follow-up": ("penta2_defaulters_3m", "Penta-2 defaulters (3 months)", "पेन्टा दोस्रो छुटेका (३ महिना)", False, "n", 0.5),
    "Measles (MR1) follow-up": ("mr1_missed_3m", "Infants without MR1 (3 months)", "MR1 नलगाएका शिशु (३ महिना)", False, "n", 0.5),
    "Vaccination coverage": ("antigen_coverage_gap_penta3", "Penta-3 coverage vs municipal average (points)",
                             "पेन्टा तेस्रो खोप दर, औसतको तुलनामा (बिन्दु)", True, "s", 1.0),
    "Recent infant illness": ("lag_adverse_rate_3m", "Infant illness per 1,000 (3 months)", "शिशु बिरामी प्रति १,००० (३ महिना)", False, "n", 2.0),
    "Data gaps": ("report_missing", "Monthly report missing (1 = yes)", "मासिक प्रतिवेदन छुटेको (१ = हो)", False, "n", 0.5),
}


def follow_up(prev_plan: dict, prev_vals: dict, now_vals: dict) -> pd.DataFrame:
    """For every ward that had actions last month: the indicator each action targeted, then and now."""
    rows = []
    for w, items in prev_plan.items():
        for it in items:
            if it["key"] not in FOLLOW:
                continue
            col, len_, lnp, hib, fmt, tol = FOLLOW[it["key"]]
            a, b = prev_vals.get(w, {}).get(col), now_vals.get(w, {}).get(col)
            if not (_ok(a) and _ok(b)):
                verdict = "n/a"
            elif abs(b - a) < tol:
                verdict = "same"
            else:
                verdict = "better" if (b > a) == hib else "worse"
            rows.append({"ward_no": w, "action_en": it["title_en"], "action_np": it["title_np"], "indicator_en": len_,
                         "indicator_np": lnp, "before": a, "now": b, "format": fmt, "verdict": verdict})
    return pd.DataFrame(rows, columns=["ward_no", "action_en", "action_np", "indicator_en", "indicator_np", "before", "now",
                                       "format", "verdict"])


# ---------------------------------------------------------------- outreach planner
STATUS_RANK = {"red": 0, "amber": 1, "green": 2}


def plan_outreach(need: pd.DataFrame, visits_available: int, sessions_available: int, method: str = "priority") -> pd.DataFrame:
    """need: ward_no, status, risk_probability, visits_needed, sessions_needed and (optional) visits_urgent.
    Visits for URGENT actions (indicator alerts) are always served first, across all wards in priority order
    (red, amber, green; higher risk first). The rest is then shared by the chosen method:
    'priority'     : wards in priority order get all the visits they still need until the visits run out;
    'proportional' : what is left is shared in proportion to remaining need; leftovers by priority.
    Extra sessions go in priority order. A ward never gets more than it needs, and never more than is available."""
    d = need.copy()
    d["_o"] = d.status.map(STATUS_RANK).fillna(3)
    d = d.sort_values(["_o", "risk_probability"], ascending=[True, False]).reset_index(drop=True)
    for c in ("visits_needed", "sessions_needed", "visits_urgent"):
        d[c] = (d[c] if c in d.columns else 0)
        d[c] = pd.Series(d[c]).fillna(0).clip(lower=0).round().astype(int)
    d["visits_urgent"] = np.minimum(d.visits_urgent, d.visits_needed)
    left = max(0, int(visits_available))
    alloc = np.zeros(len(d), dtype=int)
    for i, v in enumerate(d.visits_urgent):                      # pass 1: urgent visits, priority order
        a = min(int(v), left); alloc[i] += a; left -= a
    rest = (d.visits_needed.values - alloc).astype(int)          # pass 2: everything else
    if method == "proportional" and rest.sum() > left:
        add = np.minimum(np.floor(rest * left / rest.sum()).astype(int), rest) if rest.sum() else rest * 0
        spare = left - int(add.sum())
        for i in range(len(d)):                                  # leftovers by priority, one at a time
            if spare <= 0:
                break
            if add[i] < rest[i]:
                add[i] += 1; spare -= 1
    else:
        add = np.zeros(len(d), dtype=int)
        for i, v in enumerate(rest):
            a = min(int(v), left); add[i] = a; left -= a
    d["visits_allocated"] = alloc + add
    s_left, s_out = max(0, int(sessions_available)), []
    for v in d.sessions_needed:
        a = min(int(v), s_left); s_out.append(a); s_left -= a
    d["sessions_allocated"] = s_out
    d["visits_uncovered"] = d.visits_needed - d.visits_allocated
    d["priority"] = np.arange(1, len(d) + 1)
    return d.drop(columns="_o")


# ---------------------------------------------------------------- what-if
WHATIF = {   # slider -> how it maps onto the model's features (other features, e.g. 6- and 12-month averages, stay fixed)
    "anc": "maternal_attendance_decline_index", "penta": "vaccine_default_rate", "mr1": "mr1_completion_rate",
    "lbw": "lbw_proportion_3m", "ill": "lag_adverse_rate_3m",
}


def what_if(feature_row: pd.Series, bundle: dict, changes: dict) -> dict:
    """Risk for one ward-month after changing some indicators. changes: {feature: new value}.
    Shows how the MODEL responds - not proof that changing the indicator in real life would change outcomes."""
    feats = bundle["features"]
    X0 = pd.DataFrame([feature_row[feats].astype(float).values], columns=feats)
    X1 = X0.copy()
    for f, v in changes.items():
        if f in X1.columns:
            X1.loc[0, f] = float(v)
    p0, p1 = (float(bp.predict_proba(bundle["model"], X)[0]) for X in (X0, X1))
    tau, tau_m = bundle["tau"], bundle["tau_medium"]
    tier = lambda p: "High" if p >= tau else ("Medium" if p >= tau_m else "Low")
    row1 = feature_row.copy()
    for f, v in changes.items():
        row1[f] = v
    fired = [k for k, rule in bp.ALERT_RULES.items() if bool(rule(row1, {}))]
    return {"p_before": p0, "p_after": p1, "tier_before": tier(p0), "tier_after": tier(p1), "alerts_after": fired}


# ---------------------------------------------------------------- printable plan
def plan_html(title: str, subtitle: str, wards: list[dict], np_: bool, synthetic: bool, follow: pd.DataFrame | None = None,
              summary: str = "") -> str:
    """Self-contained, print-ready HTML (A4). wards: dicts with ward_no, facility, status, status_colour, risk,
    reasons (list) and items (list of action dicts). All text is escaped."""
    e = lambda x: html.escape(str(x))
    lang = "np" if np_ else "en"
    L = lambda en, ne: ne if np_ else en
    num = (lambda x: bp.npd(x)) if np_ else str
    head = [L("Action", "काम"), L("Who", "कसले"), L("By when", "कहिलेसम्म"), L("Check next month", "अर्को महिना जाँच्ने")]
    parts = [f"""<!doctype html><html lang="{'ne' if np_ else 'en'}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{e(title)}</title><style>
@page {{size: A4; margin: 14mm;}}
* {{-webkit-print-color-adjust: exact; print-color-adjust: exact;}}
body {{font-family: "Noto Sans Devanagari", "Nirmala UI", "Segoe UI", Arial, sans-serif; color: #101828; font-size: 12.5px; line-height: 1.45; margin: 0 auto; max-width: 900px; padding: 16px; background: #fff;}}
h1 {{font-size: 21px; margin: 0;}} .sub {{color: #475467; margin: 2px 0 10px;}}
.warn {{background: #FFFAEB; border: 1px solid #FEDF89; color: #7A2E0E; padding: 6px 10px; border-radius: 8px; margin: 8px 0;}}
.sum {{background: #F2F4F7; border-radius: 8px; padding: 8px 12px; margin: 8px 0 14px;}}
.ward {{border: 1px solid #D0D5DD; border-left: 6px solid var(--c); border-radius: 8px; padding: 9px 12px; margin: 0 0 12px; page-break-inside: avoid;}}
.ward h2 {{font-size: 15.5px; margin: 0 0 2px;}} .pill {{display: inline-block; padding: 1px 8px; border-radius: 99px; color: #fff; background: var(--c); font-size: 11.5px; margin-left: 6px;}}
.why {{color: #475467; margin: 2px 0 6px;}}
table {{border-collapse: collapse; width: 100%; margin-top: 4px;}} th, td {{border: 1px solid #EAECF0; padding: 5px 6px; text-align: left; vertical-align: top;}}
th {{background: #F9FAFB; font-size: 11.5px;}} .u {{color: #B42318; font-weight: 700;}}
.sign {{margin-top: 18px; display: flex; gap: 40px;}} .sign div {{flex: 1; border-top: 1px solid #98A2B3; padding-top: 4px; color: #475467;}}
.foot {{color: #667085; font-size: 11px; margin-top: 14px;}}
@media print {{body {{padding: 0;}} .noprint {{display: none;}}}}
</style></head><body>
<p class="noprint" style="color:#475467">{L("Print or save as PDF: press Ctrl+P (Cmd+P on a Mac).", "छाप्न वा PDF बनाउन Ctrl+P थिच्नुहोस्।")}</p>
<h1>{e(title)}</h1><div class="sub">{e(subtitle)}</div>"""]
    if synthetic:
        parts.append(f'<div class="warn">{L("SYNTHETIC DATA – for testing only. Do not use for real decisions.", "कृत्रिम तथ्यांक – परीक्षणका लागि मात्र। वास्तविक निर्णयमा प्रयोग नगर्नुहोस्।")}</div>')
    if summary:
        parts.append(f'<div class="sum">{e(summary)}</div>')
    for w in wards:
        rows = "".join(
            f'<tr><td>{num(k)}. {"<span class=u>⚠ </span>" if it["urgent"] else ""}<b>{e(it["title_" + lang])}</b><br>{e(it["detail_" + lang])}</td>'
            f'<td>{e(it["who_" + lang])}</td><td>{e(it["when_" + lang])}</td><td>{e(it["check_" + lang])}</td></tr>'
            for k, it in enumerate(w["items"], 1))
        why = "; ".join(w.get("reasons", []))
        parts.append(f'<div class="ward" style="--c:{e(w["status_colour"])}"><h2>{L("Ward", "वडा")} {num(w["ward_no"])} – {e(w["facility"])}'
                     f'<span class="pill">{e(w["status"])}</span> <span style="font-weight:400;color:#475467">{L("risk", "जोखिम")} {e(w["risk"])}</span></h2>'
                     + (f'<div class="why"><b>{L("Why", "किन")}:</b> {e(why)}</div>' if why else "")
                     + f'<table><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr>{rows}</table></div>')
    if follow is not None and len(follow):
        parts.append(f'<h2 style="font-size:15.5px">{L("Follow-up of last month’s actions", "गत महिनाका कामको फलो-अप")}</h2><table><tr>'
                     f'<th>{L("Ward", "वडा")}</th><th>{L("Action", "काम")}</th><th>{L("Indicator", "सूचक")}</th>'
                     f'<th>{L("Last month", "गत महिना")}</th><th>{L("Now", "अहिले")}</th><th>{L("Result", "नतिजा")}</th></tr>')
        word = {"better": L("better", "सुधार"), "same": L("no change", "उस्तै"), "worse": L("worse", "बिग्रियो"), "n/a": L("n/a", "उपलब्ध छैन")}
        for r in follow.itertuples():
            parts.append(f"<tr><td>{num(int(r.ward_no))}</td><td>{e(getattr(r, 'action_' + lang))}</td><td>{e(getattr(r, 'indicator_' + lang))}</td>"
                         f"<td>{e(fmt_value(r.before, r.format, np_))}</td><td>{e(fmt_value(r.now, r.format, np_))}</td><td>{e(word[r.verdict])}</td></tr>")
        parts.append("</table>")
    parts.append(f'<div class="sign"><div>{L("Prepared by", "तयार गर्ने")}</div><div>{L("Approved by", "स्वीकृत गर्ने")}</div>'
                 f'<div>{L("Date", "मिति")}</div></div><div class="foot">{L("Decision support only – combine with local knowledge. Generated", "निर्णयमा सहयोगका लागि मात्र – स्थानीय जानकारीसँग मिलाएर हेर्नुहोस्। तयार मिति")} '
                 f'{num(date.today().isoformat())}.</div></body></html>')
    return "".join(parts)


def fmt_value(v, fmt, np_=False) -> str:
    if not _ok(v):
        return "उपलब्ध छैन" if np_ else "n/a"
    s = {"p": f"{100 * float(v):.1f}%", "s": f"{float(v):+.0f}", "n": f"{float(v):,.0f}"}.get(fmt, f"{float(v):.2f}")
    return bp.npd(s) if np_ else s


def plan_table(wards: list[dict], np_: bool = False) -> pd.DataFrame:
    """One row per action (for CSV / Excel)."""
    lang = "np" if np_ else "en"
    rows = []
    for w in wards:
        for k, it in enumerate(w["items"], 1):
            rows.append({"ward_no": w["ward_no"], "facility": w["facility"], "status": w["status"], "risk": w["risk"],
                         "priority": k, "urgent": "yes" if it["urgent"] else "", "action": it["title_" + lang],
                         "details": it["detail_" + lang], "who": it["who_" + lang], "by_when": it["when_" + lang],
                         "check_next_month": it["check_" + lang], "home_visits_est": it["visits"],
                         "extra_sessions_est": it["sessions"]})
    return pd.DataFrame(rows)
