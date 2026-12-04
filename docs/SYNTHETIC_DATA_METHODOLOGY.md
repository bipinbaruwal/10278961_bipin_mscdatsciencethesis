# How the synthetic data were created — and on what basis

*Companion to `make_synthetic_data.py`. Written for the methods chapter and the viva.*

---

## 1. The short answer

The literature review report contains **no data**. It contains **knowledge about data**, and that knowledge is
enough to build a simulation. A simulation built this way is called a **knowledge-driven data-generating process
(DGP)**: you write down how the world works, using published numbers, then let the computer generate records that
behave that way.

Four ingredients were used:

| Ingredient | Where it comes from | Example |
|---|---|---|
| **Structure** — which variables exist and what affects what | Literature review report | Defaulting accumulates along the vaccine schedule [60]; LBW raises neonatal death risk [4]; vulnerable groups use fewer services [12], [13], [21] |
| **Effect sizes and rates** | Literature review report | LBW aOR 8.49 for neonatal death [4]; +59% institutional delivery per ANC visit [12]; national NMR 21/1,000 [2] |
| **Data-quality patterns** — how HMIS data go wrong | Literature review report | District over-reporting of 31–155% [32]; DHIS2 completeness 98–100% [33]; private-sector services missing from HMIS [36] |
| **Scale and calibration targets** — real Budhanilkantha numbers | FY 2082/83 annual review decks | 188,538 population; 2,271 infants; DPT3 74% → 53% → 74%; ANC1 1,337 / 1,283 / 1,300; MSS scores; FCHV counts |

Where neither source gave a number, an explicit **assumption** was made. Each assumption is labelled in the code and
listed in `synthetic_validation/synthetic_data_parameters.csv`, so an examiner can see exactly what is evidence and
what is judgement.

## Scope: infants only

The data describe **infants (0–11 months)** and nothing else. Every exported column counts infants (BCG, Penta1–3,
OPV1–3 and MR1 doses given before the first birthday; growth monitoring 0–11 months; infant ARI, pneumonia/PSBI,
diarrhoea and underweight; neonatal and post-neonatal deaths), the infant birth cohort (births, place of birth,
birth weight), or the antenatal care of the pregnancies that produce each ward's infants. ANC is kept because the
proposal names maternal service attendance as a predictor of infant risk. Second measles doses (15 months), JE and
typhoid vaccines, maternal supplements, programme statistics and under-5 populations are not simulated. The generator
writes `synthetic_validation/variable_scope.csv` and refuses to export any column outside this scope.

## 2. Why this method, and not a "synthetic data generator" like CTGAN?

Data-driven synthesizers such as CTGAN (Xu et al., 2019) or the Synthetic Data Vault **learn from real
microdata** and produce look-alike copies. They need the real monthly ward records, which are not yet available.
A knowledge-driven DGP needs only published knowledge and aggregates.

The best-known example of the same principle in health is **Synthea**, which generates synthetic patient records
from published statistics and clinical guidelines (Walonoski et al., 2018). The standard framework for designing
and reporting such simulation studies is **ADEMP** (Morris, White & Crowther, 2019), used in section 5.

## 3. How the generator works (plain language)

The code builds the data in three layers, so that "what really happened" and "what the HMIS recorded" are kept
separate. Real HMIS data have exactly this gap.

**Layer 1 — the true situation in each ward, each month.** Every ward has a hidden *infant risk level* that rises
and falls over time. It goes up when:
- the ward is economically vulnerable;
- mothers stop coming for ANC check-ups (decline episodes of 15–38%);
- children drop out of the vaccine schedule (default surges, stock-outs);
- more babies are born under 2.5 kg (above about 11.5% the effect grows sharply);
- COVID-19 disrupts services.

It goes down with more FCHVs and better facility quality (MSS score). From this hidden risk level the code
generates births, vaccine doses (each dose arrives at the right age: 6, 10, 14 weeks, 9 and 15 months), ANC
visits, infant illness, underweight and deaths. Pneumonia peaks in winter and diarrhoea in the monsoon.

**Layer 2 — what the public HMIS records.** Many families use private hospitals, so public facilities record only
part of what happens. The code solves, for every ward and year, how much the HMIS "captures", so that the recorded
totals for FY 2080/81–2082/83 reproduce your review decks. This layer also reproduces patterns seen in the decks:
- **Negative drop-out:** later doses are recorded more often than first doses (every facility deck).
- **Coverage above 100%:** Chunikhel recorded 155 DPT1 doses for 131 infants because children come from other wards.
- **Low BCG:** BCG is given at birth in private hospitals, so it is rarely recorded at the ward facility.
- **The 2081/82 dip:** a sudden drop that appears in every deck.
- **Under-recording of illness in poorer wards:** a deliberate design feature that makes RQ2 testable.

**Layer 3 — data-entry problems.** The code damages the clean records in the ways real HMIS exports are damaged:
- missing monthly reports (more in the VDC era, in vulnerable wards and during COVID-19);
- blank cells;
- typing errors that multiply a value by 10;
- numbers typed in Nepali digits;
- duplicate re-submitted reports;
- old VDC facility names;
- one facility's denominator copied to two wards, exactly as in the Mahankal deck.

Your pipeline's Phase 1 cleaning has to repair all of these.

**A household pilot** for Wards 4 and 7 imitates the CHORUS-II data, using the literature's odds ratios directly:
LBW aOR 8.49 [4], literacy OR 0.68 [11], home birth aOR 2.26 [9], ANC → institutional delivery OR 1.59 [12].

**The answer key.** Because the hidden risk level is known, the code saves it (`ground_truth.csv`). This is the
main scientific advantage of synthetic data. You can check whether SHAP recovers the true drivers, and whether the
HMIS-based label is biased against vulnerable wards. Neither check is possible with real data.

## 4. Evidence that the synthetic data are credible

| Check | Result |
|---|---|
| Calibration against your real deck values (120 indicator × year cells, infant indicators and ANC) | median error 10.4%; municipal totals 5.9% mean error; 75% of cells within ±20% |
| Household pilot vs literature (infants followed to the first birthday) | LBW 13.7%; Penta3 timely 61.5% vs crude 90.1% (same gap as [16]); 78.4% had Penta3 and MR1 by 12 months. Only 2 neonatal deaths, too few to check the LBW odds ratio |
| Reproduces documented HMIS pathologies | negative drop-out, >100% coverage, low BCG capture, 2081/82 dip, denominator error, missing reports |
| Robustness across 5 random datasets (`multi_seed_check.py`) | see the table in section 5 |
| Face validity with municipal staff | **to do:** show 2–3 health officers the ward patterns and record their comments |

## 5. Reporting it with ADEMP (suggested structure for the methods chapter)

| ADEMP | In this thesis |
|---|---|
| **A**ims | Test whether an XGBoost + SHAP pipeline can predict short-term infant health risk from ward-level HMIS data (RQ1, H1); test whether explanations and alerts mitigate bias and complacency (RQ2, H2) |
| **D**ata-generating mechanism | Three-layer DGP above; 13 wards × 156 months; calibrated to the FY 2080/81–2082/83 decks; parameters in `synthetic_data_parameters.csv` |
| **E**stimands | Observed HMIS label (`y_high_risk_next3m`), true label (`true_high_risk_next3m`), true effects (`BETA`) |
| **M**ethods | Random baseline, Logistic Regression, Random Forest, XGBoost; time-series CV with purging; SHAP |
| **P**erformance measures | AUC-ROC, weighted F1, Brier/calibration, SHAP recovery of true drivers, false-negative rate by vulnerability group vs the true label |

**Run several datasets, not one.** Results across 5 seeds (2083, 7, 11, 23, 42):

| Model | AUC-ROC mean ± SD (range) | Weighted F1 mean ± SD |
|---|---|---|
| Random baseline | 0.50 ± 0.03 (0.46–0.53) | 0.71 ± 0.04 |
| Logistic Regression | 0.67 ± 0.08 (0.59–0.77) | 0.79 ± 0.03 |
| Random Forest | 0.71 ± 0.06 (0.66–0.78) | 0.79 ± 0.02 |
| XGBoost | 0.70 ± 0.07 (0.64–0.78) | 0.79 ± 0.02 |

XGBoost beat Logistic Regression in 5 of 5 datasets, but by only 0.031 on average. Random Forest was best in 5 of 5.
The project's default dataset (seed 2083) is a favourable draw. Report means and SDs; use seed 2083 for the
dashboard and worked examples.

## 6. Limitations — state these honestly

1. **Circularity.** The author wrote the rules that generated the data, including which variables matter. Results
   show what the method *can* recover under these assumptions, **not** how well it predicts in the real
   Budhanilkantha. Real-world validity requires re-running the pipeline on the real HMIS export.
2. **Assumptions.** Of the 83 generator parameters, 31 are grounded in the decks or the literature, 1 is a
   deliberate design choice (the fairness trap) and 51 are assumptions. The most influential assumptions are the
   illness base rates, severity weights, COVID intensity, vaccine introduction months, census proxies and the
   populations of wards without a deck. Test the important ones in a sensitivity analysis.
3. **Calibration covers 3 years only.** Earlier years and wards without a deck are modelled, not observed.
4. **Ecological level.** Ward-month aggregates cannot describe individual infants. The household pilot is
   illustrative only.
5. **The decks themselves contain errors** (e.g. Mahankal's "%" fields are counts). Where a deck value was
   implausible, the interpretation used is stated in the parameter table.

## 7. Example wording for the thesis (adapt in your own words)

> Because ward-level monthly HMIS records were not yet available, a synthetic dataset was generated using a
> knowledge-driven data-generating process, following the approach of Synthea (Walonoski et al., 2018) and
> reported using the ADEMP framework (Morris et al., 2019). Its structure and effect sizes were taken from the
> literature review (e.g. low birth weight aOR 8.49 for neonatal death; cumulative vaccine defaulting along the
> schedule), its data-quality problems from documented HMIS pathologies in Nepal and comparable settings, and its
> scale from the Budhanilkantha FY 2080/81–2082/83 annual review reports. Public-sector HMIS capture rates were
> solved per ward and year so that recorded totals reproduced the review reports (median absolute error 10.4%;
> municipal totals within 5.9% on average). All 83 generator parameters and their sources are listed in
> Appendix X. Because the latent risk is known, the data allow evaluation of explanation recovery and label bias
> that real data cannot support. Results are reported across five independently generated datasets. Conclusions
> concern the method's behaviour under stated assumptions, not real-world predictive validity, which will be
> assessed when the municipal HMIS data become available.

## 8. Using the code

```bash
python tools/make_synthetic_data.py                     # writes ./synthetic_data_output (seed 2083)
python tools/make_synthetic_data.py --out data          # regenerate the project's data folder (identical files)
python tools/make_synthetic_data.py --seed 7 --out alt  # another random dataset
python tools/multi_seed_check.py                        # robustness across 5 datasets (~3 min)
```

To change an assumption, edit its value in the `PARAMS` table at the top of `make_synthetic_data.py`, regenerate,
and rerun the pipeline. Keep the seed fixed when comparing scenarios.

## References

- Morris, T.P., White, I.R. and Crowther, M.J. (2019) 'Using simulation studies to evaluate statistical methods',
  *Statistics in Medicine*, 38(11), pp. 2074–2102. doi:10.1002/sim.8086
- Walonoski, J. et al. (2018) 'Synthea: An approach, method, and software mechanism for generating synthetic
  patients and the synthetic electronic health care record', *Journal of the American Medical Informatics
  Association*, 25(3), pp. 230–238. doi:10.1093/jamia/ocx079
- Xu, L. et al. (2019) 'Modeling tabular data using conditional GAN', *Advances in Neural Information Processing
  Systems*, 32.
- Numbered references [n] = the reference list of the literature review report.
