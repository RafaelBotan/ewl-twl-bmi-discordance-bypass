# Baseline BMI and discordant weight-loss classification after gastric bypass

Analysis code and aggregated (non-identifiable) results for the study **"Baseline BMI and
discordant weight-loss classification after gastric bypass: algebraic derivation and dual-cohort
validation"** (target journal: Surgery for Obesity and Related Diseases, SOARD).

## Summary
Fixed percent-excess-weight-loss (%EWL) thresholds are algebraically coupled to baseline BMI:
`%EWL = %TWL × BMI₀ / (BMI₀ − 25)`. Any fixed %EWL cut-off therefore imposes a %TWL requirement
that rises with baseline BMI. We derive the general crossover formula
`BMI_cross = 25 × EWL_cut / (EWL_cut − TWL_cut)` and quantify the resulting classification
discordance in two independent gastric bypass cohorts (primary N=726; validation N=691).

## Key results (aggregated)
- TWL-only discordance (≥20%TWL but <75%EWL): 26.9% (primary), 18.2% (validation).
- Odds of discordance per 5 kg/m²: 4.17 (primary), 2.80 (validation); BMI×cohort interaction p=0.019.
- Discordance is algebraically impossible below BMI 34.1 (crossover for 20/75).
- Validation-cohort gradient robust under inverse-probability weighting (OR 2.65, bootstrap 95% CI
  2.17–3.48) and algebra-constrained MNAR scenarios; these sensitivity analyses are **post hoc**
  (audit-motivated), the validation follow-up weights are free-text-extracted and not independently
  validated, and residual outcome-dependent bias cannot be excluded.

## Repository structure
```
scripts/   analise_revisao_v6.py   # master analysis (reads local source bases; not included)
tables/    Tab1_baseline, Tab2_outcomes, Tab_threshold_sensitivity, Tab_selection_sensitivity (CSV, aggregated)
figures/   fig1_theoretical_curves, fig2_discordance_zone, fig3_spline_probability (PNG)
```

## Reproducibility
Python 3.13 with `pandas`, `numpy`, `scipy`, `statsmodels`, `patsy`, `matplotlib`, `python-docx`.
The analysis script reads two source super-bases (one per cohort). **Individual-level patient data
are NOT included** and cannot be shared publicly due to the Brazilian General Data Protection Law
(LGPD). De-identified data requests should be directed to the corresponding author.

## Sensitivity analyses
Inverse-probability weighting and algebra-constrained missing-not-at-random scenarios were added
**post hoc**, motivated by an internal methodological audit, to assess robustness of the
validation-cohort gradient to its lower follow-up. They are not pre-specified analyses.

## Citation
See `CITATION.cff`. Repository: https://github.com/RafaelBotan/ewl-twl-bmi-discordance-bypass · Corresponding author: Rafael de Negreiros Botan (oncologista@gmail.com).

## License
Code released under the MIT License (see `LICENSE`).
