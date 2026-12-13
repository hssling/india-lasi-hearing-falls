# Hearing loss and fall injuries among adults aged 45+ in India (LASI Wave 1)

Code and aggregate results for: Siddalingaiah HS, Balakrishna S. *Hearing loss and fall injuries in older adults in
India: a doubly robust analysis and what a public hearing-aid programme could buy* (manuscript in preparation).

## What the analysis does
- **Exposure and outcome:** a doctor-diagnosed hearing problem and a fall injury needing treatment in the past two
  years, in the Longitudinal Ageing Study in India (LASI) Wave 1, 2017-19 (n = 66,416 aged 45+). The fall-injury
  outcome corrects a questionnaire skip pattern and reproduces the Harmonized LASI variable exactly (SM1).
- **Estimation:** doubly robust (augmented inverse-probability-weighted) risk ratios and differences for the
  population (ATE) and the exposed (ATT), stratified cluster bootstrap, gradient-boosting cross-check, E-values,
  negative-control and comparison outcomes, and a misclassification grid (`01`, `08`).
- **Mechanism and heterogeneity:** difference-method mediation through measured walk speed, grip, balance and
  dizziness (`02`); subgroup contrasts and a DR-learner ranking (`07`).
- **Burden:** a hierarchical Bayesian state model (NumPyro) rescaled to official 2026 projected populations (`04`, `09`).
- **Decision analysis:** fall injuries averted and hospital-cost offset of a one-ear hearing-aid programme at the
  Health Technology Assessment in India budget, with the aid effect an explicit assumption (`03`), and an equity-weighted
  state allocation (`05`).
- `06_lasi_dad_workspace.py` is a validation script written to run inside the LASI-DAD workspace; it is not part of the
  results reported here.

## Reproduce
- **From the shipped outputs (no microdata needed):**
  `python src/13_figures.py && python src/10_supplement.py && python verify.py`
  `verify.py` recomputes 50 reported numbers from `outputs/` and compares them with `results/expected_key_results.json`;
  `python verify.py --selftest` checks that a changed number is caught.
- **From the microdata:** request LASI Wave 1 from the International Institute for Population Sciences (IIPS) or the
  Gateway to Global Aging Data, then set `LASI_SAV` (individual file `3_LASI_W1_Individual_v4.sav`) and `LASI_BIO_ZIP`
  (IIPS zip containing `4_LASI_W1_Biomarker.sav`) and run `src/01` to `src/11` in order. Unit-level data are not
  redistributed here, in line with the LASI data-use terms.

## Notes
- Bootstrap B = 100 (mediation B = 60) and the public file lacks the sub-district sampling unit, so intervals are
  probably too narrow; this is stated in the paper.
- Table 2's fall outcomes come from the corrected-definition run (`core_estimates_fixdef_*`); major injury, fracture
  and the controls from the main run, whose definitions the correction did not change.

## Licence and citation
Code: MIT. Please cite the paper when published, and this repository via `CITATION.cff`.
