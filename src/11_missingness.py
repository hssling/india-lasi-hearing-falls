"""Per-variable missingness among adults aged >= 45 (STROBE items 12c and 14) and how each variable is handled.
Reads LASI Wave 1 in place (no microdata written); writes outputs/missingness.csv."""
import os, pandas as pd, numpy as np, pyreadstat
IND = os.environ.get("LASI_SAV", "data_raw/3_LASI_W1_Individual_v4.sav")
OUT = os.path.join(os.path.dirname(__file__), "..", "outputs", "missingness.csv")
V = [  # variable, label, role, handling in 01_core_estimates.py
 ("ht021", "Diagnosed hearing or ear problem", "exposure", "complete case"),
 ("ht104", "Fracture", "outcome", "complete case"),
 ("ht101", "Major injury", "outcome", "complete case"),
 ("dm003", "Sex", "covariate", "none missing expected"),
 ("residence", "Rural/urban", "covariate", "none missing expected"),
 ("mpce_quintile", "Consumption quintile", "covariate", "missing coded to reference quintile"),
 ("dm008", "Highest schooling level", "covariate", "missing coded as no schooling"),
 ("ht019", "Vision rating", "covariate", "median imputation"),
 ("ht229s4", "Dizziness", "covariate", "missing coded as absent"),
 ("ht303", "Difficulty walking 100 m", "covariate", "missing coded as absent"),
 ("ht002", "Hypertension", "covariate", "missing coded as absent"),
 ("ht003", "Diabetes", "covariate", "missing coded as absent"),
 ("ht005", "Chronic lung disease", "covariate", "missing coded as absent"),
 ("ht006", "Heart disease", "covariate", "missing coded as absent"),
 ("ht007", "Stroke", "covariate", "missing coded as absent"),
]
d, _ = pyreadstat.read_sav(IND, usecols=["dm005", "dm006", "ht102", "ht102as7", "ht103", "ht103b"] + [v for v, *_ in V])
d = d[d.dm005 >= 45]
# derived outcomes, defined exactly as in 01_core_estimates.py (ht103 is skipped when a fall-caused major injury was already reported)
d["fall"] = np.where((d.ht103 == 1) | (d.ht102as7 == 1), 1.0, np.where(d.ht103 == 2, 0.0, np.nan))
d["fallinj"] = np.where(d.fall == 1, np.where((d.ht103b == 1) | ((d.ht102as7 == 1) & (d.ht102 == 1)), 1.0, np.where(d.ht103b == 2, 0.0, np.nan)), np.where(d.fall == 0, 0.0, np.nan))
V[1:1] = [("fall", "Any fall in past two years (derived)", "outcome", "complete case"),
          ("fallinj", "Fall injury needing treatment (derived)", "outcome", "complete case")]
rows = []
for v, lab, role, how in V:
    s = d[v]
    if v == "dm008": s = s.where(d.dm006 != 2, 0)          # never attended school: level not asked
    n_miss = int(s.isna().sum())
    rows.append(dict(variable=v, label=lab, role=role, n_eligible=len(s), n_missing=n_miss,
                     pct_missing=round(100 * n_miss / len(s), 2), handling=how))
T = pd.DataFrame(rows); T.to_csv(OUT, index=False); print(T.to_string(index=False))
