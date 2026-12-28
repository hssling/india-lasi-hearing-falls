"""Crude weighted two-year risks by exposure for every outcome in Table 2 (exposed vs not exposed), and the all-ages fall counts
quoted in Supplementary Methods SM1. Same definitions as 01_core_estimates.py. Aggregate output only."""
import json, os
import numpy as np, pyreadstat
IND = os.environ.get("LASI_SAV", "data_raw/3_LASI_W1_Individual_v4.sav")
OUT = os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "outputs/"
AS = ['ht102as%d' % i for i in range(1, 9)]
d, _ = pyreadstat.read_sav(IND, usecols=['dm005', 'indiaindividualweight', 'ht021', 'ht004', 'ht025', 'ht101', 'ht102', 'ht103', 'ht103b', 'ht104'] + AS)
yn = lambda s: np.where(s == 1, 1.0, np.where(s == 2, 0.0, np.nan))
d['fall'] = np.where((d.ht103 == 1) | (d.ht102as7 == 1), 1.0, np.where(d.ht103 == 2, 0.0, np.nan))
d['fallinj'] = np.where(d.fall == 1, np.where((d.ht103b == 1) | ((d.ht102as7 == 1) & (d.ht102 == 1)), 1.0, np.where(d.ht103b == 2, 0.0, np.nan)), np.where(d.fall == 0, 0.0, np.nan))
d['fracture'], d['majinj'], d['nc_cancer'] = yn(d.ht104), yn(d.ht101), yn(d.ht004)
d['nc_teeth'] = np.where(d.ht025 == 1, 1.0, np.where(d.ht025.isin([2, 3]), 0.0, np.nan))
nf = (d[[a for a in AS if a != 'ht102as7']] == 1).any(axis=1)
d['nonfall_inj'] = np.where(d.ht101 == 2, 0.0, np.where((d.ht101 == 1) & (d.ht102as7 != 1) & nf, 1.0, np.nan))
res = {'all_ages': dict(fallers=int((d.fall == 1).sum()), non_fallers=int((d.fall == 0).sum()), fallinj=int((d.fallinj == 1).sum()),
                        missed_by_ht103b=int(((d.fallinj == 1) & (d.ht103b != 1)).sum()))}
a = d[d.dm005 >= 45].copy(); a['A'] = yn(a.ht021)
res['adults45'] = dict(n=len(a), exposure_known=int(a.A.notna().sum()), fallinj=int((a.fallinj == 1).sum()))
for y in ('fallinj', 'fall', 'majinj', 'fracture', 'nonfall_inj', 'nc_teeth', 'nc_cancer'):
    s = a[a.A.notna() & a[y].notna()]; r = [float(np.average(s[y][s.A == k], weights=s.indiaindividualweight[s.A == k])) for k in (1, 0)]
    res[y] = dict(n=len(s), exposed=r[0], unexposed=r[1], crude_rr=r[0] / r[1])
json.dump(res, open(OUT + 'crude_risks.json', 'w'), indent=1); print(json.dumps(res, indent=1))
