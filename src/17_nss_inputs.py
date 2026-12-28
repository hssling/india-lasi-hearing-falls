"""Recompute the three National Sample Survey (80th round, Schedule 25.0, Jan-Dec 2025) constants used in 03_decision_model.py.
Weights: mult / 100. Injury = ailment code 53 (accidental injury, road traffic and falls). Expenditure: Block 7 item 15 (total,
medical + transport + other non-medical), item 16 reimbursement. Usage: python 17_nss_inputs.py  (NSS80_ZIP overrides the path)."""
import glob, json, os, re, zipfile
import numpy as np, pandas as pd
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Z = os.environ.get("NSS80_ZIP") or glob.glob(os.path.join(P, "..", "data_raw", "microdata", "nss80_health", "CSV*.zip"))[0]
z = zipfile.ZipFile(Z)
def read(i): return pd.read_csv(z.open(next(k for k in z.namelist() if k.endswith(f"L{i}.csv"))), dtype=str, low_memory=False)
p, a = read(2), read(4)
p["w"], p["age"] = p.mult.astype(float) / 100, pd.to_numeric(p.b3c5)
for c in ("mult", "b6i3", "b6i5", "b7i12", "b7i15", "b7i16"): a[c] = pd.to_numeric(a[c])
a["w"] = a.mult / 100
d = a[(a.b6i5 == 53) & (a.b6i3 >= 45)]
m = lambda y, g=d: float(np.average(y, weights=g.w))
comp = d[d.b6i11 != "1"]
r = dict(pop45_weighted=float(p.w[p.age >= 45].sum()), inj_cases45_weighted=float(d.w.sum()), inj_cases45_unweighted=len(d),
         cost45_total=m(d.b7i15), cost45_total_completed=m(comp.b7i15, comp), cost45_medical=m(d.b7i12), cost45_net=m(d.b7i15 - d.b7i16), missing_cost=int(d.b7i15.isna().sum()))
src = open(os.path.join(P, "src", "03_decision_model.py"), encoding="utf-8").read()
used = {k: float(re.search(rf"^{k} = ([\d.e]+)", src, re.M)[1]) for k in ("NSS_POP_45", "NSS_INJ_HOSP_45", "NSS_COST_45")}
print(json.dumps(dict(recomputed=r, used=used), indent=1))
json.dump(r, open(os.path.join(P, "outputs", "nss80_inputs.json"), "w"), indent=1)
for k, v, tol in (("NSS_POP_45", r["pop45_weighted"], 1e-3), ("NSS_INJ_HOSP_45", r["inj_cases45_weighted"], 1e-3), ("NSS_COST_45", r["cost45_total"], 1e-3)):
    print(k, "OK" if abs(v / used[k] - 1) < tol else f"MISMATCH {v / used[k] - 1:+.2%}")
