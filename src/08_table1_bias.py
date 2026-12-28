"""Table 1 (weighted descriptives by hearing status) and a misclassification sensitivity grid for the exposure (hearing problem diagnosed by a doctor).
Grid, not priors: the LASI public file has no audiometry, so the exposure item cannot be validated here.
Sensitivities of 0.2 to 0.4 cover the case where most hearing loss is undiagnosed. LASI-DAD is not used."""
import os
import sys, json, numpy as np
src = open(os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "src/01_core_estimates.py", encoding="utf-8").read()
exec(src.split("def fit_p(")[0].replace("B_LOGIT = int(sys.argv[1]) if len(sys.argv) > 1 else 200", "B_LOGIT = 0"))
ok = d.A.notna(); dd = d[ok]; w = dd.w.values; A = dd.A.values
def wm(x, m): x = np.asarray(x, float); k = ~np.isnan(x) & m; return float((w[k] * x[k]).sum() / w[k].sum())
rows = {}
def add(name, x):
    rows[name] = (wm(x, A == 1), wm(x, A == 0), wm(x, np.ones_like(A, bool)))
add('Age, mean (years)', dd.dm005.values)
add('Age 60 or older, %', (dd.dm005 >= 60).values * 100.0)
add('Female, %', (dd.dm003 == 2).values * 100.0)
add('Rural residence, %', (dd.residence == 1).values * 100.0)
add('Poorest two MPCE quintiles, %', dd.mpce_quintile.isin([1, 2]).values * 100.0)
add('Never attended school, %', (dd.dm006 == 2).values * 100.0)
add('Vision problem (above median score), %', (Xs.loc[dd.index, 'vis'] > Xs['vis'].median()).values * 100.0)
add('Dizziness, %', dd.ht229s4.fillna(0).values * 100.0)
add('Hypertension, %', (dd.ht002 == 1).values * 100.0); add('Diabetes, %', (dd.ht003 == 1).values * 100.0); add('Stroke, %', (dd.ht007 == 1).values * 100.0)
for o, lab in [('fall', 'Any fall, 2 y, %'), ('fallinj', 'Fall injury needing treatment, 2 y, %'), ('fracture', 'Fracture, 2 y, %'), ('majinj', 'Major injury, 2 y, %')]:
    add(lab, dd[o].values * 100.0)
n1, n0 = int((A == 1).sum()), int((A == 0).sum())
print(f"N total {len(dd)}; hearing problem n={n1} ({100*wm(np.ones(len(dd)),A==1)*0+100*(w[A==1].sum()/w.sum()):.1f}% weighted); without n={n0}")
print(f"{'':44s}{'Hearing':>9s}{'None':>9s}{'All':>9s}")
for k, v in rows.items(): print(f"{k:44s}{v[0]:9.1f}{v[1]:9.1f}{v[2]:9.1f}")
# misclassification grid: adjusted risks from doubly robust ATE (observed exposure) -> corrected RR for given Se/Sp (non-differential)
res = json.load(open(OUT + "core_estimates_fixdef_B100_G0.json"))['fallinj']['point_logit']
r1, r0 = res['risk_ate1'], res['risk_ate0']; p_obs = w[A == 1].sum() / w.sum()
print(f"\nobserved adjusted risks r1={r1:.3f} r0={r0:.3f} RR={r1/r0:.2f}; observed prevalence {p_obs:.3f}")
print("corrected RR if exposure is non-differentially misclassified (rows Se, cols Sp); '-' = infeasible")
grid = {}
paf = {}
for se in (0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    line = []
    for sp in (0.95, 0.98, 0.99, 1.0):
        pt = (p_obs + sp - 1) / (se + sp - 1)
        if not (0 < pt < 1): line.append('   -'); continue
        # observed exposed risk = [Se pt R1 + (1-Sp)(1-pt) R0]/p_obs ; observed unexposed = [(1-Se) pt R1 + Sp (1-pt) R0]/(1-p_obs)
        M = np.array([[se * pt, (1 - sp) * (1 - pt)], [(1 - se) * pt, sp * (1 - pt)]]); b = np.array([r1 * p_obs, r0 * (1 - p_obs)])
        try: R1, R0 = np.linalg.solve(M, b)
        except Exception: line.append('   -'); continue
        if R0 <= 0 or R1 <= 0: line.append('   -'); continue
        line.append(f"{R1/R0:4.2f}"); grid[f"{se}_{sp}"] = float(R1 / R0); paf[f"{se}_{sp}"] = dict(true_prev=float(pt), paf=float(pt * (R1 - R0) / (pt * R1 + (1 - pt) * R0)))
    print(f"Se {se:.2f}: " + "  ".join(line))
json.dump(dict(table1=rows, misclass_grid=grid, misclass_paf=paf, p_obs=float(p_obs), n=[n1, n0]), open(OUT + "table1_bias.json", "w"), indent=1)
