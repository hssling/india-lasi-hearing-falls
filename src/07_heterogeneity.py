"""
Who benefits most? Heterogeneity of the hearing-loss -> fall-injury absolute risk difference (doubly robust scores, cluster-robust CIs).
Policy use: prioritisation of aid fitting by risk group (and an honest check on whether targeting is worth anything), not a causal claim
about aid effects. Reuses the data preparation of 01_core_estimates.py (executed up to the estimator definitions).

Outputs: subgroup AIPW risk differences with village/ward-clustered 95% CI + interaction tests; cross-fitted DR-learner CATE by quintile
(out-of-fold, so the quintile gradient is not overfit); a calibration test of whether the predicted CATE ranking is real.
Usage: python 07_heterogeneity.py [outcome=fallinj]
"""
import os
import sys, json, numpy as np
src = open(os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "src/01_core_estimates.py", encoding="utf-8").read()
exec(src.split("def fit_p(")[0].replace("B_LOGIT = int(sys.argv[1]) if len(sys.argv) > 1 else 200", "B_LOGIT = 0"))
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
Y_NAME = sys.argv[1] if len(sys.argv) > 1 else 'fallinj'

ok = d.A.notna() & d[Y_NAME].notna()
dd = d[ok].reset_index(drop=True); XX = Xs[ok].reset_index(drop=True)
A = dd.A.values; Y = dd[Y_NAME].values; w = dd.w.values; n = len(dd)
# nuisance models (logistic, weighted) -> AIPW scores for the risk difference
Xm = XX.values
e = LogisticRegression(C=1e6, max_iter=300).fit(Xm, A, sample_weight=w).predict_proba(Xm)[:, 1]; e = np.clip(e, 0.01, 0.99)
m1 = LogisticRegression(C=1e6, max_iter=300).fit(Xm[A == 1], Y[A == 1], sample_weight=w[A == 1]); mu1 = m1.predict_proba(Xm)[:, 1]
m0 = LogisticRegression(C=1e6, max_iter=300).fit(Xm[A == 0], Y[A == 0], sample_weight=w[A == 0]); mu0 = m0.predict_proba(Xm)[:, 1]
psi = (mu1 + A * (Y - mu1) / e) - (mu0 + (1 - A) * (Y - mu0) / (1 - e))          # individual DR score for the risk difference
print(f"{Y_NAME}: n={n}, overall weighted ATE RD = {100*(w*psi).sum()/w.sum():.2f} pp")


def cl_mean(mask, label):
    """weighted mean of psi in subgroup with village/ward-clustered SE (ratio estimator)"""
    ww = w * mask; mu = (ww * psi).sum() / ww.sum()
    u = ww * (psi - mu) / ww.sum()
    s = dd.ssuid.values; tot = {}
    for si, ui in zip(s, u): tot[si] = tot.get(si, 0.0) + ui
    se = np.sqrt(sum(v * v for v in tot.values()) * len(tot) / max(len(tot) - 1, 1))
    return mu, se


def contrast(m1_, m2_):
    a, sa = cl_mean(m1_, ''); b, sb = cl_mean(m2_, '')       # independent clusters assumed across disjoint subgroups (approx.; conservative not guaranteed)
    z = (a - b) / np.sqrt(sa ** 2 + sb ** 2); return a - b, z


subs = {
    'sex': [('female', dd.dm003.values == 2), ('male', dd.dm003.values == 1)],
    'age': [('45-59', (dd.dm005 < 60).values), ('60-74', ((dd.dm005 >= 60) & (dd.dm005 < 75)).values), ('75+', (dd.dm005 >= 75).values)],
    'residence': [('rural', dd.residence.values == 1), ('urban', dd.residence.values != 1)],
    'wealth (MPCE quintile)': [('poorest 2', dd.mpce_quintile.isin([1, 2]).values), ('middle', (dd.mpce_quintile == 3).values), ('richest 2', dd.mpce_quintile.isin([4, 5]).values)],
    'vision problem': [('vision problem', (XX['vis'] > XX['vis'].median()).values), ('none/mild', (XX['vis'] <= XX['vis'].median()).values)],
}
out = {'overall_rd_pp': float(100 * (w * psi).sum() / w.sum()), 'subgroups': {}}
for k, lst in subs.items():
    rows = []
    for lab, m in lst:
        mu, se = cl_mean(m.astype(float), lab); rows.append((lab, 100 * mu, 100 * (mu - 1.96 * se), 100 * (mu + 1.96 * se), int(m.sum())))
        print(f"  {k:24s} {lab:16s} RD {100*mu:5.2f} pp ({100*(mu-1.96*se):5.2f} to {100*(mu+1.96*se):5.2f}) n={int(m.sum())}")
    dlt, z = contrast(lst[0][1].astype(float), lst[1][1].astype(float))
    print(f"    difference {lst[0][0]} vs {lst[1][0]}: {100*dlt:.2f} pp, z={z:.2f}")
    out['subgroups'][k] = dict(rows=rows, diff_pp=float(100 * dlt), z=float(z))

# cross-fitted DR-learner: CATE(x) = E[psi | x]; out-of-fold predictions; quintile gradient and a calibration regression
pred = np.zeros(n)
for tr, te in KFold(5, shuffle=True, random_state=7).split(Xm):
    g = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=2.0).fit(Xm[tr], psi[tr], sample_weight=w[tr])
    pred[te] = g.predict(Xm[te])
q = np.digitize(pred, np.quantile(pred, [0.2, 0.4, 0.6, 0.8]))
print("DR-learner CATE quintiles (out-of-fold ranking), observed AIPW RD in each, pp:")
qrows = []
for k in range(5):
    mu, se = cl_mean((q == k).astype(float), ''); qrows.append((k + 1, 100 * mu, 100 * (mu - 1.96 * se), 100 * (mu + 1.96 * se)))
    print(f"  Q{k+1}: {100*mu:5.2f} pp ({100*(mu-1.96*se):5.2f} to {100*(mu+1.96*se):5.2f})")
top, bot = (q == 4).astype(float), (q == 0).astype(float)
dlt, z = contrast(top, bot); print(f"  top vs bottom quintile: {100*dlt:.2f} pp, z={z:.2f}  (|z|<2 => no reliable targeting gradient)")
# calibration: slope of psi on out-of-fold prediction (1 = well calibrated, 0 = no signal)
pc = pred - np.average(pred, weights=w); slope = np.sum(w * pc * (psi - np.average(psi, weights=w))) / np.sum(w * pc * pc)
print(f"  calibration slope of observed score on predicted CATE = {slope:.2f}")
out['dr_learner'] = dict(quintiles=qrows, top_vs_bottom_pp=float(100 * dlt), z=float(z), calibration_slope=float(slope))
json.dump(out, open(OUT + "heterogeneity_%s.json" % Y_NAME, "w"), indent=1, default=float)
