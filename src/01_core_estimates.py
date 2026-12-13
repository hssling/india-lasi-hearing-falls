"""
LASI Wave 1 (2017-19): hearing problem -> falls / fall injury / fracture / major injury, adults 45+.

Core estimates for the feasibility + protocol stage (NOT a final analysis):
  * corrected fall definition (LASI skips HT103 for people who already reported a fall-related major injury;
    verified against the Harmonized LASI A.3 variable r1fall: 12,672 fallers, 60,496 non-fallers, exact match)
  * survey-weighted logistic OR, and AIPW (doubly robust) risk difference / risk ratio (ATE and ATT)
  * design-honest intervals: stratified cluster bootstrap (strata = state, clusters = ssuid)
  * E-values; negative-control outcomes
Inputs are read in place from the paths given by LASI_SAV / LASI_BIO_ZIP (no copies of unit-level data are made).
Usage: python 01_core_estimates.py [B_logit] [B_gbm]
"""
import sys, os, json, warnings
import numpy as np, pandas as pd, pyreadstat
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
IND = os.environ.get("LASI_SAV", "data_raw/3_LASI_W1_Individual_v4.sav")
OUT = os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "outputs/"
B_LOGIT = int(sys.argv[1]) if len(sys.argv) > 1 else 200
B_GBM = int(sys.argv[2]) if len(sys.argv) > 2 else 0
RNG = np.random.default_rng(20261212)

cols = ['prim_key', 'ssuid', 'stateid', 'residence', 'mpce_quintile', 'indiaindividualweight', 'dm003', 'dm005',
        'dm006', 'dm008', 'ht002', 'ht003', 'ht005', 'ht006', 'ht007', 'ht004', 'ht019', 'ht021', 'ht022', 'ht025',
        'ht101', 'ht102', 'ht102as7', 'ht103', 'ht103b', 'ht104', 'ht229s4', 'ht303',
        'ht008', 'ht009', 'ht010', 'mh201', 'mh012', 'ht102as1', 'ht102as2', 'ht102as3', 'ht102as4', 'ht102as5', 'ht102as6', 'ht102as8']
d, _ = pyreadstat.read_sav(IND, usecols=cols)
d = d[d.dm005 >= 45].copy()


def yn(s):  # LASI 1=yes 2=no
    return np.where(s == 1, 1.0, np.where(s == 2, 0.0, np.nan))


d['A'] = yn(d.ht021)
d['fall'] = np.where((d.ht103 == 1) | (d.ht102as7 == 1), 1.0, np.where(d.ht103 == 2, 0.0, np.nan))
# fall injury = serious fall injury needing treatment (ht103b) OR fall-caused major injury that received treatment (ht102as7 & ht102);
# matches Harmonized LASI r1fallinj exactly (7,379 events); ht103b alone misses 785 (resolved 2026-12-12)
d['fallinj'] = np.where(d.fall == 1, np.where((d.ht103b == 1) | ((d.ht102as7 == 1) & (d.ht102 == 1)), 1.0, np.where(d.ht103b == 2, 0.0, np.nan)), np.where(d.fall == 0, 0.0, np.nan))
d['fracture'] = yn(d.ht104)
d['majinj'] = yn(d.ht101)
d['nc_teeth'] = np.where(d.ht025 == 1, 1.0, np.where(d.ht025.isin([2, 3]), 0.0, np.nan))   # lost all teeth
d['nc_cancer'] = yn(d.ht004)                                                                 # ever cancer
# comparison outcome (added 2026-12-13, independent review C3): major injury from a NON-fall cause vs no major injury; fall-caused major injuries excluded.
# Not a strict negative control (hearing loss could plausibly raise traffic injury); it asks whether the excess is fall-specific or a general injury/reporting excess.
_nf = (d[['ht102as1', 'ht102as2', 'ht102as3', 'ht102as4', 'ht102as5', 'ht102as6', 'ht102as8']] == 1).any(axis=1)
d['nonfall_inj'] = np.where(d.ht101 == 2, 0.0, np.where((d.ht101 == 1) & (d.ht102as7 != 1) & _nf, 1.0, np.nan))
d['w'] = d.indiaindividualweight / d.indiaindividualweight.mean()

# covariates (confounders); mediators/measured tests are handled in the mediation step, not here
X = pd.DataFrame(index=d.index)
X['age'] = d.dm005; X['age2'] = (d.dm005 / 10) ** 2
X['fem'] = (d.dm003 == 2).astype(float); X['rural'] = (d.residence == 1).astype(float)
for q in range(2, 6): X['mpce%d' % q] = (d.mpce_quintile == q).astype(float)
edu = d.dm008.fillna(0).where(d.dm006 != 2, 0)  # never attended school -> level 0
for k in sorted(edu.dropna().unique())[1:]: X['edu%g' % k] = (edu == k).astype(float)
X['vis'] = d.ht019.fillna(d.ht019.median()); X['dizzy'] = d.ht229s4.fillna(0); X['walk100'] = (d.ht303 == 1).astype(float)
for v, n in [('ht002', 'htn'), ('ht003', 'dm'), ('ht005', 'lung'), ('ht006', 'heart'), ('ht007', 'stroke')]:
    X[n] = (d[v] == 1).astype(float)
if os.environ.get('EXTRA_COV') == '1':   # sensitivity: more confounders (arthritis/joint disease, neuro-psychiatric diagnosis, cholesterol, sadness, immediate word recall)
    X['arth'] = (d.ht008 == 1).astype(float); X['neuro'] = (d.ht009 == 1).astype(float); X['chol'] = (d.ht010 == 1).astype(float)
    X['sad'] = (d.mh201 == 1).astype(float); X['recall'] = d.mh012.fillna(d.mh012.median()); X['recall_miss'] = d.mh012.isna().astype(float)
if os.environ.get('DROP_MED') == '1':    # sensitivity: drop covariates that may lie on the causal path (dizziness, walking difficulty)
    X = X.drop(columns=['dizzy', 'walk100'])
for s in sorted(d.stateid.dropna().unique())[1:]: X['st%g' % s] = (d.stateid == s).astype(float)
X = X.astype(float)
Xs = (X - X.mean()) / X.std().replace(0, 1)


def fit_p(model, Xm, y, w):
    model.fit(Xm, y, sample_weight=w); return model


def aipw(df_idx, y_name, learner='logit'):
    sub = d.loc[df_idx]; ok = sub.A.notna() & sub[y_name].notna()
    idx = sub.index[ok]
    A = d.loc[idx, 'A'].values; Y = d.loc[idx, y_name].values; w = d.loc[idx, 'w'].values; Xm = Xs.loc[idx].values
    n = len(idx); mu1 = np.zeros(n); mu0 = np.zeros(n); e = np.zeros(n)
    mk = (lambda: LogisticRegression(C=1e6, max_iter=300)) if learner == 'logit' else \
         (lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=120, l2_regularization=1.0))
    folds = [(np.arange(n), np.arange(n))] if learner == 'logit' else list(KFold(5, shuffle=True, random_state=1).split(Xm))
    for tr, te in folds:
        pe = mk().fit(Xm[tr], A[tr], sample_weight=w[tr]); e[te] = pe.predict_proba(Xm[te])[:, 1]
        t1 = tr[A[tr] == 1]; t0 = tr[A[tr] == 0]
        m1 = mk().fit(Xm[t1], Y[t1], sample_weight=w[t1]); m0 = mk().fit(Xm[t0], Y[t0], sample_weight=w[t0])
        mu1[te] = m1.predict_proba(Xm[te])[:, 1]; mu0[te] = m0.predict_proba(Xm[te])[:, 1]
    e = np.clip(e, 0.01, 0.99)
    p1 = mu1 + A * (Y - mu1) / e; p0 = mu0 + (1 - A) * (Y - mu0) / (1 - e)
    W = w.sum(); r1 = (w * p1).sum() / W; r0 = (w * p0).sum() / W
    # ATT: counterfactual unexposed risk among exposed
    c0 = (w * (A * mu0 + (1 - A) * e / (1 - e) * (Y - mu0))).sum() / (w * A).sum()
    t1r = (w * A * Y).sum() / (w * A).sum()
    return dict(n=n, exposed=int(A.sum()), risk_exposed_obs=t1r, risk_ate1=r1, risk_ate0=r0, rd=r1 - r0, rr=r1 / r0,
                att_rd=t1r - c0, att_rr=t1r / c0, att_cf0=c0, pop_risk=(w * Y).sum() / W)


def logit_or(df_idx, y_name):
    sub = d.loc[df_idx]; ok = sub.A.notna() & sub[y_name].notna(); idx = sub.index[ok]
    Xm = np.column_stack([d.loc[idx, 'A'].values, Xs.loc[idx].values])
    m = LogisticRegression(C=1e6, max_iter=300).fit(Xm, d.loc[idx, y_name].values, sample_weight=d.loc[idx, 'w'].values)
    return float(np.exp(m.coef_[0][0]))


groups = {st: g for st, g in d.groupby('stateid').ssuid.unique().items()}
by_ssu = {s: np.asarray(ix) for s, ix in d.reset_index().groupby('ssuid')['index'].apply(list).items()}


def boot_idx():
    out = []
    for st, ssus in groups.items():
        pick = RNG.choice(ssus, size=len(ssus), replace=True)
        out.extend(by_ssu[s] for s in pick)
    return np.concatenate(out)


def bootstrap(fn, B):
    res = []
    for b in range(B):
        bi = boot_idx()
        # bootstrap by index relabel: rebuild frames on the resampled index (duplicates allowed)
        res.append(fn(bi))
    return res


def evalue(rr):
    rr = rr if rr >= 1 else 1 / rr
    return rr + np.sqrt(rr * (rr - 1))


def summarise(vals):
    a = np.array(vals); return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


# resampling with duplicated index labels breaks .loc; use a lightweight positional copy instead
d_full, X_full = d.copy(), Xs.copy()


def with_frame(bi, fn):
    global d, Xs
    d0, X0 = d, Xs
    d = d_full.loc[bi].reset_index(drop=True); Xs = X_full.loc[bi].reset_index(drop=True)
    try:
        return fn(d.index)
    finally:
        d, Xs = d0, X0


results = {}
import os
outs = os.environ.get('OUTCOMES', 'fall,fallinj,fracture,majinj,nc_teeth,nc_cancer,nonfall_inj').split(',')
TAG = os.environ.get('TAG', '')
print("n age>=45:", len(d), "exposed (hearing dx):", int((d.A == 1).sum()), "weighted prev:",
      round(float((d.w * (d.A == 1)).sum() / d.w[d.A.notna()].sum()), 4), flush=True)
print("fall prevalence (corrected) unweighted/weighted:", round(d.fall.mean(), 4),
      round(float((d.w * d.fall)[d.fall.notna()].sum() / d.w[d.fall.notna()].sum()), 4), flush=True)
for y in outs:
    r = {'point_logit': aipw(d.index, y, 'logit'), 'or_logit': logit_or(d.index, y)}
    if B_LOGIT:
        bs = [with_frame(boot_idx(), lambda ix: aipw(ix, y, 'logit')) for _ in range(B_LOGIT)]
        for k in ['rd', 'rr', 'att_rd', 'att_rr']:
            r['ci_' + k] = summarise([b[k] for b in bs])
        r['ci_or_logit'] = summarise([with_frame(boot_idx(), lambda ix: logit_or(ix, y)) for _ in range(min(B_LOGIT, 100))])
    r['evalue_rr_point'] = float(evalue(r['point_logit']['rr']))
    if B_LOGIT:
        lo = r['ci_rr'][0]; r['evalue_rr_ci'] = float(evalue(lo)) if lo > 1 else 1.0
    if B_GBM or os.environ.get('GBM_POINT'):
        r['point_gbm'] = aipw(d.index, y, 'gbm')
    if B_GBM:
        bs = [with_frame(boot_idx(), lambda ix: aipw(ix, y, 'gbm')) for _ in range(B_GBM)]
        for k in ['rd', 'rr', 'att_rd', 'att_rr']:
            r['gbm_ci_' + k] = summarise([b[k] for b in bs])
    results[y] = r
    p = r['point_logit']
    print(f"{y:10s} n={p['n']} exp={p['exposed']} risk_exp={p['risk_exposed_obs']:.3f} ATE RR={p['rr']:.2f} "
          f"{r.get('ci_rr')} RD={p['rd']*100:.1f}pp {r.get('ci_rd')} ATT RR={p['att_rr']:.2f} {r.get('ci_att_rr')} "
          f"OR={r['or_logit']:.2f} {r.get('ci_or_logit')} E={r['evalue_rr_point']:.2f}", flush=True)
json.dump(results, open(OUT + "core_estimates%s_B%d_G%d.json" % (TAG, B_LOGIT, B_GBM), "w"), indent=1, default=float)
