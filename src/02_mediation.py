"""
Mediation of the hearing-problem -> fall/injury association through MEASURED function (LASI W1 biomarker file).

Mediators (measured by interviewers/health workers, not self-report):
  M1 timed walk (mean of 2 trials, log seconds), M2 balance failure (semi-tandem or full tandem), M3 grip strength
  (max of 4 efforts, kg); plus self-reported persistent dizziness (M4).
Two estimators:
  (a) difference method on the log-odds scale (weighted logistic with and without mediators),
  (b) parametric g-formula (interventional-style) on the risk scale among the exposed (ATT-type):
        NDE = E[Y(1, M(0))] - E[Y(0, M(0))],  NIE = E[Y(1, M(1))] - E[Y(1, M(0))]
      mediators drawn jointly (shared residual vector / shared uniform) to keep their correlation.
Assumptions (reported, not hidden): no unmeasured exposure-outcome, mediator-outcome or exposure-mediator confounding
(cross-sectional data; mediators and outcome are both recent-past states, so ordering is NOT guaranteed - the result is
a pathway decomposition under assumptions, not proof of mechanism). Intervals: stratified cluster bootstrap (state, ssuid).
Usage: python 02_mediation.py [B]
"""
import sys, json, zipfile, warnings
import numpy as np, pandas as pd, pyreadstat
from sklearn.linear_model import LogisticRegression, LinearRegression

warnings.filterwarnings("ignore")
B = int(sys.argv[1]) if len(sys.argv) > 1 else 0
IND = os.environ.get("LASI_SAV", "data_raw/3_LASI_W1_Individual_v4.sav")
# biomarker file: extracted once from the durable IIPS zip into the system temp folder (unit-level data stay out of the project)
import os, tempfile
BIO_ZIP = os.environ.get("LASI_BIO_ZIP", "data_raw/65dc53fced0231708938236.zip")
BIO = os.path.join(tempfile.gettempdir(), "lasi_bio", "4_LASI_W1_Biomarker.sav")
if not os.path.exists(BIO):
    os.makedirs(os.path.dirname(BIO), exist_ok=True); zipfile.ZipFile(BIO_ZIP).extract("4_LASI_W1_Biomarker.sav", os.path.dirname(BIO))
OUT = os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "outputs/"
rng = np.random.default_rng(20261213)

cols = ['prim_key', 'ssuid', 'stateid', 'residence', 'mpce_quintile', 'indiaindividualweight', 'dm003', 'dm005', 'dm006',
        'dm008', 'ht002', 'ht003', 'ht005', 'ht006', 'ht007', 'ht019', 'ht021', 'ht101', 'ht102', 'ht102as7', 'ht103', 'ht103b',
        'ht104', 'ht229s4', 'ht303']
d, _ = pyreadstat.read_sav(IND, usecols=cols)
bio, _ = pyreadstat.read_sav(BIO, usecols=['prim_key', 'bm038', 'bm049_iwer', 'bm056', 'bm057', 'bm028', 'bm029', 'bm030', 'bm031'])
d = d[d.dm005 >= 45].merge(bio, on='prim_key', how='left').reset_index(drop=True)
yn = lambda s: np.where(s == 1, 1.0, np.where(s == 2, 0.0, np.nan))
d['A'] = yn(d.ht021)
d['fall'] = np.where((d.ht103 == 1) | (d.ht102as7 == 1), 1.0, np.where(d.ht103 == 2, 0.0, np.nan))
# fall injury = serious fall injury needing treatment (ht103b) OR fall-caused major injury that received treatment (ht102as7 & ht102);
# matches Harmonized LASI r1fallinj exactly (7,379 events); ht103b alone misses 785 (resolved 2026-12-12)
d['fallinj'] = np.where(d.fall == 1, np.where((d.ht103b == 1) | ((d.ht102as7 == 1) & (d.ht102 == 1)), 1.0, np.where(d.ht103b == 2, 0.0, np.nan)), np.where(d.fall == 0, 0.0, np.nan))
d['fracture'] = yn(d.ht104); d['majinj'] = yn(d.ht101)
d['w'] = d.indiaindividualweight / d.indiaindividualweight.mean()

X = pd.DataFrame(index=d.index)
X['age'] = d.dm005; X['age2'] = (d.dm005 / 10) ** 2; X['fem'] = (d.dm003 == 2).astype(float); X['rural'] = (d.residence == 1).astype(float)
for q in range(2, 6): X['mpce%d' % q] = (d.mpce_quintile == q).astype(float)
edu = d.dm008.fillna(0).where(d.dm006 != 2, 0)
for k in sorted(edu.dropna().unique())[1:]: X['edu%g' % k] = (edu == k).astype(float)
X['vis'] = d.ht019.fillna(d.ht019.median()); X['walk100'] = (d.ht303 == 1).astype(float)
for v, n in [('ht002', 'htn'), ('ht003', 'dm'), ('ht005', 'lung'), ('ht006', 'heart'), ('ht007', 'stroke')]: X[n] = (d[v] == 1).astype(float)
for s in sorted(d.stateid.dropna().unique())[1:]: X['st%g' % s] = (d.stateid == s).astype(float)
C = ((X - X.mean()) / X.std().replace(0, 1)).astype(float)

walk = d[['bm056', 'bm057']].mean(axis=1)
d['M_walk'] = np.log(walk.clip(1, 40))
# balance sequence: full tandem is only attempted by people who passed semi-tandem, so combine into ONE indicator:
# fail = failed semi-tandem OR failed full tandem; pass = passed full tandem (criterion 30 s if younger tier, 60 s if older; age-adjusted)
d['M_balance_fail'] = np.where(d.bm038 == 2, 1.0, np.where(d.bm049_iwer == 2, 1.0, np.where(d.bm049_iwer == 1, 0.0, np.nan)))
d['M_grip'] = d[['bm028', 'bm029', 'bm030', 'bm031']].max(axis=1)
d['M_dizzy'] = d.ht229s4
CONT = ['M_walk', 'M_grip']; BIN = ['M_balance_fail', 'M_dizzy']; MED = CONT + BIN
print("mediator availability:", d[MED].notna().mean().round(3).to_dict(), flush=True)

# complete cases on exposure, mediators
base = d.A.notna() & d[MED].notna().all(axis=1)
D = d[base].reset_index(drop=True); CC = C[base].reset_index(drop=True)
print("analysis n:", len(D), "exposed:", int(D.A.sum()), flush=True)
# standardise continuous mediators for the outcome models
for m in CONT: D[m + '_z'] = (D[m] - D[m].mean()) / D[m].std()
MZ = [m + '_z' for m in CONT] + BIN

groups = {st: np.asarray(g) for st, g in D.groupby('stateid').ssuid.unique().items()}
by_ssu = {s: np.asarray(ix) for s, ix in D.reset_index().groupby('ssuid')['index'].apply(list).items()}


def resample():
    out = []
    for st, ssus in groups.items():
        for s in rng.choice(ssus, size=len(ssus), replace=True): out.append(by_ssu[s])
    return np.concatenate(out)


def logit(Xm, y, w): return LogisticRegression(C=1e6, max_iter=400).fit(Xm, y, sample_weight=w)


def one(ix, y):
    sub = D.iloc[ix]; ok = sub[y].notna().values; sub = sub[ok]; ci = CC.iloc[ix][ok]
    A = sub.A.values; Y = sub[y].values; w = sub.w.values; Cm = ci.values; Mm = sub[MZ].values
    # (a) difference method
    t = logit(np.column_stack([A, Cm]), Y, w); b_tot = t.coef_[0][0]
    res = {'b_total': float(b_tot)}
    for nm, cols_ in [('walk', [0]), ('balance', [2]), ('grip', [1]), ('dizzy', [3]), ('all4', [0, 1, 2, 3]), ('balance_gait_strength', [0, 1, 2])]:
        r = logit(np.column_stack([A, Cm, Mm[:, cols_]]), Y, w); res['b_' + nm] = float(r.coef_[0][0])
    # (b) g-formula among exposed
    inter = lambda a, M: np.column_stack([np.full(len(M), a), Cm_e, M, a * M])
    om = logit(np.column_stack([A, Cm, Mm, A[:, None] * Mm]), Y, w)
    mod = {}
    for j, m in enumerate(MZ):
        Xa = np.column_stack([A, Cm])
        if m in BIN: mod[m] = logit(Xa, Mm[:, j], w)
        else:
            lr = LinearRegression().fit(Xa, Mm[:, j], sample_weight=w); mod[m] = (lr, Mm[:, j] - lr.predict(Xa))
    e = A == 1; Cm_e = Cm[e]; we = w[e]; n_e = e.sum(); u = rng.uniform(size=n_e)
    resid_idx = rng.integers(0, len(A), size=n_e)  # joint residual resampling (same person's residuals for all continuous mediators)

    def draw(a):
        cols = []
        for j, m in enumerate(MZ):
            Xa = np.column_stack([np.full(n_e, a), Cm_e])
            if m in BIN: cols.append((u < mod[m].predict_proba(Xa)[:, 1]).astype(float))
            else: lr, rs = mod[m]; cols.append(lr.predict(Xa) + rs[resid_idx])
        return np.column_stack(cols)

    M0, M1 = draw(0), draw(1)
    pY = lambda a, M: om.predict_proba(np.column_stack([np.full(n_e, a), Cm_e, M, a * M]))[:, 1]
    y11, y10, y00 = (pY(1, M1) * we).sum() / we.sum(), (pY(1, M0) * we).sum() / we.sum(), (pY(0, M0) * we).sum() / we.sum()
    res.update(dict(y11=float(y11), y10=float(y10), y00=float(y00), total=float(y11 - y00), nde=float(y10 - y00), nie=float(y11 - y10),
                    prop_med=float((y11 - y10) / (y11 - y00)) if abs(y11 - y00) > 1e-6 else None))
    return res


results = {}
for y in ['fallinj', 'fall', 'fracture', 'majinj']:
    allix = np.arange(len(D)); pt = one(allix, y)
    r = {'point': pt}
    pm = {k: 1 - pt['b_' + k] / pt['b_total'] for k in ['walk', 'balance', 'grip', 'dizzy', 'all4', 'balance_gait_strength']}
    r['pct_logodds_attenuation_point'] = pm
    if B:
        bs = [one(resample(), y) for _ in range(B)]
        for k in ['total', 'nde', 'nie']: r['ci_' + k] = list(np.percentile([b[k] for b in bs], [2.5, 97.5]))
        r['ci_prop_med'] = list(np.nanpercentile([b['prop_med'] for b in bs if b['prop_med'] is not None], [2.5, 97.5]))
        r['ci_atten_all4'] = list(np.percentile([1 - b['b_all4'] / b['b_total'] for b in bs], [2.5, 97.5]))
        r['ci_atten_bgs'] = list(np.percentile([1 - b['b_balance_gait_strength'] / b['b_total'] for b in bs], [2.5, 97.5]))
    results[y] = r
    print(y, "total RD %.3f NDE %.3f NIE %.3f prop_med %s | log-odds attenuation all5 %.2f bal/gait/str %.2f" % (
        pt['total'], pt['nde'], pt['nie'], None if pt['prop_med'] is None else round(pt['prop_med'], 2), pm['all4'], pm['balance_gait_strength']),
        r.get('ci_prop_med'), r.get('ci_atten_bgs'), flush=True)
json.dump(results, open(OUT + "mediation_B%d.json" % B, "w"), indent=1, default=float)
