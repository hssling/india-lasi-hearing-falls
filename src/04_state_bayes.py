"""
State-level Bayesian layer (NumPyro): hearing-problem prevalence, fall-injury risk and the hearing -> fall-injury effect by state/UT,
with partial pooling, then g-computation to get
   * state prevalence of a diagnosed hearing problem (adults 45+),
   * per-person annual fall-injury excess risk among the exposed (benefit per fitting, before the aid-effect share phi),
   * population attributable fraction (PAF) of fall injuries and attributable annual fall-injury events.
Model (survey pseudo-likelihood: weights rescaled to mean 1 within each state, so each state's information = its sample size):
   logit P(Y=1) = a_s + b_s * A + C.gamma ;  a_s ~ N(mu_a, sig_a), b_s ~ N(mu_b, sig_b)   (non-centred)
   logit P(A=1) = c_s + C.delta ;            c_s ~ N(mu_c, sig_c)
Y = fall needing medical treatment in past 2 years (corrected fall definition).  Denominators: LASI state weights
(post-stratified to projected state populations, 2017-19) -> LASI-weighted persons 45+, NOT official 2026 projections.
Usage: python 04_state_bayes.py
"""
import os, json, numpy as np, pandas as pd, pyreadstat
import jax, jax.numpy as jnp
import numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

numpyro.set_host_device_count(2)
IND = os.environ.get("LASI_SAV", "data_raw/3_LASI_W1_Individual_v4.sav")
OUT = os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "outputs/"
cols = ['stateid', 'residence', 'mpce_quintile', 'stateindividualweight', 'dm003', 'dm005', 'dm006', 'dm008', 'ht002', 'ht003', 'ht005',
        'ht006', 'ht007', 'ht019', 'ht021', 'ht102', 'ht102as7', 'ht103', 'ht103b', 'ht303']
d, meta = pyreadstat.read_sav(IND, usecols=cols)
names = {int(k): v.split(' ', 1)[1] for k, v in meta.variable_value_labels['stateid'].items()}
d = d[d.dm005 >= 45].copy()
d['A'] = np.where(d.ht021 == 1, 1.0, np.where(d.ht021 == 2, 0.0, np.nan))
fall = np.where((d.ht103 == 1) | (d.ht102as7 == 1), 1.0, np.where(d.ht103 == 2, 0.0, np.nan))
d['Y'] = np.where(fall == 1, np.where((d.ht103b == 1) | ((d.ht102as7 == 1) & (d.ht102 == 1)), 1.0, np.where(d.ht103b == 2, 0.0, np.nan)), np.where(fall == 0, 0.0, np.nan))   # corrected fall-injury definition (see 01)
d = d.dropna(subset=['A', 'Y', 'stateindividualweight']).reset_index(drop=True)
X = pd.DataFrame(index=d.index)
X['age'] = d.dm005; X['age2'] = (d.dm005 / 10) ** 2; X['fem'] = (d.dm003 == 2).astype(float); X['rural'] = (d.residence == 1).astype(float)
for q in range(2, 6): X['mpce%d' % q] = (d.mpce_quintile == q).astype(float)
edu = d.dm008.fillna(0).where(d.dm006 != 2, 0)
for k in sorted(edu.dropna().unique())[1:]: X['edu%g' % k] = (edu == k).astype(float)
X['vis'] = d.ht019.fillna(d.ht019.median()); X['walk100'] = (d.ht303 == 1).astype(float)
for v, n in [('ht002', 'htn'), ('ht003', 'dm'), ('ht005', 'lung'), ('ht006', 'heart'), ('ht007', 'stroke')]: X[n] = (d[v] == 1).astype(float)
C = ((X - X.mean()) / X.std().replace(0, 1)).astype(float).values
sid = pd.factorize(d.stateid, sort=True)[0]; sids = sorted(d.stateid.unique()); S = len(sids)
w_raw = d.stateindividualweight.values
w = w_raw / pd.Series(w_raw).groupby(sid).transform('mean').values     # mean 1 within state
A = d.A.values.astype(np.float32); Y = d.Y.values.astype(np.float32)
print("n", len(d), "states", S, "exposed", int(A.sum()), "events", int(Y.sum()), flush=True)
Cj, sj, wj, Aj, Yj = map(jnp.asarray, (C.astype(np.float32), sid, w.astype(np.float32), A, Y))


def model():
    mu_a = numpyro.sample('mu_a', dist.Normal(-2, 1.5)); sig_a = numpyro.sample('sig_a', dist.HalfNormal(1.0))
    mu_b = numpyro.sample('mu_b', dist.Normal(0.3, 0.5)); sig_b = numpyro.sample('sig_b', dist.HalfNormal(0.5))
    if os.environ.get('COMMON') == '1': sig_b = sig_b * 0.0   # sensitivity: common effect across states
    mu_c = numpyro.sample('mu_c', dist.Normal(-3, 1.5)); sig_c = numpyro.sample('sig_c', dist.HalfNormal(1.0))
    za = numpyro.sample('za', dist.Normal(0, 1).expand([S])); zb = numpyro.sample('zb', dist.Normal(0, 1).expand([S]))
    zc = numpyro.sample('zc', dist.Normal(0, 1).expand([S]))
    a = numpyro.deterministic('a', mu_a + sig_a * za); b = numpyro.deterministic('b', mu_b + sig_b * zb)
    c = numpyro.deterministic('c', mu_c + sig_c * zc)
    g = numpyro.sample('gamma', dist.Normal(0, 1).expand([Cj.shape[1]])); dl = numpyro.sample('delta', dist.Normal(0, 1).expand([Cj.shape[1]]))
    ly = a[sj] + b[sj] * Aj + Cj @ g
    lc = c[sj] + Cj @ dl
    numpyro.factor('lik_y', (wj * dist.Bernoulli(logits=ly).log_prob(Yj)).sum())
    numpyro.factor('lik_a', (wj * dist.Bernoulli(logits=lc).log_prob(Aj)).sum())


mcmc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=int(os.environ.get('WARMUP', 400)), num_samples=int(os.environ.get('SAMPLES', 400)), num_chains=2, chain_method='parallel', progress_bar=False)
mcmc.run(jax.random.PRNGKey(int(os.environ.get('SEED', 7))))
mcmc.print_summary(exclude_deterministic=True) if False else None
smp = mcmc.get_samples(group_by_chain=False)
from numpyro.diagnostics import summary
sm = summary(mcmc.get_samples(group_by_chain=True), group_by_chain=True)
rh = {k: float(np.nanmax(v['r_hat'])) for k, v in sm.items() if k in ('mu_a', 'sig_a', 'mu_b', 'sig_b', 'mu_c', 'sig_c', 'a', 'b', 'c', 'gamma', 'delta')}
ndiv = int(mcmc.get_extra_fields()['diverging'].sum())
print("max r_hat", rh, "divergences", ndiv, flush=True)

# g-computation over a thinned set of posterior draws
idx = np.arange(0, 800, 4)  # 200 draws
sig = lambda x: 1 / (1 + np.exp(-x))
ANN = lambda p2: 1 - (1 - p2) ** 0.5
a = np.asarray(smp['a'])[idx]; b = np.asarray(smp['b'])[idx]; g = np.asarray(smp['gamma'])[idx]; c = np.asarray(smp['c'])[idx]; dl = np.asarray(smp['delta'])[idx]
rows = []
draws = {k: [] for k in ['prev', 'excess_ann', 'paf', 'events', 'n_hear', 'pop']}
for si, sidv in enumerate(sids):
    m = sid == si; Cm = C[m]; wm = w_raw[m]; Am = A[m]
    pop = wm.sum()                                   # LASI-weighted persons 45+ in state
    lin0 = a[:, [si]] + Cm @ g.T.T if False else (a[:, si][:, None] + g @ Cm.T)    # draws x persons
    p0 = sig(lin0); p1 = sig(lin0 + b[:, [si]])
    pobs = np.where(Am[None, :] == 1, p1, p0)
    wsum = wm.sum()
    prev = (sig(c[:, si][:, None] + dl @ Cm.T) * wm).sum(1) / wsum
    ex = Am == 1
    exc = (wm[ex] * (ANN(p1[:, ex]) - ANN(p0[:, ex]))).sum(1) / wm[ex].sum()      # annual excess risk per exposed person
    paf = 1 - (p0 * wm).sum(1) / (pobs * wm).sum(1)
    ev = ANN((pobs * wm).sum(1) / wsum) * pop                                     # annual fall-injury events in state (model)
    n_h = prev * pop
    for k, v in [('prev', prev), ('excess_ann', exc), ('paf', paf), ('events', ev), ('n_hear', n_h), ('pop', np.full(len(idx), pop))]: draws[k].append(v)
    q = lambda v: [float(x) for x in np.percentile(v, [2.5, 50, 97.5])]
    rows.append(dict(stateid=int(sidv), state=names.get(int(sidv), str(sidv)), n=int(m.sum()), pop45=float(pop), prev=q(prev), excess_ann=q(exc), paf=q(paf),
                     attrib_events=q(paf * ev), n_hear=q(n_h)))
    print(f"{names.get(int(sidv),sidv):28s} n={m.sum():5d} prev {np.median(prev)*100:4.1f}%  excess/yr {np.median(exc)*100:4.2f}pp  PAF {np.median(paf)*100:4.1f}%", flush=True)
np.savez(OUT + "state_draws%s.npz" % os.environ.get("TAG", ""), **{k: np.array(v) for k, v in draws.items()}, stateids=np.array(sids))
res = dict(rhat=rh, divergences=ndiv, mu_b=[float(x) for x in np.percentile(np.asarray(smp['mu_b']), [2.5, 50, 97.5])],
           sig_b=[float(x) for x in np.percentile(np.asarray(smp['sig_b']), [2.5, 50, 97.5])], states=rows)
res['national_attrib_events_ann'] = [float(x) for x in np.percentile(np.sum([np.array(draws['paf'][i]) * np.array(draws['events'][i]) for i in range(S)], axis=0), [2.5, 50, 97.5])]
res['national_events_ann'] = [float(x) for x in np.percentile(np.sum(draws['events'], axis=0), [2.5, 50, 97.5])]
json.dump(res, open(OUT + "state_bayes%s.json" % os.environ.get("TAG", ""), "w"), indent=1)
print("mu_b (log-OR) ", res['mu_b'], "sig_b", res['sig_b'], "national attributable events/yr", res['national_attrib_events_ann'], "of", res['national_events_ann'])
