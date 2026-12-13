"""
Equity-aware allocation of a notional hearing-aid budget across states/UTs (follows the house convention of
meta_cross_injury_portfolio_india/src/welfare.py: Atkinson over PER-CAPITA benefit, population-share weights, equity ONLY in epsilon;
burden/need weights are not used inside the welfare function).

Benefit per fitting in state s (per unit of the aid-effect share phi, phi cancels in the allocation):
    b_s = excess annual fall-injury risk among exposed in s  x 3-year horizon     (from 04_state_bayes.py draws)
Decision: x_s fittings, sum x_s = F  (F = HTAIn budget INR 1,163.9 crore / one-ear cost INR 11,420, arithmetic only),
          x_s <= cap * N_hear_s (uptake ceiling), x_s >= floor * pro-rata-by-need share (keeps every state funded; needed for eps >= 1).
Welfare: W_eps = [ sum_s pi_s d_s^(1-eps) ]^(1/(1-eps)),  d_s = b_s x_s / pop_s,  pi_s = pop_s / sum pop   (eps = 1: geometric).
Solved exactly by KKT bisection (concave, separable). eps = 0 is the utilitarian solution (maximum total injuries averted).
Comparators: pro-rata to need (hearing-problem persons), pro-rata to population.
"""
import json, numpy as np
OUT = os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "outputs/"
import os
TAG = os.environ.get("TAG", "")
D = np.load(OUT + "state_draws%s.npz" % TAG); J = json.load(open(OUT + "state_bayes%s.json" % TAG))
names = [r['state'] for r in J['states']]
import csv
# OFFICIAL denominators: TGPP (National Commission on Population) projected 45+ population, 1 March 2026, by state (outputs/official_pop45_by_state.csv;
# built by 09_official_denominators.py). LASI-weighted counts are rescaled state by state; per-person risks are unchanged.
off = {r['state']: float(r['pop45_2026']) for r in csv.DictReader(open(OUT + "official_pop45_by_state.csv"))}
pop_lasi = D['pop'][:, 0]; pop = np.array([off[n] for n in names]); scale = pop / pop_lasi
exc = D['excess_ann'].T; nh = D['n_hear'].T * scale        # saved as S x draws -> draws x S; hearing-problem persons on the official base
S = exc.shape[1]; HOR = 3.0
F = 1163.9e7 / 11420.0; CAP = 0.5; FLOOR = 0.25
P = pop.sum(); pi = pop / P


def welfare(d, eps):
    d = np.maximum(d, 1e-12)
    return float(np.exp((pi * np.log(d)).sum())) if abs(eps - 1) < 1e-9 else float(((pi * d ** (1 - eps)).sum()) ** (1 / (1 - eps)))


def solve(b, nhear, eps):
    lo = FLOOR * F * nhear / nhear.sum(); hi = CAP * nhear
    hi = np.maximum(hi, lo)
    if eps == 0:                                   # greedy: fill highest benefit first above floors
        x = lo.copy(); rem = F - x.sum()
        for s in np.argsort(-b):
            add = min(hi[s] - x[s], rem); x[s] += add; rem -= add
            if rem <= 1e-9: break
        return x
    def x_of(lam):                                 # d_s = (b_s/(P lam))^(1/eps), x_s = d_s pop_s / b_s
        d = (b / (P * lam)) ** (1 / eps); return np.clip(d * pop / b, lo, hi)
    a_, b_ = 1e-30, 1e30
    for _ in range(300):
        m = np.sqrt(a_ * b_)
        if x_of(m).sum() > F: a_ = m
        else: b_ = m
    return x_of(np.sqrt(a_ * b_))


bm = (exc * HOR).mean(0); nhm = nh.mean(0)
sets = {}
sets['pro_rata_need'] = F * nhm / nhm.sum()
sets['pro_rata_population'] = np.minimum(F * pop / P, CAP * nhm)
for eps in [0, 0.5, 1, 2]: sets['atkinson_eps_%g' % eps] = solve(bm, nhm, eps)
res = {}
print(f"F = {F/1e6:.2f} m fittings; cap {CAP:.0%} of hearing-problem persons; floor {FLOOR:.0%} of need share")
for k, x in sets.items():
    # rescale pro-rata to the exact budget if the cap bound
    x = x * (F / x.sum()) if k.startswith('pro_rata') else x
    d = bm * x / pop
    tot = float((bm * x).sum())
    # posterior distribution of total benefit for this allocation
    tot_draws = ((exc * HOR) * x).sum(1)
    res[k] = dict(total_per_phi1=tot, total_ci=[float(v) for v in np.percentile(tot_draws, [2.5, 50, 97.5])],
                  d_min_per_100k=float(d.min() * 1e5), d_max_per_100k=float(d.max() * 1e5), atkinson_W_eps1=welfare(d, 1.0),
                  top5=[names[i] for i in np.argsort(-x / nhm)[:5]], bottom5=[names[i] for i in np.argsort(x / nhm)[:5]])
    print(f"{k:22s} total averted (phi=1, 3y) {tot/1e3:7.1f}k [{np.percentile(tot_draws,2.5)/1e3:.0f}-{np.percentile(tot_draws,97.5)/1e3:.0f}k]  per 100k pop: min {d.min()*1e5:6.1f} max {d.max()*1e5:6.1f}  W(eps=1) {welfare(d,1.0)*1e5:6.1f}")
base = res['pro_rata_need']['total_per_phi1']
for k in sets: res[k]['gain_vs_prorata_need_pct'] = 100 * (res[k]['total_per_phi1'] / base - 1)
print({k: round(v['gain_vs_prorata_need_pct'], 1) for k, v in res.items()})
# heterogeneity of benefit per fitting across states
print("benefit per fitting (injuries averted per 1,000 fittings at phi=1, 3y): min/median/max across states:",
      np.round(1000 * np.array([bm.min(), np.median(bm), bm.max()]), 1))
# honest stability check: allocation FIXED at posterior-mean benefits, then scored on every posterior draw
# (re-optimising on each draw would beat pro-rata trivially).
for k in ['atkinson_eps_0','atkinson_eps_0.5','atkinson_eps_2','pro_rata_population']:
    tot = ((exc * HOR) * sets[k]).sum(1); base_d = ((exc * HOR) * sets['pro_rata_need']).sum(1)
    res[k]['fixed_alloc_beats_prorata_need_share'] = float((tot > base_d).mean())
    res[k]['fixed_alloc_gain_ci_pct'] = [float(v) for v in np.percentile(100 * (tot / base_d - 1), [2.5, 50, 97.5])]
    print(k, 'fixed-allocation gain vs pro-rata-need, % [2.5,50,97.5]:', np.round(res[k]['fixed_alloc_gain_ci_pct'], 1), 'share of draws better:', res[k]['fixed_alloc_beats_prorata_need_share'])
json.dump(res, open(OUT + "allocation%s.json" % TAG, "w"), indent=1)
np.savetxt(OUT + "allocation_by_state%s.csv" % TAG, np.column_stack([np.arange(S)] + [sets[k] for k in sets]), delimiter=',',
           header='idx,' + ','.join(sets.keys()), comments='')
open(OUT + "allocation_state_names.txt", "w").write("\n".join(names))
