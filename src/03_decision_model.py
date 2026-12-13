"""
Decision layer: what does a hearing-aid programme buy in fall injuries, and what does it offset?

NOT an estimate of the hearing-aid effect. LASI W1 cannot identify it (about 218 aid users among those asked). The aid effect is an
explicit transport parameter phi = share of the hearing-loss EXCESS fall-injury risk that an aid removes (phi in [0,1]); results are
shown across phi and as threshold phi*. Inputs:
  * LASI ATT risk ratio and exposed risk for 'fall needing treatment' (from 01_core_estimates.py log, bootstrap CI -> lognormal SE)
  * HTAIn policy brief Jan 2025 (verified): aid cost per person over 3 yr = INR 11,420 (one ear) / 19,420 (both ears);
    ICER INR 6,670 / 11,617 per QALY; national budget impact INR 387.9 crore per year
  * NSS 80th round (2025) hospitalised accidental injury (code 53), age 45+: mean total expenditure INR 58,110 per case;
    hospitalised cases 1.60 million weighted (survey-weighted population 327 million aged 45+, which is BELOW official counts)
Unsourced parameters are NOT invented: outpatient costs of fall injuries are left out (offset is a LOWER BOUND), and the share of
fall injuries that reach hospital is derived from the data (NSS hospitalised injuries / LASI-implied fall-injury events), an upper bound
because code 53 also contains road injuries.
Usage: python 03_decision_model.py
"""
import os
import re, json
import numpy as np

JSON_IN = os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "outputs/core_estimates_fixdef_B100_G0.json"
OUT = os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "outputs/decision_model.json"
rng = np.random.default_rng(20261214)
J = json.load(open(JSON_IN))['fallinj']          # exact values (the earlier version parsed 3-decimal log text, ~1% error)
risk_exp = J['point_logit']['risk_exposed_obs']; rr_att = J['point_logit']['att_rr']; lo, hi = J['ci_att_rr']
se_log = (np.log(hi) - np.log(lo)) / (2 * 1.96)
print(f"inputs: exposed 2-yr fall-injury risk {risk_exp:.4f}; ATT RR {rr_att:.3f} ({lo:.3f}-{hi:.3f}); SE(log) {se_log:.3f}")

# survey-weighted LASI/NSS constants (from the scripts' output; recomputed values go in the protocol)
NSS_POP_45 = 327.44e6           # NSS 80th weighted persons 45+ (under-covered vs official)
NSS_INJ_HOSP_45 = 1.5995e6      # NSS 80th weighted hospitalised code-53 cases 45+ per year
NSS_COST_45 = 58110.0           # mean total expenditure per hospitalised injury case, 45+
PREV_HEAR = 0.0693              # LASI weighted prevalence, diagnosed hearing problem, 45+
POP_FALLINJ_2Y = 0.1227         # LASI weighted 2-yr prevalence of fall injury needing treatment, 45+, CORRECTED definition (n=66,399; was 0.1104 with ht103b alone)
AID_COST = {'one_ear': 11420.0, 'both_ears': 19420.0}
HORIZON = 3.0
ANN = lambda p2: 1 - (1 - p2) ** 0.5

N = 20000
rr = np.exp(rng.normal(np.log(rr_att), se_log, N))
p2_exp = risk_exp
p2_cf = np.minimum(p2_exp / rr, p2_exp)
excess_ann = ANN(p2_exp) - ANN(p2_cf)                      # excess annual fall-injury risk attributable to hearing problem, per exposed person
events_pop_ann = ANN(POP_FALLINJ_2Y) * NSS_POP_45
h = NSS_INJ_HOSP_45 / events_pop_ann                       # share of fall injuries reaching hospital (upper bound)
print(f"derived hospitalised share h <= {h:.2f}  (events/yr {events_pop_ann/1e6:.1f} m)")
adher = 1.0   # REMOVED 2026-12-13 (independent review C2): the former U(0.5,1) factor silently scaled every figure by 0.75 and double-counted non-adherence in the ITT trial anchor. phi is now the EFFECTIVE share of the excess removed among people fitted, including partial use.

res = {'inputs': dict(risk_exp=risk_exp, rr_att=rr_att, ci=[lo, hi], h_upper=h), 'by_phi': {}}
for phi in [0.1, 0.25, 0.5, 0.75, 1.0]:
    averted_per_1000 = 1000 * excess_ann * HORIZON * phi * adher
    offset_per_person = averted_per_1000 / 1000 * h * NSS_COST_45
    r = {}
    pos = averted_per_1000 > 0
    for k, c in AID_COST.items():
        net = c - offset_per_person
        r[k] = dict(offset_pct_of_aid_cost=list(np.percentile(100 * offset_per_person / c, [2.5, 50, 97.5])),
                    cost_per_fallinj_averted_INR=list(np.percentile(c / (averted_per_1000[pos] / 1000), [2.5, 50, 97.5])))
    r['averted_per_1000_aided_3y'] = list(np.percentile(averted_per_1000, [2.5, 50, 97.5]))
    res['by_phi'][str(phi)] = r
    print(f"phi={phi:4.2f}: averted/1000 aided over 3y {np.percentile(averted_per_1000,[2.5,50,97.5]).round(1)}; "
          f"offset % of one-ear cost {np.percentile(100*offset_per_person/AID_COST['one_ear'],[2.5,50,97.5]).round(1)}; "
          f"INR per fall injury averted (one ear) {np.percentile(AID_COST['one_ear']/(averted_per_1000[averted_per_1000>0]/1000),[2.5,50,97.5]).round(-3)}")


# ---- ACHIEVE-anchored scenario (published trial evidence; transport assumptions stated) ----
# ACHIEVE secondary analysis (Lancet Public Health 2025, DOI 10.1016/S2468-2667(25)00088-X): hearing intervention (counselling + aids) vs health-education
# control, 977 US adults 70-84, 3 yr; adjusted mean falls 1.45 vs 1.98 -> difference -0.54 (95% CI -0.77 to -0.31) = relative reduction 27% (16%-39%).
# It measures NUMBER OF FALLS (not injurious falls) and is ITT in a high-income setting, so phi derived from it is an ASSUMPTION about transport.
# phi = share of the hearing-loss excess removed = min(1, rho * RR / (RR - 1)).
rho = np.clip(rng.normal(0.27, (0.389 - 0.157) / 3.92, N), 0, 0.6)
phi_ach = np.minimum(1.0, rho * rr / np.maximum(rr - 1, 1e-6))
print(f"ACHIEVE-implied phi: median {np.median(phi_ach):.2f}, 2.5-97.5% {np.percentile(phi_ach,[2.5,97.5]).round(2)}")
av = 1000 * excess_ann * HORIZON * phi_ach * adher
off = av / 1000 * h * NSS_COST_45
res['achieve_anchor'] = dict(phi=list(np.percentile(phi_ach, [2.5, 50, 97.5])), averted_per_1000_aided_3y=list(np.percentile(av, [2.5, 50, 97.5])),
                             offset_pct_one_ear=list(np.percentile(100 * off / AID_COST['one_ear'], [2.5, 50, 97.5])))
print("ACHIEVE-anchored: averted per 1,000 aided over 3y", np.percentile(av, [2.5, 50, 97.5]).round(1),
      "; hospital-cost offset % of one-ear cost", np.percentile(100 * off / AID_COST['one_ear'], [2.5, 50, 97.5]).round(1))

# break-even: phi* at which the (lower-bound) hospital-cost offset equals 100% / 10% of one-ear aid cost
per_unit = excess_ann * HORIZON * h * NSS_COST_45 * adher   # offset per person per unit phi
for frac in [0.1, 1.0]:
    ph = frac * AID_COST['one_ear'] / per_unit[per_unit > 0]
    res['phi_star_%d' % int(frac * 100)] = list(np.percentile(ph, [2.5, 50, 97.5]))
    print(f"phi* for offset = {int(frac*100)}% of aid cost: median {np.median(ph):.1f} (>1 means impossible even at phi=1)")

# HTAIn-implied scale (arithmetic only; the brief's eligibility rules are not in the 2-page document, so no population is assumed)
for k, c in AID_COST.items():
    persons = 1163.9e7 / c          # INR 1,163.9 crore over 3 years / cost per person
    res['htain_implied_persons_' + k] = persons
    for phi in [0.1, 0.5, 1.0]:
        av = persons * excess_ann * HORIZON * phi * adher
        res['htain_implied_averted_%s_phi%s' % (k, phi)] = list(np.percentile(av, [2.5, 50, 97.5]))
    print(f"HTAIn budget (INR 1,163.9 crore / 3 yr) buys ~{persons/1e6:.2f} m {k} fittings; fall injuries averted over 3 yr at phi=0.1/0.5/1.0: "
          + " / ".join(f"{np.median(persons*excess_ann*HORIZON*ph*adher)/1e3:.0f}k" for ph in [0.1, 0.5, 1.0]))
res['share_draws_excess_le_0'] = float((excess_ann <= 0).mean())
print("share of PSA draws with ATT RR <= 1 (no excess):", res['share_draws_excess_le_0'])
json.dump(res, open(OUT, "w"), indent=1, default=float)
