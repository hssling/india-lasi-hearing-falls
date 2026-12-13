"""Official-denominator rescaling of the state model's absolute numbers (attributable events, hearing-problem persons).
Source of denominators: Technical Group on Population Projections (National Commission on Population), Population Projections for India and States
2011-2036 (report dated November 2019): Table 18 (age-sex by state, 1 March) and Table 21 (all units). Built from the PDF in injury_india_public_health/data_raw by word coordinates;
age sums reproduce the printed state totals to rounding and the 36 LASI units sum to 1,423.8 m vs the report's India total 1,423.4 m (2026).
45+ for 22 units from their own age tables; Sikkim, Arunachal, Nagaland, Manipur, Mizoram, Tripura, Meghalaya use the combined NE-states age structure;
Goa, Lakshadweep, Puducherry, A&N, Chandigarh, Daman & Diu, DNH use a neighbouring state's structure (about 1.4% of India's people; labelled proxy).
J&K includes Ladakh (LASI 2017-19 predates the UT)."""
import os
import numpy as np, json, csv, sys
OUT = os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "outputs/"
RES = {}
for TAG in ("", "_long", "_common", "_commonlong"):
    D = np.load(OUT + "state_draws%s.npz" % TAG); J = json.load(open(OUT + "state_bayes%s.json" % TAG)); names = [r['state'] for r in J['states']]
    off = {r['state']: float(r['pop45_2026']) for r in csv.DictReader(open(OUT + "official_pop45_by_state.csv"))}
    sc = (np.array([off[n] for n in names]) / D['pop'][:, 0])[:, None]
    att = (D['paf'] * D['events'] * sc).sum(0); ev = (D['events'] * sc).sum(0); nh = (D['n_hear'] * sc).sum(0); pa = att / ev
    q = lambda v, m=1: [round(float(x) * m, 1) for x in np.percentile(v, [2.5, 50, 97.5])]
    print(f"[{TAG or 'state-varying'}] official 45+ (2026) {sum(off.values())/1e6:.1f} m | fall injuries/yr {q(ev,1e-6)} m | attributable/yr {q(att,1e-3)} thousand | PAF % {q(pa,100)} | hearing-problem persons {q(nh,1e-6)} m")
    RES[TAG or "state_varying"] = dict(pop45_2026_m=round(sum(off.values()) / 1e6, 1), fall_injuries_per_year_m=q(ev, 1e-6),
                                     attributable_per_year_thousand=q(att, 1e-3), paf_pct=q(pa, 100), hearing_problem_persons_m=q(nh, 1e-6))
json.dump(RES, open(OUT + "official_denominator_totals.json", "w"), indent=1)
