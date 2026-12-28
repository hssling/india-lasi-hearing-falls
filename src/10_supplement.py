import os
import json, csv
O=os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "outputs/"
tb=json.load(open(O+"table1_bias.json")); g=tb['misclass_grid']; h=json.load(open(O+"heterogeneity_fallinj.json"))
a1=json.load(open(O+"allocation_long.json")); a2=json.load(open(O+"allocation_commonlong.json")); st=json.load(open(O+"state_bayes_long.json"))
L=["# Appendix 2. Supplementary tables\n","## Table S1. Corrected risk ratio for fall injury if hearing-problem diagnosis is non-differentially misclassified (observed adjusted RR 1.43)\n","| Sensitivity | Corrected RR, Spec 0.98 | Corrected RR, Spec 0.99 | Corrected RR, Spec 1.00 | Corrected attributable fraction, % |","|---|---|---|---|---|"]
for se in ("0.2","0.3","0.35","0.4","0.5","0.6","0.7","0.8","0.9","1.0"): L.append(f"| {se} | "+" | ".join(f"{g[se+'_'+sp]:.2f}" for sp in ("0.98","0.99","1.0"))+f" | {100*tb['misclass_paf'][se+'_1.0']['paf']:.1f} |")
L.append("\nSpecificity 0.95 omitted: implies about two thirds of reported diagnoses are false positives. A sensitivity of 0.35 matches the ratio of reported diagnosis (6.9%) to modelled moderate-or-worse hearing loss (19.9%). The attributable fraction does not depend on specificity; it assumes equal risk in diagnosed and undiagnosed hearing loss. At specificity below 1.00, a sensitivity of 0.35 implies a true prevalence below 19.9%.\n")
L+=["## Table S2. Subgroup doubly robust risk differences for fall injury (pp, village-clustered 95% CI)\n","| Subgroup | Level | RD | 95% CI | n |","|---|---|---|---|---|"]
for k,v in h['subgroups'].items():
    for r in v['rows']: L.append(f"| {k} | {r[0]} | {r[1]:.2f} | {r[2]:.2f} to {r[3]:.2f} | {r[4]:,} |")
    L.append(f"| *{k}: difference first vs second* | | {v['diff_pp']:.2f} | z = {v['z']:.2f} | |")
L.append("\nCross-fitted DR-learner, out-of-fold quintiles (RD pp): "+", ".join(f"Q{q[0]} {q[1]:.1f} ({q[2]:.1f} to {q[3]:.1f})" for q in h['dr_learner']['quintiles'])+f". Top vs bottom {h['dr_learner']['top_vs_bottom_pp']:.1f} pp (z = {h['dr_learner']['z']:.2f}); calibration slope {h['dr_learner']['calibration_slope']:.2f}.\n")
L+=["## Table S3. Allocation of HTAIn-scale fittings (official 2026 45+ denominators): injuries averted over 3 years at phi = 1 and gain over pro-rata to need\n","| Allocation | State-varying effect: total (gain) | Common effect: total (gain, 95% interval) |","|---|---|---|"]
names={'pro_rata_need':'Pro-rata to need','pro_rata_population':'Pro-rata to population','atkinson_eps_0':'Epsilon 0 (maximise total)','atkinson_eps_0.5':'Epsilon 0.5','atkinson_eps_1':'Epsilon 1','atkinson_eps_2':'Epsilon 2'}
for k,n in names.items():
    x,y=a1[k],a2[k]; ci=y.get('fixed_alloc_gain_ci_pct')
    L.append(f"| {n} | {x['total_per_phi1']/1e3:.1f}k ({x['gain_vs_prorata_need_pct']:+.0f}%) | {y['total_per_phi1']/1e3:.1f}k ({y['gain_vs_prorata_need_pct']:+.1f}%"+(f"; {ci[0]:+.0f}% to {ci[2]:+.0f}%" if ci else "")+") |")
L+=["\n## Table S4. State-level shrunken estimates (alphabetical order, not a ranking; intervals are wide, so individual states should not be interpreted)\n","| State | n | Hearing prevalence % (95% CrI) | Excess annual fall-injury risk, pp (95% CrI) | Attributable fraction % (95% CrI) |","|---|---|---|---|---|"]
f=lambda v,m=100: f"{v[1]*m:.1f} ({v[0]*m:.1f} to {v[2]*m:.1f})"
for r in sorted(st['states'],key=lambda r:r['state']): L.append(f"| {r['state']} | {r['n']:,} | {f(r['prev'])} | {f(r['excess_ann'])} | {f(r['paf'])} |")
L+=["\n## Table S5. Official population aged 45 and older, 1 March 2026, by LASI unit (TGPP, National Commission on Population, report dated November 2019)\n","| Unit | Total population (m) | 45+ share % | 45+ population (m) | Source of age structure |","|---|---|---|---|---|"]
rows=list(csv.DictReader(open(O+"official_pop45_by_state.csv")))
for r in sorted(rows,key=lambda r:r['state']): L.append(f"| {r['state']} | {float(r['total_2026'])/1e6:.2f} | {100*float(r['share45_2026']):.1f} | {float(r['pop45_2026'])/1e6:.2f} | {r['source'].replace('Nct Of Delhi', 'NCT of Delhi')} |")
L.append(f"| **Total** | {sum(float(r['total_2026']) for r in rows)/1e6:,.1f} | {100*sum(float(r['pop45_2026']) for r in rows)/sum(float(r['total_2026']) for r in rows):.1f} | {sum(float(r['pop45_2026']) for r in rows)/1e6:.1f} | |")
def row(f,k,lab):
    r=json.load(open(O+f))[k]; p=r['point_logit']
    return f"| {lab} | {p['n']:,} | {p['rr']:.2f} ({r['ci_rr'][0]:.2f} to {r['ci_rr'][1]:.2f}) | {p['rd']*100:.1f} ({r['ci_rd'][0]*100:.1f} to {r['ci_rd'][1]*100:.1f}) | {p['att_rr']:.2f} ({r['ci_att_rr'][0]:.2f} to {r['ci_att_rr'][1]:.2f}) | {r['evalue_rr_point']:.2f} |"
L+=["\n## Table S6. Additional analyses added after the protocol (B = 100 cluster bootstrap each)\n","| Analysis | n | ATE RR (95% CI) | ATE RD, pp (95% CI) | ATT RR (95% CI) | E-value |","|---|---|---|---|---|---|",
    row("core_estimates_fixdef_B100_G0.json","fallinj","Fall injury, main model"),
    row("core_estimates_dropmed_B100_G0.json","fallinj","Fall injury, without dizziness and walking difficulty"),
    row("core_estimates_extra_B100_G0.json","fallinj","Fall injury, plus arthritis, neuropsychiatric diagnosis, cholesterol, sadness, word recall"),
    row("core_estimates_dropmed_B100_G0.json","fall","Any fall, without dizziness and walking difficulty"),
    row("core_estimates_extra_B100_G0.json","fall","Any fall, with added confounders"),
    row("core_estimates_nonfall_B100_G0.json","nonfall_inj","Comparison outcome: major injury from a non-fall cause (fall-caused injuries excluded)"),
    "\nA second bootstrap run of the main fall-injury model gave a risk ratio of 1.43 (1.26 to 1.62) against 1.43 (1.23 to 1.65), indicating Monte Carlo variation in the limits at B = 100.\n"]
import pandas as _pd
_T = _pd.read_csv(O + "missingness.csv")
L += ["\n## Table S7. Missing data among respondents aged 45 and older (n = 66,606) and handling in the analysis\n",
      "| Variable | Role | Missing, n | Missing, % | Handling |", "|---|---|---|---|---|"]
L += [f"| {r.label} | {r.role} | {r.n_missing:,} | {r.pct_missing:.2f} | {r.handling} |" for r in _T.itertuples()]
L += ["\nUnweighted counts. Derived fall outcomes follow the skip-pattern correction in SM1."]
import re as _re
_parts = _re.split(r"(?m)^(?=## Table S\d)", "\n".join(L)); _new = {7: 1, 5: 2, 6: 3, 1: 4, 2: 5, 4: 6, 3: 7}   # old -> new, order of first citation
_sec = {_new[int(_re.match(r"## Table S(\d)", p)[1])]: _re.sub(r"^## Table S\d", lambda m: f"## Table S{_new[int(m[0][-1])]}", p).strip() for p in _parts[1:]}
L = (_parts[0].strip() + "\n\n" + "\n\n".join(_sec[k] for k in sorted(_sec))).split("\n")
open(os.environ.get("LHF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "results/SUPPLEMENT.md","w",encoding="utf-8").write("\n".join(L)+"\n")
print("supplement rebuilt:",len(L),"lines")
