"""Independent check of the reported numbers against the pipeline outputs.

Recomputes each reported number from the output files and checks that the expected string appears in the manuscript
or supplement (matched on number boundaries, so "4.8" cannot match "14.89"). In the public repository, where the
manuscript is not shipped, the strings are compared with results/expected_key_results.json instead.
Usage: python verify.py            (manuscript if present, else frozen expected results)
       python verify.py --freeze   (write results/expected_key_results.json from the current outputs)
       python verify.py --selftest (alters one number and requires a failure)
Exit code 1 on any failure.
"""
import json, math, os, pathlib, re, sys

P = pathlib.Path(__file__).resolve().parent
O = P / "outputs"
MS = P / "manuscript" / os.environ.get("MS_FILE", "MANUSCRIPT_IP_2026-12-28.md")
SUP = P / "manuscript" / "SUPPLEMENT_v0.5_2026-12-28.md"
SM = P / "manuscript" / "SUPPLEMENTARY_METHODS_v0.5_2026-12-28.md"
FROZEN = P / "results" / "expected_key_results.json"


def j(name):
    return json.load(open(O / name, encoding="utf-8"))


def r2(x): return f"{x:.2f}"
def r1(x): return f"{x:.1f}"
def pc(x): return f"{100 * x:.0f}"                       # proportion -> whole percent
def ci2(v, lo, hi, sep=" to "): return f"{r2(v)} ({r2(lo)}{sep}{r2(hi)})"
def thou(x): return f"{x:,.0f}"


def expected():
    C, CN, CD, CX = (j(f"core_estimates_{t}_B100_G0.json") for t in ("fixdef", "nonfall", "dropmed", "extra"))
    D, M, H = j("decision_model.json"), j("mediation_B60.json"), j("heterogeneity_fallinj.json")
    SB, OD, T1 = j("state_bayes_long.json"), j("official_denominator_totals.json")["_long"], j("table1_bias.json")
    AC, AL = j("allocation_commonlong.json"), j("allocation_long.json")
    C0 = j("core_estimates_B100_G0.json")   # outcomes not affected by the fall-definition fix (major injury, fracture, controls)
    C["majinj"], C["fracture"], C["nc_teeth"], C["nc_cancer"] = C0["majinj"], C0["fracture"], C0["nc_teeth"], C0["nc_cancer"]
    fi, fa, mj, fr = C["fallinj"], C["fall"], C["majinj"], C["fracture"]
    pt = lambda o, k: o["point_logit"][k]
    t1 = T1["table1"]; dm = M["fallinj"]
    mu = [math.exp(x) for x in SB["mu_b"]]
    phi = lambda p, k: D["by_phi"][p][k] if k == "averted_per_1000_aided_3y" else D["by_phi"][p]["one_ear"][k]
    out = [
        ("n", f"Of {T1['n'][0] + T1['n'][1]:,} respondents, {T1['n'][0]:,}"),
        ("crude fall injury", f"{r1(t1['Fall injury needing treatment, 2 y, %'][0])}% vs {r1(t1['Fall injury needing treatment, 2 y, %'][1])}%"),
        ("crude any fall", f"any fall ({r1(t1['Any fall, 2 y, %'][0])}% vs {r1(t1['Any fall, 2 y, %'][1])}%)"),
        ("crude fracture", f"fracture ({r1(t1['Fracture, 2 y, %'][0])}% vs {r1(t1['Fracture, 2 y, %'][1])}%)"),
        ("crude major", f"major injury ({r1(t1['Major injury, 2 y, %'][0])}% vs {r1(t1['Major injury, 2 y, %'][1])}%)"),
        ("age", f"mean {r1(t1['Age, mean (years)'][0])} vs {r1(t1['Age, mean (years)'][1])} years"),
        ("ATE RR fall injury", f"ATE risk ratio {r2(pt(fi, 'rr'))} (95% CI {r2(fi['ci_rr'][0])} to {r2(fi['ci_rr'][1])})"),
        ("ATE RD fall injury", f"risk difference {r1(100 * pt(fi, 'rd'))} percentage points ({r1(100 * fi['ci_rd'][0])} to {r1(100 * fi['ci_rd'][1])})"),
        ("ATT RR fall injury", f"ATT risk ratio {ci2(pt(fi, 'att_rr'), *fi['ci_att_rr'])}"),
        ("GBM cross-check", f"(ATE {r2(fi['point_gbm']['rr'])})"),
        ("E-value", f"{r2(fi['evalue_rr_point'])} ({r2(fi['evalue_rr_ci'])})"),
        ("any fall RR", f"{ci2(pt(fa, 'rr'), *fa['ci_rr'])}"),
        ("any fall ATT", f"{ci2(pt(fa, 'att_rr'), *fa['ci_att_rr'])}"),
        ("major injury RR", f"{ci2(pt(mj, 'rr'), *mj['ci_rr'])}"),
        ("fracture", f"ATE {r2(pt(fr, 'rr'))}, {r2(fr['ci_rr'][0])} to {r2(fr['ci_rr'][1])}; ATT {r2(pt(fr, 'att_rr'))}, {r2(fr['ci_att_rr'][0])} to {r2(fr['ci_att_rr'][1])}"),
        ("teeth control", f"{ci2(pt(C['nc_teeth'], 'rr'), *C['nc_teeth']['ci_rr'])}"),
        ("cancer control", f"risk ratio {r2(pt(C['nc_cancer'], 'rr'))}, 95% CI {r2(C['nc_cancer']['ci_rr'][0])} to {r2(C['nc_cancer']['ci_rr'][1])}"),
        ("non-fall comparison", f"ATE risk ratio {r2(pt(CN['nonfall_inj'], 'rr'))}, 95% CI {r2(CN['nonfall_inj']['ci_rr'][0])} to {r2(CN['nonfall_inj']['ci_rr'][1])}; n = {pt(CN['nonfall_inj'], 'n'):,}"),
        ("drop mediators", f"ATE risk ratio {r2(pt(CD['fallinj'], 'rr'))}, {r2(CD['fallinj']['ci_rr'][0])} to {r2(CD['fallinj']['ci_rr'][1])}"),
        ("extra covariates", f"({r2(pt(CX['fallinj'], 'rr'))}, {r2(CX['fallinj']['ci_rr'][0])} to {r2(CX['fallinj']['ci_rr'][1])};"),
        ("misclassification range", f"from {r2(T1['misclass_grid']['1.0_1.0'])} to {r2(max(v for k, v in T1['misclass_grid'].items() if float(k.split('_')[1]) >= 0.98 and float(k.split('_')[0]) >= 0.5))}"),
        ("misclassification Se 0.35", f"corrected risk ratio was {r2(T1['misclass_grid']['0.35_1.0'])} and the attributable fraction {r1(100 * T1['misclass_paf']['0.35_1.0']['paf'])}%, against {r1(100 * T1['misclass_paf']['1.0_1.0']['paf'])}% uncorrected"),
        ("mediation pp", f"{r1(100 * dm['point']['nie'])} percentage points of a {r1(100 * dm['point']['total'])}-point"),
        ("mediation share", f"about {pc(dm['point']['prop_med'])}% of the excess"),
        ("attenuation all4", f"by {pc(dm['pct_logodds_attenuation_point']['all4'])}% (95% CI {pc(dm['ci_atten_all4'][0])}% to {pc(dm['ci_atten_all4'][1])}%)"),
        ("attenuation bgs", f"by {r1(100 * dm['pct_logodds_attenuation_point']['balance_gait_strength'])}% ({r1(100 * dm['ci_atten_bgs'][0])}% to {r1(100 * dm['ci_atten_bgs'][1])}%)"),
        ("subgroup wealth z", f"z = {r2(H['subgroups']['wealth (MPCE quintile)']['z'])}"),
        ("subgroup vision z", f"z = {r2(H['subgroups']['vision problem']['z'])}"),
        ("dr learner", f"{r1(H['dr_learner']['top_vs_bottom_pp'])} points, z = {r2(H['dr_learner']['z'])}; calibration slope {r2(H['dr_learner']['calibration_slope'])}"),
        ("state OR", f"odds ratio of {r2(mu[1])} ({r2(mu[0])} to {r2(mu[2])})"),
        ("rhat", f"r-hat at most {math.ceil(100 * max(SB['rhat'].values())) / 100:.2f}"),
        ("divergences", "no divergent transitions" if SB["divergences"] == 0 else f"{SB['divergences']} divergent"),
        ("PAF", f"about {r1(OD['paf_pct'][1])}% of fall injuries (95% interval {r1(OD['paf_pct'][0])}% to {r1(OD['paf_pct'][2])}%"),
        ("pop 45+", f"{OD['pop45_2026_m']} million;"),
        ("fall injuries/yr", f"about {OD['fall_injuries_per_year_m'][1]} million people with a fall injury"),
        ("attributable/yr", f"roughly {thou(round(OD['attributable_per_year_thousand'][1], -1) * 1000)} ({thou(round(OD['attributable_per_year_thousand'][0]) * 1000)} to {thou(round(OD['attributable_per_year_thousand'][2]) * 1000)})"),
        ("hearing persons", f"about {OD['hearing_problem_persons_m'][1]} million people have a diagnosed"),
        ("fittings", f"about {D['htain_implied_persons_one_ear'] / 1e6:.2f} million one-ear fittings"),
    ]
    for p in ("0.1", "0.5", "1.0"):
        a, o = phi(p, "averted_per_1000_aided_3y"), phi(p, "offset_pct_of_aid_cost")
        out.append((f"averted phi {p}", f"{r1(a[1])} ({r1(a[0])} to {r1(a[2])}) | {r1(o[1])} ({r1(o[0])} to {r1(o[2])})"))
        out.append((f"scale phi {p}", f"about {thou(round(D['htain_implied_averted_one_ear_phi' + p][1], -4))} |"))
    A = D["achieve_anchor"]
    out += [
        ("trial scenario", f"(median {r2(A['phi'][1])}) | {r1(A['averted_per_1000_aided_3y'][1])} ({r1(A['averted_per_1000_aided_3y'][0])} to {r1(A['averted_per_1000_aided_3y'][2])}) | {r1(A['offset_pct_one_ear'][1])} ({r1(A['offset_pct_one_ear'][0])} to {r1(A['offset_pct_one_ear'][2])})"),
        ("break-even", f"about {10 * D['phi_star_10'][1]:.0f} times (95% interval {10 * D['phi_star_10'][0]:.0f} to {10 * D['phi_star_10'][2]:.0f})"),
        ("prorata benchmark", f"about {thou(round(AC['pro_rata_need']['total_per_phi1'], -3))} fall injuries"),
        ("eps0 common", f"{AC['atkinson_eps_0']['gain_vs_prorata_need_pct']:.0f}% more ({AC['atkinson_eps_0']['fixed_alloc_gain_ci_pct'][0]:.0f}% to {AC['atkinson_eps_0']['fixed_alloc_gain_ci_pct'][2]:.0f}%)"),
        ("eps0.5 common", f"(epsilon = 0.5) {AC['atkinson_eps_0.5']['gain_vs_prorata_need_pct']:.0f}% more"),
        ("eps2 common", f"(epsilon = 2) {-AC['atkinson_eps_2']['gain_vs_prorata_need_pct']:.0f}% fewer"),
        ("state-varying gains", f"({AL['atkinson_eps_0']['gain_vs_prorata_need_pct']:.0f}% and {AL['atkinson_eps_0.5']['gain_vs_prorata_need_pct']:.0f}%)"),
    ]
    CR, NS = j("crude_risks.json"), j("nss80_inputs.json"); nf = CN["nonfall_inj"]
    p1 = lambda k: f"{r1(100 * CR[k]['exposed'])}% vs {r1(100 * CR[k]['unexposed'])}%"
    h = NS["inj_cases45_weighted"] / ((1 - (1 - 0.1227) ** 0.5) * NS["pop45_weighted"])
    out += [("T2 crude " + k, p1(k)) for k in ("fallinj", "fall", "majinj", "fracture", "nonfall_inj", "nc_teeth", "nc_cancer")]
    out += [("T2 non-fall RD", f"{r1(100 * pt(nf, 'rd'))} ({r1(100 * nf['ci_rd'][0])} to {r1(100 * nf['ci_rd'][1])})"),
            ("T2 non-fall ATT", ci2(pt(nf, "att_rr"), *nf["ci_att_rr"])), ("T2 non-fall E", f"{r2(nf['evalue_rr_point'])} ({r2(nf['evalue_rr_ci'])})"),
            ("SM1 counts", f"{CR['all_ages']['fallers']:,} fallers and {CR['all_ages']['non_fallers']:,} non-fallers"),
            ("SM1 missed", f"miss {CR['all_ages']['missed_by_ht103b']:,} of the {CR['all_ages']['fallinj']:,} respondents"),
            ("events 45+", f"{CR['adults45']['fallinj']:,} events"), ("NSS mean cost", f"mean INR {thou(NS['cost45_total'])}"), ("hospital share", f"{r1(100 * h)}% of fall injuries")]
    return out


def tables_text(text):  # collapse table rows "| a | b |" to "a | b |" so row strings can be matched
    return text + "\n" + "\n".join(" | ".join(c.strip() for c in l.strip("|").split("|")) + " |" for l in text.splitlines() if l.startswith("|"))


def present(s, text):
    return re.search(r"(?<![\d.])" + re.escape(s) + r"(?![\d])", text) is not None


def main(argv):
    E = expected()
    if "--freeze" in argv:
        FROZEN.parent.mkdir(exist_ok=True); json.dump(dict(E), open(FROZEN, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"froze {len(E)} strings to {FROZEN}"); return 0
    if MS.exists():
        text = tables_text(MS.read_text(encoding="utf-8") + "".join(f.read_text(encoding="utf-8") for f in (SUP, SM) if f.exists()))
        if "--selftest" in argv:
            text = text.replace("1.43 (95% CI 1.23", "1.44 (95% CI 1.23")
        bad = [(k, s) for k, s in E if not present(s, text)]; src = "manuscript"
    else:
        F = json.load(open(FROZEN, encoding="utf-8"))
        if "--selftest" in argv:
            F["ATE RR fall injury"] = F["ATE RR fall injury"].replace("1.43", "1.44")
        bad = [(k, s) for k, s in E if F.get(k) != s]; src = "frozen expected results"
    for k, s in bad:
        print(f"FAIL {k}: expected '{s}' not found in {src}")
    print(f"{len(E) - len(bad)}/{len(E)} checks passed against {src}")
    if "--selftest" in argv:
        ok = len(bad) > 0; print("selftest", "PASSED (mutation detected)" if ok else "FAILED (mutation not detected)"); return 0 if ok else 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
