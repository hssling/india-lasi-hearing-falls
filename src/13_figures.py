"""Figures 1 and 2 of the manuscript, drawn from the pipeline outputs (300 dpi PNG).
Figure 1: doubly robust ATE risk ratios with 95% CIs (fall outcomes from the corrected-definition run; other outcomes
from the main run, whose definitions the correction did not change). Figure 2: fall injuries averted per 1,000 fitted
over three years by phi, from the decision model ([lower, median, upper] lists)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = os.path.join(ROOT, "outputs")
FIG = os.environ.get("FIG_DIR", os.path.join(ROOT, "figures"))
os.makedirs(FIG, exist_ok=True)
J = lambda n: json.load(open(os.path.join(O, n), encoding="utf-8"))
BLUE, GREY, ORANGE = "#1f5c99", "#7f7f7f", "#c8641e"

# ---- Figure 1
C, C0 = J("core_estimates_fixdef_B100_G0.json"), J("core_estimates_B100_G0.json")
rows = [("Fall injury needing treatment (primary)", C["fallinj"], BLUE), ("Any fall", C["fall"], BLUE),
        ("Any major injury", C0["majinj"], BLUE), ("Fracture (exploratory)", C0["fracture"], BLUE),
        ("Negative control: lost all teeth", C0["nc_teeth"], GREY), ("Negative control: ever cancer*", C0["nc_cancer"], GREY)]
fig, ax = plt.subplots(figsize=(6.6, 3.0), dpi=300)
for i, (lab, r, col) in enumerate(rows):
    y = len(rows) - 1 - i; rr = r["point_logit"]["rr"]; lo, hi = r["ci_rr"]
    ax.plot([lo, hi], [y, y], color=col, lw=1.6); ax.plot(rr, y, "s", color=col, ms=5)
    ax.text(3.6, y, f"{rr:.2f} ({lo:.2f} to {hi:.2f})", va="center", fontsize=7.5)
ax.axvline(1, ls="--", color="black", lw=0.8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
ax.set_xlim(0.6, 3.4); ax.set_xticks([1, 2, 3])
ax.set_xlabel("Adjusted risk ratio, diagnosed hearing problem vs none (95% CI)", fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.text(0.01, 0.01, "*Ever-cancer control has little power (8 per 1,000). Doubly robust ATE; cluster bootstrap B = 100.", fontsize=6)
plt.tight_layout(rect=(0, 0.04, 0.8, 1)); fig.savefig(os.path.join(FIG, "Figure1_forest.png")); plt.close(fig)

# ---- Figure 2
D = J("decision_model.json")
items = [(f"phi = {p}", D["by_phi"][k]["averted_per_1000_aided_3y"], BLUE) for p, k in (("0.1", "0.1"), ("0.5", "0.5"), ("1.0", "1.0"))]
items.append(("Trial-anchored (upper scenario)", D["achieve_anchor"]["averted_per_1000_aided_3y"], ORANGE))
fig, ax = plt.subplots(figsize=(6.6, 2.9), dpi=300)
for i, (lab, (lo, med, hi), col) in enumerate(items):
    y = len(items) - 1 - i
    ax.plot([lo, hi], [y, y], color=col, lw=1.6); ax.plot(med, y, "o", color=col, ms=5)
    ax.text(165, y, f"{med:.0f} ({lo:.0f} to {hi:.0f})", va="center", fontsize=7.5)
ax.set_yticks(range(len(items))); ax.set_yticklabels([t[0] for t in items][::-1], fontsize=8)
ax.set_xlim(0, 215); ax.set_xlabel("Fall injuries averted per 1,000 fitted over 3 years", fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.text(0.01, 0.01, "phi = effective share of the hearing-loss excess fall-injury risk removed among people fitted (assumption). "
         "Intervals reflect uncertainty\nin the estimated excess risk only, not in phi. One-ear aid.", fontsize=6)
plt.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, "Figure2_averted.png")); plt.close(fig)
print("wrote", FIG)
