"""
LASI-DAD analysis for use INSIDE the AD Workbench workspace (data cannot leave the platform).
Written BEFORE seeing the files: step 0 discovers the real file/variable names; edit CONFIG then run steps 1-3.
Only the printed summary tables (small cells >= platform minimum cell size) may be exported; do not export row-level data.
Harmonized LASI-DAD variable names follow the g2aging codebook (r1/r2 = wave; PTA lives in the separate Hearing codebook).
"""
import re, sys, glob, numpy as np, pandas as pd

# ---------- STEP 0: discover (run first, then fill CONFIG) ----------
def discover(root="."):
    files = [f for f in glob.glob(root + "/**/*", recursive=True) if re.search(r"\.(dta|sav|csv|parquet|xlsx)$", f, re.I)]
    print("data files:", *files, sep="\n  ")
    for f in files:
        try:
            if f.lower().endswith(".dta"): cols = pd.read_stata(f, iterator=True).__enter__().read(1).columns
            elif f.lower().endswith(".csv"): cols = pd.read_csv(f, nrows=1).columns
            else: continue
        except Exception as e:
            print("  could not read", f, e); continue
        hit = [c for c in cols if re.search(r"hear|pta|audio|thresh|fall|prim_key|hhid|wtr|age|^r[12]agey|^ragender|educ|wealth|state", str(c), re.I)]
        print("\n", f, len(cols), "cols; candidate vars:", hit[:80])

# ---------- CONFIG (edit after discover) ----------
CONFIG = dict(
    file_main="harmonized_lasi_dad.dta",           # TODO real name
    id="prim_key",
    age2="r2agey", female="ragender",               # TODO check coding (1 male / 2 female)
    fall2="r2hfall1y", fallinj2="r2hfallinj1y",    # from codebook; verify codes (1 = yes)
    pta2_better="TODO_pta_better_ear_W2",           # from Hearing codebook
    hear_screen1="TODO_hearing_screen_W1",
    selfhear="TODO_self_reported_hearing_if_present",
    weight2="TODO_weight_W2",
    covars=["r2agey", "female", "TODO_education", "TODO_wealth"],
)

def load():
    c = CONFIG; f = c["file_main"]
    return pd.read_stata(f, convert_categoricals=False) if f.endswith(".dta") else pd.read_csv(f)

def wlogit(df, y, x, covars, w=None):
    import statsmodels.api as sm
    d = df[[y, x] + covars + ([w] if w else [])].dropna()
    X = sm.add_constant(d[[x] + covars].astype(float)); m = sm.GLM(d[y].astype(float), X, family=sm.families.Binomial(),
                                                                   freq_weights=(d[w] / d[w].mean()) if w else None).fit(cov_type="HC1")
    b, ci = m.params[x], m.conf_int().loc[x]
    return dict(n=len(d), OR=float(np.exp(b)), lo=float(np.exp(ci[0])), hi=float(np.exp(ci[1])))

# ---------- STEP 1: validate self-reported hearing against measured hearing (gives sens/spec for the bias analysis) ----------
def step1(df):
    c = CONFIG; d = df.dropna(subset=[c["pta2_better"], c["selfhear"]])
    for cut in (25, 35, 40):                        # WHO-style cut-offs on better-ear PTA (dB HL); report all, choose a priori: 35
        truth = d[c["pta2_better"]] >= cut; test = d[c["selfhear"]] == 1
        tp, fn, fp, tn = (test & truth).sum(), (~test & truth).sum(), (test & ~truth).sum(), (~test & ~truth).sum()
        print(f"PTA>={cut}: n={len(d)} sens {tp/(tp+fn):.2f} spec {tn/(tn+fp):.2f} PPV {tp/(tp+fp):.2f} (cells tp{tp} fn{fn} fp{fp} tn{tn})")

# ---------- STEP 2: falls vs measured hearing (cross-sectional W2), per 10 dB and by category ----------
def step2(df):
    c = CONFIG; df = df.copy(); df["pta10"] = df[c["pta2_better"]] / 10
    for y in (c["fall2"], c["fallinj2"]):
        print(y, "per 10 dB:", wlogit(df, y, "pta10", c["covars"], c["weight2"] if c["weight2"] in df else None))
        df["hl_mod"] = (df[c["pta2_better"]] >= 35).astype(float); print(y, "PTA>=35:", wlogit(df, y, "hl_mod", c["covars"]))

# ---------- STEP 3: W1 hearing screen -> W2 falls among the 2,566 follow-ups (temporal order) ----------
def step3(df):
    c = CONFIG; d = df[df[c["hear_screen1"]].notna() & df[c["fall2"]].notna()].copy()
    print("follow-ups with W1 screen and W2 falls:", len(d), "; W2 fall prevalence", d[c["fall2"]].mean().round(3))
    print(wlogit(d, c["fall2"], c["hear_screen1"], c["covars"]))

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "discover": discover(sys.argv[2] if len(sys.argv) > 2 else ".")
    else:
        df = load(); step1(df); step2(df); step3(df)
