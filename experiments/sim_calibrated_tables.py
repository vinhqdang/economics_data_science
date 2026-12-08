"""LaTeX tables for the application-calibrated study (reads results/sim2/calibrated.csv)."""
import argparse
import os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
METHODS = ["EW", "Ref", "Pooled", "PerUnit", "Shrink", "KMeans2S", "GDMA", "Soft",
           "FairSoft", "FairSoftCap", "FairSoftSqrt", "Oracle"]
MLABEL = {"EW": "EW", "Ref": "Ref (candidate 0)", "Pooled": "Pooled", "PerUnit": "Per-unit",
          "Shrink": "Shrink", "KMeans2S": "2-step", "GDMA": "GDMA", "Soft": "Soft",
          "FairSoft": "FairSoft", "FairSoftCap": "FairSoftCap", "FairSoftSqrt": "FairSoftSqrt",
          "Oracle": "Oracle"}
FAIR = ["Soft", "FairSoft", "FairSoftCap", "FairSoftSqrt", "PerUnit", "Shrink"]
OMEGA = ["FairSoft", "FairSoftCap", "FairSoftSqrt"]


def mcse(x):
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(ROOT, "results", "sim2", "calibrated.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "paper", "tables", "simulation_calibrated.tex"))
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    n = len(df)
    L = [f"% Application-calibrated study, {n} replications; MCSE in parentheses."]
    L += [r"\begin{tabular}{@{}lr@{}}", r"\toprule", r"Method & Cost / oracle (MCSE) \\", r"\midrule"]
    for m in METHODS:
        c = df[f"ratio_{m}"]
        L.append(f"{MLABEL[m]} & {c.mean():.3f} ({mcse(c):.3f}) " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", "", r"\medskip", ""]
    L += [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
          r"Method & Median cost ratio & P90 cost ratio & Share worse than Ref & Total / Ref & Mean max $\omega_i$ \\",
          r"\midrule"]
    for m in FAIR:
        om = f"{df[f'omax_{m}'].mean():.2f}" if m in OMEGA else "--"
        L.append(f"{MLABEL[m]} & {df[f'fair_{m}_med'].mean():.3f} & {df[f'fair_{m}_p90'].mean():.3f} & "
                 f"{df[f'fair_{m}_worse'].mean():.3f} & {df[f'fair_{m}_tot'].mean():.3f} & {om} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", "", r"\medskip", ""]
    L += [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r"Method & ARI & Purity & Mean $G$ \\", r"\midrule",
          f"GDMA & {df.ari_gdma.mean():.3f} & {df.purity_gdma.mean():.3f} & {df.G_gdma.mean():.2f} " + r"\\",
          f"2-step & {df.ari_km.mean():.3f} & {df.purity_km.mean():.3f} & {df.G_km.mean():.2f} " + r"\\",
          f"Soft & -- & -- & {df.G_soft.mean():.2f} " + r"\\",
          r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
