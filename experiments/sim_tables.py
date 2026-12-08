"""LaTeX tables and summaries for the Monte Carlo study (reads results/sim2/*.csv)."""
import argparse
import os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
METHODS = ["EW", "Pooled", "PerUnit", "Shrink", "KMeans2S", "GDMA", "GDMA-soft"]
HEAD = ["EW", "Pooled", "Per-unit", "Shrink", "2-step", "GDMA", "Soft"]
DESIGNS = ["grouped", "homogeneous", "continuous"]
PAIRS = [("Soft - Per-unit", "GDMA-soft", "PerUnit"), ("Soft - Shrink", "GDMA-soft", "Shrink"),
         ("Soft - 2-step", "GDMA-soft", "KMeans2S"), ("GDMA - 2-step", "GDMA", "KMeans2S")]


def load(indir, name):
    path = os.path.join(indir, name + ".csv")
    if not os.path.exists(path):
        print("missing, table skipped:", path)
        return None
    return pd.read_csv(path)


def table_main(df, outdir):
    g = df.groupby(["design", "N", "T"])
    mean = g[METHODS].mean()
    extra = g[["G_hat", "ARI", "ARI_km"]].mean()
    reps = g.size()
    se = g[METHODS].std().div(np.sqrt(reps), axis=0)
    lines = [r"\begin{tabular}{@{}llr" + "c" * len(METHODS) + "ccc@{}}", r"\toprule",
             r" & & & \multicolumn{%d}{c}{Out-of-sample cost / oracle} & & \multicolumn{2}{c}{ARI} \\" % len(METHODS),
             r"\cmidrule(lr){4-%d}\cmidrule(lr){%d-%d}" % (3 + len(METHODS), 5 + len(METHODS), 6 + len(METHODS)),
             "Design & $N$ & $T$ & " + " & ".join(HEAD) + r" & $\bar G$ & GDMA & 2-step \\", r"\midrule"]
    for design in DESIGNS:
        first = True
        for (d, N, T), row in mean.loc[[design]].iterrows():
            best = row.min()
            cells = [(r"\textbf{%.3f}" % v) if abs(v - best) < 5e-4 else f"{v:.3f}" for v in row.values]
            e = extra.loc[(d, N, T)]
            ari = f"{e.ARI:.2f} & {e.ARI_km:.2f}" if design == "grouped" else "-- & --"
            name = design.capitalize() if first else ""
            first = False
            lines.append(f"{name} & {N} & {T} & " + " & ".join(cells) + f" & {e.G_hat:.1f} & {ari}" + r" \\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    write(outdir, "simulation.tex", lines)
    print("replications per cell:", reps.min(), "to", reps.max())
    print(mean.round(3).to_string())
    print(extra.round(2).to_string())
    print("maximum Monte Carlo standard error:", round(se.max().max(), 4))


def fmt_diff(d):
    m = d.mean() * 100
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) * 100
    return f"{m:.1f} [{m - half:.1f}, {m + half:.1f}]"


def table_diff(df, outdir):
    lines = [r"\begin{tabular}{@{}llr" + "c" * (len(PAIRS) + 1) + "@{}}", r"\toprule",
             "Design & $N$ & $T$ & " + " & ".join(p[0] for p in PAIRS) + r" & Soft $<$ Per-unit (\%) \\",
             r"\midrule"]
    for design in DESIGNS:
        first = True
        sub = df[df.design == design]
        for (N, T), x in sub.groupby(["N", "T"]):
            cells = [fmt_diff(x[a] - x[b]) for _, a, b in PAIRS]
            share = 100 * (x["GDMA-soft"] < x["PerUnit"]).mean()
            name = design.capitalize() if first else ""
            first = False
            lines.append(f"{name} & {N} & {T} & " + " & ".join(cells) + f" & {share:.1f}" + r" \\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    write(outdir, "simulation_diff.tex", lines)


def table_exact(df, outdir):
    m = df.groupby(["N", "T"]).mean(numeric_only=True)
    lines = [r"\begin{tabular}{@{}rr" + "r" * 10 + "@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{GDMA (selected $G$)} & \multicolumn{3}{c}{GDMA ($G=3$)} & "
             r"\multicolumn{2}{c}{2-step ($G=3$)} & \multicolumn{3}{c}{Cost / oracle} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(lr){11-13}",
             r"$N$ & $T$ & ARI & Purity & $\bar G$ & ARI & Misc.\ (\%) & ARI & Misc.\ (\%) & "
             r"Per-unit & GDMA & GDMA ($G=3$) \\", r"\midrule"]
    for (N, T), r in m.iterrows():
        cells = [f"{r.ARI:.2f}", f"{r.purity:.2f}", f"{r.G_hat:.1f}", f"{r.ARI_g3:.2f}",
                 f"{100 * r.miscl_g3:.1f}", f"{r.ARI_km3:.2f}", f"{100 * r.miscl_km3:.1f}",
                 f"{r.PerUnit:.3f}", f"{r.GDMA:.3f}", f"{r['GDMA-G3']:.3f}"]
        lines.append(f"{N} & {T} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(outdir, "simulation_exact.tex", lines)
    print(m[["ARI", "purity", "G_hat", "ARI_g3", "miscl_g3", "ARI_km3", "miscl_km3",
             "PerUnit", "GDMA", "GDMA-G3", "KMeans2S", "KMeans2S-G3"]].round(3).to_string())


def table_presample(pre, base, outdir):
    cols = ["PerUnit", "Shrink", "KMeans2S", "GDMA", "GDMA-soft"]
    parts = [pre]
    if base is not None:
        parts.append(base[(base.N == 50) & base.design.isin(["grouped", "continuous"])
                          & base["T"].isin([48, 168])])
    m = pd.concat(parts).groupby(["design", "T", "t_pre"])[cols].mean().reset_index()
    m["d"] = m.design.map({"grouped": 0, "continuous": 1})
    m = m.sort_values(["d", "T", "t_pre"])
    lines = [r"\begin{tabular}{@{}llr" + "c" * len(cols) + "@{}}", r"\toprule",
             "Design & $T$ & $T_{\\mathrm{pre}}$ & " + " & ".join(["Per-unit", "Shrink", "2-step", "GDMA", "Soft"])
             + r" \\", r"\midrule"]
    prev = None
    for _, r in m.iterrows():
        name = r.design.capitalize() if r.design != prev else ""
        prev = r.design
        lines.append(f"{name} & {r['T']} & {r.t_pre} & " + " & ".join(f"{r[c]:.3f}" for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(outdir, "simulation_presample.tex", lines)


def write(outdir, name, lines):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, name), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(outdir, name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default=os.path.join(ROOT, "results", "sim2"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "paper", "tables"))
    a = ap.parse_args()
    main_df, exact_df, pre_df = (load(a.indir, n) for n in ("main", "exact", "presample"))
    if main_df is not None:
        table_main(main_df, a.outdir)
        table_diff(main_df, a.outdir)
        gp = main_df[main_df.design == "grouped"].groupby(["N", "T"])[["purity", "purity_km"]].mean()
        print("purity, main grouped design (GDMA, 2-step):")
        print(gp.round(2).to_string())
    if exact_df is not None:
        table_exact(exact_df, a.outdir)
    if pre_df is not None:
        table_presample(pre_df, main_df, a.outdir)
    frames = [d for d in (main_df, exact_df, pre_df) if d is not None]
    if frames:
        secs = pd.concat(frames).groupby(["N", "T"]).secs.agg(["mean", "count"])
        print("runtime per replication (seconds, all loaded experiments):")
        print(secs.round(1).to_string())


if __name__ == "__main__":
    main()
