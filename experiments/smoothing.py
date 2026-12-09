"""Smoothing comparison for the newsvendor weight fit on pooled calibrated samples.

Each sample pools one segment of 30 units from sim_calibrated.window (M = 11,
672 estimation hours per unit).  The exact LP (fit_weights_exact) is the
reference.  fit_weights is run with smoothing in {softplus, gauss, quad} and
bandwidth fraction eps_frac (eps = eps_frac * the unit's mean absolute error of the
equal-weight decision, core.error_scale, as in the estimators).  Recorded:
time, in-sample cost excess over the LP optimum, out-of-sample excess on the
next week, L1 distance of the weights to the LP weights and SLSQP iterations.
usage: python experiments/smoothing.py [--quick] [--outdir results]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import sim_calibrated as sc  # noqa: E402
from gdma.core import fit_weights, fit_weights_exact, newsvendor_cost, error_scale  # noqa: E402

SMOOTHINGS = ["softplus", "gauss", "quad"]
EPS_FRACS = [0.005, 0.01, 0.02, 0.05, 0.10]
N_POOL = 30


def pooled_sample(seed):
    """30 units of latent segment 0 from one calibrated window, pooled."""
    w = sc.window(np.random.default_rng([seed, 3031]))
    idx = np.flatnonzero(w["seg"] == 0)[:N_POOL]
    Qe, ye, Qt, yt = w["Qe"][idx], w["ye"][idx], w["Qt"][idx], w["yt"][idx]
    n, T, m = Qe.shape
    return dict(Q=Qe.reshape(-1, m), y=ye.reshape(-1), u=np.repeat(w["u"][idx], T),
                o=np.repeat(w["o"][idx], T), s=np.repeat(error_scale(Qe, ye), T),
                Qt=Qt.reshape(-1, m), yt=yt.reshape(-1), ut=np.repeat(w["u"][idx], Qt.shape[1]),
                ot=np.repeat(w["o"][idx], Qt.shape[1]))


def cost(Q, y, u, o, W):
    return newsvendor_cost(y, Q @ W, u, o).sum()


def run(samples):
    rows = []
    for k, d in enumerate(samples):
        t0 = time.perf_counter()
        W_lp = fit_weights_exact(d["Q"], d["y"], d["u"], d["o"])
        t_lp = time.perf_counter() - t0
        c_lp = cost(d["Q"], d["y"], d["u"], d["o"], W_lp)
        o_lp = cost(d["Qt"], d["yt"], d["ut"], d["ot"], W_lp)
        rows.append(dict(sample=k, smoothing="LP", eps_frac=np.nan, seconds=t_lp, excess_in=0.0,
                         excess_out=0.0, l1=0.0, nit=np.nan))
        for sm in SMOOTHINGS:
            for ef in EPS_FRACS:
                info = {}
                t0 = time.perf_counter()
                W = fit_weights(d["Q"], d["y"], d["u"], d["o"], scale=d["s"], eps_frac=ef,
                                smoothing=sm, info=info)
                sec = time.perf_counter() - t0
                c_in = cost(d["Q"], d["y"], d["u"], d["o"], W)
                c_out = cost(d["Qt"], d["yt"], d["ut"], d["ot"], W)
                rows.append(dict(sample=k, smoothing=sm, eps_frac=ef, seconds=sec,
                                 excess_in=100 * (c_in / c_lp - 1), excess_out=100 * (c_out / o_lp - 1),
                                 l1=float(np.abs(W - W_lp).sum()), nit=info.get("nit", np.nan)))
        print(f"sample {k} done", flush=True)
    return rows


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=os.path.join(sc.ROOT, "results"))
    args = ap.parse_args()
    n_samples = 3 if args.quick else 20
    rows = run([pooled_sample(s) for s in range(n_samples)])
    df = pd.DataFrame(rows)
    if args.quick:
        print(df.groupby(["smoothing", "eps_frac"], dropna=False)[["seconds", "excess_in", "excess_out", "l1", "nit"]]
              .mean().round(4).to_string())
        return
    os.makedirs(args.outdir, exist_ok=True)
    df.to_csv(os.path.join(args.outdir, "smoothing.csv"), index=False)
    write_tex(df)


def write_tex(df):
    g = df.fillna({"eps_frac": -1.0}).groupby(["smoothing", "eps_frac"]).mean(numeric_only=True).drop(columns="sample")
    name = {"softplus": "Softplus", "gauss": "Gaussian", "quad": "Quadratic", "LP": "LP"}
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r" & & & \multicolumn{2}{c}{Excess (\%)} & & SLSQP \\", r"\cmidrule(lr){4-5}",
             r"Smoothing & $\varepsilon$ & Seconds & In sample & Out of sample & "
             r"$\lVert w-w^{\mathrm{LP}}\rVert_1$ & iterations \\", r"\midrule"]
    for (sm, ef), r in g.iterrows():
        if sm == "LP":
            continue
        lines.append(f"{name[sm]} & {ef:.3f} & {r.seconds:.3f} & {r.excess_in:.3f} & {r.excess_out:.3f} & "
                     f"{r.l1:.3f} & {r.nit:.1f} " + r"\\")
    lp = g.loc[("LP", -1.0)]
    lines += [r"\midrule", f"Exact LP & -- & {lp.seconds:.3f} & 0.000 & 0.000 & 0.000 & -- " + r"\\",
              r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(sc.ROOT, "paper", "tables", "smoothing.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
