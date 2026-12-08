"""Monte Carlo study of grouped decision-focused model averaging.

DGP.  Unit i (critical ratio tau_i ~ U[0.6, 0.95], u_i = tau_i/(1-tau_i), o_i=1)
has demand y_it = mu_i + x_it with x_it a stationary AR(1) (rho=0.5), and M = 5
candidate point forecasts f_itm = y_it - e_itm.  Forecast errors are serially
correlated (AR(1), rho=0.5) with innovation scales s_{i,m} and skewness signs
k_{i,m} that define the latent heterogeneity:
  'grouped'     : (s_i, k_i) take one of G0 = 3 group-specific profiles
  'homogeneous' : one common profile for all units
  'continuous'  : error scales mix the three profiles with Dirichlet(1,1,1)
                  weights (skewness from the dominant profile), so no two units
                  share the same optimal weights
  'exact'       : grouped profiles, and every unit in group g has the same
                  critical ratio TAU_EXACT[g], so Theorem 2 holds exactly
Candidate decisions are q_itm = f_itm + Qhat_tau_i(e_im) (residual quantile from
a pre-sample of t_pre periods).  Weights are estimated on T periods and evaluated
on T_TEST fresh periods.

Experiments (--exp): main (grouped, homogeneous, continuous), exact, and presample
(margin sensitivity to t_pre).  Rows are checkpointed to <outdir>/<exp>.csv.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import csv
import time
import argparse
import itertools
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from gdma.core import (newsvendor_cost, fit_per_unit, fit_grouped, select_grouped,  # noqa: E402
                       fit_kmeans_two_step, fit_weights_exact, select_soft_grouped,
                       holdout_split, one_se)

M = 5
PROFILES_S = np.array([[1.0, 2.0, 2.0, 1.5, 3.0],
                       [2.5, 1.0, 2.0, 1.5, 3.0],
                       [2.5, 2.0, 1.0, 3.0, 1.2]])
PROFILES_K = np.array([[+1, -1, +1, 0, -1],
                       [-1, +1, 0, -1, +1],
                       [+1, +1, -1, +1, 0]])
TAU_EXACT = np.array([0.70, 0.80, 0.90])
T_TEST = 1000
T_PRE = 200
DESIGN_CODE = {"grouped": 1, "homogeneous": 2, "continuous": 3, "exact": 4}
METHODS = ["EW", "Pooled", "PerUnit", "Shrink", "KMeans2S", "GDMA", "GDMA-soft", "Oracle"]
RATIOS = METHODS + ["GDMA-G3", "KMeans2S-G3"]
FIELDS = (["N", "T", "design", "rep", "t_pre"] + RATIOS +
          ["G_hat", "G_soft", "kappa", "G_km", "ARI", "ARI_km", "purity", "purity_km",
           "ARI_g3", "purity_g3", "miscl_g3", "ARI_km3", "purity_km3", "miscl_km3", "secs"])


def ar1(shape, rho, rng):
    z = rng.standard_normal(shape)
    out = np.empty(shape)
    out[..., 0] = z[..., 0] / np.sqrt(1 - rho ** 2)
    for t in range(1, shape[-1]):
        out[..., t] = rho * out[..., t - 1] + z[..., t]
    return out * np.sqrt(1 - rho ** 2)


def skewed(shape, k, rng):
    """Standardised innovations: k=+1 right-skewed, -1 left-skewed, 0 symmetric."""
    g = (rng.gamma(2.0, 1.0, shape) - 2.0) / np.sqrt(2.0)
    n = rng.standard_normal(shape)
    return np.where(k == 0, n, k * g)


def simulate(N, T, design, rng, t_pre=T_PRE):
    if design in ("grouped", "exact"):
        g0 = rng.integers(3, size=N)
        mix = np.eye(3)[g0]
    elif design == "homogeneous":
        g0 = np.zeros(N, int)
        mix = np.tile([1.0, 0, 0], (N, 1))
    else:
        mix = rng.dirichlet(np.ones(3), size=N)
        g0 = mix.argmax(1)
    s = mix @ PROFILES_S
    k = PROFILES_K[g0]
    tau = TAU_EXACT[g0] if design == "exact" else rng.uniform(0.6, 0.95, N)
    mu = rng.uniform(20, 100, N)
    TT = t_pre + T + T_TEST
    y = mu[:, None] + 5 * ar1((N, TT), 0.5, rng)
    innov = skewed((N, M, TT), k[:, :, None], rng)
    e = np.empty_like(innov)
    e[..., 0] = innov[..., 0]
    for t in range(1, TT):
        e[..., t] = 0.5 * e[..., t - 1] + np.sqrt(1 - 0.25) * innov[..., t]
    e *= s[:, :, None]
    f = y[:, None, :] - e
    qadj = np.array([np.quantile(e[i, :, :t_pre], tau[i], axis=1) for i in range(N)])
    q = f + qadj[:, :, None]
    Q = q.transpose(0, 2, 1)   # (N, TT, M)
    return Q, y, tau, g0


def unit_cost(Q, Y, W, u, o):
    """Newsvendor cost of each unit under its own weight vector W[i] (N,)."""
    D = np.einsum("itm,im->it", Q, W)
    return newsvendor_cost(Y, D, u[:, None], o[:, None]).sum(axis=1)


def purity(true, est):
    return sum(np.bincount(true[est == g], minlength=3).max() for g in np.unique(est)) / len(true)


def misclass(true, est):
    """Misclassification rate under the best matching of the three estimated labels."""
    C = np.zeros((3, 3))
    np.add.at(C, (est, true), 1)
    r, c = linear_sum_assignment(-C)
    return 1 - C[r, c].sum() / len(true)


def one_rep(args):
    N, T, design, rep, t_pre = args
    t0 = time.time()
    rng = np.random.default_rng([rep, N, T, DESIGN_CODE[design], t_pre])
    Q, y, tau, g0 = simulate(N, T, design, rng, t_pre)
    u, o = tau / (1 - tau), np.ones(N)
    Qa, ya = Q[:, t_pre:t_pre + T], y[:, t_pre:t_pre + T]
    Qb, yb = Q[:, t_pre + T:], y[:, t_pre + T:]
    scale = y[:, :t_pre].mean(1)
    fi, vi = holdout_split(T)
    Qf, yf, Qv, yv = Qa[:, fi], ya[:, fi], Qa[:, vi], ya[:, vi]
    tot = {}

    def test_cost(W):
        return unit_cost(Qb, yb, W, u, o).sum()

    # infeasible benchmark: exact per-unit optimum on the test sample itself
    Wor = np.vstack([fit_weights_exact(Qb[i], yb[i], u[i], o[i]) for i in range(N)])
    tot["Oracle"] = test_cost(Wor)
    Wu = fit_per_unit(Qa, ya, u, o, scale=scale)
    Wf = fit_per_unit(Qf, yf, u, o, scale=scale)
    tot["PerUnit"] = test_cost(Wu)

    # two-step: G chosen by one-standard-error rule on the hold-out days
    sc = []
    for G in range(1, 7):
        fk = fit_kmeans_two_step(Qf, yf, G, u, o, scale=scale, W_unit=Wf)
        sc.append(unit_cost(Qv, yv, fk["W"][fk["labels"]], u, o))
    G_km = one_se(np.array(sc)) + 1
    km = fit_kmeans_two_step(Qa, ya, G_km, u, o, scale=scale, W_unit=Wu)
    tot["KMeans2S"] = test_cost(km["W"][km["labels"]])

    g = select_grouped(Qa, ya, 6, u, o, scale=scale, n_init=6, seed=rep)
    tot["GDMA"] = test_cost(g["W"][g["labels"]])

    out = {k: np.nan for k in FIELDS}
    out.update(N=N, T=T, design=design, rep=rep, t_pre=t_pre, G_hat=g["G"], G_km=G_km)
    if design in ("grouped", "exact"):
        out.update(ARI=adjusted_rand_score(g0, g["labels"]),
                   ARI_km=adjusted_rand_score(g0, km["labels"]),
                   purity=purity(g0, g["labels"]), purity_km=purity(g0, km["labels"]))

    if design != "exact":
        tot["EW"] = test_cost(np.full((N, M), 1 / M))
        pooled = fit_grouped(Qa, ya, 1, u, o, scale=scale)["W"][0]
        tot["Pooled"] = test_cost(np.tile(pooled, (N, 1)))
        ks = np.linspace(0, 1, 5)
        pf = fit_grouped(Qf, yf, 1, u, o, scale=scale)["W"][0]
        sc = [unit_cost(Qv, yv, (1 - k) * Wf + k * pf, u, o).sum() for k in ks]
        kap = float(ks[int(np.argmin(sc))])
        tot["Shrink"] = test_cost((1 - kap) * Wu + kap * pooled)
        sg = select_soft_grouped(Qa, ya, 6, u, o, scale=scale, n_init=6, seed=rep)
        tot["GDMA-soft"] = test_cost(sg["W_units"])
        out.update(G_soft=sg["G"], kappa=sg["kappa"])
    else:
        g3 = fit_grouped(Qa, ya, 3, u, o, scale=scale, n_init=6, seed=rep, W_unit=Wu)
        tot["GDMA-G3"] = test_cost(g3["W"][g3["labels"]])
        k3 = fit_kmeans_two_step(Qa, ya, 3, u, o, scale=scale, W_unit=Wu)
        tot["KMeans2S-G3"] = test_cost(k3["W"][k3["labels"]])
        out.update(ARI_g3=adjusted_rand_score(g0, g3["labels"]),
                   purity_g3=purity(g0, g3["labels"]), miscl_g3=misclass(g0, g3["labels"]),
                   ARI_km3=adjusted_rand_score(g0, k3["labels"]),
                   purity_km3=purity(g0, k3["labels"]), miscl_km3=misclass(g0, k3["labels"]))

    out.update({m: tot[m] / tot["Oracle"] for m in tot})
    out["secs"] = time.time() - t0
    return out



def repair_csv(path):
    """Drop a partly written last line (or any malformed line) left by an interrupted run."""
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        return
    with open(path) as f:
        lines = f.readlines()
    n = lines[0].count(",")
    good = [lines[0]] + [l for l in lines[1:] if l.endswith("\n") and l.count(",") == n]
    if len(good) != len(lines) or not lines[0].endswith("\n"):
        with open(path, "w") as f:
            f.writelines(good if lines[0].endswith("\n") else [])

def grid(exp, reps):
    if exp == "main":
        cells = itertools.product([50, 200], [48, 168, 672],
                                  ["grouped", "homogeneous", "continuous"], [T_PRE])
    elif exp == "exact":
        cells = itertools.product([50, 200], [48, 168, 672, 2016], ["exact"], [T_PRE])
    else:
        cells = itertools.product([50], [48, 168], ["grouped", "continuous"], [28, 56, 672])
    return [(N, T, d, r, tp) for N, T, d, tp in cells for r in range(reps)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["main", "exact", "presample"])
    ap.add_argument("--reps", type=int, default=int(os.environ.get("REPS", 200)))
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "sim2"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    path = os.path.join(a.outdir, a.exp + ".csv")
    repair_csv(path)
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    done = set()
    if exists:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                done.add((int(r["N"]), int(r["T"]), r["design"], int(r["rep"]), int(r["t_pre"])))
    jobs = grid(a.exp, a.reps)
    todo = [j for j in jobs if j not in done]
    print(f"{a.exp}: {len(jobs)} cells, {len(done)} done, {len(todo)} to run -> {path}", flush=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        with Pool(a.pool) as pool:
            for i, row in enumerate(pool.imap_unordered(one_rep, todo, chunksize=1), 1):
                w.writerow(row)
                f.flush()
                if (len(done) + i) % 25 == 0:
                    print(len(done) + i, len(jobs), row["design"], row["N"], row["T"],
                          row["rep"], row["t_pre"], f"{row['secs']:.1f}s", flush=True)
    print("finished", a.exp, flush=True)


if __name__ == "__main__":
    main()
