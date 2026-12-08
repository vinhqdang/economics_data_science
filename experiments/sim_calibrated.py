"""Application-calibrated Monte Carlo study of grouped model averaging.

DGP (all constants are module-level names).  N units with M candidate policies,
H = 24 hours per day.  Days: BURN = 28 burn-in days (candidate margins), WIN = 28
estimation days (T = 672 hours) and TEST = 7 test days, as in the weekly rolling
application.
- Latent segments with shares SEG_SHARE; the segment loading on the common
  weather factor is BETA.
- Critical ratios tau_i are resampled from the calibrated application ratios
  (results/storage_per_area_weather-plus.csv); u_i = tau_i / (1 - tau_i), o_i = 1.
- Scales mu_i are log-uniform on [MU_RANGE]; levels follow a random walk with a
  unit-specific linear trend.
- Demand y = mu L (1 + A sin(daily cycle) + beta_g F + 0.03 x), F a common weather
  factor (daily AR(1) plus hourly AR(1) noise), x a unit hourly AR(1).
- Candidate forecasts f = y (1 - e) with relative errors
  e = a_m C + B_COMMON eta + s_{g,m} nu.  C is a common daily forecast-error factor
  (constant within a day), a_m = 1 for the weather-type candidates WEATHER and 0.3
  otherwise; eta is a unit error shared by all candidates; nu is a skewed AR(1)
  innovation with sign K_SIGN and scale S_SCALE.  A random SPECIAL_FRAC of units
  (at least SPECIAL_MIN) has all of candidate 0's relative error multiplied by SPECIAL_FACTOR
  (an operator with an excellent own forecast), so that its reference cost is tiny.
- Commitments q = f (1 + Qhat), Qhat the tau_i-quantile of (y - f) / f for the
  same candidate and unit over the trailing 28 days, recomputed daily, floored at 0.
- Unbalanced panel: each unit keeps its most recent 28, 21, 14 or 7 estimation days
  (probabilities 0.7, 0.1, 0.1, 0.1); other hours are zeroed in the estimation
  arrays.  The scale of each unit is its mean demand over the usable window.

usage: python experiments/sim_calibrated.py [--reps 200] [--pool 4] [--outdir results/sim2] [--check]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from functools import lru_cache  # noqa: E402
from multiprocessing import Pool  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import lfilter  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from gdma.core import (newsvendor_cost, fit_per_unit, fit_grouped, select_grouped,  # noqa: E402
                       fit_kmeans_two_step, cost_matrix, fit_weights_exact, select_soft_grouped,
                       holdout_split, one_se)

N, M, H = 125, 11, 24
BURN, WIN, TEST = 28, 28, 7
D = BURN + WIN + TEST
T, TEST_H = WIN * H, TEST * H
SEG_SHARE = (0.4, 0.3, 0.2, 0.1)
BETA = np.array([0.5, 1.0, 1.5, 0.2])
MU_RANGE = (50.0, 90000.0)
WEATHER = (0, 8, 9, 10)
B_COMMON = 0.02
S_BASE, S_BEST, S_SECOND = 0.02, 0.005, 0.010
S_SCALE = np.full((4, 11), S_BASE)
for _g in range(4):
    S_SCALE[_g, _g + 1] = S_BEST          # each segment has its own best candidate
    S_SCALE[_g, _g + 5] = S_SECOND        # and its own second-best one
K_SIGN = np.array([[1, -1, 1, 0, -1, 1, -1, 1, 0, -1, 1],
                   [-1, 1, 0, -1, 1, -1, 1, 0, 1, -1, 1],
                   [1, 1, -1, 1, 0, -1, 1, -1, 1, 0, -1],
                   [0, -1, 1, 1, -1, 0, 1, -1, 1, 1, -1]])
SPECIAL_FRAC, SPECIAL_MIN, SPECIAL_FACTOR = 0.05, 3, 0.1
G_MAX, N_INIT = 6, 4
TAU_FILE = os.path.join(ROOT, "results", "storage_per_area_weather-plus.csv")
FAIR_NAMES = ["Soft", "FairSoft", "FairSoftCap", "FairSoftSqrt", "PerUnit", "Shrink"]
OMEGA_NAMES = ["FairSoft", "FairSoftCap", "FairSoftSqrt"]
METHODS = ["EW", "Ref", "Pooled", "PerUnit", "Shrink", "KMeans2S", "GDMA", "Soft",
           "FairSoft", "FairSoftCap", "FairSoftSqrt", "Oracle"]


@lru_cache(maxsize=None)
def tau_pool():
    import csv as _csv
    with open(TAU_FILE) as f:
        return np.array([float(r["tau"]) for r in _csv.DictReader(f)])


def ar1(shape, rho, rng):
    """Stationary AR(1) with unit variance along the last axis."""
    z = rng.standard_normal(shape)
    z[..., 1:] *= np.sqrt(1 - rho ** 2)
    return lfilter([1.0], [1.0, -rho], z, axis=-1)


def skewed(shape, k, rng):
    """Standardised innovations: k=+1 right-skewed, -1 left-skewed, 0 symmetric."""
    g = (rng.gamma(2.0, 1.0, shape) - 2.0) / np.sqrt(2.0)
    n = rng.standard_normal(shape)
    return np.where(k == 0, n, k * g)


def candidate_tables(M):
    """Error scales, signs and weather loadings of M candidates; candidates beyond
    the 11 tabulated ones reuse the tabulated columns cyclically."""
    idx = np.arange(M) % S_SCALE.shape[1]
    a = np.where(np.isin(np.arange(M), WEATHER), 1.0, 0.3)
    return S_SCALE[:, idx], K_SIGN[:, idx], a


def generate(rng, n=N, m_cand=M):
    """Demand y (n, D, H), forecasts F (m, n, D, H), relative errors e and unit
    parameters for the full horizon of BURN + WIN + TEST days."""
    counts = [int(round(n * s)) for s in SEG_SHARE[1:]]
    seg = rng.permutation(np.repeat(np.arange(4), [n - sum(counts)] + counts))
    tau = rng.choice(tau_pool(), n, replace=True)
    u, o = tau / (1 - tau), np.ones(n)
    mu = np.exp(rng.uniform(np.log(MU_RANGE[0]), np.log(MU_RANGE[1]), n))
    A = rng.uniform(0.05, 0.25, n)
    g_tr = rng.uniform(-0.02, 0.04, n)
    days = np.arange(D)
    hours = np.arange(H)
    weather = ar1((D,), 0.8, rng)[:, None] * 0.06 + ar1((D * H,), 0.9, rng).reshape(D, H) * 0.01
    x = ar1((n, D * H), 0.9, rng).reshape(n, D, H)
    level = np.exp(np.cumsum(0.004 * rng.standard_normal((n, D)), axis=1)) * \
        (1 + g_tr[:, None] * days[None, :] / 365)
    cycle = np.sin(2 * np.pi * (hours - 6) / 24)
    y = mu[:, None, None] * level[:, :, None] * (
        1 + A[:, None, None] * cycle[None, None, :] + BETA[seg][:, None, None] * weather[None]
        + 0.03 * x)
    C = np.broadcast_to((ar1((D,), 0.5, rng) * 0.02)[:, None], (D, H))
    eta = ar1((n, D * H), 0.8, rng).reshape(n, D, H)
    S_m, K_m, a_m = candidate_tables(m_cand)
    s_un = S_m[seg].T.copy()                     # (m, n)
    k_un = K_m[seg].T                            # (m, n)
    special = np.zeros(n, bool)
    special[rng.choice(n, max(SPECIAL_MIN, int(round(SPECIAL_FRAC * n))), replace=False)] = True
    innov = skewed((m_cand, n, D * H), k_un[:, :, None], rng)
    innov[..., 1:] *= np.sqrt(0.75)
    nu = lfilter([1.0], [1.0, -0.5], innov, axis=-1).reshape(m_cand, n, D, H)
    e = a_m[:, None, None, None] * C[None, None] + B_COMMON * eta[None] + s_un[:, :, None, None] * nu
    e[0, special] *= SPECIAL_FACTOR
    return dict(y=y, F=y[None] * (1 - e), e=e, u=u, o=o, tau=tau, seg=seg, special=special)


def commitments(F, y, tau):
    """Candidate commitments with rolling tau_i-quantile margins (NaN in burn-in)."""
    m_cand, n = F.shape[:2]
    rel = (y[None] - F) / F
    q = np.full(F.shape, np.nan)
    pos = tau * (BURN * H - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, BURN * H - 1)
    fr = pos - lo
    ii = np.arange(n)
    for d in range(BURN, D):
        win = np.sort(rel[:, :, d - BURN:d, :].reshape(m_cand, n, -1), axis=-1)
        qh = win[:, ii, lo] * (1 - fr) + win[:, ii, hi] * fr
        q[:, :, d, :] = np.maximum(F[:, :, d, :] * (1 + qh[:, :, None]), 0.0)
    return q


def window(rng, n=N, m_cand=M):
    """One rolling-origin data set: estimation arrays (n, T, m) and test arrays."""
    data = generate(rng, n, m_cand)
    q = commitments(data["F"], data["y"], data["tau"])
    L = rng.choice([28, 21, 14, 7], size=n, p=[0.7, 0.1, 0.1, 0.1])
    usable = np.arange(WIN)[None, :] >= (WIN - L)[:, None]
    hm = np.repeat(usable, H, axis=1)
    Qe = q[:, :, BURN:BURN + WIN].reshape(m_cand, n, T).transpose(1, 2, 0)
    ye = data["y"][:, BURN:BURN + WIN].reshape(n, T)
    Qe = np.where(hm[..., None], Qe, 0.0)
    ye = np.where(hm, ye, 0.0)
    sa = ye.sum(1) / hm.sum(1) + 1e-8
    Qt = q[:, :, BURN + WIN:].reshape(m_cand, n, TEST_H).transpose(1, 2, 0)
    yt = data["y"][:, BURN + WIN:].reshape(n, TEST_H)
    return dict(Qe=Qe, ye=ye, Qt=Qt, yt=yt, u=data["u"], o=data["o"], sa=sa, seg=data["seg"],
                special=data["special"], e=data["e"], m=m_cand)


def unit_cost(Qx, yx, W, u, o):
    return newsvendor_cost(yx, np.einsum("itm,im->it", Qx, W), u[:, None], o[:, None]).sum(1)


def purity(true, lab):
    return sum(np.bincount(true[lab == c]).max() for c in np.unique(lab)) / len(true)


def run_methods(w, seed):
    Qe, ye, Qt, yt, u, o, sa = (w[k] for k in ("Qe", "ye", "Qt", "yt", "u", "o", "sa"))
    n, m_cand = Qe.shape[0], Qe.shape[2]
    Wd = {}
    Wd["EW"] = np.full((n, m_cand), 1.0 / m_cand)
    Wd["Ref"] = np.tile(np.eye(m_cand)[0], (n, 1))
    pooled = fit_grouped(Qe, ye, 1, u, o, scale=sa)["W"][0]
    Wd["Pooled"] = np.tile(pooled, (n, 1))
    Wu = fit_per_unit(Qe, ye, u, o, scale=sa)
    Wd["PerUnit"] = Wu
    fi, vi = holdout_split(Qe.shape[1])
    Wa = fit_per_unit(Qe[:, fi], ye[:, fi], u, o, scale=sa)
    pa = fit_grouped(Qe[:, fi], ye[:, fi], 1, u, o, scale=sa)["W"][0]
    ks = np.linspace(0, 1, 5)
    sc = [np.diag(cost_matrix(Qe[:, vi], ye[:, vi], (1 - k) * Wa + k * pa, u, o)).sum() for k in ks]
    Wd["Shrink"] = (1 - ks[int(np.argmin(sc))]) * Wu + ks[int(np.argmin(sc))] * pooled
    sc = []
    for G in range(1, G_MAX + 1):
        f = fit_kmeans_two_step(Qe[:, fi], ye[:, fi], G, u, o, scale=sa, W_unit=Wa)
        sc.append(cost_matrix(Qe[:, vi], ye[:, vi], f["W"], u, o)[np.arange(n), f["labels"]])
    Gk = one_se(sc) + 1
    km = fit_kmeans_two_step(Qe, ye, Gk, u, o, scale=sa, W_unit=Wu, seed=seed)
    Wd["KMeans2S"] = km["W"][km["labels"]]
    g = select_grouped(Qe, ye, G_MAX, u, o, scale=sa, n_init=N_INIT, seed=seed)
    Wd["GDMA"] = g["W"][g["labels"]]
    sg = select_soft_grouped(Qe, ye, G_MAX, u, o, scale=sa, n_init=N_INIT, seed=seed)
    Wd["Soft"] = sg["W_units"]
    c0 = newsvendor_cost(ye, Qe[:, :, 0], u[:, None], o[:, None]).sum(1)
    om = {"FairSoft": 1.0 / np.maximum(c0, 1e-9)}
    r10 = np.percentile(c0 / sa, 10)
    om["FairSoftCap"] = 1.0 / np.maximum(c0, r10 * sa)
    om["FairSoftSqrt"] = np.maximum(c0, 1e-9) ** -0.5
    fair = {}
    for name in OMEGA_NAMES:
        omega = om[name] / np.mean(om[name])
        fs = select_soft_grouped(Qe, ye, G_MAX, u * omega, o * omega, scale=sa, n_init=N_INIT, seed=seed)
        Wd[name] = fs["W_units"]
        fair[name] = dict(omax=float(omega.max()), G=fs["G"])
    Wd["Oracle"] = np.vstack([fit_weights_exact(Qt[i], yt[i], u[i], o[i]) for i in range(n)])
    costs = {k: unit_cost(Qt, yt, Wd[k], u, o) for k in METHODS}
    return dict(costs=costs, labels_gdma=g["labels"], G_gdma=g["G"], labels_km=km["labels"], G_km=Gk,
                G_soft=sg["G"], kappa_soft=sg["kappa"], fair=fair)


def one_rep(rep):
    t0 = time.time()
    rng = np.random.default_rng([rep, 2027])
    w = window(rng)
    res = run_methods(w, seed=rep)
    costs, seg = res["costs"], w["seg"]
    tot = {k: costs[k].sum() for k in METHODS}
    row = dict(rep=rep, special_share=w["special"].mean())
    for k in METHODS:
        row[f"ratio_{k}"] = tot[k] / tot["Oracle"]
    row["ari_gdma"] = adjusted_rand_score(seg, res["labels_gdma"])
    row["purity_gdma"] = purity(seg, res["labels_gdma"])
    row["ari_km"] = adjusted_rand_score(seg, res["labels_km"])
    row["purity_km"] = purity(seg, res["labels_km"])
    row["G_gdma"], row["G_soft"], row["G_km"] = res["G_gdma"], res["G_soft"], res["G_km"]
    row["kappa_soft"] = res["kappa_soft"]
    for name in OMEGA_NAMES:
        row[f"omax_{name}"] = res["fair"][name]["omax"]
        row[f"G_{name}"] = res["fair"][name]["G"]
    for k in FAIR_NAMES:
        r = costs[k] / costs["Ref"]
        row[f"fair_{k}_med"] = np.median(r)
        row[f"fair_{k}_p90"] = np.percentile(r, 90)
        row[f"fair_{k}_worse"] = np.mean(r > 1)
        row[f"fair_{k}_tot"] = tot[k] / tot["Ref"]
    row["secs"] = time.time() - t0
    return row


def candidate_error_corr(e):
    """Median pairwise correlation of candidate errors within a unit."""
    iu = np.triu_indices(e.shape[0], 1)
    vals = [np.corrcoef(e[:, i].reshape(e.shape[0], -1))[iu] for i in range(e.shape[1])]
    return float(np.median(np.concatenate(vals)))


def check():
    w = window(np.random.default_rng([0, 2027]))
    print("candidate-error correlation (median pairwise, within unit): "
          f"{candidate_error_corr(w['e']):.3f}")
    for g in range(len(SEG_SHARE)):
        sel = w["seg"] == g
        best = int(np.argmin(np.abs(w["e"][:, sel]).mean(axis=(1, 2, 3))))
        print(f"segment {g}: units {sel.sum()}, best candidate by mean |relative error| = {best}")
    print(f"special units: {w['special'].sum()} of {N}")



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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "sim2"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check()
        return
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, "calibrated.csv")
    repair_csv(path)
    done, header = set(), None
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path) as f:
            rd = csv.DictReader(f)
            header = rd.fieldnames
            done = {int(r["rep"]) for r in rd}
    todo = [r for r in range(args.reps) if r not in done]
    print(f"{len(done)} replications done, {len(todo)} to run", flush=True)
    with open(path, "a", newline="") as f, Pool(args.pool) as pool:
        writer = csv.DictWriter(f, fieldnames=header) if header else None
        for i, row in enumerate(pool.imap_unordered(one_rep, todo)):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"[{i + 1}/{len(todo)}] rep {row['rep']} {row['secs']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
