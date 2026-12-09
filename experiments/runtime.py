"""Single-thread wall-clock times of the estimators on the calibrated design.

One rolling window is drawn from sim_calibrated.window for each N (and for
M = 15 with four extra candidates).  Each timing is the median over REPEATS runs.
The neural gate is timed for one training with its two seeds (the application
re-trains every 4 weeks, so its cost per week is the time below divided by 4).
usage: python experiments/runtime.py [--quick] [--outdir results]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(__file__))
import sim_calibrated as sc  # noqa: E402
from gdma.core import fit_per_unit, fit_grouped, select_soft_grouped, fit_kmeans_two_step, newsvendor_cost  # noqa: E402

ROOT = sc.ROOT
HIDDEN, LR, WD, EPOCHS, VAL_WEEKS, WEEKS, SEEDS = 64, 3e-3, 1e-4, 400, 4, 52, (0, 1)


class Gate(torch.nn.Module):
    """Same architecture as experiments/neural_gate.py: two hidden layers of 64, softmax output."""

    def __init__(self, k, m, hidden=HIDDEN):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(k, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, m))

    def forward(self, z):
        return torch.softmax(self.net(z), dim=-1)


def gate_loss(g, Z, Q, y, st, u, o, tau):
    w = g(Z)
    r = y - (Q * w[:, :, None, :]).sum(-1)
    eps = 0.02 * st[:, :, None]
    smooth = tau * r + eps * torch.nn.functional.softplus(-r / eps)
    return ((u + o)[None, :, None] * smooth).sum() / (st.mean() * r[0].numel() * r.shape[0] + 1e-9)


def train_gate(Z, Q, y, st, u, o, epochs):
    """One re-training of the gate for both seeds, as in neural_gate.py (last VAL_WEEKS held out)."""
    tau = (u / (u + o))[None, :, None]
    tr, va = slice(0, WEEKS - VAL_WEEKS), slice(WEEKS - VAL_WEEKS, WEEKS)
    for sd in SEEDS:
        torch.manual_seed(sd)
        g = Gate(Z.shape[-1], Q.shape[-1])
        opt = torch.optim.Adam(g.parameters(), lr=LR, weight_decay=WD)
        best, best_state = np.inf, None
        for ep in range(epochs):
            loss = gate_loss(g, Z[tr], Q[tr], y[tr], st[tr], u, o, tau)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ep % 10 == 9:
                with torch.no_grad():
                    v = float(gate_loss(g, Z[va], Q[va], y[va], st[va], u, o, tau))
                if v < best:
                    best = v
                    best_state = {k: t.clone() for k, t in g.state_dict().items()}
        if best_state is not None:
            g.load_state_dict(best_state)


def timed(fn, repeats):
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return float(np.median(out))


def estimators(w, G=4, S=4, gate_epochs=EPOCHS, repeats=3, gate=True):
    Qe, ye, u, o, sa = w["Qe"], w["ye"], w["u"], w["o"], w["sa"]
    n, T, m = Qe.shape
    res = {}
    res["PerUnit"] = timed(lambda: fit_per_unit(Qe, ye, u, o, scale=sa), repeats)
    res["Pooled"] = timed(lambda: fit_grouped(Qe, ye, 1, u, o, scale=sa), repeats)
    res["KMeans2S"] = timed(lambda: fit_kmeans_two_step(Qe, ye, G, u, o, scale=sa), repeats)
    res["GDMA"] = timed(lambda: fit_grouped(Qe, ye, G, u, o, scale=sa, n_init=S), repeats)
    res["Soft"] = timed(lambda: select_soft_grouped(Qe, ye, sc.G_MAX, u, o, scale=sa, n_init=S), repeats)
    if gate:
        rng = np.random.default_rng(0)
        k = 3 * m + 8
        Z = torch.tensor(rng.standard_normal((WEEKS, n, k)), dtype=torch.float32)
        wk = 168  # one week of hourly commitments per training sample, as in the application
        Q = torch.tensor(np.broadcast_to(Qe[None, :, -wk:], (WEEKS, n, wk, m)).copy(), dtype=torch.float32)
        y = torch.tensor(np.broadcast_to(ye[None, :, -wk:], (WEEKS, n, wk)).copy(), dtype=torch.float32)
        st = torch.ones(WEEKS, n)
        ut, ot = torch.tensor(u, dtype=torch.float32), torch.tensor(o, dtype=torch.float32)
        res["NeuralGate"] = timed(lambda: train_gate(Z, Q, y, st, ut, ot, gate_epochs), 1)
    return res


def machine_info():
    try:
        cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        model = next(l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("Model name"))
    except Exception:
        model = platform.processor() or "unknown"
    return dict(cpu=model, cores_used=1, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, torch=torch.__version__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()
    Ns = [25, 125] if args.quick else [25, 50, 125, 250, 500]
    Ms = [5, 11] if args.quick else [5, 7, 11, 15]
    Gs = [1, 4] if args.quick else [1, 2, 3, 4, 5, 6]
    Ss = [1, 4] if args.quick else [1, 2, 4, 8, 16]
    repeats = 1 if args.quick else 3
    epochs = 20 if args.quick else EPOCHS
    rng = np.random.default_rng(2027)
    rows = []
    for n in Ns:
        w = sc.window(np.random.default_rng([n, 1]), n=n, m_cand=sc.M)
        for name, t in estimators(w, repeats=repeats, gate_epochs=epochs).items():
            rows.append(dict(block="N", method=name, N=n, M=sc.M, G=4, S=4, seconds=t))
            print(rows[-1], flush=True)
    w15 = sc.window(np.random.default_rng([125, 15]), n=125, m_cand=15)
    for mm in Ms:
        w = dict(w15, Qe=w15["Qe"][:, :, :mm], Qt=w15["Qt"][:, :, :mm])
        for name, t in estimators(w, repeats=repeats, gate=False).items():
            rows.append(dict(block="M", method=name, N=125, M=mm, G=4, S=4, seconds=t))
            print(rows[-1], flush=True)
    w = sc.window(np.random.default_rng([125, 1]), n=125, m_cand=sc.M)
    for G in Gs:
        t = timed(lambda: fit_grouped(w["Qe"], w["ye"], G, w["u"], w["o"], scale=w["sa"], n_init=4), repeats)
        rows.append(dict(block="G", method="GDMA", N=125, M=sc.M, G=G, S=4, seconds=t))
        print(rows[-1], flush=True)
    for S in Ss:
        t = timed(lambda: fit_grouped(w["Qe"], w["ye"], 4, w["u"], w["o"], scale=w["sa"], n_init=S), repeats)
        rows.append(dict(block="S", method="GDMA", N=125, M=sc.M, G=4, S=S, seconds=t))
        print(rows[-1], flush=True)
    info = machine_info()
    print(info)
    if args.quick:
        return
    import pandas as pd
    os.makedirs(args.outdir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.outdir, "runtime.csv"), index=False)
    write_tex(rows, info)


LABELS = {"PerUnit": "Per-unit", "KMeans2S": "Two-step (fixed $G=4$)", "GDMA": "GDMA (fixed $G=4$)",
          "Soft": "Soft GDMA (full selection)", "NeuralGate": "Neural gate (one training)"}


def write_tex(rows, info):
    import pandas as pd
    df = pd.DataFrame(rows)
    order = ["PerUnit", "Pooled", "KMeans2S", "GDMA", "Soft", "NeuralGate"]
    nb = df[df.block == "N"].pivot(index="method", columns="N", values="seconds").reindex(order)
    lines = [r"\begin{tabular}{@{}l" + "r" * nb.shape[1] + r"@{}}", r"\toprule",
             "Method & " + " & ".join(f"$N={n}$" for n in nb.columns) + r" \\", r"\midrule"]
    for name, row in nb.iterrows():
        lines.append(LABELS.get(name, name) + " & " + " & ".join("--" if pd.isna(v) else f"{v:.2f}" for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "", r"\medskip", "",
              r"\begin{tabular}{@{}llr@{}}", r"\toprule", r"GDMA ($N=125$) & Setting & Seconds \\", r"\midrule"]
    for block, label, col in [("M", "candidates $M$", "M"), ("G", "groups $G$", "G"), ("S", "starts $S$", "S")]:
        sub = df[(df.block == block) & (df.method == "GDMA")].sort_values(col)
        for _, r in sub.iterrows():
            lines.append(f"{label if r[col] == sub[col].iloc[0] else ''} & ${int(r[col])}$ & {r.seconds:.2f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.join(ROOT, "paper", "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "paper", "tables", "runtime.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
        f.write(f"% Machine: {info['cpu']}, cores used {info['cores_used']}, Python {info['python']}, "
                f"numpy {info['numpy']}, scipy {info['scipy']}, torch {info['torch']}.\n")
        f.write("% Neural gate: one training with two seeds; the application re-trains every 4 weeks.\n")


if __name__ == "__main__":
    main()
