"""Final paired protocol ported from DeepLearningProject.ipynb."""

import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from wearable_sensor_correction.model import CNN, invariant, mf1, predict, rotations
from wearable_sensor_correction.correction import rank_candidates

dev_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
R = rotations(dev_)
from scipy.optimize import nnls

Rn = R.cpu().numpy().astype(float)
R6 = np.stack([np.block([[M, 0 * M], [0 * M, M]]) for M in Rn])
iu = np.triu_indices(6)


def moments(W):  # W: (N,T,6) -> means, second moments per window
    W = W.astype(float)
    return W.mean(1), np.einsum("nti,ntj->nij", W, W) / W.shape[1]


def phi(mu, S):
    return np.concatenate([mu, S[..., iu[0], iu[1]]], -1)


def solve(A, b):  # simplex-constrained least squares
    w = 100.0
    p, _ = nnls(np.vstack([A, w * np.ones(A.shape[1])]), np.r_[b, w], maxiter=5000)
    p /= p.sum()
    return float(((b - A @ p) ** 2).sum())


def cost(method, m, D, src):
    if method == "mixture":
        return solve(D[:, None] * src["B"], D * m)
    ref = src["B"] @ src["pi"] if method == "fixed" else src["pooled"]
    return float(((D * (m - ref)) ** 2).sum())


def source(mu, S, y, sub, train, C):
    P = phi(mu, S)
    B = np.stack(
        [
            np.mean(
                [
                    P[(sub == s) & (y == c)].mean(0)
                    for s in train
                    if ((sub == s) & (y == c)).any()
                ],
                0,
            )
            for c in range(C)
        ],
        1,
    )
    pi = np.mean(
        [np.bincount(y[sub == s], minlength=C) / (sub == s).sum() for s in train], 0
    )
    pooled = np.mean([P[sub == s].mean(0) for s in train], 0)
    return dict(B=B, pi=pi / pi.sum(), pooled=pooled, var=P[np.isin(sub, train)].var(0))


METHODS = ["mixture", "fixed", "pooled"]
FLOORS = [0.01, 0.1, 1.0]


def accept(e, t):
    return (
        (e.best != 0)
        & (e.g1 >= t[0])
        & (e.g2 >= t[1])
        & (e.g3 >= t[2])
        & (e.res <= t[3])
    )


def tune(e):  # development subjects only
    best = (0.0, FLOORS[0], (np.inf, 0, 0, 0))  # reject everything
    for fl in FLOORS:
        d = e[e.floor == fl]
        gain = d.f_best - d.f_id
        for t in itertools.product(
            [0, 0.05, 0.1, 0.2, 0.4],
            [0, 0.01, 0.05, 0.1],
            [-np.inf, 0, 0.05, 0.1, 0.2],
            list(d.res.quantile([0.5, 0.75, 0.9])) + [np.inf],
        ):
            score = (gain * accept(d, t)).groupby(d.subject).mean().mean()
            if score > best[0]:
                best = (score, fl, t)
    return best[1], best[2]


def draw_n(rng, pool, pi, dom, nf, nv):
    cl = list(pool)
    n = nf + nv
    idx = np.concatenate([pool[c] for c in cl])
    if dom is None:
        if len(idx) < n:
            return None
        p = np.concatenate([np.full(len(pool[c]), pi[c] / len(pool[c])) for c in cl])
        s = rng.choice(idx, n, replace=False, p=p / p.sum())
        return s[:nf], s[nf:]
    a, b = int(dom * nf + 0.5), int(dom * nv + 0.5)
    ok = [c for c in cl if len(pool[c]) >= a + b]
    if not ok:
        return None
    d = rng.choice(ok)
    main = rng.choice(pool[d], a + b, replace=False)
    rest = np.concatenate([pool[c] for c in cl if c != d])
    o = rng.choice(rest, n - a - b, replace=False)
    return np.r_[main[:a], o[: nf - a]], np.r_[main[a:], o[nf - a :]]


import tracemalloc
from scipy.spatial.transform import Rotation

I3 = np.eye(3)


def six(Q):
    return np.block([[Q, 0 * Q], [0 * Q, Q]])


def load_models(ds, fold, kind):
    out = []
    for seed in range(3):
        c = torch.load(
            CK / f"{ds}_f{fold}_s{seed}_{kind}.pt",
            weights_only=False,
            map_location=dev_,
        )
        m = CNN(8 if kind == "invariant" else 6, c["n"]).to(dev_)
        m.load_state_dict(c["state"])
        m.eval()
        out.append((m, c["mean"].to(dev_), c["std"].to(dev_)))
    return out


def turn(x, Q):
    M = torch.tensor(Q, dtype=torch.float32, device=dev_)
    return torch.cat([x[..., :3] @ M.T, x[..., 3:] @ M.T], -1)


def logits_pred(models, kind, x, lags):
    return [
        predict(m, ((invariant(x, lags) if kind == "invariant" else x) - mean) / std)
        for m, mean, std in models
    ]


class Eval:  # metrics on one fixed evaluation pool
    def __init__(self, X, y, idx, M, lags, C):
        self.x = torch.tensor(X[idx], device=dev_)
        self.y = y[idx]
        self.M, self.lags, self.C, self.cache = M, lags, C, {}
        self.cls = np.unique(self.y)

    def __call__(self, kind, Q):
        key = (kind, np.round(Q, 5).tobytes())
        if key not in self.cache:
            vals, recs = [], []
            for p in logits_pred(self.M[kind], kind, turn(self.x, Q), self.lags):
                rec = np.full(self.C, np.nan)
                for c in self.cls:
                    rec[c] = (p[self.y == c] == c).mean()
                vals.append(
                    [mf1(self.y, p), np.nanmean(rec), (~np.isin(p, self.cls)).mean()]
                )
                recs.append(rec)
            self.cache[key] = (np.mean(vals, 0), np.mean(recs, 0))
        return self.cache[key]


def decide(meth, Wf, Wv, Q, D, src):
    try:
        st = []
        for W in (Wf, Wv):
            m, S2 = moments(W)
            m, S2 = six(Q) @ m.mean(0), six(Q) @ S2.mean(0) @ six(Q).T
            st.append([phi(R6[r] @ m, R6[r] @ S2 @ R6[r].T) for r in range(24)])
        J = np.array([cost(meth, f, D, src) for f in st[0]])
        b, improvement, gap = rank_candidates(J)
        v0, v1 = cost(meth, st[1][0], D, src), cost(meth, st[1][b], D, src)
        return dict(
            best=b,
            g1=improvement,
            g2=gap,
            g3=(v0 - v1) / (v0 + 1e-12),
            res=J[b],
            failed=0,
        )
    except Exception:  # solver failure: identity
        return dict(best=0, g1=0, g2=0, g3=0, res=np.inf, failed=1)


def pools(y, sub, order, s):
    allw = np.flatnonzero(sub == s)
    allw = allw[np.argsort(order[allw])]
    pool, ev = {}, []
    for c in np.unique(y[allw]):
        i = allw[y[allw] == c]
        i = i[np.argsort(order[i])]
        h = len(i) // 2
        if h:
            pool[c] = i[:h]
            ev.append(i[h:])
    return allw, pool, np.concatenate(ev)


def episode_list(ds, y, sub, order, s, src, mode, rng):
    allw, pool, ev = pools(y, sub, order, s)
    eps = []  # (case, mixture, state, rep, fit, ver, eval, Q)
    chrono = (allw[:10], allw[10:15], allw[15:])
    if mode == "self":
        for rep in range(5):
            got = draw_n(rng, pool, src["pi"], None, 10, 5)
            eps.append(("self_mixed", "ref", "real", rep, *got, ev, I3))
        eps.append(("self_chrono", "chrono", "real", 0, *chrono, I3))
        return eps
    for rep in range(5):
        q = int(rng.integers(1, 24))
        Qa = Rotation.random(random_state=rng).as_matrix()
        for mix, dom in [("ref", None), ("70", 0.7), ("90", 0.9), ("single", 1.0)]:
            got = draw_n(rng, pool, src["pi"], dom, 10, 5)
            if got is None:
                continue
            for state, Q in [("none", I3), ("grid", Rn[q]), ("arbitrary", Qa)]:
                eps.append((f"{state}_{mix}", mix, state, rep, *got, ev, Q))
    if ds == "realdisp":  # DSADS has no continuous recording order
        for state, Q in [("none", I3), ("grid", Rn[int(rng.integers(1, 24))])]:
            eps.append((f"chrono_{state}", "chrono", state, 0, *chrono, Q))
    return eps


MAIN = [f"{a}_{b}" for a in ("none", "grid") for b in ("ref", "70", "90")]


def run_subject(ds, fold, s, data, src, M, lags, C, mode, T=None):
    X, y, sub, order = data
    rng = np.random.default_rng([fold, int(s), int(mode == "self")])
    rows, recalls, cache = [], [], {}
    for case, mix, state, rep, fit_i, ver_i, ev_i, Q in episode_list(
        ds, y, sub, order, s, src, mode, rng
    ):
        if T is None and case not in MAIN:
            continue  # tuning uses A-D only
        key = ev_i.tobytes()
        if key not in cache:
            cache[key] = Eval(X, y, ev_i, M, lags, C)
        E = cache[key]
        base = E("plain", Q)[0][0]
        meta = dict(ds=ds, subject=int(s), case=case, mix=mix, state=state, rep=rep)

        def record(name, kind, Qf, **extra):
            (f1, bacc, absent), rec = E(kind, Qf)
            gain = f1 - base
            rows.append(
                dict(
                    meta,
                    name=name,
                    f1=f1,
                    bacc=bacc,
                    absent=absent,
                    gain=gain,
                    harm=float(gain < -0.02),
                    anyloss=float(gain < -1e-9),
                    **extra,
                )
            )
            recalls.append(
                pd.DataFrame(
                    dict(
                        ds=ds,
                        name=name,
                        case=case,
                        subject=int(s),
                        activity=np.arange(C) + 1,
                        recall=rec,
                    )
                ).dropna()
            )

        for meth in METHODS:
            if T is None:
                for fl in FLOORS:
                    D = 1 / np.sqrt(src["var"] + fl * np.median(src["var"]))
                    d = decide(meth, X[fit_i], X[ver_i], Q, D, src)
                    rows.append(
                        dict(
                            meta,
                            method=meth,
                            floor=fl,
                            f_id=base,
                            f_best=E("plain", Rn[d["best"]] @ Q)[0][0],
                            **d,
                        )
                    )
                continue
            fl, t = T[meth]
            D = 1 / np.sqrt(src["var"] + fl * np.median(src["var"]))
            d = decide(meth, X[fit_i], X[ver_i], Q, D, src)
            for rej in [False, True]:
                use = d["best"] != 0 and (
                    not rej
                    or (
                        d["g1"] >= t[0]
                        and d["g2"] >= t[1]
                        and d["g3"] >= t[2]
                        and d["res"] <= t[3]
                    )
                )
                k = d["best"] if use else 0
                inv = (
                    np.nan
                    if state in ("arbitrary", "real")
                    else float(np.allclose(Rn[k] @ Q, I3, atol=1e-5))
                )
                record(
                    meth + ("+reject" if rej else ""),
                    "plain",
                    Rn[k] @ Q,
                    action=float(use),
                    rejected=float(not use),
                    inverse=inv,
                    chosen=k,
                    failed=d["failed"],
                )
        if T is None:
            continue
        for name in ["plain", "rotaug", "invariant"]:
            record(name, name, Q)
        if state in ("none", "grid"):
            k = int(np.argmin([np.abs(Rn[r] @ Q - I3).sum() for r in range(24)]))
            record("known_inverse", "plain", Rn[k] @ Q)
        cal = np.r_[fit_i, ver_i]
        xc = turn(torch.tensor(X[cal], device=dev_), Q)
        acc = [
            np.mean(
                [
                    (p == y[cal]).mean()
                    for p in logits_pred(M["plain"], "plain", turn(xc, Rn[r]), lags)
                ]
            )
            for r in range(24)
        ]
        k = 0 if acc[0] >= max(acc) else int(np.argmax(acc))
        record("label_selected", "plain", Rn[k] @ Q)
    return rows, recalls


def evaluate(SRC, F, OUTD, checkpoints, selected=None):
    global CK
    CK = checkpoints
    for ds in ["realdisp", "dsads"]:
        if selected and ds != selected[0]:
            continue
        d = np.load(SRC / ("realdisp_ideal.npz" if ds == "realdisp" else "dsads.npz"))
        data = (d["X"], d["y"], d["subject"], d["order"])
        X, y, sub, order = data
        mu, S = moments(X)
        C = int(y.max()) + 1
        lags = (1, 5, 10) if ds == "realdisp" else (1, 3, 5)
        for fold, sp in enumerate(F[ds]):
            if selected and fold != selected[1]:
                continue
            done_file = OUTD / f"{ds}_{fold}.pkl"
            if done_file.exists():
                continue
            M = {k: load_models(ds, fold, k) for k in ["plain", "rotaug", "invariant"]}
            src = source(mu, S, y, sub, sp["train"], C)
            skip = lambda s: ds == "realdisp" and s == 7
            dv = pd.DataFrame(
                [
                    r
                    for s in sp["dev"]
                    if not skip(s)
                    for r in run_subject(ds, fold, s, data, src, M, lags, C, "ideal")[0]
                ]
            )
            T = {m: tune(dv[dv.method == m]) for m in METHODS}
            rows, rec = [], []
            for s in sp["test"]:
                if not skip(s):
                    a, b = run_subject(ds, fold, s, data, src, M, lags, C, "ideal", T)
                    rows += a
                    rec += b
                if ds == "realdisp":
                    z = np.load(SRC / "realdisp_self.npz")
                    sdata = (z["X"], z["y"], z["subject"], z["order"])
                    if (sdata[2] == s).any():
                        a, b = run_subject(
                            ds, fold, s, sdata, src, M, lags, C, "self", T
                        )
                        rows += a
                        rec += b
            pd.to_pickle((pd.DataFrame(rows), pd.concat(rec)), done_file)
            print(ds, "fold", fold, "done", flush=True)


def aggregate(files, OUTD):
    parts = [pd.read_pickle(p) for p in sorted(files)]
    res = pd.concat([p[0] for p in parts], ignore_index=True)
    res.to_csv(OUTD / "episodes.csv", index=False)
    (
        pd.concat([p[1] for p in parts])
        .groupby(["ds", "name", "case", "activity", "subject"])
        .recall.mean()
        .groupby(["ds", "name", "case", "activity"])
        .mean()
        .to_csv(OUTD / "per_class_recall.csv")
    )

    aggregate_scores(res, OUTD)


def aggregate_scores(res, OUTD):
    key = ["ds", "case", "name"]
    cols = [
        "f1",
        "bacc",
        "absent",
        "gain",
        "harm",
        "anyloss",
        "action",
        "rejected",
        "inverse",
        "failed",
    ]
    ps = res.groupby(key + ["subject"])[cols].mean()
    summ = ps.groupby(key).mean()
    summ["worst_participant_gain"] = ps.groupby(key).gain.min()
    summ["worst_episode_gain"] = res.groupby(key).gain.min()
    summ["loss_episodes"] = res.groupby(key).anyloss.sum()
    summ["episodes"] = res.groupby(key).size()
    summ.round(4).to_csv(OUTD / "summary.csv")

    rng = np.random.default_rng(0)

    def ci(v):
        v = v.dropna().to_numpy()
        lo, hi = np.percentile(rng.choice(v, (2000, len(v))).mean(1), [2.5, 97.5])
        return dict(diff=v.mean(), lo=lo, hi=hi, n=len(v))

    out = []
    for (ds, case), g in ps.groupby(level=["ds", "case"]):
        w = g.f1.droplevel(["ds", "case"]).unstack("name")
        for a in w.columns.drop("plain"):
            out.append(
                dict(ds=ds, case=case, compare=f"{a} - plain", **ci(w[a] - w["plain"]))
            )
        for suf in ["", "+reject"]:
            for b in ["fixed" + suf, "pooled" + suf, "rotaug", "invariant"]:
                out.append(
                    dict(
                        ds=ds,
                        case=case,
                        compare=f"mixture{suf} - {b}",
                        **ci(w["mixture" + suf] - w[b]),
                    )
                )
    pd.DataFrame(out).round(4).to_csv(OUTD / "ci.csv", index=False)

    # mixture sensitivity: altered minus reference, and how often the rotation changes
    m = res[res.name.str.startswith(("mixture", "fixed", "pooled"))]
    m = m[m.mix.isin(["ref", "70", "90", "single"]) & (m.state != "real")]
    k = ["ds", "name", "state", "subject", "rep"]
    j = m[m["mix"] != "ref"].merge(
        m[m["mix"] == "ref"][k + ["f1", "chosen"]], on=k, suffixes=("", "_ref")
    )
    j["f1_change"] = j.f1 - j.f1_ref
    j["rotation_changed"] = (j.chosen != j.chosen_ref).astype(float)
    g = ["ds", "name", "state", "mix"]
    (
        j.groupby(g + ["subject"])[["f1_change", "rotation_changed"]]
        .mean()
        .groupby(g)
        .mean()
        .round(4)
        .to_csv(OUTD / "sensitivity.csv")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, default=Path("folds.json"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument(
        "--aggregate-only", type=Path, help="Directory with all trusted fold pickles"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    F = json.loads(args.folds.read_text())
    folds = [(ds, i) for ds in F for i in range(len(F[ds]))]
    files = [(args.aggregate_only or args.output) / f"{ds}_{i}.pkl" for ds, i in folds]
    required = (
        files
        if args.aggregate_only
        else [
            args.checkpoints / f"{ds}_f{i}_s{seed}_{kind}.pt"
            for ds, i in folds
            for seed in range(3)
            for kind in ("plain", "rotaug", "invariant")
        ]
    )
    missing = [p.name for p in required if not p.is_file()]
    if missing:
        parser.error(f"Missing {len(missing)} files: " + ", ".join(missing))
    if not args.aggregate_only and not args.data:
        parser.error("--data required for inference")
    args.output.mkdir(parents=True, exist_ok=False)
    if not args.aggregate_only:
        evaluate(args.data, F, args.output, args.checkpoints)
    aggregate(files, args.output)
