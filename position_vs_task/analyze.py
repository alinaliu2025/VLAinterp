"""
Step 3: how strongly does each layer depend on the task and on the position? (CPU)

    python position_vs_task/analyze.py --out_dir runs/run11 --workers 8

Reads hidden.npy, meta.json, images.csv. Writes strength.csv, probe.csv (one row
per layer and slot) and probe_predictions.npz.

Strength = how much the state changes with a factor, divided by how inconsistent
that change is from scene to scene. Near 1 means no detectable effect. It is not
turned into a p-value, because the 4096 dimensions are not independent.
"""

import os

# One BLAS thread per worker; the parallelism is over (layer, slot) pairs.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import multiprocessing

import numpy as np

import common

ALPHAS = np.logspace(-5, 3, 17)      # ridge penalties; kernel diagonal is about 1


# ---------------------------------------------------------------------------
# Strength
# ---------------------------------------------------------------------------

def standardize(h):
    """h [T, P, S, D]: z-score every dimension over all runs; constant ones -> 0."""
    h = h.astype(np.float64)
    mean, std = h.mean((0, 1, 2)), h.std((0, 1, 2))
    return np.divide(h - mean, std, out=np.zeros_like(h), where=std > 0)


def strengths(h):
    """
    h [T, P, S, D] -> strengths and shares of total variation.

    If the runs are exactly the same for every task, task and interaction strength
    are 0 / 0 and come back as nan. This always happens in the image slot: image
    tokens come before the instruction, so they cannot depend on it. Without the
    check, rounding error would give an arbitrary number.
    """
    T, P, S, _ = h.shape
    same_for_all_tasks = bool((h == h[:1]).all())
    h = h - h.mean((0, 1, 2))
    sq = lambda a: float((a ** 2).sum())
    t, p, s = h.mean((1, 2)), h.mean((0, 2)), h.mean((0, 1))
    tp, ts, ps = h.mean(2), h.mean(1), h.mean(0)

    ss_t, ss_p, ss_s = P * S * sq(t), T * S * sq(p), T * P * sq(s)
    ss_tp = S * sq(tp - t[:, None] - p[None])
    ss_ts = P * sq(ts - t[:, None] - s[None])
    ss_ps = T * sq(ps - p[:, None] - s[None])
    total = sq(h)
    ss_tps = total - ss_t - ss_p - ss_s - ss_tp - ss_ts - ss_ps

    dt, dp, ds = T - 1, P - 1, S - 1
    ratio = lambda a, da, b, db: (a / da) / (b / db) if b > 0 else np.nan
    share = lambda a: a / total if total > 0 else np.nan
    out = {
        "task_strength": ratio(ss_t, dt, ss_ts, dt * ds),
        "position_strength": ratio(ss_p, dp, ss_ps, dp * ds),
        "interaction_strength": ratio(ss_tp, dt * dp, ss_tps, dt * dp * ds),
        "task_share": share(ss_t), "position_share": share(ss_p),
        "scene_share": share(ss_s), "interaction_share": share(ss_tp),
    }
    if same_for_all_tasks:
        out.update(task_strength=np.nan, interaction_strength=np.nan,
                   task_share=0.0, interaction_share=0.0)
    return out


def scene_gram(m):
    """m [levels, scenes, D] -> dot products between cells, scene means removed."""
    m = (m - m.mean(0)).reshape(-1, m.shape[-1])
    return m @ m.T


def strength_from_gram(gram, cells):
    """
    Strength for many rearrangements at once, without touching the 4096
    dimensions again. cells [N, levels, scenes] says which original cell
    (level * n_scenes + scene) sits in each place.
    """
    _, L, S = cells.shape
    level = gram[cells[..., :, None], cells[..., None, :]].sum((1, 2, 3)) / S   # S * sum ||mean||^2
    total = gram[cells, cells].sum((1, 2))
    return (level / (L - 1)) / ((total - level) / ((L - 1) * (S - 1)))


def shuffled_cells(n, P, S, rng):
    """Shuffle the position labels separately inside each scene."""
    order = rng.permuted(np.tile(np.arange(P)[:, None], (n, 1, S)), axis=1)
    return order * S + np.arange(S)


def resampled_cells(draws, L):
    """draws [N, S]: resampled scenes, copies treated as separate scenes."""
    S = draws.shape[1]
    return np.arange(L)[None, :, None] * S + draws[:, None, :]


def log_band(estimate, boot):
    """
    Approximate 95% band. A scene drawn twice agrees perfectly with its copy, so
    resampled strengths run too high. Their spread is used, centered on the
    estimate (in log units), instead of their level. On fake data these bands
    came out 1.5 to 2 times wider than the true spread, so they are cautious.
    """
    lo, mid, hi = np.percentile(np.log(boot), [2.5, 50, 97.5])
    return estimate * np.exp(lo - mid), estimate * np.exp(hi - mid)


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------

def ridge_predict(X, Y, groups, alphas=ALPHAS):
    """
    Predict Y [N, 2] from X [N, D], holding out one group at a time. The penalty
    is chosen inside the training groups, again holding out one group at a time.
    """
    pred = np.empty_like(Y)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        mean, std = X[tr].mean(0), X[tr].std(0)
        z = lambda a: np.divide(a - mean, std, out=np.zeros_like(a), where=std > 0)
        Ztr, D, n = z(X[tr]), X.shape[1], tr.sum()
        y0 = Y[tr].mean(0)
        w, V = np.linalg.eigh(Ztr @ Ztr.T / D)
        w = np.clip(w, 0, None)
        VtY = V.T @ (Y[tr] - y0)

        # Held-out errors without refitting: e_out = (I - H_gg)^-1 e_in.
        inner = [np.flatnonzero(groups[tr] == k) for k in np.unique(groups[tr])]
        errors = []
        for a in alphas:
            shrink = w / (w + a)
            resid = Y[tr] - y0 - V @ (shrink[:, None] * VtY)
            err = 0.0
            for i in inner:
                H = (V[i] * shrink) @ V[i].T + 1.0 / n
                err += (np.linalg.solve(np.eye(len(i)) - H, resid[i]) ** 2).sum()
            errors.append(err)
        a = alphas[int(np.argmin(errors))]
        coef = V @ (VtY / (w + a)[:, None])
        pred[te] = z(X[te]) @ Ztr.T / D @ coef + y0
    return pred


def r2(Y, pred):
    return 1 - ((Y - pred) ** 2).sum(-2) / ((Y - Y.mean(-2, keepdims=True)) ** 2).sum(-2)


def error_cm(Y, pred):
    return 100 * np.linalg.norm(Y - pred, axis=-1).mean(-1)


def probe(h, xy, n_shuffles, draws, rng):
    """h [T, P, S, D], xy [P, S, 2] in meters -> (row, predictions [T, P, S, 2])."""
    T, P, S, D = h.shape
    X = h.reshape(-1, D).astype(np.float64)
    Y = np.broadcast_to(xy, (T, P, S, 2)).reshape(-1, 2).astype(np.float64)
    groups = np.broadcast_to(np.arange(P)[None, :, None], (T, P, S)).reshape(-1)
    pred = ridge_predict(X, Y, groups).reshape(T, P, S, 2)
    r = r2(Y, pred.reshape(-1, 2))
    row = {"r2_x": r[0], "r2_y": r[1], "error_cm": error_cm(Y, pred.reshape(-1, 2))}

    # Bands: resample scenes of the held-out predictions. The probe is not
    # refitted, so they show scene-to-scene spread only.
    full = np.broadcast_to(xy, (T, P, S, 2))
    pick = lambda a: np.moveaxis(a[:, :, draws], 2, 0).reshape(len(draws), -1, 2)
    boot = r2(pick(full), pick(pred))
    for i, k in enumerate("xy"):
        row[f"r2_{k}_lo"], row[f"r2_{k}_hi"] = np.percentile(boot[:, i], [2.5, 97.5])

    # Control: position labels shuffled inside each scene, same for all tasks.
    control = []
    for cells in shuffled_cells(n_shuffles, P, S, rng):
        label = cells // S                                     # [P, S]
        Yc = np.broadcast_to(xy[label, np.arange(S)], (T, P, S, 2)).reshape(-1, 2).astype(np.float64)
        gc = np.broadcast_to(label, (T, P, S)).reshape(-1)
        control.append(r2(Yc, ridge_predict(X, Yc, gc)))
    row["r2_x_shuffled"], row["r2_y_shuffled"] = np.mean(control, axis=0)
    return row, pred


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def analyze_cell(h, xy, a):
    """All results for one layer and slot. h [T, P, S, D]."""
    T, P, S, _ = h.shape
    h = h.astype(np.float32)
    rng = np.random.default_rng(a["seed"])     # same shuffles and draws in every cell
    shuffles = shuffled_cells(a["n_shuffles"], P, S, rng)
    draws = rng.integers(0, S, (a["n_bootstrap"], S))
    draws = draws[(draws != draws[:, :1]).any(1)]     # one scene S times has no spread

    row = {}
    for suffix, x in (("", standardize(h)), ("_raw", h.astype(np.float64))):
        res = strengths(x)
        gram_p, gram_t = scene_gram(x.mean(0)), scene_gram(x.mean(1))
        res["position_null95"] = np.percentile(strength_from_gram(gram_p, shuffles), 95)
        for name, gram, L in (("task", gram_t, T), ("position", gram_p, P)):
            if np.isnan(res[f"{name}_strength"]):
                res[f"{name}_lo"] = res[f"{name}_hi"] = np.nan
                continue
            boot = strength_from_gram(gram, resampled_cells(draws, L))
            res[f"{name}_lo"], res[f"{name}_hi"] = log_band(res[f"{name}_strength"], boot)
        row.update({k + suffix: v for k, v in res.items()})
    probe_row, pred = probe(h, xy, a["n_probe_shuffles"], draws, rng)
    return row, probe_row, pred


def _job(job):
    path, layer, slot, xy, a = job
    h = np.load(path, mmap_mode="r")[:, :, :, layer, slot]
    return analyze_cell(np.array(h), xy, a)


def write_csv(path, rows):
    """nan is written as an empty cell."""
    text = lambda v: ("" if np.isnan(v) else f"{v:.6g}") if isinstance(v, float) else v
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: text(v) for k, v in r.items()})
    print(f"[csv] {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    a = common.load_config()["analysis"]

    path = os.path.join(args.out_dir, "hidden.npy")
    with open(os.path.join(args.out_dir, "meta.json")) as f:
        scenes = json.load(f)["scenes"]
    T, P, S, L, K, D = np.load(path, mmap_mode="r").shape
    if S < 3:
        raise SystemExit(f"Only {S} scene(s). Strength compares scenes, so it needs the full run.")
    assert S == len(scenes) and K == len(common.SLOTS)
    xy = np.full((P, S, 2), np.nan)
    with open(os.path.join(args.out_dir, "images.csv"), newline="") as f:
        for r in csv.DictReader(f):
            xy[int(r["pos_id"]), scenes.index(int(r["scene"]))] = float(r["x_actual"]), float(r["y_actual"])
    assert np.isfinite(xy).all(), "images.csv does not match hidden.npy"

    cells = [(l, k) for l in range(L) for k in range(K)]
    strength_rows, probe_rows, preds = [], [], np.empty((L, K, T, P, S, 2))
    with multiprocessing.Pool(args.workers) as pool:
        jobs = [(path, l, k, xy, a) for l, k in cells]
        for (l, k), (s_row, p_row, pred) in zip(cells, pool.imap(_job, jobs)):
            head = {"layer": l + 1, "slot": common.SLOTS[k]}
            strength_rows.append({**head, **{n: float(v) for n, v in s_row.items()}})
            probe_rows.append({**head, **{n: float(v) for n, v in p_row.items()}})
            preds[l, k] = pred
            if k == K - 1:
                print(f"[ok] layer {l + 1}/{L}", flush=True)
    write_csv(os.path.join(args.out_dir, "strength.csv"), strength_rows)
    write_csv(os.path.join(args.out_dir, "probe.csv"), probe_rows)
    np.savez(os.path.join(args.out_dir, "probe_predictions.npz"), pred=preds, xy=xy)


if __name__ == "__main__":
    main()
