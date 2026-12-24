"""
Checks for analyze.py on fake data. No GPU, no simulator.

    python position_vs_task/test_analyze.py      (or pytest)
"""

import analyze              # first: it limits numpy to one thread

import numpy as np

T, P, S, D = 3, 9, 10, 1024
GRID = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)], float)
XY = np.broadcast_to(GRID[:, None], (P, S, 2))


def fake(position, task, seed=0):
    r = np.random.default_rng(seed)
    return (task * r.normal(size=(T, 1, 1, D))
            + position * (GRID @ r.normal(size=(2, D)))[None, :, None]
            + r.normal(size=(1, 1, S, D)) + r.normal(size=(T, P, S, D)))


def summary(position, task):
    out = []
    for seed in range(3):
        raw = fake(position, task, seed)
        h = analyze.standardize(raw)
        s = analyze.strengths(h)
        Y = np.broadcast_to(XY, (T, P, S, 2)).reshape(-1, 2)
        g = np.tile(np.repeat(np.arange(P), S), T)
        # The spec's share column is unstandardized; its strength column is standardized.
        out.append((analyze.strengths(raw)["position_share"], s["position_strength"],
                    analyze.r2(Y, analyze.ridge_predict(h.reshape(-1, D), Y, g)).mean()))
    share, strength, r2 = np.mean(out, axis=0)
    print(f"  position {position}, task {task}: share {share:.3f}, "
          f"strength {strength:.2f}, probe R2 {r2:.2f}")
    return share, strength, r2


def test_no_position_signal():
    share, strength, r2 = summary(0, 1)
    assert share < 0.02 and 0.9 < strength < 1.1 and r2 < 0


def test_position_with_small_task():
    share, strength, r2 = summary(0.5, 1)
    assert 0.10 < share < 0.15 and 9 < strength < 14 and r2 > 0.95


def test_large_task_shrinks_share_but_not_strength():
    share, strength, r2 = summary(0.5, 5)
    assert 0.01 < share < 0.03 and 9 < strength < 14 and r2 > 0.95


def test_weak_position():
    # The spec's simulation got R2 0.3 to 0.4. The penalty chosen here by nested
    # cross-validation is smaller and does better (about 0.57; a fixed penalty of
    # 0.1 gives 0.43). It is not leakage: shuffled labels stay below 0.
    share, strength, r2 = summary(0.1, 5)
    assert share < 0.005 and 1.2 < strength < 1.7 and 0.3 < r2 < 0.7


def test_strength_matches_spec_formula():
    """Written out exactly as in the spec, on data with every effect present."""
    h = fake(0.5, 2)
    m, p, s, ps = h.mean((0, 1, 2)), h.mean((0, 2)), h.mean((0, 1)), h.mean(0)
    t, ts = h.mean((1, 2)), h.mean(1)
    ms_p = 3 * 10 * ((p - m) ** 2).sum() / 8
    ms_ps = 3 * ((ps - p[:, None] - s[None] + m) ** 2).sum() / (8 * 9)
    ms_t = 9 * 10 * ((t - m) ** 2).sum() / 2
    ms_ts = 9 * ((ts - t[:, None] - s[None] + m) ** 2).sum() / (2 * 9)
    got = analyze.strengths(h)
    assert np.isclose(got["position_strength"], ms_p / ms_ps)
    assert np.isclose(got["task_strength"], ms_t / ms_ts)


def test_fast_version_matches_direct():
    """Shuffling and resampling through dot products = redoing it on the data."""
    h, rng = fake(0.3, 2), np.random.default_rng(1)
    gram = analyze.scene_gram(h.mean(0))
    cells = analyze.shuffled_cells(3, P, S, rng)
    fast = analyze.strength_from_gram(gram, cells)
    for f, c in zip(fast, cells):
        label = c // S
        assert all(sorted(label[:, s]) == list(range(P)) for s in range(S))
        assert np.isclose(f, analyze.strengths(h[:, label, np.arange(S)])["position_strength"])
    draws = rng.integers(0, S, (3, S))
    for f, d in zip(analyze.strength_from_gram(gram, analyze.resampled_cells(draws, P)), draws):
        assert np.isclose(f, analyze.strengths(h[:, :, d])["position_strength"])


def test_ridge_matches_refitting():
    """The no-refit shortcut picks the same penalty as really refitting."""
    r = np.random.default_rng(0)
    n, d = 40, 60
    X, g = r.normal(size=(n, d)), np.repeat(np.arange(5), 8)
    Y = X[:, :2] + r.normal(size=(n, 2))
    alphas = np.logspace(-3, 2, 6)

    def fit_predict(Xtr, Ytr, Xte, a):
        xm, ym = Xtr.mean(0), Ytr.mean(0)
        A = (Xtr - xm).T @ (Xtr - xm) / d + a * np.eye(d)
        return (Xte - xm) @ np.linalg.solve(A, (Xtr - xm).T @ (Ytr - ym) / d) + ym

    want = np.empty_like(Y)
    for k in range(5):
        tr = g != k
        mean, std = X[tr].mean(0), X[tr].std(0)
        Z = (X - mean) / std
        err = [sum(((Y[g == j] - fit_predict(Z[tr & (g != j)], Y[tr & (g != j)], Z[g == j], a)) ** 2).sum()
                   for j in range(5) if j != k) for a in alphas]
        want[~tr] = fit_predict(Z[tr], Y[tr], Z[~tr], alphas[int(np.argmin(err))])
    assert np.allclose(analyze.ridge_predict(X, Y, g, alphas), want)


def test_full_cell():
    """The whole per-cell path, including a constant dimension and both controls."""
    a = {"seed": 0, "n_shuffles": 200, "n_bootstrap": 200, "n_probe_shuffles": 2}
    h = fake(0.5, 5)
    h[..., 0] = 7.0
    s, p, pred = analyze.analyze_cell(h, XY / 100, a)
    assert np.isfinite(list(s.values())).all() and np.isfinite(list(p.values())).all()
    assert s["position_lo"] < s["position_strength"] < s["position_hi"]
    assert s["task_lo"] < s["task_strength"] < s["task_hi"]
    assert 0.9 < s["position_null95"] < 1.5 < s["position_strength"]
    assert p["r2_x"] > 0.9 and p["r2_x_shuffled"] < 0.1 and p["error_cm"] < 0.3
    assert pred.shape == (T, P, S, 2)

    none, _, _ = analyze.analyze_cell(fake(0, 1), XY / 100, a)
    assert none["position_strength"] < 1.3


def test_same_for_all_tasks():
    """Like the image slot: no task strength, everything else still works."""
    a = {"seed": 0, "n_shuffles": 200, "n_bootstrap": 200, "n_probe_shuffles": 1}
    h = fake(0.5, 0)
    h[:] = h[:1]
    s, p, _ = analyze.analyze_cell(h.astype(np.float16), XY / 100, a)
    for suffix in ("", "_raw"):
        for k in ("task_strength", "task_lo", "task_hi", "interaction_strength"):
            assert np.isnan(s[k + suffix])
        assert s["task_share" + suffix] == s["interaction_share" + suffix] == 0
        assert s["position_lo" + suffix] < s["position_strength" + suffix] < s["position_hi" + suffix]
        assert s["position_strength" + suffix] > 2 * s["position_null95" + suffix]
    assert p["r2_x"] > 0.9

    # One differing value is enough to count as a real difference again.
    h[1, 0, 0, 0] += 1
    assert np.isfinite(analyze.strengths(h)["task_strength"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("[ok] all checks passed")
