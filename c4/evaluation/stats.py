"""Elo fitting and intervals."""
import numpy as np


def fit_elo(score, games, anchor, prior=0.5, iters=2000):
    """Bradley-Terry ratings from a matrix of points score[i, j] (draw = half).

    `prior` adds that many drawn games to every pair that met. It keeps ratings
    finite when a player loses every game, and pulls extreme gaps in slightly.
    """
    s = score + prior * (games > 0) / 2
    g = games + prior * (games > 0)
    r = np.ones(len(s))
    wins = s.sum(1)
    for _ in range(iters):
        new = wins / (g / (r[:, None] + r[None, :])).sum(1)
        new /= np.exp(np.log(new).mean())
        if np.abs(np.log(new / r)).max() < 1e-7:
            r = new
            break
        r = new
    elo = 400 * np.log10(r)
    return elo - elo[anchor]


def bootstrap_elo(results, n, anchor, draws=500, seed=0):
    """results: {(i, j): array (openings, 2) of i's points}. Resamples whole openings,
    the same ones for every pairing, so that shared openings are not counted as
    independent evidence. Returns (elo, low, high) with a 95% interval."""
    m = len(next(iter(results.values())))
    per = {k: v.sum(1) for k, v in results.items()}

    def fit(idx):
        s, g = np.zeros((n, n)), np.zeros((n, n))
        for (i, j), v in per.items():
            x = v[idx].sum()
            s[i, j] += x
            s[j, i] += 2 * len(idx) - x
            g[i, j] += 2 * len(idx)
            g[j, i] += 2 * len(idx)
        return fit_elo(s, g, anchor)

    rng = np.random.default_rng(seed)
    boot = np.array([fit(rng.integers(m, size=m)) for _ in range(draws)])
    return fit(np.arange(m)), *np.percentile(boot, [2.5, 97.5], axis=0)


def mean_interval(x, draws=4000, seed=0):
    """Mean with a 95% bootstrap interval over the first axis."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = x[rng.integers(len(x), size=(draws, len(x)))].mean(1)
    return [round(float(v), 4) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))]
