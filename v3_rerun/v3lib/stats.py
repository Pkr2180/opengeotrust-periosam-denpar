"""Statistics used in v3: ICC(2,1) with the correct CI, clustered bootstrap, trend test."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def icc21(x, y):
    """ICC(2,1) absolute agreement with McGraw & Wong (1996) 95% CI. Returns (icc, lo, hi)."""
    d = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    n, k = d.shape
    gm = d.mean()
    msr = k * ((d.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((d.mean(0) - gm) ** 2).sum() / (k - 1)
    sst = ((d - gm) ** 2).sum()
    mse = (sst - (n - 1) * msr - (k - 1) * msc) / ((n - 1) * (k - 1))
    icc = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    # McGraw & Wong, ICC(A,1)
    a = k * icc / (n * (1 - icc))
    b = 1 + k * icc * (n - 1) / (n * (1 - icc))
    v = (a * msc + b * mse) ** 2 / ((a * msc) ** 2 / (k - 1) + (b * mse) ** 2 / ((n - 1) * (k - 1)))
    fs = stats.f.ppf(0.975, n - 1, v)
    lo = n * (msr - fs * mse) / (fs * (k * msc + (k * n - k - n) * mse) + n * msr)
    fs2 = stats.f.ppf(0.975, v, n - 1)
    hi = n * (fs2 * msr - mse) / (k * msc + (k * n - k - n) * mse + n * fs2 * msr)
    return float(icc), float(lo), float(hi)


def cluster_bootstrap(values, clusters, fn=np.mean, B: int = 2000, seed: int = 0):
    """Percentile bootstrap resampling whole clusters (images). Returns (point, lo, hi)."""
    v = np.asarray(values, float)
    c = np.asarray(clusters)
    keep = np.isfinite(v)
    v, c = v[keep], c[keep]
    if len(v) == 0:                                    # e.g. a severity band with no sites: undefined, not an error
        return float("nan"), float("nan"), float("nan")
    uniq = np.unique(c)
    idx = {u: np.where(c == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        pick = rng.choice(uniq, len(uniq))
        out[b] = fn(v[np.concatenate([idx[p] for p in pick])])
    return float(fn(v)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def cluster_bootstrap_icc(x, y, clusters, B: int = 2000, seed: int = 0):
    x, y, c = np.asarray(x, float), np.asarray(y, float), np.asarray(clusters)
    uniq = np.unique(c)
    idx = {u: np.where(c == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        pick = rng.choice(uniq, len(uniq))
        ix = np.concatenate([idx[p] for p in pick])
        if len(ix) > 3:
            out.append(icc21(x[ix], y[ix])[0])
    return float(icc21(x, y)[0]), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def cochran_armitage(failures, totals, scores=None):
    """Two-sided Cochran-Armitage trend test for failure rate across ordered groups."""
    f, n = np.asarray(failures, float), np.asarray(totals, float)
    s = np.arange(len(f), dtype=float) if scores is None else np.asarray(scores, float)
    N, p = n.sum(), f.sum() / n.sum()
    t = (s * (f - n * p)).sum()
    var = p * (1 - p) * ((n * s ** 2).sum() - (n * s).sum() ** 2 / N)
    z = t / math.sqrt(var)
    return float(z), float(2 * (1 - stats.norm.cdf(abs(z))))
