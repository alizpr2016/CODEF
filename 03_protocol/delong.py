#!/usr/bin/env python3
"""Fast DeLong test for paired ROC curves (DeLong 1988; Sun and Xu 2014).

The clip bootstrap treats each clip as one observation, so on Ped2 it estimates
a sampling distribution from twelve units and has almost no power.  DeLong works
at the level of the frame pairs that the AUC is actually computed over, which is
the right unit for a paired comparison of two scores on the same frames, and it
is the test the earlier draft used.  Both are reported; neither replaces the
other.
"""
import math
import numpy as np


def _midrank(x):
    J = np.argsort(x, kind="mergesort")
    Z = x[J]
    N = len(x)
    T = np.zeros(N, float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N, float)
    out[J] = T
    return out


def delong_cov(scores, lab):
    """scores: (k, N) array of k score vectors on the same N frames.
    Returns (aucs, covariance matrix of the k AUC estimates)."""
    lab = np.asarray(lab, int)
    order = np.argsort(-lab, kind="mergesort")        # positives first
    s = np.asarray(scores, float)[:, order]
    m = int((lab == 1).sum())
    n = s.shape[1] - m
    k = s.shape[0]
    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(s[r, :m])
        ty[r] = _midrank(s[r, m:])
        tz[r] = _midrank(s[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01, ddof=1).reshape(k, k)
    sy = np.cov(v10, ddof=1).reshape(k, k)
    return aucs, sx / m + sy / n


def delong_test(a, b, lab):
    """Two-sided p value for AUC(a) - AUC(b) on the same frames."""
    aucs, cov = delong_cov(np.vstack([a, b]), lab)
    L = np.array([1.0, -1.0])
    var = float(L @ cov @ L)
    d = float(aucs[0] - aucs[1])
    if var <= 0:
        return d, float("nan"), 1.0
    z = d / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return d, z, p


def holm(pvals):
    """Holm step-down adjusted p values, order preserved."""
    p = np.asarray(pvals, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj
