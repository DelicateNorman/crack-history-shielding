"""Diagnostic: full positive gaps on periodic triangular meshes and quadratic sine series."""

import numpy as np
from scipy.fft import dst
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from itertools import combinations


def need(test, why):
    if not test:
        raise ValueError(why)


def direct(N, p):
    # Log-polar mesh. Form triangles directly in the wrapped physical log chart.
    M = 6 * N
    x = np.arange(3 * N + 1) / N
    theta = np.interp(
        x, np.linspace(1, 3, len(p) + 1), np.r_[0, np.cumsum(p)] * 2 / len(p)
    )
    y = np.arange(M + 1) * 2 * np.pi / M
    i, j = np.mgrid[: 3 * N, :M]
    a = (i * (M + 1) + j).ravel()
    s = np.r_[
        np.stack([a, a + M + 1, a + 1], 1), np.stack([a + M + 2, a + 1, a + M + 1], 1)
    ]
    # Flip the diagonal along the horizontal midline for mirror balance.
    idx = np.nonzero(j.ravel() >= M // 2)[0]
    u = a[idx]
    s[idx, :] = np.stack([u + 1, u, u + M + 2], 1)
    s[len(a) + idx, :] = np.stack([u + M + 1, u + M + 2, u], 1)
    X = x[s // (M + 1)]
    Y = y[s % (M + 1)] + theta[s // (M + 1)]
    b = X[:, 1] - X[:, 0]
    c = Y[:, 1] - Y[:, 0]
    d = X[:, 2] - X[:, 0]
    e = Y[:, 2] - Y[:, 0]
    det = b * e - c * d
    need(np.max(abs(abs(det) * N * M / (2 * np.pi) - 1)) < 1e-11, "areas")
    fx = np.stack([c - e, e, -c], 1)
    fy = np.stack([d - b, -d, b], 1)
    S = (fx[:, :, None] * fx[:, None, :] + fy[:, :, None] * fy[:, None, :]) / (
        2 * abs(det[:, None, None])
    )
    ids = (s // (M + 1)) * M + (s % (M + 1)) % M
    K = coo_matrix(
        (S.ravel(), (np.repeat(ids, 3, axis=1).ravel(), np.tile(ids, (1, 3)).ravel()))
    ).tocsc()
    out = []
    for tip in [N // 6, N // 12, 1]:
        U = np.zeros((3 * N + 1, M))
        U[0] = 1
        free = np.ones_like(U, bool)
        free[0] = free[-1] = False
        free[tip:, 0] = False
        z = U.ravel()
        f = free.ravel()
        z[f] = spsolve(K[f, :][:, f], -(K @ z)[f])
        force = K @ z
        need(np.max(abs(force[f])) < 1e-10, "force")
        need(abs(np.dot(force, z) - sum(force[:M])) < 1e-9, "flux")
        out.append(float(np.dot(force, z)))
    return np.array(out)


def matrix(M, A=1.0, T=3.0, K=3 * 2**13):
    X = np.arange(1, K) * T / K
    b = np.arange(1, 90, 2) * 0.5
    g = (
        2
        / np.pi
        * (
            (np.exp(-b * X[:, None]) - np.exp(-b * (2 * T - X[:, None])))
            / (1 - np.exp(-2 * b * T))
        ).sum(axis=1)
    )
    u = np.clip(X[:, None] - np.arange(M) * (T - A) / M - A, 0, (T - A) / M)
    s = dst(g[:, None] * u, type=1, axis=0) / K
    k = np.arange(1, K) * np.pi / T
    H = T * s.T @ ((k / np.tanh(np.pi * k))[:, None] * s)
    return H


def test():
    paths = [[1, -1], [1, -1, 1, -1], [1, 1, 1, -1, -1, -1, -1, 1]]
    H = matrix(16)
    for p in paths:
        v = np.repeat(p, 16 // len(p))
        print("sine energy", p, v @ H @ v)
    signs = np.array(list(combinations(range(1, 16), 7)))
    w = -np.ones((len(signs), 16))
    w[np.arange(len(w))[:, None], signs] = 1
    w[:, 0] = 1
    scores = ((w @ H) * w).sum(1)
    print("16-cell scores", len(w), "best and next", *np.sort(scores)[-2:][::-1])
    need(np.argmax(scores) == 0, "turn comparison")
    for n in (24, 48, 72):
        base = direct(n, [0])
        print("mesh", n, "radial capacities", base, flush=True)
        for p in paths:
            vals = direct(n, p)
            print("excess", p, vals - base, flush=True)
        if n == 24:
            need(max(abs(direct(n, [-1, 1]) - direct(n, [1, -1]))) < 1e-9, "reflection")


if __name__ == "__main__":
    test()
