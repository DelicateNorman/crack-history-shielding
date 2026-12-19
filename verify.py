"""Primal/dual bounds on the finite memory and on its quadratic part."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from flint import arb as R, arb_mat as Mat, ctx

ctx.prec = 112
pi = R.pi()


def need(c, why):
    if not c:
        raise ValueError(why)


def background(N):
    hx = R(1) / N
    hy = pi / (3 * N)
    xs = [[] for a in range(4)]
    ys = [[] for a in range(4)]
    xx = yy = R(0)
    for j in range(1, 96, 2):
        b = R(j) / 2
        E = (-b * hx).exp()
        I0 = (1 - E) / b
        I1 = I0 / (b * hx) - E / b - I0 / 2
        scale = 2 / pi / (1 - (-6 * b).exp())
        sq = ((-2 * b).exp() - (-10 * b).exp()) / (2 * b)
        cross = 4 * (-6 * b).exp()
        xx += pi * scale**2 * (sq + cross)
        yy += pi * scale**2 * (sq - cross)
        f0 = (-b).exp()
        f1 = (-5 * b).exp() / E
        X = [[] for a in xs]
        for i in range(2 * N):
            X[0].append(-scale * (f0 + f1) * I0)
            X[1].append(-scale * (f0 - f1) * I1)
            X[2].append(scale * (f0 - f1) * I0)
            X[3].append(scale * (f0 + f1) * I1)
            f0 *= E
            f1 /= E
        Y = [[] for a in ys]
        s, c = R(0), R(1)
        for k in range(6 * N):
            t = (b * hy * (k + 1)).sin()
            d = (b * hy * (k + 1)).cos()
            si = (c - d) / b
            co = (t - s) / b
            Y[0].append(si)
            Y[1].append(-(c + d) / (2 * b) + co / (b * hy))
            Y[2].append(co)
            Y[3].append((s + t) / (2 * b) - si / (b * hy))
            s, c = t, d
        for a in range(4):
            xs[a].append(X[a])
            ys[a].append(Y[a])
    err = R(0, R("1e-18"))
    # x derivative, x derivative times xi, times eta; similarly for y
    W = []
    for a, b in ((0, 0), (1, 0), (0, 1), (2, 2), (3, 2), (2, 3)):
        W.append(Mat(xs[a]).transpose() * Mat(ys[b]))
    return W, xx + err, yy + err, err


def coeffs(N, history, amp, dual, BG):
    W, xx, yy, err = BG
    hx = R(1) / N
    hy = pi / (3 * N)
    need(
        len(history) > 0
        and 2 * N % len(history) == 0
        and set(history) == {1, -1}
        and sum(history) == 0,
        "path",
    )
    rows = []
    for i in range(3 * N):
        v = history[(i - N) * len(history) // (2 * N)] if i >= N else 0
        t = amp * v
        k = hx * hy * (1 / hx**2 + (1 + t * t) / hy**2) / 12
        H = [hx * hy, -2 * t * hx * hy, (1 + t * t) * hx * hy, k]
        F = []
        for j in range(6 * N):
            if not v:
                F.append((R(0), R(0), R(0)))
                continue
            x, xi, xe, y, yi, ye = [A[i - N, j] + err for A in W]
            if dual:
                F.append(
                    (-v * x, v * y + amp * x, -v * xe / hx + (v * yi + amp * xi) / hy)
                )
            else:
                F.append(
                    (v * y, v * x - amp * y, v * ye / hx + (v * xi - amp * yi) / hy)
                )
        rows.append((H, F))
    return rows, xx if dual else yy


def proposal(N, rows, dual):
    ny = 6 * N
    z = np.arange((3 * N + 1) * (ny + 1)).reshape(3 * N + 1, ny + 1)
    a = z[:-1, :-1].ravel()
    ids = np.stack([a, a + ny + 1, a + 1, a + ny + 2], 1)
    X = N * np.array([-1.0, 1, -1, 1]) / 2
    Y = 3 * N / np.pi * np.array([-1.0, -1, 1, 1]) / 2
    C = np.array([1.0, -1, -1, 1])
    M = []
    b = []
    for H, F in rows:
        d, e, f, k = map(float, H)
        M.append(
            d * np.outer(X, X)
            + e * (np.outer(X, Y) + np.outer(Y, X)) / 2
            + f * np.outer(Y, Y)
            + k * np.outer(C, C)
        )
        b.extend([[float(t) for t in v] for v in F])
    mats = np.repeat(M, ny, axis=0)
    A = coo_matrix(
        (
            mats.ravel(),
            (np.repeat(ids, 4, axis=1).ravel(), np.tile(ids, (1, 4)).ravel()),
        ),
        shape=(z.size,) * 2,
    ).tocsc()
    rhs = np.bincount(ids.ravel(), (np.array(b) @ np.stack([X, Y, C])).ravel())
    active = z.ravel()[1:] if dual else z[1:-1, 1:-1].ravel()
    out = np.zeros(z.size)
    out[active] = spsolve(A[active, :][:, active], rhs[active])
    return out.reshape(z.shape)


def evaluate(N, rows, z, dual):
    if not dual:
        need(not any(np.any(u) for u in (z[0], z[-1], z[:, 0], z[:, -1])), "trace")
    need(np.all(np.isfinite(z)), "finite")
    total = R(0)
    U = [[R(float(t)) for t in row] for row in z]
    for i, (H, F) in enumerate(rows):
        for j, (fx, fy, fc) in enumerate(F):
            a, b = U[i][j : j + 2]
            c, d = U[i + 1][j : j + 2]
            x = N * (c + d - a - b) / 2
            y = 3 * N * (b + d - a - c) / (2 * pi)
            k = d + a - b - c
            total += (
                H[0] * x * x
                + H[1] * x * y
                + H[2] * y * y
                + H[3] * k * k
                - 2 * (x * fx + y * fy + k * fc)
            )
    return total


def solve(N, path, amp, BG):
    out = []
    for dual in (True, False):
        rows, constant = coeffs(N, path, amp, dual, BG)
        z = proposal(N, rows, dual)
        val = constant + evaluate(N, rows, z, dual)
        out.append(-val if dual else val)
    need(out[0] < out[1], "order")
    print(N, path, amp, *(x.str(9) for x in out), flush=True)
    return out


if __name__ == "__main__":
    N = 48
    BG = background(N)
    print("remote gradient integrals", BG[1].str(12), BG[2].str(12))
    need(BG[2] < R(".251"), "remote trial")
    paths = [[1, -1], [1, -1, 1, -1], [1, 1, 1, -1, -1, -1, -1, 1]]
    for i, path in enumerate(paths):
        for a in (0, 1):
            lo, hi = solve(N, path, a, BG)
            if i == 0:
                if a == 0:
                    need(R(".09563") < lo and hi < R(".09579"), "quadratic")
                else:
                    need(R(".09062") < lo and hi < R(".09100"), "single")
            elif i == 1 and a == 1:
                need(R(".05091") < lo and hi < R(".05161"), "double")
            elif i == 2 and a == 1:
                need(R(".07462") < lo and hi < R(".07511"), "late turn")
    rows, _ = coeffs(N, paths[0], 1, False, BG)
    z = np.zeros((3 * N + 1, 6 * N + 1))
    z[0, 1] = 0.01
    try:
        evaluate(N, rows, z, False)
    except ValueError as err:
        print("rejected boundary error", err)
    else:
        raise ValueError("bad trace accepted")
    try:
        coeffs(N, [1, 1, -1], 1, True, BG)
    except ValueError as err:
        print("rejected open path", err)
    else:
        raise ValueError("bad path accepted")
