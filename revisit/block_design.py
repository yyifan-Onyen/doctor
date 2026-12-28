"""Greedy log determinant on single inputs and two-input blocks.

The first argument is a public Gram matrix. A block j has rows B_j, scaled
by sqrt(width) so duplicate exposures do not raise the acquisition weight.
The objective is log det(I + sum_j B_j^T B_j / width). The algorithm
receives no annotations, component labels, source types or model outcomes.
"""

import math
from itertools import combinations

import numpy as np


def select(gram, blocks, limit):
    ind = np.asarray(blocks, dtype=int)
    n, width = ind.shape
    assert 0 < limit <= n and width in (1, 2)
    assert ind.min() >= 0 and ind.max() < len(gram)
    assert len(set(ind.ravel())) == n*width
    k = gram[np.ix_(ind.ravel(), ind.ravel())] / width
    assert np.allclose(k, k.T) and np.all(np.isfinite(k))
    residual = k.copy()
    used, gains = [], []
    for _ in range(limit):
        # Gain is the log determinant of I plus a 1x1 or 2x2 residual block.
        values = residual.diagonal().reshape(n, width)
        if width == 1:
            det = 1 + values[:, 0]
        else:
            cross = residual.diagonal(1)[::2]
            det = (1+values[:, 0])*(1+values[:, 1])-cross*cross
        assert np.min(det) >= 1-1.e-8
        det[used] = -np.inf
        j = int(np.argmax(det))
        gains.append(float(np.log(det[j])))
        used.append(j)
        block = slice(width*j, width*j+width)
        u = residual[block, :]
        lower = np.linalg.cholesky(np.eye(width) + u[:, block])
        # Solve the tiny triangular system explicitly to avoid thread overhead.
        v = np.empty_like(u)
        v[0] = u[0] / lower[0, 0]
        if width == 2:
            v[1] = (u[1]-lower[1, 0]*v[0])/lower[1, 1]
        residual -= v.T @ v
    flat = [width*j+h for j in used for h in range(width)]
    sign, value = np.linalg.slogdet(np.eye(len(flat))+k[np.ix_(flat, flat)])
    assert sign == 1 and abs(math.fsum(gains)-value) < 1.e-7
    assert len(set(used)) == limit
    assert all(a+1.e-9 >= b for a, b in zip(gains, gains[1:]))
    return used, gains


def utility(rows, ids):
    total = np.eye(rows.shape[2])
    for i in ids:
        total += rows[i].T @ rows[i] / rows.shape[1]
    return np.linalg.slogdet(total)[1]


def check():
    count = 0
    rng = np.random.default_rng(403)
    for width in (1, 2):
        for n in range(3, 9):
            for _ in range(12):
                x = rng.standard_normal((n, width, 6))
                flat = x.reshape(-1, 6)
                groups = np.arange(n*width).reshape(n, width)
                order, gains = select(flat @ flat.T, groups, n)
                for t in range(1, n+1):
                    seen = order[:t-1]
                    best = max(utility(x, seen+[i]) for i in range(n) if i not in seen)
                    assert abs(sum(gains[:t])-best) < 1.e-8
                    optimum = max(utility(x, c) for c in combinations(range(n), t))
                    assert best+1.e-8 >= (1-(1-1/t)**t)*optimum
                    count += 1
                signs = rng.choice([-1., 1.], size=(len(flat), 1))
                flip, check_values = select((flat*signs) @ (flat*signs).T, groups, n)
                assert flip == order and np.allclose(gains, check_values)
    print("Checked every greedy set against direct enumeration", count, flush=True)


if __name__ == "__main__":
    check()
