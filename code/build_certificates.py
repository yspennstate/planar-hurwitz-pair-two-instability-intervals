"""Propose the test functions: solve the truncated Poisson equation in floating point, for several scalings T, and keep
the smallest degree K whose exact bounds have the required sign.  Writes data/certificates.json."""
import json
from fractions import Fraction as Q
import numpy as np
from verify_certificates import bounds, PAIRS, DIGITS


def propose(pair, r, K, T):
    B = [(float(b) * T, float(c) / T) for b, c in pair]
    w = [c - b for b, c in B]; u = [(c + b) / 2 for b, c in B]
    A = np.zeros((2 * K, 2 * K), complex); y = np.zeros(2 * K, complex)
    for i in (0, 1):
        for k in range(1, K + 1):
            j = 2 * (k - 1) + i
            A[j, j] += 1j * k * w[i] - r
            A[j, 2 * (k - 1) + 1 - i] += r
            if k > 1: A[j, j - 2] += 1j * u[i] * (k - 1)
            if k < K: A[j, j + 2] += 1j * u[i] * (k + 1)
        y[i] = 0.5j * u[i]
    s = np.linalg.solve(A, y)
    m = [-2 * u[i] * s[i].imag for i in (0, 1)]
    d = (m[1] - m[0]) / (2 * r)
    dec = lambda x: ('%.*f' % (DIGITS, x))
    # f_i = c0 + sum c_k cos(k phi) + s_k sin(k phi), p_k = (c_k - i s_k)/2
    return [dict(c0=dec(0 if i == 0 else d), c=[dec(2 * s[2 * k + i].real) for k in range(K)],
                 s=[dec(-2 * s[2 * k + i].imag) for k in range(K)]) for i in (0, 1)]


GOALS = [('two rotations', r, s, ('1', '3/2', '2', '9/4', '5/2', '3', '4', '5')) for r, s in (('1/10', -1), ('8', 1), ('200', -1), ('2000', 1))]
GOALS += [('one rotation', r, s, ('5', '10', '17')) for r, s in (('1', -1), ('20', 1), ('800', -1))]

if __name__ == '__main__':
    out = []
    for name, r, want, scales in GOALS:
        level, B = PAIRS[name]; best = None
        for T in scales:
            for K in list(range(1, 40)) + list(range(40, 200, 4)):
                if best and K >= best[0]: break
                f = propose(B, float(Q(r)), K, float(Q(T))); b = bounds(B, Q(r), Q(T), f)
                lo = min(x[0] for x in b); hi = max(x[1] for x in b)
                if (hi < level) if want < 0 else (lo > level): best = (K, T, f, float(lo - level), float(hi - level)); break
        K, T, f, lo, hi = best
        print(name, 'r', r, 'K', K, 'T', T, 'bounds for lambda: %.6f %.6f' % (lo, hi), flush=True)
        out.append(dict(pair=name, r=r, T=T, K=K, sign=want, f=f))
    json.dump(out, open('data/certificates.json', 'w'), indent=1)
