"""Shape of r -> G(r) for many pairs of trace-free matrices (floating point, needs numpy).
Two rotations: B_0 = [[0,-1],[1,0]] with B_1 = [[0,b],[-c,0]] (opposite senses) or B_1 = [[0,-b],[c,0]] (same sense);
I jumps 0->1 at rate r*q and 1->0 at rate r/q.  One rotation: B_0 = [[0,1],[1,0]], B_1 = [[0,-b],[c,0]]; I jumps
0->1 at rate r*q and 1->0 at rate r.  Exchanging the coordinates exchanges b and c, so b <= c.  Run from the repository root:  python code/scan.py

The dip of a curve is the largest d such that, for some rates r1 < r < r2, G(r) + d <= min(G(r1), G(r2)); the limit at fast rates
counts as a value at the right end.  With a floor h the curve is replaced by max(G, h), so that a positive dip
means that some level above h is passed upwards, downwards and upwards again.
"""
import numpy as np
from exponent import G

RATES = np.logspace(-1.5, 3, 46)


def curves(sign, b, c, q, N):
    """G at the rates RATES*max(1, sqrt(bc)) and the limit at fast rates."""
    t = np.sqrt(np.sqrt(c / b)); f = lambda x: x[:, None]; z = 0 * f(b)
    scale = np.maximum(1, np.sqrt(b * c))[:, None]
    g = G((z, -f(t), 1 / f(t)), (z, sign * f(b * t), -sign * f(c / t)), RATES * scale, f(q), 1 / f(q), N=N)
    p0 = 1 / (1 + q * q); p1 = 1 - p0
    return g, np.sqrt(np.maximum((-p0 + p1 * sign * b) * (p0 - p1 * sign * c), 0))


def dip(g, limit, floor=None):
    """Largest dip and the smaller of its two neighbouring maxima."""
    h = np.concatenate([g, limit[:, None]], 1)
    if floor is not None: h = np.maximum(h, floor[:, None])
    left = np.maximum.accumulate(h, 1); right = np.maximum.accumulate(h[:, ::-1], 1)[:, ::-1]
    top = np.minimum(left, right); d = top - h; k = d.argmax(1); j = np.arange(len(h))
    return d[j, k], top[j, k]


def scan(sign, b, c, q, use_floor, tol=1e-3):
    """Relative dips above tol with 150 modes that are still there with 600 modes."""
    out = []
    for s in np.array_split(np.arange(len(b)), max(1, len(b) // 400)):
        for N in (150, 600):
            if not len(s): break
            g, lim = curves(sign, b[s], c[s], q[s], N); d, top = dip(g, lim, lim if use_floor else None)
            rel = d / np.maximum(top, 1e-300); s, rel = s[rel > tol], rel[rel > tol]
        out += list(zip(rel, s))
    return sorted(out, reverse=True)


if __name__ == '__main__':
    v = np.logspace(-2.5, 2.5, 30); q = np.logspace(-1.5, 1.5, 21)
    b, c, q = [x.ravel() for x in np.meshgrid(v, v, q, indexing='ij')]; m = b <= c * (1 + 1e-12); b, c, q = b[m], c[m], q[m]
    for name, sign in (('opposite senses', 1), ('same sense', -1)):
        hit = scan(sign, b, c, q, False)
        print('grid,', name + ':', len(b), 'triples,', len(hit), 'with a dip', flush=True)
        for rel, i in hit[:3]: print('   relative dip %.4f at b=%.4g c=%.4g q0/q1=%.4g' % (rel, b[i], c[i], q[i] ** 2))
    rng = np.random.default_rng(5); n = 1000
    b, c, q = np.exp(rng.uniform(-4, 4, n)), np.exp(rng.uniform(-4, 4, n)), np.exp(rng.uniform(-2, 2, n))
    hit = scan(1, b, c, q, True); lim = curves(1, b, c, q, 2)[1]
    print('random, opposite senses:', n, 'triples,', int((lim > 0).sum()), 'with a positive limit;', len(hit), 'with a dip below a level above the limit', flush=True)
