"""Simulate X' = A_I X itself, with matrix exponentials over exponential holding times: no angle and no Fourier series.
Prints the mean of eight runs and its standard error.  Needs numpy."""
import math
import numpy as np


def flow(d, t):
    """exp(tB) = C + S B for a trace-free B with -det B = d, without the factor exp(sqrt(d) t) when d > 0 (its log is L)."""
    if d < 0:
        w = math.sqrt(-d); return np.cos(w * t), np.sin(w * t) / w, 0.
    w = math.sqrt(d); e = np.exp(-2 * w * t); return (1 + e) / 2, (1 - e) / (2 * w), w * t.sum()


def run(a, B, r, n, rng):
    x, y, lg, total = 1., .3, 0., 0.; (b0, c0), (b1, c1) = B
    for _ in range(max(1, n // 100000)):
        m = min(n, 100000); t = rng.exponential(1 / r, (2, m)); total += t.sum()
        C0, S0, L0 = flow(b0 * c0, t[0]); C1, S1, L1 = flow(b1 * c1, t[1]); lg += L0 + L1
        for p, q, u, v in zip(C0.tolist(), S0.tolist(), C1.tolist(), S1.tolist()):
            x, y = p * x + q * b0 * y, q * c0 * x + p * y
            x, y = u * x + v * b1 * y, v * c1 * x + u * y
            h = math.hypot(x, y); lg += math.log(h); x /= h; y /= h
    return lg / total - a


if __name__ == '__main__':
    rng = np.random.default_rng(11)
    for name, a, B, rates in (('two rotations', .45, ((-1., 1.), (.95, -25.)), ((.1, 20000), (8, 400000), (200, 1000000), (2000, 2500000))),
                              ('one rotation', 2., ((1., 1.), (-.95, 400.)), ((1, 100000), (20, 400000), (800, 1000000)))):
        for r, n in rates:
            v = [run(a, B, r, n, rng) for _ in range(8)]
            print(name + ', r = %g: %.4f +- %.4f' % (r, np.mean(v), np.std(v, ddof=1) / 8 ** .5), flush=True)
