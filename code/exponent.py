"""Lyapunov exponent of x' = B_{I_t} x, B_0, B_1 trace-free 2x2, I jumping 0->1 at rate r*l0, 1->0 at rate r*l1.
Fourier modes of the angle phi = 2 theta satisfy a block three-term recursion; solved by a backward 2x2
matrix continued fraction, vectorised over parameters.
B = [[a, b], [c, -a]]:  phi' = (c-b) + (c+b) cos phi - 2 a sin phi,  d log|x|/dt = a cos phi + (b+c)/2 sin phi.
"""
import numpy as np


def G(B0, B1, r, l0=1.0, l1=1.0, N=600):
    """B0, B1: tuples (a,b,c) of broadcastable arrays."""
    a0, b0, c0 = B0
    a1, b1, c1 = B1
    arrs = np.broadcast_arrays(*[np.asarray(z, float) for z in (a0, b0, c0, a1, b1, c1, r, l0, l1)])
    a0, b0, c0, a1, b1, c1, r, l0, l1 = arrs
    w0, w1 = c0 - b0, c1 - b1                      # mean of phi'
    u0, u1 = (c0 + b0) / 2 + 1j * a0, (c1 + b1) / 2 + 1j * a1   # coefficient of e^{i phi}
    q0, q1 = r * l0, r * l1
    # mode k: -ik( w P_k + u P_{k-1} + conj(u) P_{k+1} ) + Q^T P_k = 0  (P_k a 2-vector)
    R = np.zeros(a0.shape + (2, 2), complex)
    for k in range(N, 0, -1):
        # M = D_k + U_k R_{k+1}
        m00 = -1j * k * (w0 + np.conj(u0) * R[..., 0, 0]) - q0
        m01 = -1j * k * np.conj(u0) * R[..., 0, 1] + q1
        m10 = -1j * k * np.conj(u1) * R[..., 1, 0] + q0
        m11 = -1j * k * (w1 + np.conj(u1) * R[..., 1, 1]) - q1
        det = m00 * m11 - m01 * m10
        e0, e1 = 1j * k * u0 / det, 1j * k * u1 / det      # -L_k = ik diag(u)
        R = np.stack([np.stack([m11 * e0, -m01 * e1], -1), np.stack([-m10 * e0, m00 * e1], -1)], -2)
    p0, p1 = l1 / (l0 + l1), l0 / (l0 + l1)
    P0 = R[..., 0, 0] * p0 + R[..., 0, 1] * p1
    P1 = R[..., 1, 0] * p0 + R[..., 1, 1] * p1
    return a0 * P0.real - (b0 + c0) / 2 * P0.imag + a1 * P1.real - (b1 + c1) / 2 * P1.imag


def rho(B):
    a, b, c = B
    return np.sqrt(np.maximum(np.asarray(a) ** 2 + np.asarray(b) * np.asarray(c), 0))


def monte(B0, B1, r, l0=1.0, l1=1.0, n=20000, seed=1):
    rng = np.random.default_rng(seed)
    from math import cos, cosh, sin, sinh, sqrt, hypot, log, exp
    x, y, L, T = 1.0, 0.3, 0.0, 0.0
    for j in range(2 * n):
        a, b, c = (B0, B1)[j % 2]
        t = rng.exponential(1 / (r * (l0, l1)[j % 2]))
        d = a * a + b * c
        if d > 0:
            s = sqrt(d); w = exp(-2 * s * t); C, S = (1 + w) / 2, (1 - w) / (2 * s); L += s * t
        elif d < 0:
            s = sqrt(-d); C, S = cos(s * t), sin(s * t) / s
        else:
            C, S = 1.0, t
        x, y = (C + S * a) * x + S * b * y, S * c * x + (C - S * a) * y
        h = hypot(x, y); L += log(h); x /= h; y /= h; T += t
    return L / T


if __name__ == '__main__':
    for B0, B1, r, l in [((0, -1, 1), (0, .5, -2), .7, (1, 1)), ((0, -1, 1), (0, 3, 1), 1.3, (1, 2)), ((1, 0, 0), (.3, 1, -1), .8, (1, 1)), ((0, -1, 1), (0, -.2, 4), 2., (3, 1))]:
        print(B0, B1, r, l, 'fourier %.5f %.5f' % (G(B0, B1, r, *l, N=400), G(B0, B1, r, *l, N=1600)), 'monte %.4f %.4f' % (monte(B0, B1, r, *l, n=60000), monte(B0, B1, r, *l, n=60000, seed=2)))
