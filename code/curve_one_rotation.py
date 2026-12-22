"""The exponent of the pair A_0 = [[-2,1],[1,-2]], A_1 = [[-2,-19/20],[400,-2]] at 101 rates, its zeros and its extrema
(floating point, needs numpy).  Writes data/curve_one_rotation.csv.  Run from the repository root."""
import math
import numpy as np
from exponent import G

T = (400 / .95) ** .25


def lam(r, N=700):
    return float(G((0., T, 1 / T), (0., -.95 * T, 400 / T), float(r), N=N)) - 2


def zero(a, b):
    s = lam(a) > 0
    for _ in range(40):
        m = math.sqrt(a * b); a, b = (m, b) if (lam(m) > 0) == s else (a, m)
    return a


def extremum(a, b, sign):
    for _ in range(60):
        x, y = a * (b / a) ** .382, a * (b / a) ** .618; a, b = (a, y) if sign * lam(x) > sign * lam(y) else (x, b)
    return a, lam(a)


if __name__ == '__main__':
    rates = np.logspace(0, 5, 101); v = np.array([lam(r, 1000) for r in rates]); w = np.array([lam(r, 2000) for r in rates])
    with open('data/curve_one_rotation.csv', 'w', newline='') as f:
        f.write('r,lambda_1000_modes,lambda_2000_modes' + chr(10)); f.writelines('%.10g,%.10f,%.10f' % z + chr(10) for z in zip(rates, v, w))
    print('largest difference between 1000 and 2000 modes: %.2g' % abs(v - w).max())
    print('monotone pieces on the grid:', 1 + int((np.diff(np.sign(np.diff(w))) != 0).sum()))
    print('zeros: %.4g %.4g %.5g' % (zero(1, 20), zero(20, 800), zero(800, 1e5)))
    print('maximum: r = %.4g, %.5f' % extremum(3, 100, 1)); print('minimum: r = %.4g, %.5f' % extremum(60, 8000, -1))
