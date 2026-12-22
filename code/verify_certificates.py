"""Check data/certificates.json in exact rational arithmetic.  Standard library only.
Run from the repository root:  python code/verify_certificates.py

A_i = B_i - a I with B_i = [[0,b_i],[c_i,0]], for the two pairs in PAIRS.  With D = diag(T,1), D B_i D^-1 = [[0,T b_i],[c_i/T,0]].
For phi = 2 theta the direction moves by phi' = w_i + 2 u_i cos(phi) and log|x| grows at rate u_i sin(phi), where
w_i = c_i/T - T b_i and u_i = (c_i/T + T b_i)/2.  For trigonometric polynomials f_0, f_1 put
    g_i = u_i sin(phi) + (w_i + 2 u_i cos(phi)) f_i' + r (f_{1-i} - f_i).
Then min g <= lambda(r) + a <= max g.
"""
import json
from fractions import Fraction as Q

DIGITS = 12
# name: (a, [(b_0, c_0), (b_1, c_1)])
PAIRS = {'two rotations': (Q(9, 20), [(Q(-1), Q(1)), (Q(19, 20), Q(-25))]),
         'one rotation': (Q(2), [(Q(1), Q(1)), (Q(-19, 20), Q(400))])}


def residual(B, r, T, f):
    """Fourier coefficients (constant, cos k phi, sin k phi) of g_0 and g_1."""
    out = []
    for i in (0, 1):
        b, c = B[i][0] * T, B[i][1] / T
        w, u = c - b, (b + c) / 2
        K = len(f[i]['c'])
        C = [[Q(0)] * (K + 3) for _ in (0, 1)]; S = [[Q(0)] * (K + 3) for _ in (0, 1)]
        for j in (0, 1):
            C[j][0] = Q(f[j]['c0'])
            for k in range(1, K + 1): C[j][k], S[j][k] = Q(f[j]['c'][k - 1]), Q(f[j]['s'][k - 1])
        gc = [r * (C[1 - i][k] - C[i][k]) for k in range(K + 2)]
        gs = [r * (S[1 - i][k] - S[i][k]) for k in range(K + 2)]
        gs[1] += u
        for k in range(1, K + 1):
            # f' has cos coefficient k s_k and sin coefficient -k c_k
            dc, ds = k * S[i][k], -k * C[i][k]
            gc[k] += w * dc; gs[k] += w * ds
            # 2 cos(phi) cos(k phi) = cos((k+1)phi) + cos((k-1)phi),  2 cos(phi) sin(k phi) = sin((k+1)phi) + sin((k-1)phi)
            gc[k + 1] += u * dc; gc[k - 1] += u * dc
            gs[k + 1] += u * ds
            if k > 1: gs[k - 1] += u * ds
        out.append((gc, gs))
    return out


def bounds(B, r, T, f):
    ans = []
    for gc, gs in residual(B, r, T, f):
        rad = sum(map(abs, gc[1:])) + sum(map(abs, gs[1:]))
        ans.append((gc[0] - rad, gc[0] + rad))
    return ans


if __name__ == '__main__':
    good = True
    for e in json.load(open('data/certificates.json')):
        LEVEL, B = PAIRS[e['pair']]; r, b = Q(e['r']), bounds(B, Q(e['r']), Q(e['T']), e['f'])
        lo, hi = min(x[0] for x in b) - LEVEL, max(x[1] for x in b) - LEVEL
        # the sign persists for |rate - r| <= h, because g_i changes by (rate - r)(f_{1-i} - f_i)
        f = e['f']; gap = abs(Q(f[1]['c0']) - Q(f[0]['c0'])) + sum(abs(Q(x) - Q(y)) for z in 'cs' for x, y in zip(f[0][z], f[1][z]))
        ok = hi < 0 if e['sign'] < 0 else lo > 0
        h = (-hi if e['sign'] < 0 else lo) / gap
        good &= ok
        print(e['pair'] + ': r = %s, degree %d, T = %s: %.6f <= lambda <= %.6f, sign %s %s, same sign for |rate - r| < %.4g'
              % (e['r'], e['K'], e['T'], lo, hi, 'negative' if e['sign'] < 0 else 'positive', 'proved' if ok else 'NOT PROVED', h))
        for i in (0, 1): print('    state %d: %.9f  %.9f' % (i, b[i][0] - LEVEL, b[i][1] - LEVEL))
    print('all signs proved' if good else 'FAILED'); raise SystemExit(0 if good else 1)
