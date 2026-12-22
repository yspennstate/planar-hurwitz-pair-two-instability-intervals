import numpy as np, json
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exponent import G
b, c, t = .95, 25., (25/.95)**.25
g = lambda r, N=400: G((0,-t,1/t),(0,b*t,-c/t),np.atleast_1d(np.asarray(r,float)),N=N)
r = np.logspace(-1.5, 5, 131)
a, b2 = g(r, 500), g(r, 1000); print('max change 500 -> 1000 modes', np.nanmax(abs(a-b2)), 'nan', np.isnan(b2).sum())
np.savetxt('data/curve.csv', np.c_[r, b2-.45], delimiter=',', header='r,lambda', comments='', fmt='%.10g')
def bis(lo, hi, f):
    s = np.sign(f(lo))
    for _ in range(45):
        m = (lo*hi)**.5
        if np.sign(f(m)) == s: lo = m
        else: hi = m
    return (lo*hi)**.5
f = lambda x: g(x, 500)[0]-.45
print('zeros', [bis(*z, f) for z in ((1,8),(8,200),(200,2000))])
d = lambda x: f(x*1.0005)-f(x/1.0005)
for z in ((4,15),(100,500)):
    x = bis(*z, d); print('extremum', x, f(x))
print('sign changes on grid', np.where(np.diff(np.sign(b2-.45)))[0].size, 'monotone pieces', np.where(np.diff(np.sign(np.diff(b2))))[0].size+1, 'last', b2[-1]-.45, 'limit', .3**.5-.45)
