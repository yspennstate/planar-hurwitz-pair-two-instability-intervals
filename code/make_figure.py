"""Write paper/curve.tikz from data/curve.csv, and print the rows of Table 1 from data/certificates.json.
Run from the repository root."""
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_certificates import PAIRS, Q, bounds

pts = [(float(a['r']), float(a['lambda'])) for a in csv.DictReader(open('data/curve.csv'))]
LOW = -.19


def X(r): return 1.95 * (math.log10(r) + 1.5)
def Y(v): return 24 * v


o = [r'\begin{tikzpicture}[font=\footnotesize]',
     r'\draw[->] (0,0)--(13.2,0) node[right] {$r$};',
     r'\draw (0,%.3f)--(0,%.3f) node[above] {$\lambda(r)$};' % (Y(LOW), Y(.12))]
for v in ('-0.15', '-0.10', '-0.05', '0', '0.05', '0.10'):
    y = Y(float(v))
    o.append(r'\draw (-.07,%.3f)--(.07,%.3f); \node[left] at (-.07,%.3f) {$%s$};' % (y, y, y, v))
for e in range(-1, 6):
    x = X(10.0 ** e)
    o.append(r'\draw (%.3f,-.07)--(%.3f,.07); \node[below] at (%.3f,%.3f) {$10^{%d}$};' % (x, x, x, Y(LOW), e))
lim = Y(math.sqrt(.3) - .45)
o.append(r'\draw[dashed] (6.8,%.3f)--(12.9,%.3f);' % (lim, lim))
o.append(r'\draw[thick] plot coordinates {%s};' % ' '.join('(%.3f,%.3f)' % (X(r), Y(v)) for r, v in pts if v > LOW))
for r, v in ((8, .5221158152), (200, .3880215266), (2000, .5113827035)):
    o.append(r'\fill (%.3f,%.3f) circle (1.8pt);' % (X(r), Y(v - .45)))
o.append(r'\end{tikzpicture}')
open('paper/curve.tikz', 'w', newline='\n').write('\n'.join(o) + '\n')

for e in json.load(open('data/certificates.json')):
    LEVEL, B = PAIRS[e["pair"]]; b = bounds(B, Q(e['r']), Q(e['T']), e['f'])
    v = []
    for lo, hi in b:
        v += [Q(math.floor((lo - LEVEL) * 10**6), 10**6), Q(math.ceil((hi - LEVEL) * 10**6), 10**6)]
    print('$%s$&$%d$&$%s$&%s' % (e['r'], e['K'], e['T'], '&'.join('$%.6f$' % float(x) for x in v)) + r'\\')
