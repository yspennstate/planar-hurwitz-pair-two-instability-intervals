# Two instability intervals for a switched pair of planar Hurwitz matrices

Zenodo: [doi:10.5281/zenodo.25565723](https://doi.org/10.5281/zenodo.25565723) (all versions).

Yitzchak Shmalo

Let I be a Markov process that jumps between 0 and 1 at rate r, and let X' = A_I X in the plane. F. Malrieu
([Some simple but challenging Markov processes](https://arxiv.org/abs/1412.7516), Open question 3) asked whether the
matrices A_0, A_1 can be chosen so that the set of unstable jump rates is a union of several intervals. The paper gives two
pairs of Hurwitz matrices for which it has at least two components.

- For A_0 = [[-9/20, -1], [1, -9/20]] and A_1 = [[-9/20, 19/20], [-25, -9/20]] the top Lyapunov exponent is negative at r = 1/10,
  positive at r = 8, negative at r = 200, and positive at r = 2000 and for all large r.
- For A_0 = [[-2, 1], [1, -2]] and A_1 = [[-2, -19/20], [400, -2]] it is negative at r = 1, positive at r = 20, negative at r = 800,
  and positive for all large r.
- If the trace-free parts B_0, B_1 of the two matrices have real nonzero eigenvalues ±ρ_0, ±ρ_1 and tr(B_0 B_1) ≥ -2ρ_0ρ_1, the set of
  unstable rates is empty or a half-line.

The paper is `paper/main.pdf`, with source `paper/main.tex`.

## Checking the signs

The seven signs are proved with trigonometric polynomials whose coefficients are in `data/certificates.json`. The check uses exact
rational arithmetic and only the Python standard library:

    python code/verify_certificates.py

It prints the bounds of Table 1 and ends with `all signs proved`.

## Other programs

Run them from the root of the repository. They need `numpy`, except `make_figure.py`.

| Program | Purpose |
|---|---|
| `code/build_certificates.py` | finds the certificates in floating point |
| `code/exponent.py` | the exponent from a recursion for Fourier coefficients |
| `code/curve.py`, `code/curve_one_rotation.py` | the curves of Section 5, written to `data/` |
| `code/check_direct.py` | simulation with matrix exponentials (Table 2) |
| `code/scan.py` | the shape of the curve for many pairs (Section 5 and open problem 2) |
| `code/make_figure.py` | Figure 1 and the rows of Table 1 |

Section 5 of the paper is numerical. The theorems do not depend on it.
