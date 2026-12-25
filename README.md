# Exact Parallel Submodular Function Minimization

Qian Peng and Peiwei Wu  
First posted December 21, 2026. Expanded December 25, 2026.  
[Paper](main.pdf) · [Source](main.tex) · [Code repository](https://github.com/zxcipo753/exact-parallel-submodular-minimization) · [December 22 archive](https://doi.org/10.5281/zenodo.25625270)

The paper studies batches of exact subset evaluations. All sets in one batch must be chosen before any of its answers are known. Local computation between batches is charged separately.

## Results

- Theorem 1 gives a uniform randomized algorithm for integer submodular functions bounded in absolute value by a binary integer $M$. With $D=n+2$ and $s=\min\{D^2,3+\lceil\log_D(2M)\rceil\}$ it recovers all minimizers with probability at least $0.99$ in $O(\sqrt n\,s\log^{13/4} D)$ rounds. Every execution takes polynomially many queries in $n$ and polynomial bit time in $n$ and $\log(2M)$. The degrees are large.
- Theorem 2 gives two range-dependent lower bounds for distinguishing minimum zero from minimum one. At width $n^a$ for fixed $a\ge1$, the required rounds reach $\Omega_a(n/\log n)$ already at $\log_2 M=\Theta_a(n/\log n)$. At $M=n$ the lower and upper exponents are $1/3$ and $1/2$.
- For real submodular functions determined by counts in $p$ unknown parts, Theorem 3 finds a minimizer in $O(p^7)$ rounds. The total query cost is $O(p^9+n^2p^2)$ deterministically and $O(p^9+np^2\log(p+1))$ with success probability at least $0.99$. Neither algorithm needs the part count or a lower bound on part sizes. The randomized query bound is for one minimizer. Recovering the whole family by parallel constraints uses additional queries.
- Section 3 gives matching recovery algorithms for the constructed instances. Theorem 4 bounds what the two nested chains can conceal when replies can be simulated from a bounded prefix under the stated fixed-tail assumptions. It does not bound general submodular minimization.

## Reading and checking the proofs

The source is self-contained. Run `tectonic main.tex` to build the PDF. Appendix A includes the continuous argument and finite arithmetic for Theorem 1. The related [shrinking Gaussian frames paper](https://doi.org/10.5281/zenodo.25499982) gives the arithmetic-model comparison.

Run `python3 verify.py` with Python 3.8 or later. The script uses the standard library, fixed seeds and no external data. A successful run ends with `PASS`. Section 6 describes the scope. In particular, enumeration supplies approximate points in the discrete tests. On small quotients the script enumerates exact dual certificates independently of Schrijver's implementation. The script checks the representative assignments against exhaustive minima and checks the moment identities and first-position move by direct enumeration. The numerical tests neither implement the full asymptotic algorithm nor certify the general probability bounds.

The [Lean 4 archive](ExactParallelSFMLean_4K.tar.gz) accompanies the December 22 range results. In `ExactParallelSFMLean/SpecGate.lean`, `headline_theorem2` proves both rates, including the public shift and the extra round for search. `headline_theorem2_decision` states the nonnegative decision bounds directly for probability spaces with measurable success events. Choices of absolute packing constants differ from the paper.

For Theorem 1 the archive proves selected ring, rounding and analytic lemmas. `headline_section2_prefix_decoding` requires a point with a specified objective gap. The full pinned quotient construction, phase cap, continuous optimizer, success guarantee and bit complexity are proved in the paper. The recovery algorithms and Theorems 3 and 4 are also analytic. The earlier archive does not contain these additional results.
