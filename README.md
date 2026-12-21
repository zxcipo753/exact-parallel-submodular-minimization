# Exact Parallel Submodular Function Minimization

**Qian Peng and Peiwei Wu** · December 21, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py)

How many times must an algorithm wait for answers if it can evaluate many sets at once? We study an integer submodular function on $n$ elements with values in $[-M,M]$, where $M\ge 1$ is supplied. Every query specifies a subset and receives its exact value. The entire batch is fixed before any reply in that round.

## Results

Both randomized algorithms recover a minimizing set, its value and a description of **all minimizers** by fixed coordinates and implications, with probability at least $0.99$. Their batch sizes are independent of $M$. Write $D=n+2$, $L=\log D$ and $s=\min\{D^2,3+\lceil\log_D(2M)\rceil\}$.

| Result | Adaptive rounds | Queries per round | Local computation |
| --- | --- | --- | --- |
| Theorem 1 | $O(\sqrt n\,(2n)^{1/k} L^{50}s)$ | $D^{O(k)}$ | Finite nonuniform advice and unrestricted local work |
| Theorem 2 | $O(n^{2/3}L^4s)$ | $D^{O(1)}$ | Uniform bit time polynomial in $n$ and $\log(2M)$ |

In Theorem 1, $1\le k\le\lceil\log(2n)\rceil$ is an integer. For any fixed $\eta>0$, a fixed choice of $k$ gives $\widetilde O_\eta(n^{1/2+\eta}\log(2M))$ rounds at polynomial width. The largest allowed $k$ gives quasipolynomial width. Theorem 2 gives $\widetilde O(n^{2/3}\log(2M))$ rounds. The tildes hide powers of $L$ only. The polynomial exponents in the local implementation are large.

For each fixed $c>0$, Theorem 1 gives sublinear rounds for $\log(2+M)\le n^{1/2-c}$ with $1/k<c$, and Theorem 2 does so for $\log(2+M)\le n^{1/3-c}$. In particular, both cover polynomial ranges. This answers the first question in [Chakrabarty, Graur, Jiang and Sidford, NeurIPS 2023, Section 4](https://arxiv.org/pdf/2309.04643#page=14).

**Theorem 3** considers fixed $a\ge1$, width at most $n^a$ and sufficiently large $n$. Even distinguishing minimum zero from minimum one with success probability at least $2/3$ requires

$$
\Omega_a\!\left(\frac{n^{1/3}\min\{B,n\}^{2/3}}{\log n}\right)
\qquad\text{for } B=\log_2 M\ge\log_2(16(n+1)^2).
$$

The lower bound reaches $\Omega_a(n/\log n)$ at $M=2^{\Theta_a(n)}$. The construction interpolates between polynomial and single-exponential ranges. Its one-block case requires $M\ge16(n+1)^2$. The optimal round exponent at polynomial range remains open.

## Reading the proofs

Section 2 shows how approximate solutions with two prescribed membership bits generate a smaller ring that retains every minimizer. Sections 3 and 4 supply the common Gaussian estimates. Section 5 proves Theorem 2 independently of the prediction argument in Sections 6–9 for Theorem 1. Section 10 proves Theorem 3 independently of both upper bounds.

The Gaussian argument builds on Peng and Wu, [Sublinear-Round High-Accuracy Parallel Convex Optimization via Shrinking Gaussian Frames](https://doi.org/10.5281/zenodo.25423143). The proofs needed here are included in the paper. Directly choosing accuracy $1/(2M)$ in the companion bound would make its width depend on $M$.

## Reproducing the checks

From the directory containing the source, use Tectonic to compile the paper and Python 3.8 or later to run the standalone verifier.

```sh
tectonic -X compile main.tex
python3 -I -B -W error verify.py
```

The verifier uses the Python standard library, a default seed of `144792` and a 60-second budget. A successful run ends with `PASS finite falsification only`. The timed search counts vary with machine speed. Use `--seconds 3` for a short run or `--seed` to change the seed.

The discrete tests enumerate all 168 normalized submodular tables on three elements with entries in $\{-1,0,1\}$ and use exhaustive small-instance searches for the pinned calls. Further tests cover selected Gaussian and matrix identities, rounding, block inequalities and transcript agreement under the balance condition. Appendix A explains the scope. Neither full optimizer is implemented in the script. The proofs of the asymptotic guarantees are analytic.
