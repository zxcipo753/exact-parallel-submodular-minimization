# Exact Parallel Submodular Function Minimization

**Qian Peng and Peiwei Wu** · December 22, 2026\
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)  
[Concept DOI 10.5281/zenodo.25476887](https://doi.org/10.5281/zenodo.25476887) · [Paper](main.pdf) · [Source](main.tex) · [Finite checks](verify.py) · [Citation](CITATION.cff)

How many times must a minimization algorithm wait for answers if it can evaluate many sets at once? In one round the algorithm chooses every subset in a batch before receiving any of the answers. The width is the largest batch size.

We study an integer submodular function on $n$ elements with values in $[-M,M]$. The bound $M\ge 1$ is given in binary. Each query returns one exact signed integer. The value of the empty set is unrestricted within the range.

## Results

**Theorem 1.** A uniform randomized algorithm finds the minimum value, a minimizing set and a description of **all minimizers** by fixed coordinates and implications with probability at least $0.99$. Write $D=n+2$, $L=\log D$ and $s=\min\{D^2,3+\lceil\log_D(2M)\rceil\}$. Unmarked logarithms are natural. The following bounds hold on every execution, including unsuccessful runs.

| Resource | Bound |
| --- | --- |
| Adaptive rounds | $O(\sqrt n\,L^{13/4}s)$ |
| Total subset evaluations | $D^{O(1)}$, independent of $M$ |
| Sequential bit time | Polynomial in $n$ and $\log(2M)$ |

The round bound grows at most linearly in the bit length of the range and is capped at $O(n^{5/2}L^{13/4})$. It is sublinear for $\log(2M)=o(\sqrt n/L^{9/4})$, including polynomial ranges. Bit time includes forming queries and reading answers. The proof uses very large polynomial degrees.

**Theorem 2.** Fix $a\ge1$ and width at most $n^a$. For $M\ge n$ put $L_2=\lceil\log_2(n+2)\rceil$, $b=\min\{\log_2 M,n/L_2\}$ and $\ell=\lceil\log_2(2+n/(bL_2))\rceil$. Even distinguishing minimum zero from minimum one on nonnegative inputs with success at least $2/3$ on each input requires

$$
\Omega_a\!\left((n/L_2)^{1/3}(b/\ell)^{2/3}\right)
$$

rounds for sufficiently large $n$. For $C'_a L_2\le M\le n$ a single block gives $\Omega_a((M/L_2)^{1/3})$ rounds. The bound reaches $\Omega_a(n/\log n)$ already at $\log_2 M=\Theta_a(n/\log n)$. The optimal exponent for polynomial range remains open.

## Guide to the paper

- Section 2 uses pairs of membership constraints to keep every minimizer while reducing the range. Rounding on the parent scale lets all stages use the same accuracy. It also gives an additive variant for bounded real values under exact comparisons.
- Appendix A proves the continuous step for a globally penalized Lovász extension using only values. It develops the Gaussian construction of Peng and Wu, [Sublinear-Round High-Accuracy Parallel Convex Optimization via Shrinking Gaussian Frames](https://doi.org/10.5281/zenodo.25423143), including the estimates and finite arithmetic needed here. The proof is self-contained.
- Sections 3 and 4 give the lower bound and a limitation of the two chains of suffixes used to hide later blocks. Controlling each marginal by the scale of its own block reduces the number of bits needed per block.
- Section 5 explains which claims the finite tests illustrate and which results Lean proves.

## Reproducing the checks

Run these commands in the directory containing the paper. The verifier uses Python 3.8 or later, the standard library, fixed seeds and one thread. It requires no external data. A successful run ends with `PASS`.

```sh
tectonic main.tex --keep-logs
nice -n 20 python3 -I -B -W error verify.py
```

The discrete checks enumerate the 168 normalized ternary submodular tables on three elements. A separate loop tests 102,816 supporting inequalities with one selected comparison point per grid point. On 220 tables, exhaustive search supplies admissible, sometimes inexact, answers to 3,383 nontrivial pinned problems.

The Gaussian tests include four runs with four temperature doublings each on the diagonal restriction $2+p(t,t)$ of genuine two-element objectives. The 16 synthetic unit-ball workloads are separate. The script also checks selected rational identities, projection and rounding bounds, and the use of independent observations at a common outer draw.

The partition simulation fixes previous blocks at hidden optimal counts. Its 29 balanced queries among 72 are empty, full or one element from an extreme. Separate tests cover 9,072 interior comparisons with prescribed continuation costs, including 36 ties, and 2,016 terminal comparisons. Some continuation data are synthetic.

The verifier exercises parts of the construction at small scales. The full sampling schedules, the success probability for adaptive executions and the worst-case complexity bounds are established in the paper.

## Lean 4 companion archive

Lean 4 proves both range bounds of Theorem 2 for distinguishing minimum zero from minimum one on nonnegative integer submodular inputs by randomized algorithms of width at most $n^a$, with unrestricted local computation and success probability at least $2/3$ on each promised input. The formalization allows arbitrary probability spaces with measurable success events, proves the weighted construction, exact adaptive simulation, concentration and packing estimates, and covers normalized signed inputs after a public shift and minimizer search up to one extra evaluation round. For Theorem 1, Lean verifies selected ring reduction, rounding and analytic lemmas, including prefix decoding from a given sufficiently accurate point, while the uniform algorithm, its success guarantee and its worst-case complexity bounds are proved analytically.

The archive contains 358 public proofs. The kernel checks with `lake --wfail`, `leanchecker`, `leanchecker-paranoid` and `nanoda_bin` all passed (4/4). In the full export, `nanoda_bin` checked 49,900 declarations. The standard axioms `[propext, Classical.choice, Quot.sound]` suffice. The source audit found 0 uses of `sorry`, 0 custom axioms and 0 uses of `native_decide`.

In the [archive](ExactParallelSFMLean_4K.tar.gz), `ExactParallelSFMLean/SpecGate.lean` gives the full statement in `headline_theorem2` and the decision bound in `headline_theorem2_decision`. The hypothesis on the point used for prefix decoding appears in `headline_section2_prefix_decoding`.
