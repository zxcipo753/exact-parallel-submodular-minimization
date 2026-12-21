#!/usr/bin/env python3
"""Finite counterexample search for Exact Parallel Submodular Function Minimization. Python 3.8+, standard library.
Run with no arguments for a one-minute budget. --seconds 3 gives a smoke test.
Fractions and Python integers cover the discrete core. Analytic estimates are
stress tested, never certified by this script. No file or network I/O.
Gaussian and matrix tests adapted from the Peng-Wu Gaussian frame companion
(https://doi.org/10.5281/zenodo.25423143). The SFM tests are specific to this paper.
"""

import itertools
import time
from collections import Counter
import argparse
import math
import random
from fractions import Fraction as Rat
from functools import lru_cache

STATS = Counter()


def require(ok, *data):
    STATS["predicates"] += 1
    if not ok:
        raise AssertionError(data)


def close(x, y, tol=4e-9):
    require(
        math.isfinite(x)
        and math.isfinite(y)
        and abs(x - y) <= tol * (1 + abs(x) + abs(y)),
        x,
        y,
    )


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y))


def mul(t, x):
    return tuple(t * a for a in x)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def norm(x):
    return math.sqrt(dot(x, x))


# Matrices in row order. Frobenius pairing uses both off-diagonal entries.
I = (1, 0, 0, 1)


def tr(A):
    return A[0] + A[3]


def det(A):
    return A[0] * A[3] - A[1] * A[2]


def tp(A):
    return A[0], A[2], A[1], A[3]


def inv(A):
    return mul(1 / det(A), (A[3], -A[1], -A[2], A[0]))


def mm(A, B):
    a, b, c, d = A
    e, f, g, h = B
    return (a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h)


def mv(A, x):
    return A[0] * x[0] + A[1] * x[1], A[2] * x[0] + A[3] * x[1]


def outer(x, y):
    return x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1]


def unit(t):
    return math.cos(t), math.sin(t)


def spectral(t, p, q):
    u = unit(t)
    return add(mul(q, I), mul(p - q, outer(u, u)))


def psi(A):
    return tr(A) - 2 - math.log(det(A))


def exact_polynomial():
    # Rational polynomials in two standard normals. Integrate products
    # from monomials, independently of score or derivative formulas.
    def plus(*args):
        z = {}
        for p in args:
            for m, x in p.items():
                z[m] = z.get(m, 0) + x
        return z

    def times(c, p):
        return {m: c * x for m, x in p.items()}

    def prod(*args):
        z = {(0, 0): 1}
        for p in args:
            w = {}
            for (i, j), x in z.items():
                for (k, l), y in p.items():
                    w[i + k, j + l] = w.get((i + k, j + l), 0) + x * y
            z = w
        return z

    def grad(p, i):
        return {
            (a - (i == 0), b - (i == 1)): x * (a, b)[i]
            for (a, b), x in p.items()
            if (a, b)[i]
        }

    def moment(k):
        return 0 if k % 2 else math.prod(range(1, k, 2))

    def mean(p):
        return sum(x * moment(i) * moment(j) for (i, j), x in p.items())

    def quad(A, x):
        return plus(
            *(times(A[2 * i + j], prod(x[i], x[j])) for i in range(2) for j in range(2))
        )

    def linear(A, x):
        return [plus(*(times(A[2 * i + j], x[j]) for j in range(2))) for i in range(2)]

    W = [{(1, 0): 1}, {(0, 1): 1}]
    u = (Rat(3, 5), Rat(-4, 5))
    A = (Rat(7, 5), Rat(1, 3), Rat(1, 3), Rat(5, 6))
    B = (Rat(2, 5), Rat(-1, 4), Rat(-1, 4), Rat(-1, 7))
    y = linear(A, W)
    y = [plus(p, {(0, 0): v}) for p, v in zip(y, u)]
    p = quad(I, y)
    ell = plus(prod(p, p, p), prod(y[0], y[0]), prod(y[1], y[1]))
    L = [grad(grad(ell, i), j) for i in range(2) for j in range(2)]
    M = tuple(map(mean, L))
    BW = linear(B, W)
    BL = plus(*(times(b, p) for b, p in zip(B, L)))
    actual = mean(
        plus(*(prod(BW[i], BW[j], L[2 * i + j]) for i in range(2) for j in range(2)))
    )
    uncentered = mean(prod(quad(B, W), BL))
    first = dot(mm(B, B), M)
    correction = tr(B) * mean(BL)
    require(actual == first + uncentered - correction, "fourth derivative")
    require(
        actual != first + uncentered and actual != first + uncentered + correction,
        "missing or wrong centering undetected",
    )
    vgrad = sum(t * mean(grad(BL, i)) for i, t in enumerate(u))
    orient = sum(
        u[i] * mean(prod(L[2 * i + j], BW[j])) for i in range(2) for j in range(2)
    )
    require(orient == vgrad and orient != 0, "third derivative")
    # Check that replacing the physical frame by a commuting product fails.
    R = (Rat(1), Rat(2, 7), Rat(-1, 9), Rat(4, 3))
    P = A
    C = mm(mm(R, mm(P, P)), tp(R))
    require(
        C == mm(mm(R, P), tp(mm(R, P))) and C != mm(mm(P, P), mm(R, tp(R))),
        "frame order",
    )
    print("rational Gaussian identities passed, centered fourth moment =", actual)


def temperatures_and_prox(rng):
    # Exact sign-sensitive primal/dual drift using an affine objective
    # minimized over a box. The local ball is inactive in this test.
    x = (Rat(1, 4), Rat(1, 3))
    v = (Rat(1, 5), Rat(1, 2))
    z = (Rat(-1), Rat(1))
    t, w = Rat(1, 3), Rat(3, 2)
    g = (Rat(1, 2), Rat(-2, 3))
    w1 = w / (1 - t)
    y = add(mul(1 - t, x), mul(t, v))
    s = mul(-w1 * t * t, g)
    x1 = add(y, s)
    v1 = add(v, mul(1 / t, s))

    def V(a, b, c):
        return c * dot(g, sub(a, z)) + dot(sub(b, z), sub(b, z)) / 2

    deduction = dot(s, s) / (2 * t * t)
    require(V(x1, v1, w1) + deduction == V(x, v, w) and deduction > 0)
    require(
        V(x1, sub(v, mul(1 / t, s)), w1) + deduction > V(x, v, w),
        "wrong dual sign undetected",
    )
    # Perturb the displacement and compare after projecting, even on
    # a saturated face where the unprojected norm is very large.
    clip = lambda z: max(-1, min(1, z))
    for v0, s0 in [(Rat(1, 2), Rat(1)), (Rat(0), Rat(1, 10**4))]:
        for e in (Rat(-1, 10**6), Rat(1, 10**6)):
            theta = Rat(1, 10**3)
            a, b = clip(v0 + s0/theta), clip(v0 + (s0+e)/theta)
            require(abs(a-b) <= abs(e)/theta)
            require(abs((a-1)**2-(b-1)**2) <= 4*abs(e)/theta)
    # Nonlinear projected steps with an active face allowed.
    active = 0
    for _ in range(1200):
        b = 1 + rng.random()
        t = rng.uniform(0.03, 0.49)
        w = 10 ** rng.uniform(-1, 3)
        w1 = w / (1 - t)
        y = tuple(rng.uniform(-1, 1) for _ in range(2))
        v = tuple(rng.uniform(-1, 1) for _ in range(2))
        x = y
        y = add(mul(1 - t, x), mul(t, v))
        d = tuple(10 ** rng.uniform(-1, 1) for _ in range(2))
        c = tuple(rng.uniform(-3, 3) for _ in range(2))

        def proj(a):
            return tuple(min(1, max(-1, e)) for e in a)

        opt = proj(c)

        def G(a, d=d, c=c):
            return sum(q * (i - j) ** 2 / 2 for q, i, j in zip(d, a, c))

        kap = w1 * t * t
        x1 = proj(tuple((e + kap * q * h) / (1 + kap * q) for e, q, h in zip(y, d, c)))
        active += int(max(map(abs, x1)) == 1)
        s = sub(x1, y)
        v1 = proj(add(v, mul(1 / t, s)))

        def pot(a, h, k, opt=opt, G=G):
            return k * (G(a) - G(opt)) + 0.5 * dot(sub(h, opt), sub(h, opt))

        rhs = pot(x, v, w)
        lhs = pot(x1, v1, w1) + dot(s, s) / (2 * t * t)
        require(lhs <= rhs + 1e-9 * (1 + rhs), "projected step", lhs, rhs)
        p = 10 ** rng.uniform(-3, 3)
        val = b * (p - 1 - math.log(p)) + (b - 1) * math.log(p)
        require(val >= math.log(b) - (b - 1) - 1e-12, "temperature")
        close(
            b * (1 / b - 1 - math.log(1 / b)) + (b - 1) * math.log(1 / b),
            math.log(b) - (b - 1),
        )
    require(active > 0)
    print("acceleration and temperature checks passed, active boxes =", active)


zero = (0,) * 4


def signal_close(x, y, tol=3e-9):
    close(x, y, tol)


def quadratic(x):
    return outer(x, x)


def top(a):
    return (tr(a) + math.hypot(a[0] - a[3], a[1] + a[2])) * 0.5


def exact_core():
    # Reverse and forward determinant decompositions, with correlated columns.
    points = [
        (Rat(5, 3), Rat(1, 7)),
        (Rat(-1, 6), Rat(3, 4)),
        (Rat(100, 9), Rat(-2, 3)),
        (Rat(-5, 3), Rat(-1, 7)),
        (Rat(-5, 3), Rat(-1, 7)),
        (Rat(5, 8), Rat(-4, 9)),
    ]
    products = []
    for path in (points, list(reversed(points))):
        A = mul(Rat(1), I)
        total = zero
        prod = Rat(1)
        for x in path:
            e = dot(x, mv(inv(A), x))
            prod *= 1 + e
            A1 = add(A, quadratic(x))
            v = mv(inv(A1), x)
            require(dot(x, v) == e / (1 + e))
            require(sub(inv(A), inv(A1)) == mul(1 + e, quadratic(v)))
            total = add(total, quadratic(v))
            A = A1
        require(prod == det(A))
        slack = sub(sub(I, inv(A)), total)
        require(tr(slack) >= 0 and det(slack) >= 0)
        products.append(prod)
    require(products[0] == products[1])
    # Split each point into two scalar blocks. Forward and reverse
    # products use the same columns. The first block alone gives a smaller determinant.
    require(A[0] < det(A) < A[0] * A[3])
    single = add(I, quadratic((1, 1)))
    require((det(single), single[0], single[0] * single[3]) == (3, 2, 4))
    # Matrix martingale inverse identity without commuting endpoints.
    U = (Rat(3), Rat(-1, 2), Rat(-1, 2), Rat(2))
    V = (Rat(1), Rat(2, 3), Rat(2, 3), Rat(5))
    require(mm(U, V) != mm(V, U))
    p = Rat(3, 11)
    M = add(mul(p, U), mul(1 - p, V))
    im = inv(M)
    A = zero
    B = zero
    wrong = zero
    for prob, X in [(p, U), (1 - p, V)]:
        d = sub(inv(X), im)
        A = add(A, mul(prob, mm(d, mm(X, d))))
        B = add(B, mul(prob, d))
        wrong = add(wrong, mul(prob, mm(X, mm(d, d))))
    require(A == B and A != wrong)

    # Exact integration by parts for a shifted Gaussian signal. Conditional
    # scalar innovation Z with untruncated linear weight, residual variance
    # decreases by w^2. Each monomial compared to an independent integral.
    def moment(n):
        return 0 if n % 2 else math.prod(range(1, n, 2))

    def normal(n, mu, var):
        return sum(
            math.comb(n, i) * mu ** (n - i) * var ** (i // 2) * moment(i)
            for i in range(0, n + 1, 2)
        )

    mu, var, w = Rat(-5, 7), Rat(9, 10), Rat(3, 11)
    for j in range(1, 19):
        for zpower in (0, 1):
            val = sum(
                math.comb(j, i)
                * w**i
                * moment(i + zpower)
                * normal(j - i, mu, var - w * w)
                for i in range(j + 1)
            )
            expected = (
                normal(j, mu, var) if not zpower else w * j * normal(j - 1, mu, var)
            )
            require(val == expected)

    # Orthogonal Gaussian score and OU attenuation using the explicit
    # unnormalized probabilists' Hermite polynomial coefficients.

    def hermite(j):
        return [
            (
                j - 2 * k,
                Rat(
                    (-1) ** k * math.factorial(j),
                    (2**k) * math.factorial(k) * math.factorial(j - 2 * k),
                ),
            )
            for k in range(j // 2 + 1)
        ]

    rho = Rat(2, 7)
    x = Rat(-4, 3)
    for j in range(1, 20):
        lhs = sum(c * normal(i, rho * x, 1 - rho * rho) for i, c in hermite(j))
        require(lhs == rho**j * sum(c * x**i for i, c in hermite(j)))
        n = j + 4
        # H_j paired with the ordinary second derivative of X^n
        require(
            n * (n - 1) * sum(c * moment(i + n - 2) for i, c in hermite(j))
            == sum(c * moment(i + n) for i, c in hermite(j + 2))
        )
    print(
        "exact: both determinant orders",
        products[0],
        "noncommuting inverse identity, 36 scalar moments, 19 OU/score tests",
    )


def conditional_means(rng):
    exact_core()
    cap_active = 0
    for _ in range(600):
        # Smooth quadratic with designed positive lower and upper multipliers.
        t = 6 * rng.random()
        c = 1 / 8
        C = 4 + 12 * rng.random()
        P = spectral(t, c, C)
        e = rng.uniform(0.02, 40.0)
        d = rng.uniform(0.1, 0.99)
        L = spectral(t, (1 + e) / c**2, (1 - d) / C**2)
        Z = sub(mul(0.5, add(mm(L, P), mm(P, L))), inv(P))
        expected = spectral(t, e / c, -d / C)
        require(max(map(abs, sub(Z, expected))) < 1e-8)
        require(max(map(abs, sub(mm(P, mm(L, P)), spectral(t, 1 + e, 1 - d)))) < 1e-8)

        def gap(X, L=L):
            return (
                tr(mm(L, mm(X, X))) - 2 - math.log(det(L)) - 2 * math.log(det(X))
            ) / 2

        require((1 / c - 1) * e + (1 - 1 / C) * d <= gap(I) + 1e-7)
        # Projection after transfer uses a Gram square root. Inspect row norm
        # by the quadratic form, without constructing a numerically tiny root.
        Q = spectral(6 * rng.random(), rng.uniform(0.2, 10.0), rng.uniform(0.2, 9.0))
        u = (-math.sin(t), math.cos(t))
        R = mm(inv(P), Q)
        signal_close(dot(u, mv(mm(R, tp(R)), u)), dot(mv(Q, u), mv(Q, u)) / C**2, 1e-8)
        cap_active += 1

    # A posterior walking up only in the same direction cannot be
    # charged a fresh factor of 2 on every such move.
    repeated = [Rat(1)] * 300
    require(1 + sum(x * x for x in repeated) < 2 ** len(repeated))
    # Operator norm of row collection under rapidly changing inverses.
    # All individual norm caps hold, but the adaptive product can grow.
    d = 64
    x = Rat(1, 3)
    require(d * x * x > 1)
    # e_j, j=2..d+1, mixed with e_1 by 2x2 inverse blocks
    # [[1/2,1/3],[1/3,1/2]], other diagonal entries 1/2.
    print("cap/floor active", cap_active, "uncontrolled row operator lower", d * x * x)


def reverse_case(x):
    # Build a nonnegative multiplicative martingale with very rare jumps.
    # Follow one candidate path, test the local square-root bound, and
    # optimize the probability of a path with small reverse leverage.
    alpha = 10 ** (3 * x[0])
    low = 1 - 10 ** (-4 * x[1])
    high = 1 + 10 ** (4 * x[2] - 2)
    p = (1 - low) / (high - low)
    mean = p * high + (1 - p) * low
    signal_close(mean, 1)
    h = 1 - p * math.sqrt(high) - (1 - p) * math.sqrt(low)
    require(h >= -1e-12)
    a = alpha
    y = a
    logp = 0.0
    sq = 0.0
    paid = 0.0
    entered = False
    for z in x[3:13]:
        up = z > 0.5
        prob = p if up else (1 - p)
        logp += math.log(max(1e-300, prob))
        y1 = y * (high if up else low)
        old = math.sqrt(y)
        r = (math.sqrt(y1) - old) ** 2 / (2 * old) if y > 0 else 0
        if not entered and y1 <= 4 * a:
            require((y1 - y) ** 2 <= 64 * a**1.5 * r + 1e-8 * (1 + (y1 - y) ** 2))
        sq += (y1 - y) ** 2
        paid += r
        y = y1
        if y > 4 * a:
            entered = True
    reverse = alpha**2 / (1 + sq)
    if sq <= 1024 * alpha**2:
        require(reverse >= 1 / 1025 - 1e-12)
    # Numerical one-step crossing bound, including huge overshoots.
    require((p if high > 4 else 0) <= 0.250000001)
    bad = int(alpha**2 > 2 and reverse < 0.001)
    require(sq >= 0 and paid >= 0)
    return (1 / (1 + reverse), logp if bad else -1e5, h), bad


def signal_case(x):
    # Tilted scalar chooses one of two full conditional means under a
    # nonquadratic 2D potential.  Exact clipped-normal truncated moments
    # (computed by recursion) vs the Stein formula and its explicit tail.
    angle = 6.28 * x[0]
    u = unit(angle)
    v = unit(6.28 * x[1])
    t = 0.025 + 0.86 * x[2]
    L = 2 + 4 * x[3]
    Q = spectral(6.28 * x[4], 0.08 + 1.3 * x[5], 0.2 + 1.4 * x[6])
    w = mul(0.65 * x[7], unit(6 * x[8]))
    A = (2 * x[9] - 1, 2 * x[10] - 1)
    D = mul(0.55 * x[11], quadratic(unit(6.28 * x[12])))
    require(top(add(D, quadratic(w))) <= 1.0)
    mu = t * dot(A, u)
    nu = 1 - t * t * dot(u, mv(D, u))
    s = t * dot(w, u)
    r = nu - s * s
    require(r > 0)
    # l(x)= x'Qx/2 + (u'x)^4/4.  First moment of child gradient.
    g0 = add(mv(Q, mul(t, A)), mul(mu**3 + 3 * mu * nu, u))
    H = add(Q, mul(3 * (mu * mu + nu), quadratic(u)))
    # Conditional E[g|Z] cubic coefficients
    co = [
        add(mv(Q, mul(t, A)), mul(mu**3 + 3 * mu * r, u)),
        add(mv(Q, mul(t, w)), mul(3 * s * (mu * mu + r), u)),
        mul(3 * mu * s * s, u),
        mul(s**3, u),
    ]
    for b, c in zip(add(co[0], co[2]), g0):
        signal_close(b, c)
    # chi(z)=clip(z/L); E[chi Z], E[chi Z^3].
    tail = 0.5 * math.erfc(L / math.sqrt(2))
    pdf = math.exp(-L * L / 2) / math.sqrt(2 * math.pi)
    i2 = L * pdf + tail
    i3 = (L * L + 2) * pdf
    i4 = L**3 * pdf + 3 * i2
    a1 = (1 - 2 * i2) / L + 2 * pdf
    a3 = (3 - 2 * i4) / L + 2 * i3
    clipped = dot(v, add(mul(a1, co[1]), mul(a3, co[3])))
    linear = dot(v, add(co[1], mul(3, co[3]))) / L
    predicted = t * dot(v, mv(H, w)) / L
    signal_close(linear, predicted, 1e-11)
    exact_tail = dot(
        v, add(mul(-2 * tail / L, co[1]), mul(-2 * L * pdf / L - 6 * tail / L, co[3]))
    )
    signal_close(clipped - linear, exact_tail, 1e-11)
    bad = abs(3 * mu * s * s * dot(u, v))  # omitted covariance restoration in mean
    # Integrate t H(t) over uniform [0,t] with two-point Gauss quadrature
    Hbar = add(
        Q, mul(3 * (1 + t * t * (dot(A, u) ** 2 - dot(u, mv(D, u))) / 2), quadratic(u))
    )
    U = inv(Hbar)
    z = mv(U, v)
    raw = 0.0
    for node in (-1, 1):
        a = t * (0.5 + node / math.sqrt(12))
        Ht = add(
            Q, mul(3 * (1 + a * a * (dot(A, u) ** 2 - dot(u, mv(D, u)))), quadratic(u))
        )
        raw += a * dot(v, mv(Ht, z)) / 2
    signal_close(raw, t / 2, 1e-10)
    wrong = add(
        Q, mul(3 * (1 + t * t * (dot(A, u) ** 2 - dot(u, mv(D, u))) / 3), quadratic(u))
    )
    loss = abs(dot(v, mv(wrong, z)) - 1)
    return (abs(exact_tail), bad, loss), int(bad > 0.01 and loss > 0.001)


def allocation_case(x):
    # At each chosen node the matrix law has two positive children.
    # Check their conditional average and follow a stress path.
    B = spectral(6 * x[0], 0.55 + x[1], 1 + x[2])
    D = I
    load = zero
    wrong = zero
    cost = 0.0
    lost = 0.0
    mixed = 0.0
    it = 3
    for _ in range(6):
        # subtract no more than 90% of current excess in any direction.
        u = unit(6.28 * x[it])
        h = dot(u, mv(inv(sub(B, mul(0.25, I))), u))
        step = 0.9 * x[it + 1] / h
        p = 0.04 + 0.92 * x[it + 2]
        plus = add(B, mul((1 - p) * step, quadratic(u)))
        minus = sub(B, mul(p * step, quadratic(u)))
        U = inv(B)
        b = mul(10 ** (2 * x[it + 3] - 1), unit(6 * x[it + 4]))
        c = mul(-p / (1 - p), b)
        vecs = []
        direct = 0.0
        local = 0.0
        avg = zero
        for prob, child, delta in [(p, plus, b), (1 - p, minus, c)]:
            dU = sub(inv(child), U)
            expect = mm(dU, mm(child, dU))
            avg = add(avg, mul(prob, expect))
            require(top(mul(-1.0, child)) < -0.249999)
            Y = add(D, quadratic(delta))
            v = mv(inv(Y), delta)
            local += prob * dot(delta, v)
            direct += prob * dot(delta, mv(B, mv(U, v)))
            vecs.append((delta, v, Y))
        require(
            max(
                map(
                    abs,
                    sub(avg, sub(add(mul(p, inv(plus)), mul(1 - p, inv(minus))), U)),
                )
            )
            < 1e-7
        )
        signal_close(local, direct)
        # Iid peer correction, including draws in which both children coincide.
        payoff = p * (1 - p) * dot(sub(b, c), mv(B, mv(U, sub(vecs[0][1], vecs[1][1]))))
        signal_close(payoff, local, 1e-7)
        # Wrong choice uses next inverse after the fact.
        broken = (
            p
            * (1 - p)
            * dot(
                sub(b, c),
                mv(B, sub(mv(inv(plus), vecs[0][1]), mv(inv(minus), vecs[1][1]))),
            )
        )
        lost += abs(broken - local)
        child = 0 if x[it + 5] < 0.5 else 1
        delta, v, D = vecs[child]
        B = plus if child == 0 else minus
        load = add(load, quadratic(mv(U, v)))
        wrong = add(wrong, quadratic(v))
        cost += dot(delta, v)
        mixed += abs(det(U) * dot(v, delta))
        it += 6
    require(top(wrong) <= 1 + 1e-8 and cost <= math.log(det(D)) + 1e-8)
    return (top(load), lost, mixed), int(lost > 0.015)


def family_case(x):
    # Polynomial at the end of an adaptive two-stage Gaussian allocation.
    # Covariance of the second shift and the test direction depend on the
    # actual first scalar. Integrate remaining coordinates analytically.
    u = unit(6 * x[0])
    a = mul(0.6 * x[1], unit(6 * x[2]))
    bp = mul(0.65 * x[3], unit(6 * x[4]))
    bm = mul(0.65 * x[5], unit(6 * x[6]))
    testp, testm = unit(6 * x[7]), unit(6 * x[8])
    r = 0.05 + 0.9 * x[9]
    beta = 0.2 + 20 * x[10]
    # H=I+5 beta (u'W)^4 uu'.  Terminal projection depends on both signs.
    # Conditional means of the powers of |Z| through 4.
    moment = (1, math.sqrt(2 / math.pi), 1, 2 * math.sqrt(2 / math.pi), 3)
    coef = [0.0] * 5
    signed = 1.0
    delta = 1.0
    for first, b, test in [(1, bp, testp), (-1, bm, testm)]:
        A = first * dot(u, a)
        for second in (1, -1):
            B = second * dot(u, b)
            v = test if second > 0 else unit(6 * (x[11] if first > 0 else x[12]))
            s = A * A + B * B
            m2 = A * A + B * B + 2 * A * B * moment[1] ** 2
            m4 = sum(
                math.comb(4, i) * A**i * B ** (4 - i) * moment[i] * moment[4 - i]
                for i in range(5)
            )
            q = 5 * beta * dot(u, v) ** 2
            coef[0] += (1 + 3 * q) / 4
            coef[2] += q * (6 * m2 - 6 * s) / 4
            coef[4] += q * (m4 - 6 * s * m2 + 3 * s * s) / 4
            delta += (
                q
                * (
                    r**4 * m4
                    + 6 * r * r * (1 - r * r * s) * m2
                    + 3 * (1 - r * r * s) ** 2
                )
                / 4
            )
            signed += q * (r**4 * m4 + 6 * r * r * m2 + 3) / 4
    value = coef[0] + r * r * coef[2] + r**4 * coef[4]
    signal_close(value, delta)
    avg = coef[0] + r * r * coef[2] / 2 + r**4 * coef[4] / 3
    require(avg >= coef[0] / (32 * 4**4) and value >= 1 - 1e-8)
    return (coef[0] / avg, abs(coef[4]) * r**4, abs(value - signed)), int(
        value < 0.8 * coef[0]
    )


def elementary_checks():
    # A binary tree compressed by the first tails time. At step i, X_i
    # equals I if the first i flips were heads and zero otherwise.
    # The maximizing event is the all-heads leaf, with W=diag(1,0).
    # On this ray Z_i is diagonal, so use scalar spectral thresholds.
    for levels in range(1, 5):
        H = 2
        T = 8 * H * (levels + 1) ** 2 + 1
        prob = Rat(1, 2**T)
        before = paid = telescoped = 0
        discarded = [0] * levels
        for i in range(1, T + 1):
            alive = Rat(1, 2**i)
            Z = prob / alive
            for r in range(1, levels + 1):
                if Z > Rat(1, 2**r) and not discarded[r - 1]:
                    discarded[r - 1] = alive
            # The lost space at threshold r is the complement of the
            # intersection of retained spaces for thresholds 1 through r.
            lost = [any(discarded[:r]) for r in range(1, levels + 1)]
            trace_A = (levels + 1) * (
                Rat(2, 2**levels)
                + sum(Rat(1, 2**r) for r, v in enumerate(lost) if v)
            )
            require(trace_A >= before and trace_A - Rat(levels + 1, 2**levels) >= Z)
            tail = 2 - Rat(1, 2 ** (T - i))
            require(tail <= H)
            paid += alive * trace_A
            telescoped += alive * (trace_A - before) * tail
            before = trace_A
        require(paid == telescoped and prob * T <= paid)
        require(all(x <= 2 ** (i + 1) * prob for i, x in enumerate(discarded)))
        require(paid <= H * (levels + 1) * (Rat(2, 2**levels) + 4 * levels * prob))
        require(prob <= Rat(2, 2**levels))
    # He_s by recurrence, multiplied out before integration. The pairing
    # bound for its eighth moment counts all (8s-1)!! matchings.
    prev, cur = [0], [1]
    for s in range(25):
        poly = [1]
        for _ in range(8):
            nxt = [0] * (len(poly) + len(cur) - 1)
            for i, a in enumerate(poly):
                for j, b in enumerate(cur):
                    nxt[i + j] += a * b
            poly = nxt
        eighth = sum(
            c * math.prod(range(1, i, 2)) for i, c in enumerate(poly) if i % 2 == 0
        )
        require(0 < eighth <= math.prod(range(1, 8 * s, 2)), s)
        prev, cur = cur, [x - s * y for x, y in zip([0] + cur, prev + [0, 0])]
    print(
        "exact Schur comparison, 4 diagonal projection trees, 25 Hermite eighth moments"
    )


# ---- Lattice and range tests. Every represented set is a Python bit mask. ----


def count(x):
    return bin(x).count("1")


def bits(x):
    while x:
        y = x & -x
        yield y
        x -= y


@lru_cache(None)
def patterns(d):
    D = d + 2
    all_bits = (1 << D) - 1
    pats = []
    for x in range(1 << d):
        u = x | (1 << d)  # force s in, leave t out
        pats.append(sum((all_bits ^ u) << (D * (i.bit_length() - 1)) for i in bits(u)))
    return tuple(pats)


def union(xs):
    a = 0
    for x in xs:
        a |= x
    return a


def meet(xs):
    it = iter(xs)
    a = next(it)
    for x in it:
        a &= x
    return a


def is_sub(f):
    return all(
        f[x] + f[y] >= f[x & y] + f[x | y] for x in range(len(f)) for y in range(x)
    )


def scale(f, ring, d):
    lower, upper = meet(ring), union(ring)
    unused = upper ^ lower
    value = 0
    while unused:
        i = unused & -unused
        lo = meet(x for x in ring if x & i)
        hi = union(x for x in ring if not (x & i))
        group = lo & ~hi
        require(group & i and (group & unused) == group, "class", lo, hi)
        unused ^= group
        require((lo ^ group) in ring and (hi | group) in ring)
        a = f[lo] - f[lo ^ group]
        b = f[hi | group] - f[hi]
        require(a >= b, group, lo, hi)
        for x in ring:
            if not x & i and (x | group) in ring:
                require(b <= f[x | group] - f[x] <= a)
        value = max(value, abs(a), abs(b))
    w = max(f[x] for x in ring) - min(f[x] for x in ring)
    require(value <= w <= d * value, "endpoint scale", ring, f, w)
    return d * value


def abstract_ring(f, ring, witnesses, d, m, err_num, divisor):
    # Start with no new implications. A false assignment either reconstructs
    # from witnesses by unions of intersections, or a missing pair refines the abstraction.
    pats = patterns(d)
    D = d + 2
    known = union(pats[x] for x in witnesses)
    abstract = ring.copy()
    while True:
        spurious = [x for x in abstract if pats[x] & ~known]
        if not spurious:
            break
        x = max(spurious, key=lambda y: f[y])
        miss = pats[x] & ~known
        constraint = miss & -miss
        abstract = {y for y in abstract if not pats[y] & constraint}
        STATS["implication_refinements"] += 1
    # Independently construct the generated ring by algebraic closure.
    closed = set(witnesses)
    while True:
        last = len(closed)
        for x in list(closed):
            for y in list(closed):
                closed.update((x & y, x | y))
        if last == len(closed):
            break
    require(closed == abstract, "ring disagreement", f, closed, abstract)
    for x in abstract:
        result = 0
        leaves = 0
        for i in bits(x | (1 << d)):
            ys = []
            for j in bits(((1 << D) - 1) ^ (x | (1 << d))):
                pin = 1 << ((i.bit_length() - 1) * D + j.bit_length() - 1)
                w = next(y for y in witnesses if pats[y] & pin)
                ys.append(w)
                leaves += 1
            result |= meet(ys)
        require(
            result == x and (f[x] - m) * divisor <= leaves * err_num,
            "reconstruction",
            x,
            f,
            witnesses,
            result,
            leaves,
        )
    return abstract


def simulate_phases(f, rng):
    # An adversarial e-accurate oracle, implemented by exhaustive search.
    # It may choose different near-minimizers on different restrictions.
    d = len(f).bit_length() - 1
    D = d + 2
    divisor = 16 * D**4
    pats = patterns(d)
    m = min(f)
    opt = {x for x in range(1 << d) if f[x] == m}
    ring = set(range(1 << d))
    history = []
    for _ in range(D**2 + 1):
        R = scale(f, ring, d)
        if R == 0:
            require(ring == opt, "final family", f, history, ring, opt)
            STATS["phase_runs"] += 1
            STATS["max_phases"] = max(STATS["max_phases"], len(history))
            return len(history)
        known = union(pats[x] for x in ring)
        choices = []
        for pin in bits(known):
            feas = [x for x in ring if pats[x] & pin]
            minimum = min(f[x] for x in feas)
            valid = [x for x in feas if (f[x] - minimum) * divisor <= R]
            y = (
                rng.choice(valid)
                if rng.random() < 0.4
                else max(valid, key=f.__getitem__)
            )
            choices.append(y)
            if f[y] > minimum:
                STATS["inexact_pins"] += 1
        v = min(f[x] for x in choices)
        require(0 <= (v - m) * divisor <= R)
        keep = set(x for x in choices if (f[x] - v) * divisor <= R)
        new = abstract_ring(f, ring, keep, d, m, 2 * R, divisor)
        require(opt <= new < ring, "lost minimizer or no progress", f, opt, keep, new)
        require(scale(f, new, d) * 8 * D <= R, "shrink", f, ring, new)
        require(union(pats[x] for x in new) != known)
        history.append(R)
        ring = new
    raise AssertionError(("phase cap", f, history))


def randomized_table(d, rng):
    # Sum of modular terms, directed hyperedge costs and concave counts.
    f = [rng.randrange(-11, 12)] * (1 << d)
    for _ in range(2 * d + 2):
        a = rng.randrange(1, 1 << d)
        b = rng.randrange(1, 1 << d)
        weight = rng.randint(1, 6) * 10 ** rng.choice((0, 0, 2, 7, 13, 25))
        typ = rng.randrange(4)
        cap = rng.randint(1, 3)
        for x in range(1 << d):
            if typ == 0:
                y = -int(a & x == a)
            elif typ == 1:
                y = int(bool(a & x) and bool(b & ~x))
            elif typ == 2:
                y = min(cap, count(a & x))
            else:
                y = -count(x & b)
            f[x] += weight * y
    return tuple(f)


def extension_test(f, rng, seeds=None, pin=None):
    # Compare the padded quotient with the uncompressed family of ideals.
    d = len(f).bit_length() - 1
    D, Q = d + 2, (d + 2)**12
    pats = patterns(d)
    if seeds is None:
        seeds = [rng.randrange(1 << d) for _ in range(rng.randint(2, 8))]
    allowed = union(pats[x] for x in seeds)
    parent = [x for x in range(1 << d) if not pats[x] & ~allowed]
    R = max(1, scale(f, parent, d))
    if pin is None:
        pin = rng.choice(list(bits(allowed)))
    ring = [x for x in parent if pats[x] & pin]
    low, high = meet(ring), union(ring)
    require(max(f[x] for x in ring) - min(f[x] for x in ring) <= R)
    STATS["proper_pins"] += int(len(ring) < len(parent))
    # Equivalence is equality of membership columns on this pinned ring.
    columns = {}
    for bit in bits(high ^ low):
        col = tuple(bool(t & bit) for t in ring)
        columns[col] = columns.get(col, 0) | bit
    classes = list(columns.values())
    k = len(classes)
    STATS["merged_quotients"] += int(any(count(c) > 1 for c in classes))
    STATS["padded_quotients"] += int(k < d)
    mask = (1 << k) - 1

    def expand(x):
        return low | union(classes[i.bit_length()-1] for i in bits(x & mask))

    ideals = {sum(1 << j for j, c in enumerate(classes) if t & c) for t in ring}
    require({expand(x) for x in ideals} == set(ring))
    cl = [meet(t for t in ideals if x & ~t == 0) for x in range(1 << k)]
    for x, z in enumerate(cl):
        require(expand(z) == meet(t for t in ring if expand(x) & ~t == 0))
    # Ignore padding only in g. The rounding correction uses all d coordinates.
    num, h = [], []
    for x in range(1 << d):
        z = cl[x & mask]
        u = f[expand(z)] - f[low] + R * count(z & ~x)
        num.append(u)
        h.append(u * Q // R + count(x) * (d - count(x)))
        require(num[x] == num[x & mask] and f[expand(z)] - f[low] <= u)
        require(abs(R * h[x] - Q * u) <= D**2 * R and abs(h[x]) <= D * Q)
        if x & ~mask:
            STATS["padded_masks"] += 1
    optimum = min(f[x] for x in ring)
    require(is_sub(num) and is_sub(h) and h[0] == 0, "padded extension", ring, h)
    require(min(num) == optimum - f[low])
    best = min(h)
    for x, val in enumerate(h):
        if val - best <= 10 * D**4:
            excess = f[expand(cl[x & mask])] - optimum
            require(0 <= 16 * D**4 * excess <= R, "decoding")
            STATS["decoded_sets"] += 1

    def greedy(point):
        order = sorted(range(d), key=lambda j: -point[j])
        u, pref = [0] * d, [0]
        for j in order:
            new = pref[-1] | (1 << j)
            u[j] = h[new] - h[pref[-1]]
            pref.append(new)
        for t in range(1 << d):
            require(sum(u[j.bit_length() - 1] for j in bits(t)) <= h[t])
        return dot(u, point), pref

    for _ in range(3):
        z = [rng.randrange(-10, 21) for _ in range(d)]
        value, _ = greedy(z)
        x = [min(10, max(0, t)) for t in z]
        cut, pref = greedy(x)
        require(value + 4 * D * Q * sum(abs(a - b) for a, b in zip(x, z)) >= cut)
        require(10 * min(h[i] for i in pref) <= cut)
        require(cut == sum(
            h[sum(1 << j for j, w in enumerate(x) if w >= t)] for t in range(1, 11)
        ))
    require(16 * (10 * D**2 + 2) <= D**6)
    STATS["extension_tests"] += 1


def discrete_core(rng):
    for vals in itertools.product(range(-1, 2), repeat=7):
        f = (0,) + vals
        if is_sub(f):
            STATS["ternary_tables"] += 1
            simulate_phases(f, rng)
            extension_test(f, rng)
    require(STATS["ternary_tables"] == 168)
    # The first two bits always occur together, the last is pinned out.
    f = tuple(sum(w for i, w in enumerate((1, 1, 5)) if x & (1 << i)) for x in range(8))
    extension_test(f, rng, [0, 3, 4, 7], 1 << (3 * 5 + 2))
    require(STATS["merged_quotients"] and STATS["padded_masks"] and STATS["proper_pins"])
    raw = [u * 5**12 // 15 for u in f]
    require(not is_sub(raw) and raw[1] + raw[2] < raw[3])
    # Rounding without a strict submodular correction can break a modular tie.
    require(not is_sub([0, 0, 0, 1]) and is_sub([0, 1, 1, 1]))
    # A family recovered only from unpinned and unary witnesses can be too big.
    # Optima empty, full, and {2}. The first two already cover every unary bit.
    require(
        is_sub([0, 1, 0, 0])
        and union(patterns(2)[x] for x in [0, 3]) & patterns(2)[1] != patterns(2)[1]
    )
    f = tuple(sum(10 ** (8 * i) for i in range(5) if x & (1 << i)) for x in range(32))
    require(simulate_phases(f, rng) >= 3)
    print(
        "All normalized ternary submodular tables on 3 elements:",
        STATS["ternary_tables"],
    )


# ---- Conditional block and hidden-tail tests ----


def block(x, g, D, H, child, y, reveal=None, reverse=False):
    """Evaluate a recursive block by minimizing the two independent state costs.
    If reveal is set, use only the total and the indicated prefix.
    """
    r = len(x)
    m = 32 * r * g
    tau, sigma, gamma = m // 2 - g, m // 2 - g // 4, r * g // 4
    A = 4 * (D + 1) * H
    total = sum(x)
    odd = [H * y]
    even = [0]
    if reveal is None:
        odd.append(A * (sigma - x[-1]) + child)
        even.append(A * (sigma - x[-1]))
    suffix = total
    for t in range(1, r + 1 if reveal is None else reveal + 1):
        p = A * ((r - t + 1) * tau + gamma - suffix)
        if t % 2:
            odd.append(p + (1 if reverse else -1) * H * y)
        else:
            even.append(p)
        suffix -= x[t - 1]
    return A * (total + g // 2) + min(odd) + min(even)


def lower_symbolic(r, g):
    m = 32 * r * g
    tau, sigma, gamma = m // 2 - g, m // 2 - g // 4, r * g // 4
    # Enumerate every state pair, optimizing X separately membership by membership.
    for a in (0, -1, *range(r, 0, -2)):
        for b in (0, -1, *range(r - 1, 0, -2)):

            def price(l):
                return 0 if not l else sigma if l == -1 else tau * l + gamma

            opt = price(a) + price(b) - m * min(abs(a), abs(b))
            require(opt == -g // 2 if a == b == -1 else opt >= 0, a, b, opt)
    # Continuous interval refinement in 16*z. Split at the proof's cutoff
    # only when the crude interval cannot certify a uniform safe response.
    todo = [(0, 16 * m)]
    cut = 16 * tau + 2 * g
    while todo:
        lo, hi = todo.pop()
        if r * max(0, hi + g - 16 * tau) < 16 * gamma and hi + g < 16 * sigma:
            continue
        if lo - g > 16 * tau:
            # An active special state forces z >= sigma - g/16.
            for i in range(1, r // 2 + 1):
                for t in (i, i + 1):
                    require(
                        (r - t) * (16 * sigma - 2 * g - 16 * tau)
                        + 16 * (sigma - tau - gamma)
                        > 0
                    )
            continue
        require(lo < cut < hi, "unresolved hidden interval", r, g, lo, hi)
        todo.extend(((lo, cut), (cut, hi)))
        STATS["interval_refinements"] += 1
    STATS["state_pair_tables"] += 1


def lower_core():
    for r in range(16, 77, 4):
        for g in (4, 16, 764, 100000000):
            lower_symbolic(r, g)
    # For the actual block parameters, enumerate ALL common count centers,
    # allowing both extremes of the g/16 deviation at the last coordinate.
    r, g = 16, 16
    m = 32 * r * g
    H, D = 3, r * m + 4
    for center in range(m + 1):
        k = center % (r // 4)
        prefix = [m if i % 3 else 0 for i in range(2 * k)]
        for sign in (-1, 1):
            x = prefix + [max(0, min(m, center + sign * (-1)**i))
                          for i in range(r - len(prefix))]
            x[-1] = max(0, min(m, center + sign))
            z = block(x, g, D, H, 0, 2, 2 * k + 2)
            require(z == block(x, g, D, H, H, 2) == block(x, g, D, H, 0, 2),
                    center, sign)
            STATS["low_endpoint" if sign < 0 else "high_endpoint"] += 1
        STATS["balanced_centers"] += 1
    require(STATS["low_endpoint"] == STATS["high_endpoint"] == m + 1)
    # Negative control. At the exact special pattern an early restriction is false.
    x = [0] * (r - 1) + [m]
    require(block(x, g, D, H, 2, 1) == 2 and block(x, g, D, H, 2, 1, 2) != 2)
    # Mixed marginal counterexample when one sign of the block formula is reversed.
    # Give the child a decreasing marginal (from 3 to 0).
    vals = [
        block(X, g, D, H, c, y, reverse=True)
        for X in [x, [m] * r]
        for c, y in [(3, 0), (0, 1)]
    ]
    require(vals[1] - vals[0] < vals[3] - vals[2], "negative control", vals)
    # Exact hypergeometric masses on small urns. Compare with both tail bounds.
    for pop in range(2, 24):
        for marked in range(pop + 1):
            for draws in range(1, pop + 1):
                den = math.comb(pop, draws)
                weights = Counter()
                for x in range(max(0, draws + marked - pop), min(marked, draws) + 1):
                    w = math.comb(marked, x) * math.comb(pop - marked, draws - x)
                    weights[abs(pop * x - draws * marked)] += w
                require(sum(weights.values()) == den)
                s = 0
                for u in sorted(weights, reverse=True):
                    s += weights[u]
                    bound = 2 * math.exp(-((u / pop) ** 2) / (2 * draws))
                    require(s / den <= bound + 1e-14)
                    STATS["urn_tails"] += 1
    for d in (10**18, 10**40, 10**80):
        for a in (1, 2, 100, 1000):
            g = 4 * math.ceil(100000 * (a + 10) * r * math.log(d + 2))
            m = 32 * r * g
            require(g * g / (512 * m) > (a + 6) * math.log(d + 2))
            require(
                math.log(2) + (a + 2) * math.log(d) - g * g / (512 * m) < -math.log(12)
            )
    print("Hidden-state intervals, balanced centers and urn tails passed")


def block_test(rng):
    r = 4 * rng.randint(4, 10)
    g = 16 * rng.randint(1, 200)
    m = 32 * r * g
    d, H = r * m + 4, rng.randrange(1, 10**8)
    f = randomized_table(2, rng)
    mn, mx = min(f), max(f)
    G = [v - mn for v in f]
    H = max(H, mx - mn)
    val = lambda X, y: block(X, g, d, H, G[y], count(y))
    mask = rng.randrange(4)
    center = rng.choice(
        (rng.randrange(m + 1), m // 2 - g // 4, m // 2 - g, m // 2 - g + g // 8)
    )
    i = rng.randrange(r // 4) * 2
    x = [rng.randrange(m + 1) for _ in range(i)]
    x += [max(0, min(m, center + rng.randint(-g // 16, g // 16))) for _ in range(r - i)]
    y = x[: i + 2] + list(reversed(x[i + 2 :]))
    sim = block(x, g, d, H, 0, count(mask), i + 2)
    require(val(x, mask) == sim == val(y, mask), x, y, g)
    k = rng.randrange(r)
    rad = rng.choice([0, g // 4, g, rng.randrange(m + 1)])
    x = rng.choice(
        [
            x,
            [0] * (r - 1) + [m],
            [0] * k + [m] * (r - k),
            [rng.choice([0, 1, m // 2 - rad // 2, m - 1, m]) for _ in range(r)],
        ]
    )
    # Exact elementary two-bit squares, within a count or across blocks.
    if rng.random() < 0.6:
        mask = 0
    a, b = rng.randrange(r + 2), rng.randrange(r + 2)
    if a == b and a >= r:
        b = r - 1
    for j in (a, b):
        if j < r:
            x[j] = min(x[j], m - 1 - int(a == b))
        else:
            mask &= ~(1 << (j - r))

    def shift(idx):
        X, y = list(x), mask
        for j in idx:
            if j < r:
                X[j] += 1
            else:
                y |= 1 << (j - r)
        z = val(X, y)
        require(0 <= z <= 16 * (d + 1) ** 2 * H)
        require(z == G[y] if X == [0] * (r - 1) + [m] else z > H)
        return z

    slack = shift((a,)) + shift((b,)) - shift(()) - shift((a, b))
    require(slack >= 0, "product marginal", r, g, x, G, a, b, slack)
    STATS["block_squares"] += 1
    STATS["tight_squares"] += int(slack == 0)


def transcripts(rng):
    # Engineered balanced counts on three public blocks, one query per round.
    # Each adaptive query depends on previous replies. Both bits use the
    # same hidden partitions; compare all answers with the prefix simulator.
    r, g, h = 16, 16, 3
    m = 32 * r * g
    d = h * r * m
    factor = 16 * (d + 1) ** 2
    sizes = [factor ** (h - 1 - j) for j in range(h)]
    # A block relabeling is enough for this deterministic identity test.
    # The frozen-batch test below uses genuinely uniform partitions.
    labels = [rng.sample(list(range(r)), r) for _ in range(h)]
    for j in range(h):
        for l in range(r // 4):
            re = 2 * (l + 1)
            prefix = [rng.randrange(m + 1) for _ in range(re - 2)]
            density = (sum(prefix) + rng.randrange(m + 1)) % (m + 1)
            signatures = []
            for b in range(h):
                if b < j:
                    X = [0] * (r - 1) + [m]  # force previous continuations
                else:
                    # Same unobserved counts to within one, independently relabelled.
                    X = [max(0, min(m, density + (i % 3) - 1)) for i in labels[b]]
                    if b == j:
                        X[: re - 2] = prefix
                signatures.append(X)

            def reply(bit, truncate):
                z = bit
                for b in reversed(range(h)):
                    if truncate and b > j:
                        continue
                    total = sum(sum(a) for a in signatures[b + 1 :])
                    z = block(
                        signatures[b],
                        g,
                        d,
                        sizes[b],
                        z,
                        total,
                        re if truncate and b == j else None,
                    )
                return z

            z = reply(0, True)
            require(z == reply(0, False) == reply(1, False))
            # Update the next query generator using the actual transcript.
            rng.seed(rng.getrandbits(160) ^ z)
            STATS["coupled_replies"] += 1
    for bit in (0, 1):
        ans = bit
        for j in reversed(range(h)):
            ans = block([0] * (r - 1) + [m], g, d, sizes[j], ans, (h - 1 - j) * m)
        require(ans == bit)


# ---- Analytic margins, sampling, and operation-count checks. ----


def posterior_tests():
    # Four-leaf instance law, three reply labels. Verify the prospective
    # posterior move, mixture law, copy pairing and tilt before taking a
    # conditional expectation. All masses are rational.
    weights = (Rat(1, 7), Rat(1, 7), Rat(2, 7), Rat(3, 7))
    targets = ((1, 2), (2, 5), (-3, 8), (1, 0))
    labels = (0, 0, 1, 2)
    px = [sum(w for w, j in zip(weights, labels) if j == i) for i in range(3)]
    q = [
        tuple(
            sum(w * x[z] for w, x, j in zip(weights, targets, labels) if j == i) / px[i]
            for z in range(2)
        )
        for i in range(3)
    ]
    mean = tuple(sum(p * x[z] for p, x in zip(px, q)) for z in range(2))
    b = [sub(x, mean) for x in q]
    M = (Rat(2), Rat(-1, 3), Rat(-1, 3), Rat(3))
    v = [mv(inv(add(M, quadratic(delta))), delta) for delta in b]
    pay = sum(p * dot(v[i], b[i]) for i, p in enumerate(px))
    pair = sum(
        p * u * dot(sub(q[i], q[j]), sub(v[i], v[j])) / 2
        for i, p in enumerate(px)
        for j, u in enumerate(px)
    )
    require(pair == pay and pay > 0)
    # The true position stays hidden until the signed draw. Equal labels
    # contribute to both positions. A tilt depending on the already chosen
    # position before mixing would not in general restore the original law.
    for chi in [Rat(-1), Rat(-5, 11), Rat(0), Rat(4, 7), Rat(1)]:
        for i, p in enumerate(px):
            for j, u in enumerate(px):
                joint = [p * u * (1 + s * chi) / 2 for s in [1, -1]]
                require(sum(joint) == p * u)
                require(
                    add(mul(joint[0], q[i]), mul(joint[1], q[j]))
                    == mul(p * u / 2, add(add(q[i], q[j]), mul(chi, sub(q[i], q[j]))))
                )
                for pos, idx in enumerate([i, j]):
                    if joint[pos] == 0:
                        continue
                    conditional = [
                        w / px[idx] if a == idx else Rat(0)
                        for a, w in zip(labels, weights)
                    ]
                    require(sum(conditional) == 1)
                    require(
                        tuple(
                            sum(w * x[r] for w, x in zip(conditional, targets))
                            for r in range(2)
                        )
                        == q[idx]
                    )
        STATS["conditional_tilts"] += 9
    # Posterior likelihood replacement at a state chosen after two reveals.
    for node in range(3):
        members = [i for i, j in enumerate(labels) if j == node]
        for probe in range(4):
            base = Rat(10 * node - probe, 3)
            tests = [base + Rat((i + 1) * (probe + 1), 20000) for i in members]
            avg = sum(weights[i] * v0 for i, v0 in zip(members, tests)) / px[node]
            require(max(abs(v0 - avg) for v0 in tests) <= Rat(1, 1000))
            STATS["agreement_tests"] += 1
    # Markov/median inequalities on discrete laws, including exact binomial tails.
    for n in range(1, 25):
        bad = sum(
            Rat(math.comb(n, j) * 7 ** (n - j), 8**n)
            for j in range((n + 1) // 2, n + 1)
        )
        require(bad**2 <= Rat(1, 2) ** n)
    # Terminal tangent for l(x)=x^4/4+x^2/2, exact standard moments.
    for u in range(-7, 8):
        for w in range(-7, 8):
            h = lambda z: Rat(z**4, 4) + Rat(z * z, 2)
            require((u**3 + u) * w <= h(w) + (u**3 + u) * u - h(u))
    # E[g(Z) Z - l(Z)] and E[l\'\'(Z) - l(Z)] using independent moments.
    gauss_moments = {0: 1, 2: 1, 4: 3}
    lhs = 3 * gauss_moments[4] * Rat(1, 4) + Rat(gauss_moments[2], 2)
    rhs = (
        3 * gauss_moments[2]
        + gauss_moments[0]
        - Rat(gauss_moments[4], 4)
        - Rat(gauss_moments[2], 2)
    )
    require(lhs == rhs)
    # Two-action minimax with loss rows (0,a),(b,0). The same saddle value
    # is attained by the optimal prior and by private randomization.
    for a in range(1, 10):
        for b in range(1, 10):
            v0 = Rat(a * b, a + b)
            r, s = Rat(b, a + b), Rat(a, a + b)
            require(max((1 - r) * b, r * a) == min(s * b, (1 - s) * a) == v0)
    print("Exact posterior, pair tilt, median and finite game checks passed")


def rounding_core():
    # Exact Bernstein polynomials on small rational test intervals.
    for degree in [1, 4, 9, 16, 25, 64]:
        U, lo, hi = 10, Rat(1, 8), Rat(15, 4)
        clip = lambda t: max(lo, min(hi, t))
        for i in range(41):
            x = Rat(i, 40)
            mass = [
                math.comb(degree, k) * x**k * (1 - x) ** (degree - k)
                for k in range(degree + 1)
            ]
            support = [U * (Rat(2 * k, degree) - 1) for k in range(degree + 1)]
            require(sum(mass) == 1 and dot(mass, support) == U * (2 * x - 1))
            var = dot(mass, [(t - U * (2 * x - 1)) ** 2 for t in support])
            require(var == 4 * U**2 * x * (1 - x) / degree)
            ans = dot(mass, [clip(t) for t in support])
            require(lo <= ans <= hi and (ans - clip(U * (2 * x - 1))) ** 2 <= var)
            STATS["bernstein"] += 1
    # Total variation bound for cumulating rounded probabilities.
    for bits0 in [8, 12, 16]:
        N0 = 2**bits0
        raw = [Rat(k * k + 2, 3 * k + 1) for k in range(1, 20)]
        total = sum(raw)
        cdf, prev = Rat(0), Rat(0)
        variation = Rat(0)
        for p in raw:
            cdf += p / total
            nxt = Rat(int(cdf * N0), N0)
            require(prev <= nxt <= 1)
            variation += abs(p / total - (nxt - prev))
            prev = nxt
        require(prev == 1 and variation <= Rat(len(raw) * 2, N0))
    # Exponent arithmetic in the bit simulation. Exponents here multiply log N.
    require(2000 + 2 * 61000 < 140000)
    require(140000 + 10 + 10000 + 20 < 160000)
    require(160000 + 3 - 1000000 < -100)
    require(210000 - 1000000 < -62000)
    require(5000 - 150000 // 2 + 1 < -68000)
    require(9122 - 60000 + 1 < -12000)
    require(5000 + 200 - 12000 + 1 < -6000)
    require(4000 + 5 - 12000 + 1 < -6000)
    # For N >= 2**2000000 and d <= N, even the determinant ratio
    # (C/c)**d costs at most N**(2*N) in the stated Taylor estimate.
    require(1100 - 500 - 1 > 500)
    for n0 in (16, 256, 10**8):
        require(500 * n0**1100 > 2 * n0 + 1000000)
    for degree in [36, 80, 140]:
        for x in [-4, -2, 2, 4]:
            approx = sum(Rat(x**k, math.factorial(k)) for k in range(degree + 1))
            exact_error_bound = Rat(
                2 * abs(x) ** (degree + 1), math.factorial(degree + 1)
            )
            require(
                abs(float(approx) - math.exp(x)) <= float(exact_error_bound) + 1e-13
            )
    print("Rational projection, discretization and finite-bit bounds passed")


def adaptive_partitions(rng):
    # Simulate by revealed part membership and totals only. Full hidden
    # labels are reserved for checking balance and the two true answers.
    r, g, h = 16, 4, 2
    m = 32 * r * g
    size = r * m
    d = size * h
    hidden = []
    for _ in range(h):
        labels = list(range(r)) * m
        rng.shuffle(labels)
        hidden.append(labels)
    previous = 0
    factor = 16 * (d + 1) ** 2
    for j in range(h):
        visible = []
        for epoch in range(r // 4):
            first = 2 * epoch
            # A pair (start, length) specifies a cyclic interval of public
            # element indices. On past blocks use the exposed optimal set.
            batch = tuple(
                tuple(((previous + epoch*137 + b*11) % size, length)
                      for b in range(j, h))
                for length in (0, 1, size, (previous + 3) % size, size // 2)
            )
            require(len(visible) == first)
            visible.extend([tuple(i for i, t in enumerate(hidden[j]) if t == part)
                            for part in (first, first + 1)])
            replies = []
            for query in batch:
                start, length = query[0]
                prefix = [sum((i-start) % size < length for i in group)
                          for group in visible]
                # Any completion with the correct total gives the same
                # restricted formula. Pack the residual in an ignored slot.
                surrogate = prefix + [length - sum(prefix)] + [0]*(r-len(prefix)-1)
                later = sum(v for _, v in query[1:])
                sim = block(surrogate, g, d, factor**(h-1-j), 0, later, len(prefix))
                past = [[0] * (r - 1) + [m] for _ in range(j)]
                for b in reversed(range(j)):
                    sim = block(past[b], g, d, factor**(h-1-b), sim,
                                (j-1-b)*m + length + later)
                replies.append(sim)
                full = past[:]
                for b, (start, length) in enumerate(query, j):
                    counts = [0]*r
                    for i in range(length):
                        counts[hidden[b][(start+i) % size]] += 1
                    full.append(counts)
                require(full[j][:len(prefix)] == prefix)
                counts = full[j][first:]
                balanced = all(16*abs(len(counts)*x-sum(counts)) <= g*len(counts)
                               for x in counts)
                for bit in (0, 1):
                    actual = bit
                    for b in reversed(range(h)):
                        actual = block(full[b], g, d, factor**(h-1-b), actual,
                                       sum(map(sum, full[b+1:])))
                    require(not balanced or actual == sim, "leak under balance")
                    STATS["unbalanced_differences"] += int(actual != sim)
                STATS["uniform_queries"] += 1
                STATS["uniform_balanced"] += int(balanced)
            previous = sum((i+1)*z for i, z in enumerate(replies))
            STATS["frozen_batches"] += 1
    require(STATS["uniform_balanced"] >= 16 and STATS["frozen_batches"] == h*r//4)


def exact_layer_checks(rng):
    # Compare closed-form optimized chain scores with the entire state product.
    for r in (16, 20, 24):
        g = 4
        m = 32 * r * g
        d = m * r + 4
        tau, sigma, gamma = m // 2 - g, m // 2 - g // 4, r * g // 4
        H = 5
        A = 4 * (d + 1) * H
        c = (0, 5, 2, 1)
        require(is_sub(c))
        for _ in range(12):
            x = [rng.randint(0, m) for _ in range(r)]
            x[-1] = rng.choice((sigma - 1, sigma, sigma + 1))
            for y in range(4):

                def value(l):
                    if l == -1:
                        return sigma - x[-1]
                    return l * tau + gamma - sum(x[-l:]) if l else 0

                def extra(l):
                    return c[y] if l == -1 else H * count(y) * (1 if l == 0 else -1)

                brute = min(
                    A * (sum(x) + g // 2 + value(a) + value(b)) + extra(a)
                    for a in [0, -1, *range(2, r + 1, 2)]
                    for b in [0, -1, *range(1, r + 1, 2)]
                )
                require(brute == block(x, g, d, H, c[y], count(y)))
                STATS["brute_chain_minima"] += 1
        # Explicit strictly positive mixed difference at a switching boundary.
        X = [0] * (r - 1) + [sigma]
        for h0 in (-1, 0, 1):
            X[-1] = sigma + h0

            def v(n, y):
                return block(X[:-1] + [n], g, d, H, c[y], count(y))

            mid = X[-1]
            require(2 * v(mid, 0) >= v(mid - 1, 0) + v(mid + 1, 0))
            require(v(mid, 1) - v(mid, 0) >= v(mid + 1, 1) - v(mid + 1, 0))
            if h0 == 0:
                require(2 * v(mid, 0) > v(mid - 1, 0) + v(mid + 1, 0))


def solver_margins(rng):
    for d in (2, 3, 4, 10, 1000, 10**9, 10**30):
        logN = 2000000 * math.log(2) + 20 * math.log(d + 2)
        C = 10**6 * math.sqrt(d)
        require(0.5 + 2 / 10 <= 0.8 and 5 / C <= 0.08)
        require((4000 * logN - 2) * math.log(0.8) + math.log(5 * d) < -300 * logN)
        require(42 * d * C <= 1e12 * d**1.5)
        require(
            10**8 * d * logN**1.5 + 100 * 10**4 * math.sqrt(d) * logN**2
            <= 10**9 * d * logN**2
        )
        require(42 * d + 5 * 10**7 * d * logN**4 <= d * logN**6)
        require(2 * 10**9 * d / C <= 10**4 * math.sqrt(d))
        require(1e8 * d + 100 * 2e3 * math.sqrt(d) <= 1e9 * d)
        radius = 10**11 * d * logN**1.5
        theta = (1 / (4096 * 100 * radius)) ** (2 / 3)
        require(11 * 128 * (4096 * radius) ** 2 * theta**3 <= 1 and 0 < theta < 0.5)
        require(20000 * logN > (200 + 5001) * logN)
        require((2 + 2 * math.log(d + 2)) / 2 < logN)
        for k in range(1, math.ceil(math.log(2 * d)) + 1):
            K = math.ceil(1e6 * k * logN / math.log(2 * d))
            rho = (2 * d) ** (-1 / k) / 64
            require(K * math.log(2 * rho) <= -1e6 * logN)
            require(K * math.log(2 * d) < 1000001 * k * logN)
            require(1 / 256 - 4 / 100000 > 3 * math.exp(-min(100, logN)))
            require(2 * rho**2 / (1 - rho**2) < 0.02)
        require(-0.5 * 100**2 + 61 < -400)
        require(4 - 2 * (10**4) ** 2 < -200000)
        require(4 + 1000 - 15000 < -10000)
        require(50000 * math.log(2) > 30001)
        require((16 / 4096 + 64 / 4096**2) < 0.02)
        require(math.log(2 * 0.125**0.5) < -0.34)  # per median group
        require(1 + math.log(1 + 1e20) < 30 * math.log(10))
        STATS["budget_dimensions"] += 1
    # Exact scalar endpoint polynomial moment with Beta(2,1) weights.
    for k in range(1, 21):
        # p=(1-x)^k has its maximum at 0 and a steep derivative.
        val = sum(Rat(2 * (-1) ** j * math.comb(k, j), j + 2) for j in range(k + 1))
        require(val == Rat(2, (k + 1) * (k + 2)) and val >= Rat(1, 128 * (k + 1) ** 6))
    # Nonnegative martingale, exact enumeration with asymmetric large jumps.
    for prob in (Rat(1, 2), Rat(1, 31), Rat(1, 4097)):
        bag = [(Rat(1), Rat(1), Rat(0), False)]
        for _ in range(6):
            nxt = []
            for mass, y, sq, hit in bag:
                for p, z in ((prob, y * (1 + 1 / prob) / 2), (1 - prob, y / 2)):
                    nxt.append((mass * p, z, sq + (y - z) ** 2, hit or z > 4))
            bag = nxt
        require(sum(m * y for m, y, s, h in bag) == 1)
        require(sum(m for m, y, s, h in bag if h) <= Rat(1, 4))
        require(sum(m for m, y, s, h in bag if s <= 1024) >= Rat(1, 2))
    # Noncommuting covariance likelihood, fourth moment by the quadratic form
    # in the original basis and independently by the diagonal fourth moment formula.
    for _ in range(500):
        ang = rng.uniform(-3, 3)
        a, b = (1 + rng.uniform(-0.013, 0.013) for _ in range(2))
        m = (rng.uniform(-1, 1), rng.uniform(-1, 1))
        C = spectral(ang, a, b)
        H = sub(mul(4, inv(C)), mul(3, I))
        u = mul(4, mv(inv(C), m))
        direct = (
            -2 * math.log(det(C))
            - 0.5 * math.log(det(H))
            - 2 * dot(m, mv(inv(C), m))
            + 0.5 * dot(u, mv(inv(H), u))
        )
        diag = sum(
            -1.5 * math.log(t)
            - 0.5 * math.log(4 - 3 * t)
            + 6 * dot(m, unit(w)) ** 2 / (4 - 3 * t)
            for t, w in [(a, ang), (b, ang + math.pi / 2)]
        )
        close(direct, diag, 1e-11)
        require(0 <= diag + 1e-12 <= 8 * dot(m, m) + 0.01)
    print(
        "Numerical budgets, endpoint integrals, exact martingale trees and likelihoods passed"
    )


def chart_case(x):
    # Variational optimum gap in a quadratic instance with arbitrary factor.
    b = 1 + x[0]
    p = 10 ** (6 * x[1] - 3)
    q = 10 ** (6 * x[2] - 3)
    m = 100 * x[3] - 50
    old = 0.5 * (p * p + q * q + m * m - 2) - math.log(p * q)
    new = 0.5 * (b * (p * p + q * q + m * m) - 2) - math.log(b * p * q)
    price = b * old + (b - 1) * math.sqrt(max(0, 4 * old)) + 2 * (b - 1 - math.log(b))
    require(old >= -1e-9 and new <= price + 1e-8 * (1 + price))
    require(old >= p + q - 2 - math.log(p * q) - 1e-9 * (1 + old))
    y = 2 + 10 ** (10 * x[4] - 5)
    require(y / 8 <= y - 1 - math.log(y))
    C = 5 + 30 * x[5]
    clipped = min(C, (1 + y) / 2)
    require(math.log(((1 + y) / 2) / clipped) <= y / C + 1e-12)
    # Covariance perturbation from the proposal and a noncommuting local step.
    r = 1 / 4096
    den = spectral(5 * x[6], 0.125 + x[7], 0.126 + 8 * x[8])
    pert = mul(r * x[9], quadratic(unit(6 * x[10])))
    tgt = add(den, pert)
    relative = mm(inv(den), mm(mm(tgt, tgt), inv(den)))
    require(norm(sub(relative, I)) <= 16 * r + 64 * r * r + 1e-11)
    # Suffix whitening and covariance restoration, with a noncommuting suffix.
    S = mul(0.48, quadratic(unit(x[1] * 6)))
    inc = mul(0.49, quadratic(unit(x[2] * 6)))
    t = x[11] / 64
    Ci = sub(I, mul(t * t, S))
    combined = add(mul(t * t, sub(I, inc)), sub(Ci, mul(t * t, I)))
    require(norm(sub(combined, sub(I, mul(t * t, add(S, inc))))) < 1e-11)
    # Positive-form comparison for the directional lower bound in the frame argument.
    M = spectral(x[4] * 6, 0.9 + x[0], 1 + x[2])
    # M_s between M/2 and 2M, non-commuting.
    a = unit(x[5] * 6)
    Ms = add(mul(0.5, M), mul(1.5 / dot(a, mv(inv(M), a)), quadratic(a)))
    v = (1, 0)
    A, B = 100 * x[8], 20 * x[9] - 10
    direction = (A - t, B)
    pay = dot(v, mv(Ms, direction))
    lower = 0.45 * M[0] * A - 3 * t * M[0] - 4 * math.sqrt(M[0]) * abs(B)
    require(pay + 1e-9 >= lower)
    return (new / max(1e-10, price), norm(sub(relative, I)), lower - pay), int(
        new > b * old + 0.001
    )


def local_prox_case(x):
    # 1D box, exact optima at each step. Covers both changing active faces.
    a = 10 ** (4 * x[0] - 2)
    c = 8 * x[1] - 4
    u = 2 * x[2] - 1
    v = 2 * x[3] - 1
    w = 10 ** (6 * x[4] - 3)
    t = 0.01 + 0.4 * x[5]
    proj = lambda z: max(-1, min(1, z))

    def trial(t):
        y = u + t * (v - u)
        kap = w * t * t / (1 - t)
        z = proj((y + kap * a * c) / (1 + kap * a))
        return y, kap, z

    y, kap, z = trial(t)
    yp, kapp, zp = trial(t + 1e-5)
    require(abs(z - zp) <= abs(y - yp) + a * (1 + abs(c)) * abs(kap - kapp) + 1e-11)
    # Inexact gradient steps with additive perturbations and a geometric budget.
    hess = a + 1 / kap
    step = (0.05 + 0.94 * x[6]) / hess
    theta = 1 - hess * step
    zz, eps = y, 0.01 * x[7]
    e = abs(y - z)
    for j in range(5):
        grad = a * (zz - c) + (zz - y) / kap
        zz = proj(zz - step * (grad + eps * (2 * x[8 + j] - 1)))
        e = theta * e + step * eps
        require(abs(zz - z) <= e + 1e-10)
    # Check that a rejected prediction separates the whole compatible interval.
    m = 2 * x[10] - 1
    rad = 0.03
    y = u + t * (m - u)
    lo, hi = max(-1, y - rad), min(1, y + rad)
    best = proj(c)
    sol = max(lo, min(hi, c))
    obj = lambda x: a * (x - c) ** 2 / 2
    failed = obj(sol) > (1 - t) * obj(u) + t * obj(best) + 1e-10
    if failed:
        require(t * abs(best - m) >= rad - 1e-10, "separation", x)
    return (abs(z - zp), abs(zz - z), obj(sol) - (1 - t) * obj(u) - t * obj(best)), int(
        failed
    )


def adaptive_search(deadline, rng):
    groups = [
        (reverse_case, 13),
        (signal_case, 13),
        (allocation_case, 39),
        (family_case, 13),
        (chart_case, 12),
        (local_prox_case, 13),
    ]
    archive = [[(-math.inf, None) for _ in range(3)] for _ in groups]
    killed = [0] * len(groups)
    n = 0
    while time.monotonic() < deadline or n < 240:
        for _ in range(12):
            j = n % len(groups)
            f, size = groups[j]
            target = (n // len(groups)) % 3
            base = archive[j][target][1]
            if base is None or rng.random() < 0.28:
                x = [rng.random() for i in range(size)]
            else:
                x = base[:]
                STATS["mutations"] += 1
                step = 10 ** rng.uniform(-5, -0.1)
                for _ in range(rng.randint(1, 6)):
                    k = rng.randrange(size)
                    x[k] = max(0, min(1, x[k] + rng.gauss(0, step)))
            try:
                scores, control = f(x)
            except Exception:
                print("Reproduce with", f.__name__, x)
                raise
            for k, s in enumerate(scores):
                require(math.isfinite(s), f.__name__)
                if s > archive[j][k][0]:
                    archive[j][k] = (s, x[:])
                    STATS["records"] += 1
            killed[j] += control
            n += 1
        # Balance the discrete attacks with the numerical ones.
        block_test(rng)
        if n % 60 == 0:
            f = randomized_table(rng.randint(2, 6), rng)
            require(is_sub(f))
            simulate_phases(f, rng)
            extension_test(f, rng)
        if n % 600 == 0:
            transcripts(rng)
    STATS["analytic_trials"] = n
    for j, (f, _) in enumerate(groups):
        for k, (s, x) in enumerate(archive[j]):
            require(f(x)[0][k] == s, "replay", f.__name__, k)
        print(f.__name__, "trials", n // len(groups), "stress events", killed[j])
    # Stress-event frequencies are diagnostic. Correctness uses the predicates.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=144792)
    args = parser.parse_args()
    require(math.isfinite(args.seconds) and 0 < args.seconds <= 3600)
    start = time.monotonic()
    rng = random.Random(args.seed)
    print("seed", args.seed, "budget", args.seconds, flush=True)
    discrete_core(rng)
    lower_core()
    rounding_core()
    posterior_tests()
    adaptive_partitions(rng)
    exact_layer_checks(rng)
    transcripts(rng)
    exact_polynomial()
    temperatures_and_prox(rng)
    conditional_means(rng)
    elementary_checks()
    solver_margins(rng)
    adaptive_search(start + max(0, args.seconds - 0.35), rng)
    print(" ".join("%s=%d" % (k, v) for k, v in sorted(STATS.items())))
    print("PASS finite falsification only, elapsed %.3fs" % (time.monotonic() - start))


if __name__ == "__main__":
    main()
