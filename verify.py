#!/usr/bin/env python3
"""Finite adversarial checks. Python 3.8+, standard library, deterministic workloads.
The rescaled Gaussian experiments adapt the shrinking-frame tests of Peng and Wu
(doi:10.5281/zenodo.25499982). No external modules or input files are used.
These tests do not run the asymptotic algorithm or certify the analytic proof.
"""

import itertools
from collections import Counter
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
    # As in Appendix A5, approximate Bernstein coefficients before powers.
    # The example is an exact matrix test, with a rational eigenbasis.
    rot = (Rat(3, 5), Rat(-4, 5), Rat(4, 5), Rat(3, 5))

    def diag(x, y):
        return mm(mm(rot, (x, 0, 0, y)), tp(rot))

    X = diag(Rat(1, 5), Rat(7, 8))
    for j in (2, 8, 36, 72):
        coef = [min(Rat(1), max(Rat(0), 4 * Rat(k, j) - 2)) for k in range(j + 1)]
        big = [mul(c, I) for c in coef]
        while len(big) > 1:
            big = [add(mm(sub(I, X), u), mm(X, v)) for u, v in zip(big, big[1:])]

        def bern(t):
            return sum(
                a * math.comb(j, k) * t**k * (1 - t) ** (j - k)
                for k, a in enumerate(coef)
            )

        require(big[0] == diag(bern(Rat(1, 5)), bern(Rat(7, 8))))
        require(all(v.denominator.bit_length() <= 16 * j + 20 for v in big[0]))
    for i in range(-24, 25):
        x = Rat(i, 3)
        deg = 120
        v = sum(x**k / math.factorial(k) for k in range(deg + 1))
        require(2 * abs(x) ** (deg + 1) / math.factorial(deg + 1) < Rat(1, 2**150))
        close(float(v), math.exp(x), 1e-14)
        y = Rat(48 + i, 32)
        t = (y - 1) / (y + 1)
        logy = 2 * sum(t ** (2 * k + 1) / (2 * k + 1) for k in range(80))
        close(float(logy), math.log(y.numerator / y.denominator), 1e-14)

    # A negative pivot and a zero diagonal with nonzero row must be rejected.
    def psd(a, b, c):
        if a < 0 or c < 0:
            return False
        if a == 0:
            return b == 0
        return c - b * b / a >= 0

    for x, y, z in itertools.product(range(-3, 7), repeat=3):
        a, b, c = Rat(x, 3), Rat(y, 4), Rat(z, 5)
        require(psd(a, b, c) == (a >= 0 and c >= 0 and a * c >= b * b))
        for R in (1, 2, 4):
            u, v = abs(a), abs(b)
            require(
                ((R * R - u - v) >= 0 and (R * R - u - v) ** 2 >= 4 * u * v)
                == (math.sqrt(u) + math.sqrt(v) <= R + 1e-12)
            )
            STATS["guard_arithmetic"] += 1
    # Rounding only the squared inequality would accept an oversized frame.
    require((1 - 9 - 0) ** 2 >= 0 and 1 - 9 - 0 < 0)

    # Truncated clipped scalar and normal grids compared with exact cell
    # integrals in floating point, including the boundary of the tilt.
    def phi(z):
        return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)

    def cdf(z):
        return (1 + math.erf(z / math.sqrt(2))) / 2

    def mass(x, y, L):
        if not L:
            return cdf(y) - cdf(x)
        a = max(-L, x)
        b = min(y, L)
        mid = (cdf(b) - cdf(a) + (phi(a) - phi(b)) / L) if a < b else 0
        return mid + 2 * max(0, cdf(y) - cdf(max(x, L)))

    for L in (0, 2, 4):
        for bits0 in range(2, 9):
            h = 2.0**-bits0
            left = [-8 + k * h for k in range(int(16 / h))]
            vals = [
                h * phi(x + h / 2) * (1 + min(1, max(-1, (x + h / 2) / L)) if L else 1)
                for x in left
            ]
            dy = 1 << (3 * bits0)
            a = old = 0
            error = 0
            total = math.fsum(vals)
            for x, v in zip(left, vals):
                a += v
                new = dy if x == left[-1] else min(dy, math.floor(a / total * dy))
                error += abs((new - old) / dy - mass(x, x + h, L))
                require(new >= old)
                old = new
            require(old == dy and error < 3 * h)
            STATS["grid_laws"] += 1


def sym(A):
    return mul(0.5, add(A, tp(A)))


def exponential(A):
    t = 0.5 * tr(A)
    b = math.hypot(0.5 * (A[0] - A[3]), A[1])
    return mul(
        math.exp(t),
        add(mul(math.cosh(b), I), mul(math.sinh(b) / b if b else 1, sub(A, mul(t, I)))),
    )


def sfm_gaussian_scores(rng):
    """Actual 2-element prefix objective with a noncommuting physical frame.
    Integrate the linear and absolute-value ridges and compare to score identities.
    Also test directional derivatives on affine-invariant SPD geodesics.
    """
    sqrt = math.sqrt

    def gaussian(z):
        return math.exp(-z * z / 2) / sqrt(2 * math.pi)

    def vec():
        return tuple(rng.uniform(-0.7, 0.7) for _ in range(2))

    for rep in range(120):
        f = randomized_table(2, rng)
        D = 4
        Q = D**12
        scale0 = max(1, scale(f, range(4), 2))
        table = [
            (v - f[0]) * Q // scale0 + count(j) * (2 - count(j))
            for j, v in enumerate(f)
        ]
        require(is_sub(table))
        _, a, b, c = [z / (10 * D**2 * Q) for z in table]
        gap = a + b - c
        linear = (a - gap / 2, b - gap / 2)
        t = 2 * D / (10 * D**2)
        ridges = [(gap / 2, (1.0, -1.0), 0.0)] + [
            (t, v, r) for v in ((1.0, 0.0), (0.0, 1.0)) for r in (0.0, 1.0)
        ]

        def real_value(y):
            return (
                2
                - 2 * t
                + dot(linear, y)
                + sum(w * abs(dot(v, y) - r) for w, v, r in ridges)
            )

        for y in (vec(), (0.0, 0.0), (1.0, 1.0), (0.25, 0.25), (-1.1, 2.7)):
            greedy = (
                a * y[0] + (c - a) * y[1] if y[0] >= y[1] else b * y[1] + (c - b) * y[0]
            )
            close(
                real_value(y),
                2 + greedy + 2 * t * sum(max(0, -x, x - 1) for x in y),
                1e-14,
            )
        angle = rng.uniform(-3.1, 3.1)
        p, q = [10 ** rng.uniform(-0.9, 0.47) for _ in range(2)]
        P = spectral(angle, p, q)
        R = (
            rng.uniform(0.4, 1.4),
            rng.uniform(-0.38, 0.38),
            rng.uniform(-0.28, 0.28),
            rng.uniform(0.4, 1.4),
        )
        x, u = vec(), vec()
        sigma = 10 ** rng.uniform(-1.5, -0.1)
        mu = 0.12
        A = 2.0 ** rng.randint(-3, 5)

        # Exact formula for the mean and the two Gaussian derivative scores.
        def objective(u, P):
            y = add(x, mv(R, u))
            score = 2 - 2 * t + dot(linear, y)
            grad = mv(tp(R), linear)
            Hess = (0.0,) * 4
            for w, v, r in ridges:
                h = mv(tp(R), v)
                m = dot(v, y) - r
                s = math.hypot(sigma * norm(v), norm(mv(tp(P), h)))
                z = m / s
                slope = math.erf(z / sqrt(2))
                score += w * (2 * s * gaussian(z) + m * slope)
                grad = add(grad, mul(w * slope, h))
                Hess = add(Hess, mul(w * 2 * gaussian(z) / s, outer(h, h)))
            K = mm(R, P)
            score = A * (score + 0.5 * mu * (dot(y, y) + dot(K, K))) - math.log(det(P))
            grad = mul(A, add(grad, mul(mu, mv(tp(R), y))))
            Hess = mul(A, add(Hess, mul(mu, mm(tp(R), R))))
            return score, grad, sub(sym(mm(Hess, P)), inv(P)), Hess

        base, g, F, Hess = objective(u, P)
        du = vec()
        V = spectral(angle + 0.67, *vec())
        dt = 2e-6
        S = spectral(angle, sqrt(p), sqrt(q))
        Z = mm(mm(inv(S), V), inv(S))

        def along(gamma):
            W = mm(mm(S, exponential(mul(gamma, Z))), S)
            return objective(add(u, mul(gamma, du)), W)[0]

        numeric = (along(dt) - along(-dt)) / (2 * dt)
        predicted = dot(g, du) + dot(F, V)
        close(numeric, predicted, 2e-7)
        riem = mm(mm(P, F), P)
        close(dot(mm(mm(inv(P), riem), inv(P)), V) + dot(g, du), predicted, 3e-10)
        g1 = objective(add(u, mul(dt, du)), P)[1]
        g2 = objective(sub(u, mul(dt, du)), P)[1]
        for left, right in zip(mul(1 / (2 * dt), sub(g1, g2)), mv(Hess, du)):
            close(left, right, 1e-7)
        # Actual ordinary row scores at fixed observation, including both
        # off-diagonal entries and the log determinant.
        y = vec()

        def logdensity(v, B):
            z = mv(inv(B), sub(y, v))
            return -0.5 * dot(z, z) - math.log(det(B))

        z = mv(inv(P), sub(y, u))
        gm = mv(inv(P), z)
        gf = sym(mm(inv(P), sub(outer(z, z), I)))
        nu = (
            logdensity(add(u, mul(dt, du)), add(P, mul(dt, V)))
            - logdensity(sub(u, mul(dt, du)), sub(P, mul(dt, V)))
        ) / (2 * dt)
        close(nu, dot(gm, du) + dot(gf, V), 2e-7)
        require(det(Hess) > 0 and tr(Hess) > 0)
        STATS["SPD_derivatives"] += 1
        STATS["wrong_entropy_sign"] += int(
            abs(numeric - predicted - 2 * dot(inv(P), V)) > 0.01
        )
    require(STATS["wrong_entropy_sign"] >= 85)


def continuous_margins(rng):
    # Temperature, density ratios, stationarity, separation and projection.
    for _ in range(3000):
        p = 2 ** rng.uniform(-30, 30)
        l = math.log(p)
        g = p - 1 - l
        require(g >= 0 and 2 * g + l >= math.log(2) - 1 - 1e-12 and g + l >= -1 - 1e-12)
        require(l <= math.sqrt(2 * g) + 1e-10 and l <= p / 4 + math.log(4) - 1 + 1e-12)
        z = 1 + rng.uniform(-0.032, 0.032)
        q = -1.5 * math.log(z) - 0.5 * math.log(4 - 3 * z)
        require(-1e-14 <= q <= 10 * (z - 1) ** 2 + 1e-14 and 6 / (4 - 3 * z) <= 7)
        require(math.log(1 + abs(z - 1)) <= abs(z - 1) + 1e-15)
        t = rng.random()
        s = rng.random()
        coeff = 1 / 16
        top = 1280.0
        a = 15**-1 * t
        b = s
        # Product normalization at an active eigenvalue.
        for v, extra in ((coeff, a), (1.0, 0.0), (top, -b)):
            normal = extra / v
            h = (1 + extra) / (v * v)
            close(h * v - 1 / v, normal, 1e-12)
            close(
                normal * (1 - v),
                15 * a if v == coeff else (1 - 1 / top) * b if v == top else 0,
                1e-11,
            )
        # Spectral ramp transfer under small rotations of an almost active ceiling.
        t0 = 10.0 ** rng.uniform(-8, -2)
        P = spectral(t0, top, top / 2)
        require(norm(sub(P, spectral(0, top, top / 2))) <= top * t0)
        y = unit(rng.uniform(-3, 3))
        require(y[0] ** 2 <= dot(unit(t0), y) ** 2 + 10 * t0)
        # Reverse determinant bound at arbitrary slacks.
        c = 1 + 10 * rng.random()
        e = rng.uniform(0, 1) * 16 * c * c
        require(c * c / (1 + e) >= 1 / 17)
        STATS["analytic_margin_trials"] += 1
    r = Rat(1, 1024)
    require(32 * r + 256 * r * r < Rat(32, 1000))
    require(10 * (0.032) ** 2 + 7 * (16 * r) ** 2 < math.log(2))
    require(3 * r / 4 < r and 3 - Rat(1, 2) > 2)
    # Exponents for the rejection plane, projected steps, strong convexity,
    # guards, reset errors and the finite local optimizer.
    require(600 - 1200 < -500 and 30 + 8 - 600 < -500)
    require((-21000 + 10) // 2 < -10000 and (-100 + 8) // 2 < -45)
    require(4 - 50 - 2508 // 2 == -1300 and 4 + 50 - 2508 // 2 == -1200)
    require(4 - 2600 + 1300 < -1200 and 4 - 2000 < -1200)
    require(-11000 + 4 + 4 + 460 + 8 < -10000 and -10000 + 470 + 100 + 30 < -3000)
    require(1600 - 10000 < -100 and 4 + 30 - 2000 < -400)
    require(18 < 512 / 8 and 1 / 2 < 9 / 16)
    # Negative control for omitting the current cut from the covariance budget.
    require(Rat(49, 100) <= Rat(1, 2) < Rat(49, 100) + Rat(1, 5) ** 2)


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
    D, Q = d + 2, (d + 2) ** 12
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
        return low | union(classes[i.bit_length() - 1] for i in bits(x & mask))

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
        require(
            cut
            == sum(
                h[sum(1 << j for j, w in enumerate(x) if w >= t)] for t in range(1, 11)
            )
        )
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
    require(
        STATS["merged_quotients"] and STATS["padded_masks"] and STATS["proper_pins"]
    )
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
    A, size = 2048 * r * r, r * m
    for center in range(m + 1):
        k = center % (r // 4)
        prefix = [m if i % 3 else 0 for i in range(2 * k)]
        for sign in (-1, 1):
            x = prefix + [
                max(0, min(m, center + sign * (-1) ** i))
                for i in range(r - len(prefix))
            ]
            x[-1] = max(0, min(m, center + sign))
            args = (x, g, A, [1], [(0 if sign < 0 else size, size)])
            z = low_block(*args, 0, 2 * k + 2)
            require(z == low_block(*args, size) == low_block(*args, 0), center, sign)
            STATS["low_endpoint" if sign < 0 else "high_endpoint"] += 1
        STATS["balanced_centers"] += 1
    require(STATS["low_endpoint"] == STATS["high_endpoint"] == m + 1)
    # Negative control. At the exact special pattern an early restriction is false.
    x = [0] * (r - 1) + [m]
    require(
        low_block(x, g, A, [1], [(1, size)], 2) == 2
        and low_block(x, g, A, [1], [(1, size)], 2, 2) != 2
    )
    # Exact hypergeometric masses on small urns and a two-sided tail.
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
            g = 4 * 100000 * (a + 10) * r * (d + 1).bit_length()
            m = 32 * r * g
            require(g * g / (512 * m) > (a + 6) * math.log(d + 2))
            require(
                math.log(2) + (a + 2) * math.log(d) - g * g / (512 * m) < -math.log(12)
            )
    print("Hidden-state intervals, balanced centers and urn tails passed")


def adaptive_partitions(rng):
    # Queries are frozen from the simulated transcript before exposing either
    # new part. Use intentionally small g. Only agreement under balance is tested.
    r, g, h = 16, 4, 3
    m = 32 * r * g
    size = r * m
    w = [(2048 * r * r) ** j for j in reversed(range(h))]
    hidden = []
    for _ in range(h):
        labels = list(range(r)) * m
        rng.shuffle(labels)
        hidden.append(labels)
    past = []
    seed = 0
    for j in range(h):
        visible = []
        for epoch in range(r // 4):
            first = 2 * epoch
            batch = tuple(
                tuple(
                    ((seed + epoch * 137 + b * 11) % size, length) for b in range(j, h)
                )
                for length in (0, 1, size, (seed + 3) % size, size // 2, size - 1)
            )
            require(len(visible) == first)
            for part in (first, first + 1):
                visible.append(tuple(i for i, t in enumerate(hidden[j]) if t == part))
            replies = []
            for query in batch:
                start, length = query[0]
                prefix = [
                    sum((i - start) % size < length for i in group) for group in visible
                ]
                # Only the total count on the rest is known. An artificial
                # vector stores the entire remaining total in its first slot.
                surrogate = (
                    prefix + [length - sum(prefix)] + [0] * (r - len(prefix) - 1)
                )
                totals = [(m, size)] * j + [(t, size) for _, t in query]
                sim = low_block(
                    surrogate, g, w[j], w[j + 1 :], totals[j + 1 :], 0, len(prefix)
                )
                for b in reversed(range(j)):
                    sim = low_block(past[b], g, w[b], w[b + 1 :], totals[b + 1 :], sim)
                replies.append(sim)
                full = past[:]
                for b, (start, length) in enumerate(query, j):
                    counts = [0] * r
                    for i in range(length):
                        counts[hidden[b][(start + i) % size]] += 1
                    full.append(counts)
                require(full[j][: len(prefix)] == prefix)
                require(totals == [(sum(x), size) for x in full])
                unknown = full[j][first:]
                ok = all(
                    16 * abs(len(unknown) * x - sum(unknown)) <= g * len(unknown)
                    for x in unknown
                )
                if ok:
                    size0 = sum(full[j])
                    category = {0: "empty", size: "full", 1: "one", size - 1: "all_but_one"}
                    STATS["balanced_" + category.get(size0, "interior")] += 1
                for bit in (0, 1):
                    actual = bit
                    for b in reversed(range(h)):
                        actual = low_block(
                            full[b], g, w[b], w[b + 1 :], totals[b + 1 :], actual
                        )
                    require(not ok or actual == sim, "balanced leak")
                    STATS["unbalanced_differences"] += int(actual != sim)
                STATS["uniform_queries"] += 1
                STATS["uniform_balanced"] += int(ok)
            seed = sum((i + 1) * z for i, z in enumerate(replies))
            STATS["frozen_batches"] += 1
        past.append([0] * (r - 1) + [m])
    require(
        STATS["uniform_balanced"] >= 2 * h * r // 4
        and STATS["frozen_batches"] == h * r // 4
    )


def brute_weighted(rng):
    # Enumerate the product of the two chains without separating the minima.
    # Check exact transitions near every regular threshold and both sides of ties.
    for r in (16, 20, 24):
        for g in (4, 16, 400):
            m = 32 * r * g
            sigma, tau, gamma = m // 2 - g // 4, m // 2 - g, r * g // 4
            A = 2048 * r * r
            size = r * m
            for _ in range(35):
                anchor = rng.choice((0, sigma, tau, m, tau + g // 8))
                x = [max(0, min(m, anchor + rng.randint(-g, g))) for _ in range(r)]
                x[-1] = rng.choice((sigma, sigma + 1, sigma - 1, m, 0))

                def term(l):
                    if l == -1:
                        return sigma - x[-1]
                    return l * tau + gamma - sum(x[-l:]) if l else 0

                for y in (0, 1, size // 2, size):
                    child = abs(y - size // 3)

                    def extra(l):
                        return child if l == -1 else y if l == 0 else size - y

                    brute = min(
                        A * (sum(x) + g // 2 + term(i) + term(j)) + extra(i)
                        for i in (0, -1, *range(2, r + 1, 2))
                        for j in (0, -1, *range(1, r + 1, 2))
                    )
                    require(brute == low_block(x, g, A, [1], [(y, size)], child))
                    STATS["brute_chain_minima"] += 1
            # Deliberately force switching mixed slopes. Child y -> 1-y.
            for n in (sigma - 1, sigma, sigma + 1, tau, m - 2):

                def ev(a, y):
                    return low_block([0] * (r - 1) + [a], g, A, [1], [(y, 1)], 1 - y)

                require(2 * ev(n, 0) >= ev(n - 1, 0) + ev(n + 1, 0))
                require(ev(n, 1) - ev(n, 0) >= ev(n + 1, 1) - ev(n + 1, 0))
                if n == sigma:
                    require(2 * ev(n, 0) > ev(n - 1, 0) + ev(n + 1, 0))
                    STATS["strict_switches"] += 1


def square_root_checks(trials, seed):
    """Rescaled tests of the Gaussian construction and component checks."""
    import collections
    from fractions import Fraction as F
    import functools
    import math
    import random

    from math import exp, log, log1p, sqrt, fsum, hypot, erf, erfc, pi, sin, cos

    counts = collections.Counter()
    worst = collections.defaultdict(float)

    def check(condition, *why):
        if not condition:
            raise AssertionError(why)

    def close(name, err, limit):
        check(math.isfinite(err) and abs(err) <= limit, name, err, limit)
        worst[name] = max(worst[name], abs(err))

    def nodes(n, rho):
        c = type(rho)(2)
        out = []
        for i in range(1, n + 1):
            c = c * (n - i + 1) / (n + i)
            out.append((rho * i * i / (n * n), c, c / (4 * i * i), c if i % 2 else -c))
        return out

    def algebra():
        for n in list(range(1, 21)) + [26, 32, 40]:
            row = nodes(n, F(1, 64))
            for k in range(n):
                check(
                    sum(c * t**k for t, _, _, c in row) == int(k == 0), "endpoint", n, k
                )
                counts["rational_moments"] += 1
            check(sum(g for _, _, g, _ in row) <= 1, "tangent mass")
            for t, b, g, c in row:
                check(
                    0 < b == abs(c) <= 2 and g * t == b * F(1, 256 * n * n), "weights"
                )
        # Exact scalar slack and frozen derivative at rational switches.
        for r in [F(i, 2) for i in range(-4, 13)]:
            for t in [F(0), F(1, 4), F(2), max(0, r) ** 2]:
                for x in [F(i, 3) for i in range(-18, 19)] + (
                    [(r * r - t) / (2 * r)] if r > 0 else []
                ):
                    y = max(0, max(r, 0) ** 2 - t)
                    new = max(0, max(r - x, 0) ** 2 - t - x * x)
                    slopes = ([0] if not y else []) + (
                        [-2 * r] if r > 0 and r * r >= t else []
                    )
                    check(all(new >= y + g * x for g in slopes), "support", r, t, x)
                    if r > 0:
                        sw = (r * r - t) / (2 * r)
                        check((new > 0) == (x < sw), "switch")
                        check((max(0, r - x) ** 2 == t + x * x) == (x == sw), "tie")
                    else:
                        check(new == 0, "inactive replacement")
                    counts["rational_slacks"] += 1
        for j in range(-60, 601):
            l = 2.0**j
            z = sqrt(1 + l)
            # Stable evaluation of the radial function and its conjugate gap.
            delta = l / (1 + z)
            dual = log1p(delta / 2)
            check(
                min(delta - dual, dual) >= log1p(2 * l) / 8 - 1e-14, "radial bound", j
            )
            check((1 + z) ** 2 >= 1 + l - 1e-14 * (1 + l), "rank one")
        # A control where the previous square-root penalty cannot pay a fixed
        # multiple of the log for an arbitrarily large second endpoint.
        check(512 * (1 - 1 / sqrt(1 + 2.0**200)) < 18 * log1p(2.0**201), "control")
        for h in (16, 17, 25, 50, 100, 1000):
            lam = h**4
            lev = 5 * lam
            check(
                64 * (lev + 1) * (1 + lev * (10000 * lam + 1))
                < (2**16 * h**6) ** 2 / 8,
                "covariance constants",
            )
            check((10000 * lam / 2 - 2) / 16 > 300 * lam * log(2), "guard threshold")
            check((10000 * lam / 2 + 2) / 16 < 460 * lam * log(2), "active price")
            check(
                2**70 > 2 * 2**22 and (2**70 - 2**22) * 2**-45 / 1024 > 1024,
                "count vs horizon",
            )

    def plus(x, y, a=1.0):
        return (x[0] + a * y[0], x[1] + a * y[1])

    def times(x, a):
        return x[0] * a, x[1] * a

    def dot(x, y):
        return x[0] * y[0] + x[1] * y[1]

    def dist(x, y):
        return hypot(x[0] - y[0], x[1] - y[1])

    def clip_poly(poly, u, b):
        """Intersect a closed polygon with u.z >= b."""
        out = []
        p = poly[-1]
        a = dot(u, p) - b
        for q in poly:
            t = dot(u, q) - b
            if (a < 0) != (t < 0):
                out.append(plus(p, plus(q, p, -1), a / (a - t)))
            if t >= 0:
                out.append(q)
            p, a = q, t
        return out

    def minimize(poly, fg):
        """Return an incumbent and its attained value, an upper bound on the minimum."""
        val = math.inf
        for _ in range(150):
            x = (
                fsum(p[0] for p in poly) / len(poly),
                fsum(p[1] for p in poly) / len(poly),
            )
            f, g = fg(x)
            if f < val:
                val, z = f, x
            if max(dot(g, plus(x, p, -1)) for p in poly) < 3.0e-11:
                break
            sub = clip_poly(poly, times(g, -1), -dot(x, g))
            if not sub:
                break
            poly = sub
        return z, val

    def phi(a, s, t):
        return max(0.0, max(0.0, 4 * a - s) ** 2 - t) / (16 * a * a)

    BETA = 512.0
    TAU = 0.0001

    class Predict:
        def __init__(self, box):
            self.poly = box
            self.rows = []
            self.D = 1.0
            self.lin = self.off = self.v2 = self.paid = 0.0
            self.y2 = self.reward = 0.0

        def fg(self, z, price=None, base=None, new=None):
            x, y = z
            val = 0.5 * (BETA * y * y + TAU * x * x) + self.lin * x + self.off
            g = (TAU * x + self.lin, BETA * y)
            for e, b, a, t, _ in self.rows:
                s = dot(e, z) - b
                if base is not None:
                    r = 4 * a - dot(e, base) + b
                    if r <= 0:
                        continue
                    t = (0.5 * (r + t / r)) ** 2
                part = phi(a, s, t)
                val += part
                if part:
                    g = plus(g, e, -(4 * a - s) / (8 * a * a))
            if price is not None:
                u = x - price
                l = u * u / self.D
                den = 1 + sqrt(1 + l)
                val += BETA * (l / den - log1p(0.5 * l / den))
                g = plus(g, (BETA * u / (self.D * den), 0.0))
            if new:
                e, b = new
                s = dot(e, z) - b
                val -= 0.375 * log(s)
                g = plus(g, e, -0.375 / s)
            return val, g

        def predict(self, price):
            self.price = price
            self.m, _ = minimize(self.poly, lambda z: self.fg(z, price))
            return self.m

        def cut(self, e, star):
            m, c = self.m, self.price
            b = dot(e, m)
            check(
                dot(e, star) - b >= 2 - 1.0e-7 and hypot(*e) <= 1 + 1.0e-9,
                "target cut",
                m,
                e,
                star,
            )
            self.poly = clip_poly(self.poly, e, b + 1.0)
            check(self.poly, "empty polygon")
            z, _ = minimize(self.poly, lambda x: self.fg(x, c, m, (e, b)))
            p = plus(z, m, -1)
            a = dot(e, p)
            check(a >= 1 - 1.0e-7, "infeasible update")
            u, u0 = z[0] - c, m[0] - c
            v = u / (self.D * (1 + sqrt(1 + u * u / self.D)))
            old = self.D
            self.D += 2 * (u * u + u0 * u0)
            self.v2 += v * v
            self.lin += BETA * v
            self.off -= BETA * v * c
            self.y2 += p[1] * p[1]
            self.reward += v * (star[0] - c)
            for row in self.rows:
                row[3] += dot(row[0], p) ** 2
                counts["old_cut_updates"] += 1
            self.rows.append([e, b, a, 0.0, p])
            self.paid += 0.5625 + BETA * 0.5 * p[1] ** 2 + 18 * log(self.D / old)
            # Search the frozen objective for a smaller attained value. A small
            # difference between the two incumbents does not certify optimality.
            _, incumbent = minimize(self.poly, self.fg)
            recorded = self.fg(z)[0]
            close("frozen_value_difference", recorded - incumbent, 3.0e-5)
            check(
                min(incumbent, recorded) >= self.paid - 5.0e-5,
                "attained value below payment",
                incumbent,
                recorded,
                self.paid,
            )
            counts["frozen_searches"] += 1
            check(self.v2 + 1 / self.D <= 1 + 1.0e-10, "column budget")
            xx, xy, yy = 1.0, 0.0, 1.0
            total = 0.0
            for e1, b1, a1, t1, p1 in reversed(self.rows):
                x, y = e1
                close(
                    "future_squares",
                    (x * x * (xx - 1) + 2 * x * y * xy + y * y * (yy - 1) - t1)
                    / (1 + t1),
                    1e-8,
                )
                total += phi(a1, dot(e1, star) - b1, t1)
                xx += p1[0] ** 2
                xy += p1[0] * p1[1]
                yy += p1[1] ** 2
            ld = log(xx * yy - xy * xy)
            check(
                total <= 18 * ld + 1.0e-7 and ld <= log(self.D) + self.y2 + 1.0e-7,
                "reverse count",
            )
            check(
                0.5 * len(self.rows)
                <= 0.5 * TAU * star[0] ** 2
                + BETA * (0.5 * star[1] ** 2 + self.reward)
                + 1.0e-6,
                "prefix",
            )
            counts["cuts"] += 1
            return v

    def normal_pdf(z):
        return exp(-z * z / 2) / sqrt(2 * pi)

    @functools.lru_cache(None)
    def rule(m):
        # m points per Gaussian standard deviation. Extend to nine deviations.
        return [(j / m, normal_pdf(j / m) / m) for j in range(-9 * m, 9 * m + 1)]

    class Oracle:
        """f(u)=offset+l*u+k*abs(u). The physical extension is piecewise affine."""

        def __init__(self, l, k, grad):
            self.l, self.k, self.grad = l, k, grad
            self.offset = 37.0
            self.intercept = 0.0
            self.ridges = [(-1, 1.0), (1, 1.0), (0, k)]
            self.calls = 0

        def batch(self, points):
            endpoints = [p / max(1.0, abs(p)) for p in points]
            self.calls += len(points)
            if self.grad:
                flip = -1 if sum(endpoints) < 0 else 1
                ans = []
                for u in endpoints:
                    check(abs(0.5 * u) < 1, "open ray")
                    # One cell is exact on each such ray, ties may see the batch.
                    slope = self.l + self.k * (1 if u > 0 else -1 if u < 0 else flip)
                    ans.append(slope * u)
            else:
                self.calls += 1
                ans = [
                    (self.offset + self.l * u + self.k * abs(u)) - self.offset
                    for u in endpoints
                ]
            return [(2 + v) * max(1.0, abs(p)) for p, v in zip(points, ans)]

    class DiagonalSFM:
        """The global value 2+p(t,t) for a signed two-element example."""

        def __init__(self, total):
            self.calls = 0
            self.f = (37, 54, 54, 37 + total)
            D, Q = 4, 4**12
            parent = 2 * max(17, abs(17 - total))
            self.table = [
                ((v - 37) * Q // parent + count(i) * (2 - count(i))) / Q
                for i, v in enumerate(self.f)
            ]
            check(is_sub(self.table), "rounded table")
            self.l = (Q * total // parent) / (10 * D**2 * Q)
            self.penalty = 8 * D / (10 * D**2)
            # Diagonal restriction of the two-coordinate cube penalty.
            self.intercept = 2 - self.penalty / 2
            self.ridges = [(0, self.penalty / 2), (1, self.penalty / 2)]

        def batch(self, points):
            self.calls += 3 * len(points)
            out = []
            for i, x in enumerate(points):
                h = self.table
                first = 1 + i % 2
                greedy = h[first] * x + (h[3] - h[first]) * x
                cost = 32 * max(0, -x, x - 1)
                out.append(2 + (greedy + cost) / 160)
            return out

    class Chart:
        def __init__(self, oracle, x, R, A, sigma, mu, correction=0.0):
            self.o, self.x, self.R, self.A = oracle, x, R, A
            self.sigma, self.mu, self.corr = sigma, mu, correction
            # Exact cell integration for the toy oracle by linear interpolation.
            # The second calculation uses ridge data instead of these replies.
            v = oracle.batch([-2.0, -1.0, 0.0, 1.0, 2.0])
            self.base = v[0]
            self.slope = v[1] - v[0]
            self.jumps = [(i - 1.0, v[i + 2] - 2 * v[i + 1] + v[i]) for i in range(3)]
            self.lines = [
                (v[i] - (i - 2) * (v[i + 1] - v[i]), v[i + 1] - v[i]) for i in range(4)
            ]

        def score(self, y, extra=0.0):
            """Integrate the smoothing score on four affine cells, independently of obs().
            Given the standardized sum of the two Gaussian noises, the
            conditional second score is (z^2-1)/s^2. Its first two integrals
            at a cell endpoint use -z phi(z) and -(1+z^2) phi(z)."""
            p = self.x + self.R * y
            s = hypot(self.sigma, self.R * extra)
            lo = lo1 = total = 0.0
            for i, (a, b) in enumerate(self.lines):
                if i < 3:
                    z = (i - 1.0 - p) / s
                    phi = normal_pdf(z)
                    hi, hi1 = -z * phi, -(1 + z * z) * phi
                else:
                    hi = hi1 = 0.0
                total += (a + b * p) * (hi - lo) + b * s * (hi1 - lo1)
                lo, lo1 = hi, hi1
            return self.A * self.R**2 * (total / (s * s) + self.mu)

        def obs(self, y, extra=0.0):
            """Conditional value, slope and Hessian from an oracle stencil.
            The positive-part integral and its two Gaussian scores are exact."""
            x = self.x + self.R * y
            s = hypot(self.sigma, self.R * extra)
            f, g, h = self.base + self.slope * (x + 2), self.slope, 0.0
            for t, b in self.jumps:
                z = (x - t) / s
                w, p = 0.5 * erfc(-z / sqrt(2)), normal_pdf(z)
                f += b * ((x - t) * w + s * p)
                g += b * w
                h += b * p / s
            return (
                self.A * (f + 0.5 * self.mu * (x * x + (self.R * extra) ** 2)),
                self.A * self.R * (g + self.mu * x),
                self.A * self.R**2 * (h + self.mu),
            )

        def exact(self, z):
            a, p = z
            x, l = self.x + self.R * a, self.o.l
            s = hypot(self.sigma, p * self.R)
            f, g, h = self.o.intercept + l * x, l, 0.0
            for knot, w in self.o.ridges:
                v = x - knot
                t = erf(v / (sqrt(2) * s))
                u = sqrt(2 / pi) * exp(-0.5 * (v / s) ** 2)
                f += w * (v * t + s * u)
                g += w * t
                h += w * u / s
            return (
                self.A * (f + 0.5 * self.mu * (x * x + (self.R * p) ** 2)) - log(p),
                (
                    self.A * self.R * (g + self.mu * x),
                    self.A * self.R**2 * (h + self.mu) * p - 1 / p,
                ),
            )

        def target(self):
            # Independent bisections for the benchmark and correct bin only.
            pl, pu = FLOOR, CEIL
            for _ in range(50):
                p = (pl + pu) / 2
                al, au = -LIMIT, LIMIT
                for _ in range(50):
                    a = 0.5 * (al + au)
                    if self.exact((a, p))[1][0] > 0:
                        au = a
                    else:
                        al = a
                if self.exact((a, p))[1][1] > 0:
                    pu = p
                else:
                    pl = p
            return a, p

        def local_pool(self, y, m):
            a, p = y
            pool = [
                (a + p * w, wt * self.obs(a + p * w)[0], 0.5 * w * w)
                for w, wt in rule(m)
            ]

            def fg(z):
                a1, p1 = z
                t, g, h = 0.0, 0.0, 0.0
                for v, w, c in pool:
                    u = (v - a1) / p1
                    obs = w * exp(min(40.0, c - u * u * 0.5)) * p / p1
                    t += obs
                    g += u * obs
                    h += (u * u - 1) * obs
                return t - log(p1), (g / p1, (h - 1) / p1)

            return fg

    LIMIT, FLOOR, CEIL = 8.0, 0.0625, 4.0
    HX, H, RAD = 0.105, 0.075, 0.055
    THETA = RAD / (4 * H)
    TOL = 1.0e-5

    def local(chart, y, cur, b):
        """Refine any suspect local constraint or gap against closed formulas."""
        for m in (1, 2, 4, 8, 16, 32, 64):
            fg = chart.local_pool(y, m)
            ref = chart.local_pool(cur, m)(cur)[0]

            def project(x):
                v = ((x[0] - y[0]) * H / HX, x[1] - y[1])
                v = times(v, min(1.0, RAD / max(hypot(*v), 1.0e-25)))
                return max(-LIMIT, min(LIMIT, y[0] + v[0] * HX / H)), max(
                    FLOOR, min(CEIL, y[1] + v[1])
                )

            z = y
            for _ in range(90):
                f, g = fg(z)
                # Steepest step in local coordinates. The test boxes are inactive.
                q = project(plus(z, ((HX / H) ** 2 * g[0], g[1]), -0.11 * z[1] ** 2))
                if dist(q, z) < 1.0e-10:
                    break
                z = q
            f, g = fg(z)
            val, gg = chart.exact(z)
            err = max(abs(f - val), dist(g, gg), abs(ref - chart.exact(cur)[0]))
            vi = dot(g, plus(z, y, -1)) + RAD * hypot(g[0] * HX / H, g[1])
            fail = f > (1 - THETA) * ref + THETA * b + TOL
            if err > 1.0e-8 or vi > TOL / 100:
                counts["local_refinements"] += 1
                if fail and val <= (1 - THETA) * chart.exact(cur)[0] + THETA * b + TOL:
                    counts["spurious_cuts"] += 1
                continue
            close("local_score", err, 1e-8)
            check(
                hypot((z[0] - y[0]) * H / HX, z[1] - y[1]) <= RAD + 1.0e-9, "locality"
            )
            if not fail:
                return z, None
            direction = (-THETA * HX * g[0], -THETA * H * g[1])
            rhs = dot(g, plus(y, z, -1)) + TOL / 3
            check(
                rhs > 3 * hypot(*direction), "invalid empirical plane", rhs, direction
            )
            # In these tests the plane itself gives the separating normal.
            return cur, times(direction, 1 / hypot(*direction))
        raise AssertionError(("local unresolved", y, cur, err, vi))

    def residual(chart, v, nd, score=False):
        if not score:
            return chart.obs(0.0, 1.0)[2] - fsum(
                c * chart.obs(t * v, sqrt(1 - t * t))[2] for t, _, _, c in nd
            )
        # Integrate the uniform random index and the inner Gaussian noises.
        return (
            chart.score(0.0, 1.0)
            + chart.corr
            - fsum(
                c * (chart.score(t * v, sqrt(1 - t * t)) + chart.corr)
                for t, _, _, c in nd
            )
        )

    def aux(chart, M, S, nd, m, q=0.0, direct=False, score=False):
        """Integrate both independent copies conditional on each shared v.
        direct=True evaluates the tangent at q for a separate drift test."""
        G = dG = tangent = b0 = energy = de = 0.0
        for t, b, g, _ in nd:
            s = sqrt(1 - t * t * S)
            for z, r in rule(m):
                y = t * M + s * z
                if score and not direct:
                    h = chart.score(y)
                else:
                    f, gf, h = chart.obs(y)
                h += chart.corr
                G += b * r * h
                dG += b * t * r * h * z / s
                b0 += g * t * r * y * h
                if direct:
                    gf += y * chart.corr
                    tangent += (
                        g
                        * r
                        * (
                            chart.obs(q)[0]
                            + 0.5 * chart.corr * (q * q - y * y)
                            - f
                            + gf * (y - q)
                        )
                    )
        s = sqrt(1 - S)
        for z, r in rule(m):
            v = M + s * z
            # Independence given v lets us take this product of conditional
            # integrals. raw_pair() separately samples the signed probes.
            obs = residual(chart, v, nd, score) * residual(chart, v, nd, score)
            energy += r * obs
            de += r * z * obs / s
        return G, dG, b0, energy, de, tangent

    def compare_aux(chart, M, S, nd, eta):
        """Compare inputs against one fixed reference, with a shared final outer grid."""
        ref = aux(chart, M, S, nd, 24)
        # The first evaluation is discarded unconditionally. It is not a
        # convergence comparison with the next resolution.
        aux(chart, M, S, nd, 1, score=True)
        counts["forced_aux_passes"] += 1
        for m in (2, 4, 8, 16, 24):
            a = aux(chart, M, S, nd, m, score=True)
            err = max(abs(i - j) for i, j in zip(ref, a)) / eta
            counts["fixed_reference_comparisons"] += 1
            if err < 2.0e-8:
                close("accepted_input_difference_over_eta", err, 2.0e-8)
                return a
            counts["aux_refinements"] += 1
        raise AssertionError("unresolved auxiliary input comparison")

    class Marks:
        def __init__(self, G):
            self.rows = [[1 << k, G, 0.0, 0.0] for k in range(8)]
            self.G, self.a, self.i = G, 0.125, 0
            self.total = len(self.rows)

        def Q(self):
            return sum(exp(x / 16) * self.a / (16 * s * s) for _, s, x, _ in self.rows)

        def move(self, G):
            self.i += 1
            check(G >= self.a, "curvature", G)
            old = self.total + self.Q() * (G - self.G)
            self.total = 0.0
            for row in self.rows:
                size, s, x, v = row
                mark = exp(x / 16) * (1 + self.a * (G - s) / (16 * s * s))
                check(mark >= 0, "negative mark")
                if self.i % size:
                    self.total += mark
                    continue
                d = self.a * (1 / G - 1 / s)
                x += d * d / 2 - d
                row[1:] = G, x, v + d * d
                check(exp(x / 16) <= mark + 1e-10, "reset")
                self.total += exp(x / 16)
                counts["scalar_resets"] += 1
            self.G = G
            check(self.total <= old + 1.0e-9, "old price after reset")

    def tilted(rng, L):
        u = abs(rng.gauss(0, 1))
        return u if 2 * rng.random() - 1 <= min(1, u / L) else -u

    def solve(chart, rng):
        nd = nodes(3, 0.5)
        eta = nd[0][0] / 4
        q, pstar = chart.target()
        star = (q / HX, pstar / H)
        optimum = chart.exact((q, pstar))[0]
        b = math.ceil(optimum * 1.0e7) / 1.0e7
        cur = (0.0, 1.0)
        box = [
            (x / HX, y / H)
            for x, y in [(-LIMIT, FLOOR), (LIMIT, FLOOR), (LIMIT, CEIL), (-LIMIT, CEIL)]
        ]
        pred = Predict(box)
        M = S = 0.0
        marks = None
        accepted = 0
        for _ in range(160):
            G, dG, b0, E, bE, _ = compare_aux(chart, M, S, nd, eta)
            check(G > 0.25 and E >= 0, "auxiliary guard")
            if marks is None:
                marks = Marks(G)
            else:
                marks.move(G)
            price = (b0 + 10 * bE + 0.05 * dG * marks.Q()) / (eta * HX * G)
            m = pred.predict(price)
            while True:
                y = plus(times(cur, 1 - THETA), (HX * m[0], H * m[1]), THETA)
                z, e = local(chart, y, cur, b)
                if e is not None:
                    break
                check(
                    chart.exact(z)[0]
                    <= (1 - THETA) * chart.exact(cur)[0] + THETA * b + 1.01 * TOL,
                    "acceptance",
                )
                cur = z
                accepted += 1
                counts["acceptances"] += 1
                if (
                    accepted >= 38
                    or chart.obs(cur[0], cur[1])[0] - log(cur[1]) - b < 2.0e-6
                ):
                    gap = chart.exact(cur)[0] - optimum
                    close("box_gap", gap, 0.002)
                    return cur
            v = pred.cut(e, star)
            w = v / (5 * G)
            S += w * w
            check(S <= 0.5, "covariance", S)
            M += w * tilted(rng, 8)
            counts["biased_steps"] += 1
        raise AssertionError("toy horizon")

    def integrated(grad, seed):
        rng = random.Random(seed)
        sign = rng.choice([-1, 1])
        o = Oracle(sign * rng.uniform(0.58, 0.78), rng.uniform(0.055, 0.18), grad)
        A, mu, sig = 0.5, 0.28, 0.33
        x, R = 0.0, 1 / sqrt(mu * A)
        before = counts["cuts"]
        for j in range(4):
            A *= 2
            ch = Chart(o, x, R, A, sig, mu)
            a, p = solve(ch, rng)
            x, R = x + R * a, R * p
            check(R > 0 and abs(x) < 5, "frame")
            counts["chart_updates"] += 1
        out = x / max(1.0, abs(x))
        gap = o.l * out + o.k * abs(out) + abs(o.l) - o.k
        check(abs(out) <= 1 and 0 <= gap + 1.0e-12 and gap < 0.55, "projected gap", gap)
        counts["mixed_runs"] += int(counts["cuts"] - before >= 2)
        worst["toy_output_gap"] = max(worst["toy_output_gap"], gap)
        counts["stencil_calls"] += o.calls
        counts["gradient_runs" if grad else "value_runs"] += 1

    def integrated_sfm(total, seed):
        # Keep the auxiliary estimator and both prediction problems. Here the
        # oracle has no unit-ball normalization or derivative interface.
        rng = random.Random(seed)
        oracle = DiagonalSFM(total)
        A, mu, sigma = 8.0, 0.04, 0.33
        x, R = 0.0, 1 / sqrt(mu * A)
        before = counts["cuts"]
        accepted = counts["acceptances"]
        for _ in range(4):
            A *= 2
            chart = Chart(oracle, x, R, A, sigma, mu)
            a, p = solve(chart, rng)
            x, R = x + R * a, R * p
            check(R > 0 and abs(x) < 5, "SFM frame")
            counts["sfm_chart_updates"] += 1
        clipped = max(0.0, min(1.0, x))
        raw, cube = oracle.batch([x, clipped])
        check(raw + 1e-12 >= cube, "SFM clipping")
        close("sfm_cube", cube - 2 - oracle.l * clipped, 2e-14)
        # The prefix step uses actual rounded values, including the empty set.
        for first in (1, 2):
            j = min((0, first, 3), key=oracle.table.__getitem__)
            check(oracle.f[j] == min(oracle.f), "SFM prefix")
        counts["sfm_cuts"] += counts["cuts"] - before
        counts["sfm_acceptances"] += counts["acceptances"] - accepted
        counts["sfm_runs"] += 1

    def drift(rng):
        ch = Chart(
            Oracle(0.47, 0.27, False),
            rng.uniform(-0.5, 0.6),
            0.79,
            1.2,
            0.6,
            0.24,
            0.11,
        )
        M, S = rng.uniform(-1.3, 1.3), rng.uniform(0.02, 0.21)
        nd = nodes(2, 0.7)
        eta = nd[0][0] / 4
        q = rng.uniform(-1, 1)
        G, dG, b0, E, bE, T = aux(ch, M, S, nd, 8, q, True)
        check(T >= 0, "tangent")
        # Explicitly test the common outer score and an incorrect replacement.
        vals = [(z, wt, residual(ch, M + sqrt(1 - S) * z, nd)) for z, wt in rule(8)]
        wrong = (
            2
            * sum(p * r for z, p, r in vals)
            * sum(z * p * r for z, p, r in vals)
            / sqrt(1 - S)
        )
        check(E >= -1.0e-12, "negative energy")
        if abs(wrong - bE) > 1.0e-5:
            counts["independent_outer_detected"] += 1
        Q = rng.uniform(0.3, 1.5)
        ew, gw = 4.2, 0.7
        c = (b0 + ew * bE + gw * Q * dG) / (eta * HX * G)
        v = rng.choice([-1, 1]) * rng.uniform(0.3, 0.7)
        B, L = 2.0, 9.0
        w = v / (B * G)
        check(S + w * w <= 0.5, "scalar size")
        expected = -(eta * HX / (B * L)) * v * (q / HX - c)
        kept = False
        for m in (1, 2, 3, 4, 6, 8):
            total = 0.0
            opposite = 0.0
            for z, wt in rule(m):
                G1, _, _, E1, _, T1 = aux(ch, M + w * z, S + w * w, nd, m, q, True)
                total += (
                    wt
                    * (1 + min(1, max(-1, z / L)))
                    * ((T1 - T) + ew * (E1 - E) + gw * Q * (G1 - G))
                )
                opposite += (
                    wt
                    * (1 - min(1, max(-1, z / L)))
                    * ((T1 - T) + ew * (E1 - E) + gw * Q * (G1 - G))
                )
            if abs(total - expected) < 3.0e-10:
                close("drift", total - expected, 3.0e-10)
                counts["drift_identities"] += 1
                if abs(expected) > 1.0e-5:
                    check(abs(opposite - expected) > 1.0e-5, "reversed bias undetected")
                    counts["reversed_bias_detected"] += 1
                kept = True
                break
            counts["drift_refinements"] += 1
        check(kept, "drift unresolved", total, expected)

    def raw_pair(rng, n=5000):
        # Genuine unintegrated two-probe rows, both query points fixed first.
        # Random stencils cover both oracle interfaces. This is a moment
        # diagnostic. It has sampling noise even for correct code.
        o = Oracle(0.25, 0.66, rng.randrange(2))
        ch = Chart(o, 0.23, 0.95, 1.0, 0.81, 0.45, 0.13)
        M, S = 0.94, 0.18
        nd = nodes(1, 0.77)
        true = aux(ch, M, S, nd, 16)
        sq = sqrt(1 - S)
        sums, sqs = [0.0] * 3, [0.0] * 3
        for _ in range(n):
            z = rng.gauss(0.0, 1.0)
            v = M + sq * z
            args = []
            for j in range(2):
                b = 0.77 if rng.getrandbits(1) else 0.0
                y = b * v + sqrt(1 - b * b) * rng.gauss(0.0, 1.0)
                p = ch.x + ch.R * y
                noise = rng.gauss(0.0, 1.0)
                args.append((p + ch.sigma * noise, (noise**2 - 1), -2 if b else 2))
            replies = o.batch([a[0] for a in args])
            a, b = [
                sg * (ch.A * ch.R**2 * (r * score / ch.sigma**2 + ch.mu) + ch.corr)
                for r, (_, score, sg) in zip(replies, args)
            ]
            for i, u in enumerate((a * b, a * b * z / sq, a * a)):
                sums[i] += u
                sqs[i] += u * u
        for i, y in enumerate((true[3], true[4])):
            dev = abs(sums[i] - n * y) / sqrt(max(1.0e-30, sqs[i] - sums[i] ** 2 / n))
            close("pair_studentized", dev, 10.0)
        check(sums[2] / n > true[3] + 1.0, "single-probe variance control")
        counts["single_probe_detected"] += 1
        counts["raw_pairs"] += n

    # Dense symmetric two-by-two matrices are stored in (11,12,22) order.
    I = (1.0, 0.0, 1.0)
    ZERO = (0.0, 0.0, 0.0)

    def add(A, B, t=1.0):
        return tuple(a + t * b for a, b in zip(A, B))

    def scale(A, t):
        return tuple(t * a for a in A)

    def mv(A, v):
        return A[0] * v[0] + A[1] * v[1], A[1] * v[0] + A[2] * v[1]

    def rank(v):
        return v[0] * v[0], v[0] * v[1], v[1] * v[1]

    def pair(A, B):
        return A[0] * B[0] + 2 * A[1] * B[1] + A[2] * B[2]

    def tr(A):
        return A[0] + A[2]

    def eig(A):
        m = tr(A) * 0.5
        s = hypot(A[0] - m, A[1])
        return m - s, m + s

    def inv(A):
        a, b, c = A
        return scale((c, -b, a), 1 / (a * c - b * b))

    def sandwich(A, B):
        x, y = A[:2], A[1:]
        return dot(x, mv(B, x)), dot(x, mv(B, y)), dot(y, mv(B, y))

    def expm(A):
        lo, hi = eig(A)
        if hi - lo < 1.0e-14:
            return scale(I, exp(lo))
        return add(scale(I, exp(lo)), add(A, I, -lo), (exp(hi) - exp(lo)) / (hi - lo))

    def matrix_path(rng, k=32):
        a = 0.125

        def fresh():
            angle = rng.random() * pi
            return add(
                scale(I, rng.uniform(0.126, 0.4)),
                rank((cos(angle), sin(angle))),
                10 ** rng.uniform(-1.0, 2.0),
            )

        G = fresh()
        U = [inv(G)]
        acc = {1 << j: [ZERO, ZERO] for j in range(k.bit_length())}
        D = I
        S = budget = ZERO
        for i in range(1, k + 1):
            u0, u = [(rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(2)]
            b = mv(inv(D), u)
            v = times(b, 1 / (1 + sqrt(1 + dot(u, b))))
            D = add(add(D, rank(u), 2), rank(u0), 2)
            budget = add(budget, rank(v))
            check(
                eig(add(add(I, budget, -1), inv(D), -1))[0] >= -1.0e-8,
                "matrix column budget",
            )
            S = add(S, rank(mv(U[-1], v)))
            # The bound must include the proposal before looking at the child.
            bound = len(acc) + 1
            bound *= (1.0 + sum(eig(C)[1] for X, C in acc.values())) / (a * a)
            check(eig(S)[1] <= bound, "dyadic proposal")
            newG = fresh()
            U.append(inv(newG))
            for h, (X, C) in acc.items():
                if i % h:
                    continue
                V = U[i - h]
                Z = scale(add(U[i], V, -1), a)
                Z2 = (Z[0] ** 2 + Z[1] ** 2, Z[1] * tr(Z), Z[1] ** 2 + Z[2] ** 2)
                P = expm(scale(X, 1 / 16))
                Q = scale(sandwich(V, P), a / 16)
                delta = add(newG, inv(V), -1)
                rhs = add(Z, sandwich(V, delta), a)
                close(
                    "inverse_identity",
                    max(abs(c) for c in add(rhs, sandwich(Z, newG), -1 / a)),
                    2.0e-8,
                )
                check(eig(add(rhs, Z2, -1))[0] >= -1.0e-8, "Loewner")
                X = add(add(X, Z2, 0.5), Z, -1)
                C = add(C, Z2)
                acc[h] = [X, C]
                mark = tr(P) + pair(Q, delta)
                check(tr(expm(scale(X, 1 / 16))) <= mark + 5.0e-9, "trace reset", mark)
                close(
                    "telescope",
                    max(abs(c) for c in add(add(X, C, -0.5), add(U[i], U[0], -1), a)),
                    2.0e-10,
                )
                if abs(P[1] * (V[0] - V[2]) - V[1] * (P[0] - P[2])) > 1.0e-5:
                    counts["noncommuting"] += 1
                counts["matrix_resets"] += 1
        counts["matrix_paths"] += 1

    def fourier_price(rng):
        """Check the complete vector price against a second calculation of
        the tilted tangent and unreset marks in an oblique 2D chart.
        F(y)=y'Ky/2 - sum amp*cos(a'y+b). Its Hessian is positive by norm."""
        K = (1.38, 0.19, 1.17)
        waves = [
            ((1.25, 0.74), rng.random() * 4.0, 0.19),
            ((-0.63, 1.42), rng.random() * 5.0, 0.16),
        ]
        check(eig(K)[0] > sum(dot(u, u) * c for u, b, c in waves), "Fourier PSD")
        nd = nodes(2, 0.73)
        eta = nd[0][0] / 4
        M = (rng.uniform(-2, 2), rng.uniform(-2, 2))
        S = (0.14, -0.056, 0.19)
        Q = (0.39, -0.29, 1.4)
        q = (0.63, -0.71)
        ew, gw = 13.0, 0.8
        fq = dot(q, mv(K, q)) / 2 - sum(c * cos(dot(u, q) + b) for u, b, c in waves)
        # Matrix cosine series of the conditional residual. The two factors
        # share V, so their averaged dot product uses sum AND difference waves.
        terms = []
        for u, b, c in waves:
            r2 = dot(u, u)
            terms.append(((0.0, 0.0), b, scale(rank(u), c * exp(-0.5 * r2))))
            for t, _, _, l in nd:
                terms.append(
                    (
                        times(u, t),
                        b,
                        scale(rank(u), -l * c * exp(-0.5 * (1 - t * t) * r2)),
                    )
                )
        pairs = []
        for u, b, A in terms:
            for v, e, D in terms:
                for sign in (1, -1):
                    pairs.append((plus(u, v, sign), b + sign * e, 0.5 * pair(A, D)))

        def evaluate(x, H):
            G = ZERO
            b0 = dq = de = (0.0, 0.0)
            tang = energy = 0.0
            for t, w, g, _ in nd:
                m, C = times(x, t), add(I, H, -t * t)
                mat = K
                hy = mv(K, m)
                lval = fq + 0.5 * (dot(m, mv(K, m)) + pair(K, C)) - dot(q, mv(K, m))
                for u, b, c in waves:
                    var = dot(u, mv(C, u))
                    a = dot(u, m)
                    h = c * exp(-0.5 * var)
                    co, si = cos(a + b), sin(a + b)
                    mat = add(mat, rank(u), h * co)
                    hy = plus(hy, u, h * (a * co - var * si))
                    lval += h * ((a - dot(q, u)) * si + (1 + var) * co)
                    dq = plus(dq, u, -w * h * si * t * dot(u, mv(Q, u)))
                G = add(G, mat, w)
                b0 = plus(b0, hy, t * g)
                tang += g * lval
            C = add(I, H, -1)
            for u, b, c in pairs:
                k = c * exp(-0.5 * dot(u, mv(C, u)))
                energy += k * cos(dot(u, x) + b)
                de = plus(de, u, -k * sin(dot(u, x) + b))
            check(tang >= -1.0e-9 and energy >= -1.0e-9, "nonnegative potentials")
            return tang + ew * energy + gw * pair(Q, G), G, b0, de, dq

        old, G, b0, de, dq = evaluate(M, S)
        U = inv(G)
        v = (rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6))
        B, L = 3.0, 9.0
        w = times(mv(U, v), 1 / B)
        nextS = add(S, rank(w))
        check(eig(nextS)[1] < 0.5, "2D covariance")
        c = times(mv(U, plus(plus(b0, de, ew), dq, gw)), 1 / (eta * HX))
        drift0 = -eta * HX / (B * L) * dot(v, plus(times(q, 1 / HX), c, -1))
        for m in (1, 2, 4, 8):
            drift1 = fsum(
                p
                * (1 + max(-1, min(z / L, 1)))
                * (evaluate(plus(M, w, z), nextS)[0] - old)
                for z, p in rule(m)
            )
            if abs(drift1 - drift0) < 5.0e-11:
                break
            counts["vector_refinements"] += 1
        close("vector_price", drift1 - drift0, 5.0e-11)
        for vec, factor, key in (
            (de, ew, "missing_square_detected"),
            (dq, gw, "missing_mark_detected"),
        ):
            if abs(drift1 - (drift0 - factor * dot(w, vec) / L)) > 1.0e-7:
                counts[key] += 1
        counts["vector_drifts"] += 1

    def product_tree():
        """Adaptive, coupled stake choices with exact independent step coins."""
        states = {(F(1), F(1)): F(1)}
        for j in range(4):
            nxt = collections.defaultdict(F)
            for (x, y), prob in states.items():
                for public in [-1, 1]:
                    s = x * (1 if x < y else -1) * public / 3
                    t = y * (1 if y < 2 * x else -1) * public / 2
                    for i in [-1, 1]:
                        for k in [-1, 1]:
                            nxt[x + i * s, y + k * t] += prob / 8
            states = nxt
            check(
                sum(x * y * prob for (x, y), prob in states.items()) == 1,
                "product process",
            )
            check(
                sum(prob for (x, y), prob in states.items() if min(x, y) >= 2)
                <= F(1, 4),
                "product tail",
            )
            counts["coupled_states"] += len(states)
        check(
            sum((1 + F(i, 3)) * (1 + F(i, 2)) / 2 for i in [-1, 1]) > 1,
            "shared coin control",
        )

    def ray_ties():
        # Deliberately put the same kink at some queried midpoints. Use four
        # legal whole-batch rules and every chain length in a short range.
        for m in range(1, 41):
            for k in range(m):
                b = F(2 * k + 1, 2 * m)
                true = 1 - 2 * b
                for tie in (F(1), F(-1), F(0), F((-1) ** (m + k), 3)):
                    approx = (m - 1 - 2 * k + tie) / m
                    check(abs(approx - true) <= 2 * F(1, m), "midpoint tie")
                    counts["ray_ties"] += 1

    def guard_controls():
        # Construct actual sharp small-curvature states using a positive
        # Hessian bump. A low G must give a large conditional square.
        for n in (1, 2, 3, 4, 8):
            nd = nodes(n, 0.5)
            M, S = 14.0 / nd[0][0], 0.48

            def H(m, s):
                return sqrt(2 / (1 + s * s)) * exp(-0.5 * m * m / (1 + s * s))

            G = sum(b * H(t * M, sqrt(1 - t * t * S)) for t, b, _, _ in nd)
            E = 0.0
            for z, wt in rule(8):
                v = M + sqrt(1 - S) * z
                E += (
                    wt
                    * (1 - sum(c * H(t * v, sqrt(1 - t * t)) for t, _, _, c in nd)) ** 2
                )
            check(
                G < 0.25 and E > 0.9 and G + sqrt(E) >= 1 - 1.0e-9,
                "low curvature",
                G,
                E,
            )
            counts["low_guard_controls"] += 1

    print(
        "Gaussian checks | seed", seed, "|", trials, "unit-ball runs and 4 SFM runs", flush=True
    )
    algebra()
    product_tree()
    ray_ties()
    guard_controls()
    j = 0
    while j < trials:
        rng = random.Random(19000 + seed + j)
        try:
            drift(rng)
            fourier_price(rng)
            raw_pair(rng)
            for _ in range(8):
                matrix_path(rng)
            integrated(bool(j % 2), seed + j)
        except Exception:
            print("Reproduce at seed", seed, "iteration", j, flush=True)
            raise
        j += 1
    for i, total in enumerate((-23, -12, 12, 23)):
        integrated_sfm(total, seed + 100 + i)
    check(counts["sfm_chart_updates"] == 16, "SFM doubling count")
    check(counts["sfm_cuts"] > 0 and counts["sfm_acceptances"] > 0, "SFM decisions")
    check(
        counts["mixed_runs"] and counts["old_cut_updates"] and counts["noncommuting"],
        "insufficient exercised paths",
        counts,
    )
    check(
        counts["missing_square_detected"]
        and counts["missing_mark_detected"]
        and counts["independent_outer_detected"]
        and counts["reversed_bias_detected"]
        and counts["single_probe_detected"],
        "mutation control",
    )
    check(
        counts["fixed_reference_comparisons"]
        == counts["aux_refinements"] + counts["forced_aux_passes"],
        "pass counts",
    )
    check(counts["frozen_searches"] == counts["cuts"], "frozen search count")
    for key, val in sorted(counts.items()):
        print("%-36s %d" % (key, val))
    for key, val in sorted(worst.items()):
        print("max %-32s %.9g" % (key, val))
    print("Completed %d unit-ball runs and %d SFM runs" % (j, counts["sfm_runs"]))


def scale_budget():
    # Exact parameter construction, including powers of two and perfect fourth powers.
    for d in list(range(2, 257)) + [10**j for j in range(3, 42)] + [2**500, 2**2000]:
        D = d + 2
        h = 1
        while h**4 < 65536 + (D**16 - 1).bit_length():
            h += 1
        l = h**4
        U = 1 << l
        q = math.isqrt(d - 1) + 1
        H = q * h**5
        T = (1 << 70) * l * H
        acc = (1 << 22) * l * H
        C = 1024 * q * h * h
        eta = Rat(1, (1 << 22) * l**2)
        b = (1 << 16) * h**6
        kap = eta * h * h * H / (b * 128 * h * h)
        require((1 << 65536) * D**16 <= U <= ((1 << 65537) * D**16) ** 2)
        require(kap == Rat(H, (1 << 45) * h**14))
        require(kap * T / 2048 == 16384 * q**2 and 2 * acc < T < U**4)
        require(kap * (Rat(1, 512) + Rat(40 * C * d, H**2)) <= d)
        require(40 * 100 < C and Rat(1, 16) + Rat(40, C) + Rat(1, U) < Rat(8, 100))
        require(Rat(400 * d * 16 * h * h, C) ** 2 <= Rat(625, 100) ** 2 * d)
        require((5 * l + 1) * (1 + 5 * l * (10000 * l + 1)) * 64 * 8 < b * b)
        require((2 * 128 * l) ** 2 < U and 2 * 6 * 128 - 18 - 1 > 1000)
        require(4 * l + 1 < U)
        require(10 * d * D**10 < U and D**4 * 100 < U and 160 <= D**4)
        require(8 * (U**2 + 100 * (2 * d + 2 * d * l)) < 100 * U**2)
        require((3 * U + U**2 // C + 1) < U**2)
        require(1280 * d * h**2 < U and C < U and 80 * d * C < U**2)
        STATS["parameter_sets"] += 1
    require(18 * math.log1p(1 / 17) > 1 and 0.16 + 0.4 + 1 - math.log(2) < 1)
    require(math.log(80) + 6.25**2 / 2 < 24 and 2 * (1 + 1 / 15) < 2.2)
    require(Rat(7, 32) ** 2 > Rat(1, 32) and Rat(9, 4) * Rat(1, 16) < Rat(1, 2))
    require(160000 - 2 * 48300 - 2 * 12000 > 100 and 48300 - 80000 < -30000)
    require(161000 - 300000 < -1000 and 201 + (1 - 4 * 48000) / 2 < -30000)
    require(900 - 128**2 / 4 / math.log(2) < -50 and 9 - 49 / math.log(2) < -20)


def low_block(x, g, A, weights, y, child, reveal=None, negative=False):
    """Integer block, weights per later element grouped by part or whole block.
    y[i]=(number in the query, number in that group)."""
    r = len(x)
    m = 32 * r * g
    tau, sigma, gamma = m // 2 - g, m // 2 - g // 4, r * g // 4
    p = sum(w * t for w, (t, _) in zip(weights, y))
    q = sum(w * (s - t) for w, (t, s) in zip(weights, y))
    odd, even = [p], [0]
    if reveal is None:
        odd.append(A * (sigma - x[-1]) + child)
        even.append(A * (sigma - x[-1]))
    tail = sum(x)
    for t in range(1, r + 1 if reveal is None else reveal + 1):
        z = A * ((r - t + 1) * tau + gamma - tail)
        if t % 2:
            odd.append(z + (p if negative else q))
        else:
            even.append(z)
        tail -= x[t - 1]
    return A * (sum(x) + g // 2) + min(odd) + min(even)


def weighted_checks(rng):
    # A wrong element in X costs at least A with Y held fixed. Changing Y
    # can reverse the ordering, even with two blocks and only one wrong bit.
    r, g = 16, 2**21
    m, K = 32 * r * g, 2048 * r**2
    goal = [0] * (r - 1) + [m]
    near = [0] * (r - 1) + [m - 1]
    empty = [0] * r

    def two_blocks(x, y, bit):
        child = low_block(y, g, 1, [], [], bit)
        return low_block(x, g, K, [1], [(sum(y), r * m)], child)

    require(two_blocks(near, goal, 0) == K < g // 2 == two_blocks(goal, empty, 0))
    for bit in (0, 1):
        for y in (empty, goal, near, [m // 2] * r, [m] * r):
            best = low_block(y, g, 1, [], [], bit)
            require(two_blocks(goal, y, bit) == best)
            for i in range(r):
                for amount in (1, m // 2, m):
                    x = goal[:]
                    x[i] += amount if i < r - 1 else -amount
                    cost = two_blocks(x, y, bit)
                    require(cost >= best + K)
                    if amount == 1:
                        require(cost == best + K)
                    STATS["fixed_suffix_comparisons"] += 1

    for r in (16, 20, 28, 60, 100):
        K = 2048 * r * r
        for g in (4, 16, 32, 400, 2**80):
            m = 32 * r * g
            s = r * m
            tau, sigma, gamma = m // 2 - g, m // 2 - g // 4, r * g // 4
            require(32 * s < (K - 1) * g)
            require(gamma - 3 * r * g // 16 >= g // 16)
            require((r // 2 - 1) * 9 * g + 12 * g - 16 * gamma >= g)
            require((sigma - g // 8) - tau >= g // 8)
            for h in (1, 2, 3, 5, 11, 60):
                weights = [K**j for j in reversed(range(h))]
                A = weights[0]
                require(sum(weights[1:]) * s * 32 <= g * A)
                require(A * (s + g // 2) + s * sum(weights[1:]) <= 2 * s * A)
                require(s * A <= h * s * K ** (h - 1))
                # Zero pair for small totals, starts 1 and 2 for large totals.
                require(A * (s // 2 + g // 2) + s * sum(weights[1:]) <= s * A)
                require(
                    A * ((2 * r - 1) * tau + 2 * gamma - s // 2 + m + g // 2)
                    + s * sum(weights[1:])
                    <= s * A
                )
                if h > 1:
                    require(s * weights[1] * 64 == g * A)
                STATS["weighted_budgets"] += 1
                corners = [0, tau, tau + g // 8, sigma - g // 8, sigma, m]
                for z in corners:
                    j = rng.randrange(r // 4)
                    x = [rng.randrange(m + 1) for _ in range(2 * j)] + [
                        max(0, min(m, z + rng.choice([-1, 1]) * (g // 16)))
                        for _ in range(r - 2 * j)
                    ]
                    for size in (0, s):
                        later = [(size, s)] * (h - 1)
                        v = low_block(x, g, A, weights[1:], later, 0, 2 * j + 2)
                        for child in (0, 1, 2 * s * (weights[1] if h > 1 else 0)):
                            require(
                                low_block(x, g, A, weights[1:], later, child) == v,
                                r,
                                g,
                                h,
                                z,
                                j,
                            )
                            STATS["weighted_corners"] += 1
    # Freeze arbitrary prefixes, including those that force every preceding gate.
    for _ in range(80):
        r, g = 4 * rng.randint(4, 8), 16 * rng.randint(1, 30)
        m = 32 * r * g
        s = r * m
        h = rng.randint(2, 6)
        K = 2048 * r * r
        w = [K**j for j in reversed(range(h))]
        goal = [0] * (r - 1) + [m]

        def value(X, bit, truncate=None):
            j = h - 1 if truncate is None else truncate[0]
            z = bit
            for i in range(j, -1, -1):
                y = [(sum(t), s) for t in X[i + 1 :]]
                z = low_block(
                    X[i],
                    g,
                    w[i],
                    w[i + 1 :],
                    y,
                    z,
                    truncate[1] if truncate is not None and i == j else None,
                )
                require(0 <= z <= s * w[i])
            return z

        for bit in (0, 1):
            require(value([goal] * h, bit) == bit)
        require(value([[0] * r] * h, 1) == w[0] * g // 2)
        for j in range(h):
            i = rng.randrange(r // 4) * 2
            z = rng.randrange(m + 1)
            x = [rng.randrange(m + 1) for _ in range(i)]
            x.extend(
                max(0, min(m, z + rng.randint(-g // 16, g // 16))) for _ in range(r - i)
            )
            X = (
                [goal[:] for _ in range(j)]
                + [x]
                + [[rng.randrange(m + 1) for _ in range(r)] for _ in range(h - j - 1)]
            )
            require(value(X, 0) == value(X, 1) == value(X, 0, (j, i + 2)))
            STATS["weighted_transcripts"] += 1
            for _ in range(3):
                bit = rng.randrange(2)
                u, v = rng.randrange(h * r), rng.randrange(h * r)
                for a in (u, v):
                    p, k = divmod(a, r)
                    X[p][k] = min(X[p][k], m - 2)

                def shifted(indices):
                    Y = [a[:] for a in X]
                    for a in indices:
                        p, k = divmod(a, r)
                        Y[p][k] += 1
                    return value(Y, bit)

                a, b, c, d = (shifted(t) for t in [(), (u,), (v,), (u, v)])
                require(abs(a - b) <= w[u // r] and abs(a - c) <= w[v // r])
                require(b + c >= a + d)
                STATS["weighted_squares"] += 1
    # If both affine branches increase, a downward marginal at the special
    # state followed by an upward marginal violates diminishing returns.
    r, g = 16, 16
    m = 32 * r * g
    A = 2048 * r * r
    vals = [
        low_block(X, g, A, [1], [(t, 1)], 1 - t, negative=True)
        for X in ([0] * (r - 1) + [m], [m] * r)
        for t in (0, 1)
    ]
    require(vals[1] - vals[0] < vals[3] - vals[2])


def barrier_packing():
    # Arbitrary price obstruction. Maximal affordable prices at a query
    # whose last count is sigma+delta and all other counts are sigma-delta.
    for r in (4, 6, 8, 16, 28, 60):
        for m in list(range(2, 24)) + [60, 100, 512, 10000]:
            for sig in sorted({0, 1, m // 4, m // 2}):
                for t in sorted(
                    {1, max(1, m // (4 * r - 6)), m // (4 * r - 6) + 1, m // 2}
                ):
                    if not 1 <= t <= m // 2:
                        continue
                    c = max(0, sig - t)
                    for k in sorted({2, 3, r // 2}):
                        for i, j in itertools.product(
                            range(1, k + 1, 2), range(2, k + 1, 2)
                        ):
                            l, u = r + 1 - i, r + 1 - j
                            p1, p2 = sig + (l - 1) * c, sig + (u - 1) * c
                            val = p1 + p2 - min(l, u) * m
                            if val >= 2 * sig - m:
                                require(
                                    sig > t and (l + u - 2) * 2 * t <= abs(l - u) * m
                                )
                                require((k - 1) * m >= 4 * (r - k) * t)
                                if k == 2:
                                    require(m >= (4 * r - 6) * t)
                            STATS["arbitrary_price_pairs"] += 1
    for r in (16, 20, 32, 60, 160, 1024):
        g = 16
        for m in (2 * g, r * g, 3 * (r - 1) * g, 3 * r * g, 32 * r * g):
            j = (2 * r - 1) * (m // 2 - g) + r * g // 2 - (r - 1) * m + g // 2
            require(2 * j == m - 3 * (r - 1) * g)
            require((j > 0) == (m > 3 * (r - 1) * g))
    # Check the packing inequalities using the exact least integer L >= log_2(n+2).
    for a in (1, 2, 5, 30):
        C = 100000 * (a + 10)
        for t in (80, 100, 200, 500, 1000):
            n = 2**t - 2
            L = (n + 1).bit_length()
            cap = n // (256 * C * 16**3 * L)

            def size(r):
                return 128 * C * L * r**3

            require(size(16) * cap <= n)
            for B in (t, t + 1, 2 * t, t * t, math.isqrt(n), cap, n // L, n, 10 * n):
                if B < (n - 1).bit_length():
                    continue
                b = min(Rat(B), Rat(n, L))
                arg = 2 + n / (b * L)
                logscale = ((arg.numerator - 1) // arg.denominator).bit_length()
                require(2 ** (logscale - 1) < arg <= 2**logscale)
                h = max(1, min(cap, b // (1024 * logscale)))
                lo, hi = 4, 5
                while size(4 * hi) * h <= n:
                    lo, hi = hi, 2 * hi
                while hi > lo + 1:
                    k = (lo + hi) // 2
                    if size(4 * k) * h <= n:
                        lo = k
                    else:
                        hi = k
                r = 4 * lo
                K = 2048 * r * r
                s = size(r)
                m = s // r
                require(h * s <= n < h * size(r + 4))
                require(h * s * 125 > n * 64 and h * s <= n)
                require((s - 1).bit_length() + (K - 1).bit_length() * (h - 1) <= B)
                if h >= 2:
                    require(2 * t <= b and (K - 1).bit_length() <= 40 * logscale)
                for sz in (0, 1, s // 2, s // 2 + 1, s - 1, s):
                    xs = (
                        [min(m, max(0, sz - j * m)) for j in range(r)]
                        if r <= 128
                        else []
                    )
                    if xs:
                        require(sum(xs) == sz and max(xs) <= m)
                        require(0 <= low_block(xs, 4 * C * r * L, 1, [], [], 1) <= s)
                require((4 * C * r * L) ** 2 > 512 * (s // r) * (a + 6) * L)
                STATS["packing_cases"] += 1


def exact_prefix_tests(rng):
    """Exact on a grid, including all tied orderings and extreme penalty slopes."""
    d, D, Q = 3, 5, 5**12
    unit = 10 * D**2 * Q
    orders = tuple(itertools.permutations(range(d)))
    grid = tuple(itertools.product((-3, 0, 1, 2, 3), repeat=3))
    for vals in itertools.product((-1, 0, 1), repeat=7):
        f = (0,) + vals
        if not is_sub(f):
            continue
        # Enumerate every feasible pair of pins on the initial family.
        for pin in bits(union(patterns(d))):
            extension_test(f, rng, range(1 << d), pin)
        M = max(1, max(map(abs, f)))
        aug = []
        for x in range(1 << d):
            if count(x) <= 2 * M:
                aug.append(x | union(1 << i for i in range(d) if f[x | 1 << i] <= f[x]))
        require(min(f[x] for x in aug) == min(f))
        R = max(1, scale(f, list(range(8)), 3))
        table = tuple(v * Q // R + count(x) * (d - count(x)) for x, v in enumerate(f))
        require(is_sub(table))
        slopes = {}
        for order in orders:
            weight = [0] * d
            s = 0
            for i in order:
                t = s | 1 << i
                weight[i] = table[t] - table[s]
                s = t
            require(sum(weight) == table[-1])
            for x in range(8):
                require(sum(weight[i] for i in range(d) if x >> i & 1) <= table[x])
            slopes[order] = tuple(weight)

        def eval_at(x, den):
            order = tuple(sorted(range(d), key=lambda i: -x[i]))
            return dot(slopes[order], x) + 4 * D * Q * sum(
                max(0, -t, t - den) for t in x
            )

        # Work in units 1/(2*unit), so x has integer grid coordinates.
        values = {x: eval_at(x, 2) for x in grid}
        for j, x in enumerate(grid):
            y = grid[(41 * j + 37) % len(grid)]
            clip = tuple(max(0, min(t, 2)) for t in x)
            require(
                values[x] - values[clip]
                >= 2 * D * Q * sum(abs(a - b) for a, b in zip(x, clip))
            )
            require(values[x] >= 2 * min(table))
            require(
                (values[x] - values[y]) ** 2
                <= unit**2 * sum((a - b) ** 2 for a, b in zip(x, y))
            )
            require(
                eval_at(tuple(a + b for a, b in zip(x, y)), 4) <= values[x] + values[y]
            )
            for order in orders:
                if any(x[a] < x[b] for a, b in zip(order, order[1:])):
                    continue
                u = slopes[order]
                require(dot(u, x) == max(dot(v, x) for v in slopes.values()))
                choices = [
                    (-1,)
                    if t < 0
                    else (-1, 0)
                    if t == 0
                    else (0,)
                    if t < 2
                    else (0, 1)
                    if t == 2
                    else (1,)
                    for t in x
                ]
                for penalty in itertools.product(*choices):
                    w = tuple(a + 4 * D * Q * b for a, b in zip(u, penalty))
                    require(dot(w, w) <= unit**2)
                    # A global support inequality with off-cube coordinates.
                    require(
                        values[y]
                        >= values[x] + dot(w, tuple(b - a for a, b in zip(x, y)))
                    )
                    STATS["exact_subgradients"] += 1
        require(min(values.values()) == 2 * min(table))
    # Bit-length adversaries. The final unit gap lies below the first normalized
    # rounding unit by thousands of binary places, and signs matter for floors.
    for k in (53, 64, 127, 521, 2048, 8192):
        m = (1 << k) - 1
        vals = (m, -(m // 7), 1, -1)
        f = tuple(
            -m + sum(w for j, w in enumerate(vals) if x >> j & 1) for x in range(16)
        )
        R = 4 * m
        for x, v in enumerate(f):
            z = (v - f[0]) * 6**12
            q0, rem = divmod(z, R)
            require(q0 * R <= z < (q0 + 1) * R and 0 <= rem < R)
            require(Rat(z, R).__floor__() == q0)
            require((z < 0 and rem == 0) or (z >= 0) or (-((-z) // R) - q0 == 1))
            require(abs(z).bit_length() <= k + 34)
        require((f[4] - f[0]) * 6**12 // R == 0)
        require(min(f) + 1 in f)
        steps = simulate_phases(f, rng)
        require(steps >= 2)
        extension_test(f, rng, range(16), 1 << (4 * 6 + 5))
        # Near-tied dyadic probes with unequal denominators and a negative tail.
        den = 1 << k
        p = [Rat(1, 2), Rat(den + 1, 2 * den), Rat(den - 1, 2 * den), Rat(-1, den)]
        require(sorted(range(4), key=lambda i: -p[i]) == [1, 0, 2, 3])
        require(
            sum((a.numerator * (2 * den // a.denominator)) for a in p) == 3 * den - 2
        )
        STATS["large_bit_tables"] += 1
    # Scale boundary equality, and concrete mutations that lose an optimum.
    for d in (2, 3, 4, 5, 7, 12):
        D = d + 2
        for j in range(1, 13):
            for v in (D**j - 1, D**j, D**j + 1):
                power = 1
                for k in range(D * D + 1):
                    if power >= v:
                        break
                    power *= D
                require(k == j + int(v > D**j))
                require(2 * d * v < (8 * D) ** (3 + k))
        for t in (1, 19, 2**800):
            R = 16 * D**4 * t
            require(16 * D**4 * t <= R < 16 * D**4 * (t + 1))
    # For f=-|S| a unit ball cannot contain the optimal all-ones vertex.
    require(3 > math.sqrt(3))
    # A negative noninteger quotient truncated toward zero violates the floor contract.
    require(int(Rat(-1, 3)) == 0 and -1 // 3 == -1)
    # Positive and negative slacks at clip endpoints are not interchangeable.
    for kink, bad_slope in [(0, 1), (1, -1)]:
        # On the interval the penalty vanishes. A bad slope predicts a strictly positive value.
        y = Rat(1, 2)
        require(max(0, -y, y - 1) < bad_slope * (y - kink))
    t = 1 << 80
    require(float(t) == float(t + 1) and t < t + 1)


def bit_schedule_checks(rng):
    """Use log-base-nu exponents. Values with strict slack absorb constants."""
    delta = -22000
    zeta = delta - 401 - 4 - 100 - 1
    require(zeta == -22506)
    pen = 4 + 100 + 1 - zeta
    require(pen == 22611 and pen + 50 + 1 < 22700)
    alpha = 4 - 22700 - 45000
    require(alpha == -67696)
    budget = [4 + 22700 - 45000, 4 - 30000, -30000, 4 - 100000 - alpha + 1]
    require(max(budget) < delta - 1)
    require(-310000 + 1 < -300000 and 10 + 2 - 610000 // 2 < -300000)
    require(-300000 + 6 < -210000 and -210000 + 5 < -200030)
    require(5 - 110000 < -100010 and 4 + 2 - 100010 + 1 < -100000)
    require(-30000 + 4 + 50 + 1 < zeta and -30000 + 4 + 100 + 1 < delta)
    require(-40000 < -30000 - 2 and -30000 + 4 + 1 < -2510)
    require(pen + 1 - 100000 < -30000 and -22000 // 2 < -10000)
    require(3 * 300000 + 1 < 910000)
    require(-300000 + 48300 + 10 < -30000)
    require(2 + 13 - 45 + 2 < -10 and 1 + 9 - 45 + 2 < -10)
    require(-400 + 4 + 1 < -350 and -1024 / math.log(2) < -350)
    for n in (0, 1):
        for f in itertools.product(range(-2, 3), repeat=1 << n):
            opt = {x for x, v in enumerate(f) if v == min(f)}
            allpats = patterns(n)
            keep = union(allpats[x] for x in opt)
            require({x for x, t in enumerate(allpats) if not t & ~keep} == opt)
            STATS["tiny_tables"] += 1
    # Exact Euclidean projection and approximate projected subgradient lemma
    # in 1D. Alternate extremal direction errors, including active constraints.
    for trial in range(100):
        box = Rat(rng.randint(1, 4))
        opt = Rat(rng.randint(-16, 16), 4)
        project = lambda x: max(-box, min(box, x))
        x = project(Rat(rng.randint(-10, 10), 2))
        objective = lambda x: abs(x - opt)
        D = 2 * box
        M = 2
        e = Rat(1, 512)
        zeta0 = Rat(1, 4096)
        step = D / (M * 10)
        tot = 0
        for i in range(100):
            tot += x
            g = (x > opt) - (x < opt) + (-1) ** i * e
            p = project(x - step * g)
            y = project(p + (-1) ** (trial + i) * zeta0)
            require(abs(y - p) <= zeta0 and abs(y) <= box)
            x = y
        gap = objective(tot / 100) - objective(project(opt))
        upper = D * M / 10 + D * e + (2 * D * zeta0 + zeta0 * zeta0) / (2 * step)
        require(0 <= gap <= upper)
        STATS["rational_projected_runs"] += 1
    # A convex tightened hinge on [-1,1], minimized at its switching point.
    for target in [Rat(i, 10) for i in range(-9, 11)]:
        s0 = target + 1
        for eps in (Rat(1), Rat(1, 100), Rat(1, 1 << 100)):
            z = min(s0 / 4, eps * s0 / 40)
            mult = 12 / z
            feasible = target - 2 * z
            loss = lambda x: -x + mult * max(0, x - feasible)
            tests = (-1, feasible, 1, feasible + eps / (4 * (mult - 1)))
            for x in tests:
                if loss(x) <= loss(feasible) + eps / 4:
                    require(x <= target - 7 * z / 4 and target - x < eps)
                    STATS["penalty_hinge"] += 1
    # A projection to a spectral interval and Frobenius ball can have flat
    # bisection intervals. Verify the squared-distance comparison on all pairs.
    for eig in ((-1, -1), (-4, 8), (2, 3), (9, 12), (0, 16)):
        for i, j in itertools.combinations_with_replacement(range(17), 2):

            def clipped(a):
                return tuple(min(2, max(Rat(1, 16), Rat(a * u, 16))) for u in eig)

            u, v = clipped(i), clipped(j)
            require(dot(sub(v, u), sub(v, u)) <= dot(v, v) - dot(u, u))
            STATS["flat_spectrum"] += 1


def rounded_phases(f):
    """Compose the actual quotient, floor, off-cube probes, decoding and ring
    update. Exhaustive search supplies a deliberately imperfect continuous point."""
    n = len(f).bit_length() - 1
    D = n + 2
    Q = D**12
    pats = patterns(n)
    M = max(1, max(map(abs, f)))
    cap = 0
    while D**cap < 2 * M and cap < D * D:
        cap += 1
    cap = min(D**2, 3 + cap)
    parent = set(range(1 << n))
    opt = {x for x in parent if f[x] == min(f)}
    for phase in range(cap + 1):
        R = scale(f, parent, n)
        if not R:
            require(parent == opt)
            STATS["composed_tables"] += 1
            return
        require(phase < cap)
        answers = []
        for pin in bits(union(pats[t] for t in parent)):
            ring = {t for t in parent if pats[t] & pin}
            lo = meet(ring)
            free = union(ring) ^ lo
            groups = []
            # An element forces precisely its principal ideal.
            while free:
                i = free & -free
                closure = meet(t for t in ring if t & i)
                group = closure & ~union(t for t in ring if not t & i)
                require(group & i and not group & ~free)
                free ^= group
                groups.append((group, closure))
            if not groups:
                answers.append(lo)
                continue
            h = []
            mapped = []
            for S in range(1 << n):
                full = lo | union(z for j, (_, z) in enumerate(groups) if S >> j & 1)
                require(full in ring)
                mapped.append(full)
                cost = sum(
                    bool(u & full) and not S >> j & 1 for j, (u, _) in enumerate(groups)
                )
                h.append(
                    (f[full] - f[lo]) * Q // R + cost * Q + count(S) * (n - count(S))
                )
            require(is_sub(h))
            # Adversarial allowed point, with clipping at each endpoint.
            # Numerators of gaps for a vertex can be as large as 10*D**4.
            index = max(
                (j for j, z in enumerate(h) if z - min(h) <= 9 * D**4),
                key=lambda j: (f[mapped[j]], h[j]),
            )
            den = D**16
            point = [den + 1 if index >> i & 1 else -1 for i in range(n)]

            def evalp(point):
                order = sorted(range(n), key=lambda i: -point[i])
                chain = [0]
                val = 0
                for i in order:
                    u = chain[-1]
                    chain.append(u | 1 << i)
                    val += (h[chain[-1]] - h[u]) * point[i]
                val += 4 * D * Q * sum(max(0, -x, x - den) for x in point)
                return val, chain

            raw, _ = evalp(point)
            cut, chain = evalp([min(den, max(0, x)) for x in point])
            require(0 <= cut - min(h) * den <= raw - min(h) * den <= den * 10 * D**4)
            # Never use an unqueried subset for the answer. Among tied
            # minimum h prefixes, take the worst actual integer reply.
            best = min(h[j] for j in chain)
            result = max((mapped[j] for j in chain if h[j] == best), key=f.__getitem__)
            diff = f[result] - min(f[x] for x in ring)
            require(0 <= 16 * D**4 * diff <= R)
            STATS["composed_pins"] += 1
            STATS["inexact_decodings"] += int(diff > 0)
            answers.append(result)
        v = min(f[x] for x in answers)
        masks = union(pats[x] for x in answers if 16 * D**4 * (f[x] - v) <= R)
        child = {i for i in range(1 << n) if not pats[i] & ~masks}
        require(opt <= child < parent and 8 * D * scale(f, child, n) <= R)
        parent = child
    raise AssertionError("composed cap")


def combined_cases(rng):
    for vals in itertools.product((-1, 0, 1), repeat=7):
        f = (0,) + vals
        if is_sub(f):
            rounded_phases(f)
    for _ in range(48):
        rounded_phases(randomized_table(rng.randint(2, 5), rng))
    for k in (60, 200, 2048, 8192):
        w = [2**k, 2 ** (k // 2), 1, -1]
        f = tuple(
            sum(a for j, a in enumerate(w) if t >> j & 1) - (1 << k) for t in range(16)
        )
        rounded_phases(f)
    require(STATS["composed_tables"] == 220 and STATS["inexact_decodings"] > 0)


def interior_counts():
    """Interior balanced vectors, synthetic continuation values and direct costs."""
    for r, g in itertools.product((16, 20, 32), (16, 64)):
        m, A = 32 * r * g, 2048 * r**2
        size, gap = r * m, g // 16
        tau, sigma, gamma = m // 2 - g, m // 2 - g // 4, r * g // 4
        for i in (1, 2, r // 2 - 1, r // 2):
            for z in (m // 2, tau, tau + 2 * gap, tau + 4 * gap,
                      sigma - 2 * gap, sigma, sigma + gap):
                for mode in range(6):
                    x = [0 if k % 2 else m for k in range(i - 1)]
                    for k in range(i, r + 1):
                        dev = (0, gap, -gap, (-1)**k * gap,
                               gap if k == r else -gap, -gap if k == r else gap)
                        x.append(z + dev[mode])
                    require(all(0 < t < m and abs(t - z) <= gap for t in x[i - 1:]))
                    # Direct joint minimization by suffix lengths, independent
                    # of the separated recurrence and its running tail.
                    def base(length):
                        if length == -1:
                            return sigma - x[-1]
                        return length * tau + gamma - sum(x[-length:]) if length else 0

                    pairs = [(l, u, sum(x) + g // 2 + base(l) + base(u))
                             for l in (0, -1, *range(2, r + 1, 2))
                             for u in (0, -1, *range(1, r + 1, 2))]
                    for y, child in itertools.product((0, size // 2, size), (0, 1, size)):
                        def continuation(l):
                            return y if l == 0 else child if l == -1 else size - y

                        terms = [A * t + continuation(l) for l, u, t in pairs]
                        answer = low_block(x, g, A, [1], [(y, size)], child, i + 1)
                        require(answer == min(terms), "interior disagreement")
                        tied = [(l, u) for (l, u, t), cost in zip(pairs, terms)
                                if cost == answer]
                        require(all(l != -1 and u != -1 and
                                    (not l or r - l <= i) and (not u or r - u <= i)
                                    for l, u in tied))
                        STATS["interior_ties"] += int(len(tied) > 1)
                        STATS["interior_vectors_with_costs"] += 1
                    for bit in (0, 1):
                        exact = min(t + (bit if l == -1 else 0) for l, u, t in pairs)
                        require(exact == low_block(x, g, 1, [], [], bit, i + 1))
                        STATS["interior_terminal"] += 1
    require(STATS["interior_ties"] > 0)


def finite_row_checks():
    # Approximate log(2) from below. Bound the omitted positive series by
    # its geometric majorant. Check the two clips even within one tail bound.
    for k in (8, 23, 53):
        t = Rat(1, 3)
        lo = 2 * sum(t**(2 * i + 1) / (2 * i + 1) for i in range(k))
        tail = 2 * t**(2 * k + 1) / ((2 * k + 1) * (1 - t * t))
        require(lo < 2 * sum(t**(2 * i + 1) / (2 * i + 1)
                             for i in range(k + 8)) < lo + tail)
        cutoff = 48000 * k * lo
        diff = 48000 * k * tail
        for sign in (-1, 1):
            point = sign * (cutoff + diff / 2)
            require(abs(point - min(cutoff, max(-cutoff, point))) <= diff)
        den = 1 << (4 * k)
        raw = [Rat((-1)**j * (j * j + 1), 3 * j + 7) for j in range(128)]
        rows = [math.floor(v * den) for v in raw]
        require(0 <= sum(raw) - Rat(sum(rows), den) < Rat(len(raw), den))
        require(abs(sum(rows)).bit_length() <=
                max(abs(i).bit_length() for i in rows) + 7)
        STATS["dyadic_row_sums"] += 1


def small_dual(f, classes):
    """Direct rational vertex enumeration on at most three quotient elements."""
    q = len(classes)
    masks = [sum(1 << i for i in C) for C in classes]
    sets = [sum(masks[j] for j in range(q) if b >> j & 1)
            for b in range(1 << q)]
    best = min(sets, key=f.__getitem__)
    greedy = {}
    for order in itertools.permutations(range(q)):
        y = [0] * q
        s = 0
        for j in order:
            y[j] = f[s | masks[j]] - f[s]
            s |= masks[j]
        greedy[order] = y
    # A vertex in a sign cell with h positive weights has h-1
    # independent zero coordinates in addition to sum(weights)=1.
    for h in range(1, q + 1):
        for orders in itertools.combinations(greedy, h):
            for zeros in itertools.combinations(range(q), h - 1):
                a = [[Rat(1)] * (h + 1)]
                a.extend([[Rat(greedy[o][j]) for o in orders] + [Rat(0)]
                          for j in zeros])
                for j in range(h):
                    pivot = next((r for r in range(j, h) if a[r][j]), None)
                    if pivot is None:
                        break
                    a[j], a[pivot] = a[pivot], a[j]
                    a[j] = [z / a[j][j] for z in a[j]]
                    for r in range(h):
                        if r != j:
                            a[r] = [z - a[r][j] * v for z, v in zip(a[r], a[j])]
                else:
                    w = [row[-1] for row in a]
                    if min(w) <= 0:
                        continue
                    x = [sum(t * greedy[o][j] for t, o in zip(w, orders))
                         for j in range(q)]
                    if sum(min(0, z) for z in x) == f[best] - f[0]:
                        STATS["dual_support_%d" % h] += 1
                        return best, orders, x
    raise AssertionError("missing dual certificate")


def partition_example(f, types):
    """Run the deterministic procedure, using the true types only in assertions."""
    n = len(types)
    vertices = range(n)
    p = len(set(types))
    excluded = {}
    reps = [0]

    def swap(s, u, v):
        return s ^ ((1 << u) | (1 << v)) if (s >> u ^ s >> v) & 1 else s

    def exclude(a, b, s):
        require(f[s] != f[swap(s, a, b)] and types[a] != types[b])
        excluded[a, b] = excluded[b, a] = s

    def test(orders):
        for order in orders:
            prefix = 0
            for j in order:
                C = classes[j]
                m = len(C)
                for length in range(1, m):
                    row = [prefix | sum(1 << z for z in (C + C)[i:i + length])
                           for i in range(m)]
                    for i, s in enumerate(row):
                        if f[s] != f[row[(i + 1) % m]]:
                            return s, C[i], C[(i + length) % m], reps[j]
                prefix |= sum(1 << z for z in C)
        return None

    for _ in range(p):
        require(len({types[r] for r in reps}) == len(reps))
        b = reps[-1]
        for a in reps[:-1]:
            s = excluded[a, b]
            D = s & ~((1 << a) | (1 << b))
            A, B = D | (1 << a), D | (1 << b)
            require(f[A] != f[B])
            for z in vertices:
                if z in (a, b):
                    continue
                if D >> z & 1:
                    t = (D ^ (1 << z)) | (1 << a) | (1 << b)
                    u, v = b, a
                    STATS["inside_comparisons"] += 1
                else:
                    t = D | (1 << z)
                    u, v = a, b
                    STATS["outside_comparisons"] += 1
                if f[t] != f[A]:
                    exclude(z, u, A)
                if f[t] != f[B]:
                    exclude(z, v, B)
        choices = [[a for a in reps if (z, a) not in excluded] for z in vertices]
        require(all(len(c) <= 1 for c in choices))
        if [] in choices:
            reps.append(choices.index([]))
            STATS["no_choice"] += 1
            continue
        classes = [tuple(z for z in vertices if choices[z] == [a]) for a in reps]
        require(all(a in C for a, C in zip(reps, classes)))
        STATS["split_classes"] += int(any(
            types[i] == types[j] and choices[i] != choices[j]
            for i, j in itertools.combinations(vertices, 2)))
        best, orders, x = small_dual(f, classes)
        witness = test(orders)
        if witness is None:
            require(f[best] == min(f))
            y = [None] * n
            for j, C in enumerate(classes):
                for z in C:
                    y[z] = x[j] / len(C)
            for s, value in enumerate(f):
                require(sum(y[i] for i in vertices if s >> i & 1) <= value - f[0])
            STATS["partition_minima"] += 1
            return
        s, u, v, a = witness
        require(f[s] != f[swap(s, u, v)])
        if a in (u, v):
            w = u if v == a else v
            exclude(w, a, s)
        else:
            STATS["three_swaps"] += 1
            for w in (u, v, u):
                t = swap(s, w, a)
                if f[s] != f[t]:
                    exclude(a, w, s)
                    break
                s = t
            else:
                raise AssertionError("missing representative witness")
        require(all((w, r) in excluded for r in reps))
        reps.append(w)
    raise AssertionError("too many representatives")


def partition_checks():
    for values in itertools.product((-1, 0, 1), repeat=7):
        f = (0,) + values
        if is_sub(f):
            partition_example(f, (0, 1, 2))
    rng = random.Random(181)
    for _ in range(90):
        types = [0, 1, 2] + [rng.randrange(3) for _ in range(rng.randrange(2, 6))]
        rng.shuffle(types)
        size = [types.count(i) for i in range(3)]
        costs = [rng.randrange(-6, 7) for _ in range(3)]
        weights = [[rng.randrange(4) for _ in range(3)] for _ in range(3)]
        f = []
        for s in range(1 << len(types)):
            count = [sum(int(t == j) for i, t in enumerate(types) if s >> i & 1)
                     for j in range(3)]
            cut = sum(weights[i][j] * count[i] * (size[j] - count[j])
                      for i in range(3) for j in range(3))
            f.append(9 + dot(costs, count) + cut)
        require(is_sub(f))
        partition_example(f, types)
    # A three-type table in which the witness sets have a common element.
    f = [bin(s).count("1") * (4 - bin(s).count("1")) + (s in (6, 12))
         for s in range(16)]
    require(is_sub(f))
    partition_example(f, (0, 1, 2, 1))
    require(STATS["dual_support_2"] and STATS["three_swaps"])
    require(STATS["no_choice"] and STATS["inside_comparisons"])


def recovery_checks():
    for r, g in ((16, 4), (20, 16), (28, 8)):
        m = 32 * r * g
        K = 2048 * r * r
        for bit in (0, 1):
            for A, weights, y, child in ((1, [], [], bit),
                                         (K, [1], [(0, r * m)], g // 2)):
                def value(x):
                    return low_block(x, g, A, weights, y, child)
                for i in range(r - 1):
                    for offset in (0, 1, 2):
                        x = [0] * i + [m * (5 + (j + offset) % 3) // 8
                                       for j in range(i, r)]
                        for j in range(i, r):
                            for change in (-1, 1):
                                z = list(x)
                                z[j] += change
                                require(value(z) - value(x) ==
                                        (0 if j == i else -A * change))
                                STATS["toggle_comparisons"] += 1
    # A full pool can hide the boundary after the first part.
    x = [0] + [2048] * 15
    for j in range(1, 16):
        z = x[:]
        z[j] -= 1
        require(low_block(z, 4, 1, [], [], 1) == low_block(x, 4, 1, [], [], 1) + 1)

    # Nonuniform regular prices, one terminal block. Use the joint
    # minimum over all state pairs, retaining ties. Indices start at 0.
    rng = random.Random(182)
    r, m, k, sigma = 16, 64, 2, 30
    for _ in range(8):
        prices = [m * (r - u) // 2 + rng.randrange(-7, 8) for u in range(r)]
        prices[-1] = m // 2 + rng.randrange(4)
        states = [[(r, 0), (r - 1, sigma)] + [(u, prices[u])
                  for u in range(j, r, 2)] for j in (0, 1)]
        pairs = list(itertools.product(*states))
        for (u, a), (v, b) in pairs:
            floor = a + b + m - 2 * sigma - (r - max(u, v)) * m
            require(floor >= (0 if u == v == r - 1 else 2))

        def costs(x, bit=0):
            cnt = [sum(x[u:]) for u in range(r + 1)]
            return [sum(x) + a + b + m - 2 * sigma - cnt[u] - cnt[v] +
                    bit * (u == r - 1) for (u, a), (v, b) in pairs]

        for _ in range(80):
            level = rng.randint(27, 40)
            x = [rng.randint(level - 4, level + 4) for u in range(r)]
            x[-1] = rng.randint(sigma + 1, m - 1)
            z = list(x)
            z[k] -= 1
            z[-1] += 1
            c = costs(x)
            if min(c) == min(costs(z)):
                for score, ((u, a), (v, b)) in zip(c, pairs):
                    if score == min(c):
                        require(u <= k and v <= k)
                        require((r - max(u, v) - 1) * m <=
                                sum(x[u:-1]) + sum(x[v:-1]))
                STATS["oriented_agreements"] += 1
            else:
                require(min(costs(z)) < min(c))
                STATS["oriented_disagreements"] += 1
            i = rng.randrange(r - 1)
            x = [0] * i + [rng.randint(1, m // 2) for j in range(i, r - 1)]
            x.append(rng.randint(m // 2 + 3, m))
            bit = rng.randrange(2)
            base = min(costs(x, bit))
            for j in (i, r - 1):
                z = x[:]
                z[j] -= 1
                delta = min(costs(z, bit)) - base
                require(delta == 1 if j == r - 1 else delta <= 0)
            STATS["pool_witnesses"] += 1
    require(STATS["oriented_agreements"] and STATS["oriented_disagreements"])


def permutation_moments():
    """Enumerate small ordered populations, checking the clipped-sum proof."""
    for m in range(2, 11):
        for raw in itertools.combinations_with_replacement(range(4), m):
            y = raw[::-1]
            for s in range(1, m // 2 + 1):
                k = m // (2 * s)
                w = [min(y[k-1], max(value, y[m-k])) for value in y]
                z = [m * value - sum(w) for value in w]
                u = sum(a**2 for a in z)
                v = sum(a**4 for a in z)
                require(k * v <= u*u)
                total = math.comb(m, s)
                a, b, c, d = [math.comb(m - j, s - j) if j <= s else 0
                              for j in range(1, 5)]
                vals = []
                good = avoid = joint = 0
                for J in itertools.combinations(range(m), s):
                    Z = sum(z[j] for j in J)
                    vals.append(Z)
                    moved = y[0] + sum(y[j] for j in J[1:])
                    success = moved * m >= s * sum(y)
                    good += int(success)
                    if J[-1] <= m - k:
                        avoid += 1
                        joint += int(Z >= 0)
                        require(success or Z < 0)
                require(len(vals) == total and sum(vals) == 0)
                require(sum(x**2 for x in vals) == (a - b) * u)
                require(sum(x**4 for x in vals) ==
                        (a - 7*b + 12*c - 6*d) * v + 3*(b - 2*c + d) * u**2)
                require(joint * total >= avoid * sum(x >= 0 for x in vals))
                require(2 * avoid >= total and 4096 * good >= total)
                STATS["finite_population_moments"] += 1
                STATS["ordered_subsets"] += total
    # Check both end moves directly for every ternary submodular table
    # passing the deterministic tests in a three-element context.
    for vals in itertools.product((-1, 0, 1), repeat=7):
        f = (0,) + vals
        if not is_sub(f):
            continue
        for m in (2, 3):
            full = (1 << m) - 1
            for A in ([0, 4] if m == 2 else [0]):
                h = [f[A | i] - f[A] for i in range(full + 1)]
                for signs in (h, [h[full ^ i] - h[full] for i in range(full + 1)]):
                    if len({signs[1 << j] for j in range(m)}) != 1:
                        continue
                    for order in itertools.permutations(range(m)):
                        y = []
                        P = 0
                        for j in order:
                            y.append(signs[P | (1 << j)] - signs[P])
                            P |= 1 << j
                        for T in range(1, full + 1):
                            J = [i for i, j in enumerate(order) if T >> j & 1]
                            require(signs[T] >= y[0] + sum(y[i] for i in J[1:]))
                            STATS["first_move_bounds"] += 1


def main():
    permutation_moments()
    partition_checks()
    recovery_checks()
    finite_row_checks()
    interior_counts()
    rng = random.Random(172)
    combined_cases(random.Random(180))
    bit_schedule_checks(random.Random(179))
    barrier_packing()
    weighted_checks(random.Random(173))
    scale_budget()
    exact_polynomial()
    rounding_core()
    sfm_gaussian_scores(random.Random(175))
    continuous_margins(random.Random(176))
    discrete_core(rng)
    exact_prefix_tests(random.Random(174))
    lower_core()
    for _ in range(200):
        f = randomized_table(rng.randint(2, 6), rng)
        require(is_sub(f))
        simulate_phases(f, rng)
        extension_test(f, rng)
    adaptive_partitions(random.Random(177))
    brute_weighted(random.Random(178))
    for key, val in sorted(STATS.items()):
        print("%-36s %d" % (key, val))
    square_root_checks(16, 913)
    print("PASS")


if __name__ == "__main__":
    main()
