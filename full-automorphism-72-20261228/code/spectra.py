"""Finite projection spectrum check. See PROOF.md for the two design identities."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb, gcd, prod


@lru_cache(None)
def mobius(n):
    if n == 1:
        return 1
    return -sum(mobius(d) for d in range(1, n) if n % d == 0)


def ramanujan(n, k):
    g = gcd(n, k)
    return sum(d * mobius(n//d) for d in range(1, g+1) if g % d == 0)


def powers(n):
    """Traces of (2+z+1/z)^k for primitive n-th roots z, identifying z and 1/z."""
    return tuple(sum(comb(2*k, j)*ramanujan(n, k-j) for j in range(2*k+1))
                 // (1 if n <= 2 else 2) for k in range(6))


# phi(n) <= 6 implies n <= 72 since phi(n)^2 >= n/2.
POWERS = {n: powers(n) for n in range(1, 73) if ramanujan(n, 0) <= 6}
VALUES = (0, 2, 3, 4, 8)


def candidates(start=3, dim=24, interior=3):
    """All 24 eigenvalues, with at most three distinct ones strictly between 0 and 4."""
    for k in range(dim+1):
        yield tuple((n, m) for n, m in ((1, k), (2, dim-k)) if m)
    for n, sums in POWERS.items():
        degree = sums[0]
        if n < start or degree > interior:
            continue
        for m in range(1, dim//degree+1):
            for tail in candidates(n+1, dim-m*degree, interior-degree):
                yield ((n, m),) + tail


def polynomial(roots):
    coefficients = [1]
    for r in roots:
        coefficients = [a - r*b for a, b in zip([0]+coefficients, coefficients+[0])]
    return coefficients


def spectra():
    # The first six moments all use the same denominator 12*13*14*15*16.
    factors = [prod(range(12+i, 17)) for i in range(6)]
    f = polynomial(VALUES)
    survivors = {}
    tested = 0
    for terms in candidates():
        tested += 1
        p = [sum(POWERS[n][k]*m for n, m in terms) for k in range(6)]
        h = [1]
        for k in range(1, 6):
            h.append(sum(h[k-j]*p[j]*2**(j-1)*prod(range(k-j+1, k)) for j in range(1, k+1)))
        moments = [x*y for x, y in zip(h, factors)]
        if sum(a*b for a, b in zip(f, moments)):
            continue
        counts = []
        for v in VALUES:
            others = [x for x in VALUES if x != v]
            num = sum(a*b for a, b in zip(polynomial(others), moments))
            counts.append(Fraction(196560*num, factors[0]*prod(v-x for x in others)))
        if all(c >= 0 and c.denominator == 1 and c % 2 == 0 for c in counts):
            survivors[terms] = (p[1], tuple(map(int, counts)))
    return tested, survivors


@lru_cache(None)
def check_spectra():
    tested, found = spectra()
    handled = {((1, 24),), ((2, 24),), ((3, 24),), ((4, 24),), ((5, 12),),
               ((1, 8), (2, 16)), ((4, 16), (2, 8))}
    traces = {t for t, _ in found.values()}
    triples = {s for s in combinations_with_replacement(sorted(traces), 3) if sum(s) == 96}
    if set(found) != handled or triples != {(0, 0, 96), (0, 48, 48), (24, 24, 48),
                                            (24, 36, 36), (32, 32, 32)}:
        raise ArithmeticError("Projection case outside the proof")
    return tested, found


if __name__ == "__main__":
    total, valid = check_spectra()
    print(f"Checked {total} spectra")
    for terms, (trace, counts) in sorted(valid.items()):
        print(terms, "trace", trace, "counts", counts)
