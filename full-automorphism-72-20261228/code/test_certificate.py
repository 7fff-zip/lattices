"""Cross-check the spectral calculation and reject known proper subgroups."""
from itertools import combinations, product
import json
from math import factorial, prod
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from batch import INPUTS, ROOT
from certify import certify
from direct import read_gram
from leech import split
from sage.all import (QQ, ZZ, CyclotomicField, PolynomialRing, binomial,
                      diagonal_matrix, euler_phi, matrix, vector)
from spectra import check_spectra
from verify import verify


def alternate_spectra():
    """Use cyclotomic minimal polynomials and a Vandermonde system.

    No primitive-root sums, moment recurrence or projection enumeration
    are imported from spectra.py. Enumeration here is by subsets of orders.
    """
    t = PolynomialRing(QQ, "t").gen()
    degrees, powers = {}, {}
    for n in range(1, 73):
        if euler_phi(n) > 6:
            continue
        if n <= 2:
            p = t - (4 if n == 1 else 0)
        else:
            z = CyclotomicField(n).gen()
            p = (2 + z + z**(-1)).minpoly()(t)
        d = degrees[n] = int(p.degree())
        # f = product(1 - 2*lambda*t) over the roots of p.
        f = sum(p[j]*(2*t)**(d-j) for j in range(d+1))
        terms = [(f-1)**j for j in range(6)]
        powers[n] = [sum(binomial(-QQ(m)/2, j)*term for j, term in enumerate(terms)).truncate(6)
                     for m in range(24//d+1)]

    values = (0, 2, 3, 4, 8)
    V = matrix(QQ, [[x**i for x in values] for i in range(6)])
    solve = V[:5, :].inverse()
    # Coefficient of t^i in the Gaussian series, converted to a shell sum.
    scales = [QQ(196560*factorial(i))/prod(range(12, 12+i)) for i in range(6)]
    interior = [n for n in powers if n > 2]
    total, valid = 0, {}
    for count in range(4):
        for subset in combinations(interior, count):
            if sum(degrees[n] for n in subset) > 3:
                continue
            for mult in product(*(range(1, 24//degrees[n]+1) for n in subset)):
                terms = tuple(zip(subset, mult))
                left = 24 - sum(degrees[n]*m for n, m in terms)
                if left < 0:
                    continue
                base = prod((powers[n][m] for n, m in terms), start=t**0)
                for k in range(left+1):
                    total += 1
                    h = base * powers[1][k]  # remaining dimension has eigenvalue zero
                    sums = vector(QQ, [h[i]*scales[i] for i in range(6)])
                    sizes = solve*sums[:5]
                    if V*sizes != sums or any(v < 0 or v/2 not in ZZ for v in sizes):
                        continue
                    key = terms + tuple((n, m) for n, m in [(1, k), (2, left-k)] if m)
                    valid[key] = (h[1], tuple(sizes))
    return total, valid


class TestCertificate(unittest.TestCase):
    def test_spectra(self):
        self.assertEqual(alternate_spectra(), check_spectra())

    def test_proper_subgroups(self):
        # Remove every generator that moves the initial decomposition.
        # These smaller groups have valid generators and correctly reported
        # orders, yet each must fail the proof of fullness.
        for path in INPUTS:
            with self.subTest(path=path.name), TemporaryDirectory() as tmp:
                record = json.loads((ROOT / "results" / (path.stem + ".json")).read_text())
                B, _ = split(matrix(ZZ, read_gram(path)))
                Bi = B.inverse()
                signs = [B*diagonal_matrix(ZZ, [-1 if j//24 == i else 1 for j in range(72)])*Bi
                         for i in range(3)]
                kept = []
                for A in record["generators"]:
                    g = matrix(ZZ, A).T
                    if all(any(s*g == g*t for t in signs) for s in signs):
                        kept.append(A)
                self.assertLess(len(kept), len(record["generators"]))
                record.update(generators=kept, order=record["stabilizer_order"],
                              frame_orbit_size=1, generator_count=len(kept))
                result = Path(tmp) / (path.stem + ".json")
                result.write_text(json.dumps(record))
                verify((path, result))
                with self.assertRaisesRegex(ValueError, "Reached axes do not exhaust|Index bound failed"):
                    certify((path, result))


if __name__ == "__main__":
    unittest.main(verbosity=2)
