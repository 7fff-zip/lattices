"""Optional regression tests. Run with sage -python code/test_solver.py."""
import json
from itertools import product
import unittest

from batch import INPUTS, ROOT, prepare_sage

prepare_sage()
import numpy as np
from sage.all import ZZ, block_diagonal_matrix, matrix

from axes import block_involutions, construct
from direct import automorphisms, read_gram, triangular, vectors
from glue import Frame, Stabilizer
from leech import I, PARTS, UNITS, split, table


class TestSolver(unittest.TestCase):
    def test_integer_bounds(self):
        G = [[4, 1, -2], [1, 4, -1], [-2, -1, 4]]
        R = triangular(G)
        for q in range(10):
            # G >= I by diagonal dominance, hence this box is sufficient.
            box = {x for x in product(range(-3, 4), repeat=3)
                   if sum(x[i]*G[i][j]*x[j] for i in PARTS for j in PARTS) == q}
            self.assertEqual(set(vectors(R, q)), box)
        self.assertEqual(len(set(automorphisms([[2, -1], [-1, 2]]))), 12)
        self.assertEqual(len(set(automorphisms([[2, 0], [0, 2]]))), 8)

    def test_all_block_involutions(self):
        # Skip the conjugacy optimization. Test every eligible projected action.
        for path in INPUTS:
            with self.subTest(path=path.name):
                G = matrix(ZZ, read_gram(path))
                f = Frame(G, *split(G))
                H = Stabilizer(f)
                full = []
                for a, p in H.actions:
                    if p == PARTS and np.array_equal(table(a)[list(a)], UNITS):
                        for U in f.lifts(f, (a, p)):
                            if all(abs(t.trace()) == 8 and t*t == I for t in U):
                                full.append([t if t.trace() == 8 else -t for t in U])
                self.assertCountEqual(list(block_involutions(H)), full)

    def test_basis_changes(self):
        # These changes preserve the flag used by split, but alter the input
        # entries and need not be isometries.
        M = I[[*range(1, 24), 0], :]
        M.add_multiple_of_row(0, 4, -1)
        Q = I[list(reversed(range(24))), :]
        Q.add_multiple_of_row(5, 6, 1)
        R = block_diagonal_matrix([M, Q, M])
        inv = R.T.inverse()
        for path in INPUTS:
            with self.subTest(path=path.name):
                G = matrix(ZZ, read_gram(path))
                data = json.loads((ROOT / "results" / (path.stem + ".json")).read_text())
                generators, stats = construct(R*G*R.T)
                self.assertEqual(stats["order"], data["order"])
                for A in generators:
                    original = (R.T*A*inv).change_ring(ZZ)
                    self.assertEqual(original.T*G*original, G)


if __name__ == "__main__":
    unittest.main(verbosity=2)
