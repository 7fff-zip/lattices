"""Exact 24-dimensional enumeration and coordinates for the rank-72 search.

Internally, coordinates are rows. D is a change of basis over F_2, with a
residue written (x,y) D. A 12-bit integer stores each of x and y, low bit first.
"""
from functools import lru_cache
from math import isqrt

import numpy as np
from sage.all import GF, ZZ, block_diagonal_matrix, block_matrix, identity_matrix, matrix

from direct import triangular


K = GF(2)
I = identity_matrix(ZZ, 24)
UNITS = tuple(1 << i for i in range(12))
PARTS = (0, 1, 2)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def binary(rows):
    return matrix(K, [[(int(r) >> j) & 1 for j in range(12)] for r in rows])


def pack(A):
    return tuple(sum(int(a) << j for j, a in enumerate(row)) for row in A.rows())


def table(rows):
    """Values of an F_2-linear map specified by its packed rows."""
    y = np.empty(1 << len(rows), dtype=np.int32)
    y[0] = 0
    for i, r in enumerate(rows):
        y[1 << i:2 << i] = y[:1 << i] ^ r
    return y


def int_array(M):
    """Convert a Sage integer matrix straight to a rectangular NumPy array."""
    return np.asarray(M.list(), dtype=np.int64).reshape(M.dimensions())


def preimage(subspace):
    """Row basis for the preimage of a binary subspace in Z^24."""
    return subspace.change_ring(ZZ).stack(2*I).hermite_form(include_zero_rows=False)


def block(M, i):
    return M[:, 24*i:24*(i+1)]


def split(G):
    """Write 2G = B diag(F_0,F_1,F_2) B^t in the supplied basis."""
    require(G.dimensions() == (72, 72) and G.is_symmetric() and G.det() == 1
            and all(a % 2 == 0 for a in G.diagonal()), "Expected an even unimodular rank-72 form")
    F = G[48:,48:] / 2
    X = G[24:48,48:] * F.inverse()
    H = G[24:48,24:48] - X*F*X.T/2
    Z = G[:24,48:] * F.inverse()
    Y = (G[:24,24:48] - Z*F*X.T/2) * H.inverse()
    T = preimage(X.change_ring(ZZ).change_ring(K).left_kernel().basis_matrix())
    B = block_matrix([[I, 2*Y*T.inverse(), Z],
                      [0, 2*T.inverse(), X],
                      [0, 0, 2*I]]).change_ring(ZZ)
    forms = [h.change_ring(ZZ) for h in (F, T*H*T.T/2, F)]
    require(2*G == B*block_diagonal_matrix(forms)*B.T, "The input needs a different decomposition")
    return B, forms


def sections(B):
    """Put the glue into the form ((x,a),(x,b),(x,a+b))."""
    C = B.change_ring(K).row_space().basis_matrix()
    require(C.nrows() == 36 and abs(B.det()) == 2**36, "Wrong glue index")
    # Match the two pair subcodes using their common third coordinate.
    S = block(C, 1).left_kernel().basis_matrix() * C
    R = block(C, 0).left_kernel().basis_matrix() * C
    require(S.nrows() == R.nrows() == 12, "Wrong pair subcode dimension")
    S = block(S, 2).solve_left(block(R, 2)) * S
    pivots = block(S, 0).stack(block(C, 0)).T.pivots()
    U = C[[i-12 for i in pivots[12:]], :]
    D = [block(U, i).stack(block(A, i)) for i, A in enumerate((S, R, R))]
    require(all(d.is_invertible() for d in D), "A coordinate projection failed")
    # Explicitly verify the model, including both independent vertical variables.
    E = block_matrix([[d[:12] for d in D],
                      [D[0][12:], 0, D[2][12:]],
                      [0, D[1][12:], D[2][12:]]])
    require(E.row_space() == C.row_space(), "Glue reconstruction failed")
    return D


def short_vectors(F):
    return _enumerate(tuple(map(int, F.list())))


@lru_cache(maxsize=12)
def _enumerate(entries):
    """Enumerate all norm <= 4 vectors up to sign, in batches of exact integers.

    This is the same integer elimination as direct.vectors. The preliminary
    basis change affects only runtime. Its determinant is checked exactly.
    """
    F = matrix(ZZ, 24, 24, entries)
    require(F.is_symmetric() and F.det() == 1 and F.is_positive_definite()
            and all(a % 2 == 0 for a in F.diagonal()), "Invalid component form")
    T = F.LLL_gram().T
    require(T.base_ring() == ZZ and abs(T.det()) == 1, "Invalid basis change")
    H = T*F*T.T
    R = triangular(H.rows())
    # Every partial vector has a real completion of norm <= 4. Thus its fixed
    # entries satisfy |x_i| <= 2 sqrt((H^-1)_ii). These conservative limits
    # keep dot products, budgets and squares strictly within signed 64 bits.
    require(max(map(abs, T.list())) <= 10**5 and max(H.inverse().diagonal()) <= 10**5
            and max(abs(r) for row in R for r in row) <= 10**7, "Integer bounds exceeded")
    r = np.array(R, dtype=np.int64)
    X = np.empty((1, 0), dtype=np.int64)
    budget = np.array([4], dtype=np.int64)    # det(H) = 1
    for i in reversed(range(24)):
        p, q = R[i][i], R[i-1][i-1] if i else 1
        cap = budget*q
        floor, rem = np.divmod(X @ r[i, i+1:], p)
        # 0 <= rem < p, |rem+p*d| <= sqrt(4*p*q). Hence -m-1 <= d <= m.
        m = isqrt(4*q // p)
        rows, costs = [], []
        for d in range(-m-1, m+1):
            rest = cap - (rem + p*d)**2
            # Keep the sign with last nonzero coordinate positive.
            keep = (rest >= 0) & ((budget < 4*p) | (d >= floor))
            rows.append(np.column_stack((d-floor[keep], X[keep])))
            costs.append(rest[keep] // p)
        X, budget = np.vstack(rows), np.concatenate(costs)
    require(np.count_nonzero(budget == 4) == 1 and np.count_nonzero(budget == 0) == 98280
            and len(X) == 98281, "Expected minimum 4 and 196560 shortest vectors")
    V = X[budget == 0] @ int_array(T)
    require(np.abs(V).max() < 10000 and max(map(abs, entries)) < 10**6, "Vector bounds exceeded")
    require(np.all(((V @ int_array(F))*V).sum(axis=1) == 4), "Wrong vector norm")
    V.setflags(write=False)
    return V


def residues(V, D):
    """Pack (x,y) as x + 4096*y, using a matrix D of residue basis rows."""
    A = int_array(D.inverse().change_ring(ZZ))
    return ((V @ A) % 2) @ (1 << np.arange(24, dtype=np.int64))


class Component:
    """A rank-24 form with a choice of quotient and vertical labels."""

    def __init__(self, F, D):
        self.F, self.D, self.V = F, D, short_vectors(F)
        self.labels = residues(self.V, D)
        order = np.argsort(self.labels)
        self.sorted_labels = self.labels[order]
        self.order = order
        x, y = self.labels % 4096, self.labels // 4096
        require(np.all(np.diff(self.sorted_labels) > 0) and
                np.array_equal(np.bincount(x, minlength=4096), [0] + [24]*4095),
                "The shortest lines must occupy 24 different residues above each nonzero x")
        self.sets = y[np.argsort(x)].reshape(4095, 24).astype(np.int32)
        h = D*F.change_ring(K)*D.T
        require(h[12:,12:].is_zero() and h[:12,12:].is_invertible(), "Invalid vertical space")
        vertical = D[12:, :].change_ring(ZZ)
        require(all(a % 4 == 0 for a in (vertical*F*vertical.T).diagonal()),
                "The vertical space must be totally singular")
        self.P = h[:12,12:]
        # Select a spanning set whose nonorthogonality graph is connected.
        # The signs of its images will then be determined up to one global sign.
        for n in (96, 512, len(self.V)):
            self.base = list(matrix(ZZ, self.V[:n].tolist()).T.pivots())
            if len(self.base) == 24:
                break
        require(len(self.base) == 24, "Shortest lines did not span")
        self.M = matrix(ZZ, self.V[self.base].tolist())
        self.Mi = self.M.inverse()
        self.Q = self.M*F*self.M.T
        reached = {0}
        for _ in range(24):
            reached |= {j for i in reached for j in range(24) if self.Q[i,j]}
        require(len(reached) == 24, "Disconnected signing basis")

    def index(self, labels):
        i = np.searchsorted(self.sorted_labels, labels).clip(max=len(self.V)-1)
        return np.where(self.sorted_labels[i] == labels, self.order[i], -1)

    def lift(self, target, X, Y, shear):
        """Lift a specified binary action to a rank-24 isometry up to sign."""
        labels = self.labels[self.base]
        x, y = labels % 4096, labels // 4096
        ind = target.index(X[x] + 4096*(Y[y] ^ table(shear)[x]))
        if np.any(ind < 0):
            return None
        M = matrix(ZZ, target.V[ind].tolist())
        Q = M*target.F*M.T
        signs = [1] + [0]*23
        queue = [0]
        for i in queue:
            for j in range(24):
                a, b = self.Q[i,j], Q[i,j]
                if abs(a) != abs(b):
                    return None
                if a:
                    s = signs[i] if a == b else -signs[i]
                    if signs[j] and s != signs[j]:
                        return None
                    if not signs[j]:
                        signs[j] = s
                        queue.append(j)
        for i, s in enumerate(signs):
            if s == -1:
                M.rescale_row(i, -1)
        U = self.Mi*M
        if U.denominator() != 1:
            return None
        U = U.change_ring(ZZ)
        A = block_matrix([[binary(X[list(UNITS)]), binary(shear)],
                          [0, binary(Y[list(UNITS)])]])
        if self.D*U.change_ring(K) != A*target.D:
            return None
        require(U*target.F*U.T == self.F, "Isometry check failed")
        return U
