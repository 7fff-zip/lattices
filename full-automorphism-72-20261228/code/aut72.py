"""Compute and certify the four integral automorphism groups from their Gram matrices.

Run with SageMath and NumPy (tested with SageMath 10.9):
    sage -python code/aut72.py
    sage -python code/aut72.py L2.txt

Each groups/<name>.json gives the order and generators in the original basis.
The saved matrices act on columns: A.T * G * A == G. Internal calculations
act on rows, so a change of basis or isometry is transposed on output.
This computation is specific to the decompositions in the four supplied bases.
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product
import json
from math import comb, gcd, isqrt, prod
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile

# Sage needs a writable cache, including on machines with a read-only home.
_cache = tempfile.TemporaryDirectory(prefix="sage-aut72-")
os.environ["DOT_SAGE"] = _cache.name
import numpy as np
from sage.all import (GF, ZZ, block_diagonal_matrix, block_matrix,
                      diagonal_matrix, identity_matrix, matrix)


# Gram matrices, integer enumeration and the common quotient modulo two.


def read_gram(path):
    G = [list(map(int, row.split())) for row in Path(path).read_text().splitlines() if row.strip()]
    if not G or any(len(row) != len(G) for row in G) or G != [list(row) for row in zip(*G)]:
        raise ValueError("Expected a nonempty square symmetric integer matrix")
    return G


def triangular(G):
    """Integer symmetric elimination. R[i][i] is the leading minor of size i+1."""
    R = [list(map(int, row)) for row in G]
    n = len(R)
    previous = 1
    for i in range(n):
        pivot = R[i][i]
        if pivot <= 0:
            raise ValueError("G must be positive definite")
        for j in range(i + 1, n):
            for k in range(j, n):
                R[j][k] = (pivot * R[j][k] - R[i][j] * R[i][k]) // previous
        previous = pivot
    return R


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
    # Explicitly verify the model, including both independent kernel coordinates.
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
    """A rank-24 form with a choice of quotient and kernel coordinates."""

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
        require(h[12:,12:].is_zero() and h[:12,12:].is_invertible(), "Invalid kernel of the projection")
        kernel_basis = D[12:, :].change_ring(ZZ)
        require(all(a % 4 == 0 for a in (kernel_basis*F*kernel_basis.T).diagonal()),
                "The kernel of the projection must be totally singular")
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

    def lift(self, target, X, Y, translation):
        """Lift a specified binary action to a rank-24 isometry up to sign."""
        labels = self.labels[self.base]
        x, y = labels % 4096, labels // 4096
        ind = target.index(X[x] + 4096*(Y[y] ^ table(translation)[x]))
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
        A = block_matrix([[binary(X[list(UNITS)]), binary(translation)],
                          [0, binary(Y[list(UNITS)])]])
        if self.D*U.change_ring(K) != A*target.D:
            return None
        require(U*target.F*U.T == self.F, "Isometry check failed")
        return U


# Isometries between decompositions and the setwise stabilizer.
IDENTITY = (UNITS, PARTS)


def counts(sets):
    """For each x != 0, count the three difference sets and their intersections."""
    a, b = np.triu_indices(24, 1)
    D = np.zeros((3, 4095, 4096), dtype=np.uint8)
    for S, d in zip(sets, D):
        d[np.arange(4095)[:, None], S[:, a] ^ S[:, b]] = 1
    pairs = [(D[i-1] * D[i-2]).sum(axis=1) for i in PARTS]
    return np.vstack([D.sum(axis=2), pairs, (D[0]*D[1]*D[2]).sum(axis=1)]).T.astype(np.int16)


def basis_order(c):
    """Choose an order of the 12 basis vectors. All their possible images are tried."""
    cells = sorted([np.flatnonzero(c == j) for j in np.unique(c)], key=len)
    outside = np.ones(4096, dtype=bool)
    outside[0] = False
    span = np.array([0])
    basis = []
    for _ in range(12):
        # Order by the size of the class over the current span.
        best = 4097
        for cell in cells:
            x = cell[outside[cell]]
            if not len(x):
                continue
            _, first, counts = np.unique(c[x[:, None] ^ span], axis=0,
                                         return_index=True, return_counts=True)
            if counts.min() < best:
                best = counts.min()
                b = x[first[counts.argmin()]]
            if best == 1:
                break
        basis.append(int(b))
        span = np.r_[span, span ^ b]
        outside[span] = False
    return basis


def linear_maps(c, d, basis):
    """Enumerate A with c(x) = d(xA). The unique tuple at zero forces injectivity."""
    source = table(basis)
    images = np.zeros((1, 1), dtype=np.uint16)
    for k, b in enumerate(basis):
        t = 1 << k
        choices = np.flatnonzero(d == c[b]).astype(np.uint16)
        # One row per partial map, one column per element of its domain.
        row = np.repeat(np.arange(len(images)), len(choices))
        a = np.tile(choices, len(images))
        match = c[source[t:2*t]]
        # Test the entire new coset. Start with individual columns, then batches.
        n = min(16, t)
        for j in range(1, n):
            ok = d[images[row, j] ^ a] == match[j]
            row, a = row[ok], a[ok]
        for j in range(n, t, 64):
            ok = np.all(d[images[row, j:j+64] ^ a[:, None]] == match[j:j+64], axis=1)
            row, a = row[ok], a[ok]
        if not len(row):
            return []
        left = images[row]
        images = np.hstack([left, left ^ a[:, None]])
    columns = np.argsort(source)[list(UNITS)]
    return [tuple(map(int, row)) for row in images[:, columns]]


def candidates(S, T):
    """Enumerate compatible pairs (quotient action, component permutation)."""
    names = {}

    def encode(R):
        return np.array([0] + [names.setdefault(tuple(r), len(names)+1) for r in R])

    c = encode(S.counts)
    order = None
    cache = {}
    for p in permutations(PARTS):
        d = encode(T.counts[:, list(p) + [j+3 for j in p] + [6]])
        if Counter(c) != Counter(d):
            continue
        if order is None:
            order = basis_order(c)
        key = d.tobytes()
        if key not in cache:
            cache[key] = linear_maps(c, d, order)
        for a in cache[key]:
            yield a, p


def shifts(S, T):
    """Every translation carrying the 24-element set S onto T."""
    Y = set(map(int, T))
    return [t for t in (int(S[0]) ^ y for y in sorted(Y))
            if all((int(x) ^ t) in Y for x in S)]


def translations(S, T, X, Y):
    """All linear b such that S(x)Y + b(x) = T(xX) for every nonzero x."""
    s = Y[S]
    t = T[X[1:]-1]
    options = [()]
    for i, u in enumerate(UNITS):
        rows = shifts(s[u-1], t[u-1])
        if not rows:
            return []
        sums = [shifts(s[u+v-1], t[u+v-1]) for v in UNITS[:i]]
        options = [b+(h,) for b in options for h in rows
                   if all((h ^ r) in valid for r, valid in zip(b, sums))]
        if not options:
            return []
    target = np.sort(t, axis=1)
    return [b for b in options if np.array_equal(np.sort(s ^ table(b)[1:, None], axis=1), target)]


class Decomposition:
    def __init__(self, G, B, forms):
        require(2*G == B*block_diagonal_matrix(forms)*B.T, "Decomposition does not reconstruct the input")
        self.G, self.B, self.F = G, B, forms
        self.Bi = B.inverse()
        self.D = sections(B)
        self.parts = [Component(f, d) for f, d in zip(forms, self.D)]
        self.P = self.parts[0].P
        require(all(c.P == self.P for c in self.parts), "Inconsistent glue pairings")
        self.Pi = self.P.inverse()
        a, b, c = [part.sets for part in self.parts]
        self.counts = counts([a, b, c])
        # Test all possible norm-6 triples directly in the glue.
        mask = np.zeros((4095, 4096), dtype=bool)
        mask[np.arange(4095)[:, None], c] = True
        require(not mask[np.arange(4095)[:, None, None], a[:, :, None] ^ b[:, None, :]].any(),
                "A norm-6 vector exists")

    def lifts(self, target, action):
        """For fixed (A,p) yield all integral block isometries modulo three signs."""
        a, p = action
        X = table(a)
        # A P_target Y^t = P_source
        Y = table(pack((target.Pi * binary(a).inverse() * self.P).T))
        options = []
        for i, j in enumerate(p):
            valid = translations(self.parts[i].sets, target.parts[j].sets, X, Y)
            if not valid:
                return
            options.append(valid)
        for b in product(*options):
            if any(x ^ y ^ z for x, y, z in zip(*b)):
                continue
            U = [self.parts[i].lift(target.parts[j], X, Y, b[i]) for i, j in enumerate(p)]
            if all(u is not None for u in U):
                yield U

    def isometry(self, target, p, U):
        M = block_matrix(ZZ, [[U[i] if p[i] == j else 0 for j in PARTS] for i in PARTS])
        g = (self.B * M * target.Bi).change_ring(ZZ)
        require(g * self.G * g.T == self.G, "Nonisometric lift")
        return g

    def transporter(self, target):
        for action in candidates(self, target):
            U = next(self.lifts(target, action), None)
            if U is not None:
                return self.isometry(target, action[1], U)
        return None


def right_multiply(g):
    a, p = g
    values = table(a).tolist()

    def multiply(h):
        b, q = h
        return tuple(map(values.__getitem__, b)), tuple(map(p.__getitem__, q))

    return multiply


def closure(gens):
    steps = list(map(right_multiply, gens))
    group = {IDENTITY}
    queue = deque(group)
    while queue:
        h = queue.popleft()
        for step in steps:
            g = step(h)
            if g not in group:
                group.add(g)
                queue.append(g)
    return group


class Stabilizer:
    """Full stabilizer of the unordered input decomposition, by finite coset enumeration."""
    def __init__(self, decomposition):
        self.decomposition = decomposition
        self.kernel = list(decomposition.lifts(decomposition, IDENTITY))
        require(bool(self.kernel), "Missing identity lift")
        self.actions = {IDENTITY}
        self.lifted = []
        rejected = []
        seen = self.actions.copy()
        self.candidate_count = 0
        for action in candidates(decomposition, decomposition):
            self.candidate_count += 1
            if action in seen:
                continue
            U = next(decomposition.lifts(decomposition, action), None)
            if U is None:
                # The whole coset H*action fails, since every h in H lifts.
                rejected.append(action)
                seen.update(map(right_multiply(action), self.actions))
            else:
                self.lifted.append((action, U))
                self.actions = closure([g for g, _ in self.lifted])
                seen = self.actions.copy()
                for bad in rejected:
                    seen.update(map(right_multiply(bad), self.actions))
        require(len(seen) == self.candidate_count, "Incomplete coset accounting")
        self.order = 8 * len(self.kernel) * len(self.actions)

    def generators(self):
        f = self.decomposition
        for i in PARTS:
            D = diagonal_matrix(ZZ, [-1 if j//24 == i else 1 for j in range(72)])
            yield (f.B * D * f.Bi).change_ring(ZZ)
        for U in self.kernel:
            g = f.isometry(f, PARTS, U)
            if not g.is_one():
                yield g
        for (_, p), U in self.lifted:
            yield f.isometry(f, p, U)


# The finite list of spectra allowed by the spherical moments.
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


def multiplicities(start=3, dim=24, interior=3):
    """All 24 eigenvalues, with at most three distinct ones strictly between 0 and 4."""
    for k in range(dim+1):
        yield tuple((n, m) for n, m in ((1, k), (2, dim-k)) if m)
    for n, sums in POWERS.items():
        degree = sums[0]
        if n < start or degree > interior:
            continue
        for m in range(1, dim//degree+1):
            for tail in multiplicities(n+1, dim-m*degree, interior-degree):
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
    for terms in multiplicities():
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


# Images of the three summands, followed by the orbit calculation.
E = identity_matrix(ZZ, 72)
COORDINATE = (0, 0, 96)
DIAGONAL = (0, 48, 48)
SIMILARITY = (24, 24, 48)
QUADRATIC = (24, 36, 36)
BLOCK = (32, 32, 32)


def join(blocks):
    return blocks[0].augment(blocks[1]).augment(blocks[2])


def swaps(H):
    """All isometries U from j to k giving a pure exchange, up to sign."""
    f = H.decomposition
    for i in PARTS:
        j, k = (i+1) % 3, (i+2) % 3
        p = list(PARTS)
        p[j], p[k] = k, j
        action = (UNITS, tuple(p))
        if action in H.actions:
            for L in f.lifts(f, action):
                if L[i] in (I, -I) and L[j]*L[k] in (I, -I):
                    yield i, j, k, L[j]


def similarities(f, i, j, k, U):
    """All multiplier-2 maps R such that (xR, x, xU) belongs to the glue."""
    C = f.B.change_ring(K).row_space().basis_matrix()
    A, B, D = (block(C, t) for t in (i, j, k))
    rows = (B*U.change_ring(K) + D).left_kernel().basis_matrix()
    require(rows.nrows() == 24 and (rows*B).rank() == 24, "Ambiguous third component")
    r = (rows*B).inverse() * (rows*A)
    if r.rank() != 12:
        return
    # The image of R is the whole preimage of rowspace(r) in component i.
    J = preimage(r)
    F = (J*f.F[i]*J.T / 2).change_ring(ZZ)
    Y = (J.change_ring(K)*f.D[i].inverse())[:, :12]
    require(Y.rank() == 12, "Invalid quotient in multiplier-2 case")
    N = Y.left_kernel().basis_matrix()
    M = Y.solve_left(identity_matrix(K, 12))
    N = (M*F.change_ring(K)*N.T).solve_right(f.P).T*N
    target = Component(F, M.stack(N))
    require(target.P == f.P, "Incorrectly aligned pairings")
    source = f.parts[j]
    identity = table(UNITS)
    for b in translations(source.sets, target.sets, identity, identity):
        V = source.lift(target, identity, identity, b)
        if V is not None:
            R = V*J
            require(R.change_ring(K) == r and R*f.F[i]*R.T == 2*f.F[j],
                    "Invalid multiplier-2 lift")
            yield R


def exchange_subspaces(H):
    f = H.decomposition
    for i, j, k, U in swaps(H):
        N = preimage(f.D[j][12:, :])
        for sign in (-1, 1):
            W = [0*I]*3
            W[j], W[k] = N, sign*N*U
            yield DIAGONAL, join(W)
        for R in similarities(f, i, j, k, U):
            for a, b in product((-1, 1), repeat=2):
                W = [None]*3
                W[i], W[j], W[k] = a*R, I, b*U
                yield SIMILARITY, join(W)


def quadratic_operator(f, U, V):
    """Recover the self-adjoint operator D with D^2 = D + I, if it exists."""
    # Identify the last two components with the first. The putative subspace
    # reduces to (x, xD, x(D-I)) in the code, a triple with zero sum.
    M = join([block(f.B, 0), block(f.B, 1)*U.inverse(), block(f.B, 2)*V.inverse()])
    C = M.change_ring(ZZ).change_ring(K).row_space().basis_matrix()
    S = block(C, 0) + block(C, 1) + block(C, 2)
    W = S.left_kernel().basis_matrix()*C
    require(W.nrows() == 24 and block(W, 0).rank() == 24, "Ambiguous quadratic operator")
    Q = block(W, 0).inverse()*block(W, 1)
    part = f.parts[0]
    X = part.V
    A = int_array((Q*part.D.inverse()).change_ring(ZZ))
    labels = ((X @ A) % 2) @ (1 << np.arange(24, dtype=np.int64))
    first = part.index(labels) >= 0
    second = part.index(labels ^ part.labels) >= 0
    if np.any(first & second):
        return None
    # Norms of xD and x(D-I) sum to 12. Their residues determine (xD,x).
    values = np.full(len(X), 2, dtype=np.int64)
    values[first], values[second] = 0, 4
    # Fourth moment over one vector per antipodal pair.
    moment = matrix(ZZ, ((X.T*values) @ X).tolist())
    D = (part.F*moment/2520 - 12*I)/2
    if D.denominator() != 1:
        return None
    D = D.change_ring(ZZ)
    if D*D == D+I and D.change_ring(K) == Q and D*part.F == part.F*D.T:
        return D
    return None


def quadratic_subspaces(H):
    f = H.decomposition
    rotation = None
    for a, p in sorted(H.actions):
        if p != (1, 2, 0):
            continue
        t = table(a)
        if not all(t[b] == b ^ i for i, b in zip(UNITS, a)):
            continue
        for L in f.lifts(f, (a, p)):
            if rotation is None:
                rotation = L
            U, V = L[0], L[2].inverse().change_ring(ZZ)
            D = quadratic_operator(f, U, V)
            if D is None:
                continue
            for b, c in product((-1, 1), repeat=2):
                W = [I, b*D*U, c*(D-I)*V]
                # Apply the same verified three-cycle for the other positions
                # of the projection which is an isometry.
                for _ in PARTS:
                    yield QUADRATIC, join(W)
                    W = [W[2]*rotation[2], W[0]*rotation[0], W[1]*rotation[1]]


def block_involutions(H):
    """Enumerate involutions acting separately on the components, each trace 8."""
    f = H.decomposition
    pending = {a for a, p in H.actions if p == PARTS
               and np.array_equal(table(a)[list(a)], UNITS)}
    conjugators = [(table(a), list(pack(binary(a).inverse())))
                   for (a, p), _ in H.lifted if p == PARTS]

    def matching(a):
        for U in f.lifts(f, (a, PARTS)):
            if all(abs(x.trace()) == 8 and x*x == I for x in U):
                yield [x if x.trace() == 8 else -x for x in U]

    # Existence of a lift of this type is invariant under conjugation by
    # block-preserving elements. Only empty classes are skipped.
    while pending:
        a = min(pending)
        pending.remove(a)
        orbit = [a]
        for b in orbit:
            t = table(b)
            for forward, inverse in conjugators:
                c = tuple(map(int, forward[t[inverse]]))
                if c in pending:
                    pending.remove(c)
                    orbit.append(c)
        lifts = list(matching(a))
        if lifts:
            yield from lifts
            for b in orbit[1:]:
                yield from matching(b)


def block_subspaces(H):
    f = H.decomposition
    for U in block_involutions(H):
        g = f.isometry(f, PARTS, U)
        X = (g + E).left_kernel().basis_matrix()
        h = (X*f.G*X.T/2).change_ring(ZZ)
        require(X.nrows() == 24 and h.det() == 1, "Unexpected block eigenspace")
        T = h.LLL_gram().T
        require(T.base_ring() == ZZ and abs(T.det()) == 1, "Invalid kernel basis change")
        yield BLOCK, T*X*f.B


def subspaces(H):
    for i in PARTS:
        yield COORDINATE, 2*E[24*i:24*(i+1), :]
    yield from exchange_subspaces(H)
    yield from quadratic_subspaces(H)
    yield from block_subspaces(H)


def orbit(permutations):
    found = {PARTS}
    queue = [PARTS]
    for w in queue:
        for p in permutations:
            v = tuple(sorted(p[i] for i in w))
            if v not in found:
                found.add(v)
                queue.append(v)
    return found


class OrbitSearch:
    """List orthogonal triples, then determine the orbit of the starting triple."""

    def __init__(self, H):
        self.H = H
        f = H.decomposition
        F = block_diagonal_matrix(f.F)
        self.types, self.rows, self.forms, self.involutions = [], [], [], []
        for kind, W in subspaces(H):
            # In the original coordinates the subspace has basis X and Gram 2h.
            X = (W*f.Bi).change_ring(ZZ)
            h = (X*f.G*X.T/2).change_ring(ZZ)
            require(h.det() == 1 and X.change_ring(K).rank() == 24, "Nonprimitive subspace")
            hi = h.inverse().change_ring(ZZ)
            traces = [(hi*block(W, i)*f.F[i]*block(W, i).T).trace() for i in PARTS]
            require(tuple(sorted(traces)) == kind, "Incorrect subspace type")
            involution = E - f.G*X.T*hi*X
            require(involution*f.G*involution.T == f.G and X*involution == -X, "Invalid subspace involution")
            if involution not in self.involutions:
                self.types.append(kind)
                self.rows.append(W)
                self.forms.append(h)
                self.involutions.append(involution)

        indices = range(len(self.rows))
        orthogonal = {(i, j) for i, j in combinations(indices, 2)
                      if (self.rows[i]*F*self.rows[j].T).is_zero()}
        self.triples = {w for w in combinations(indices, 3)
                        if all(pair in orthogonal for pair in combinations(w, 2))}
        self.excluded = {}
        # A missing subspace with three 2*rank-16 projections would send the
        # starting triple to a triple of the block subspaces just enumerated.
        for w in sorted(self.triples):
            if all(self.types[i] == BLOCK for i in w):
                target = self.target(w)
                require(f.transporter(target) is None,
                        "A block triple is reachable. The trace-32 case needs further analysis")
                self.exclude(w, target)

    def target(self, w):
        W = self.rows[w[0]].stack(self.rows[w[1]]).stack(self.rows[w[2]])
        f = self.H.decomposition
        B = (2*f.B*W.inverse()).change_ring(ZZ)
        return Decomposition(f.G, B, [self.forms[i] for i in w])

    def exclude(self, w, target):
        self.excluded[w] = int(target.counts[:, :3].max())

    def permutation(self, g):
        inv = g.inverse().change_ring(ZZ)
        p = tuple(self.involutions.index(inv*s*g) for s in self.involutions)
        require(sorted(p) == list(range(len(self.rows))), "Incomplete subspace permutation")
        return p

    def solve(self):
        f = self.H.decomposition
        gens = list(self.H.generators())
        steps = [self.permutation(g) for g in gens]
        reached = orbit(steps)
        require(reached == {PARTS}, "Stabilizer moved the starting decomposition")
        for s in self.involutions:
            p = self.permutation(s)
            larger = orbit(steps + [p])
            if larger != reached:
                gens.append(s)
                steps.append(p)
                reached = larger
        # Search every still unaccounted-for triple. A successful transporter
        # supplies a generator. An exhaustive failure excludes that triple.
        while True:
            require(reached <= self.triples and not reached.intersection(self.excluded),
                    "Inconsistent decomposition orbit")
            remaining = self.triples - reached - self.excluded.keys()
            if not remaining:
                break
            w = min(remaining)
            target = self.target(w)
            g = f.transporter(target)
            if g is None:
                self.exclude(w, target)
            else:
                gens.append(g)
                steps.append(self.permutation(g))
                reached = orbit(steps)
                require(w in reached, "Transporter missed its target")
        self.reached = reached
        return gens


def construct(G):
    """Return integral column generators and the counts used in the proof."""
    tested, spectra = check_spectra()
    initial = Decomposition(G, *split(G))
    stabilizer = Stabilizer(initial)
    search = OrbitSearch(stabilizer)
    generators = [g.T for g in search.solve()]
    for A in generators:
        require(A.base_ring() == ZZ and A.T*G*A == G and abs(A.det()) == 1,
                "Invalid output generator")

    r, t = len(search.reached), len(search.triples)
    require(r <= t < 2*r, "Index bound failed")
    require(r + len(search.excluded) == t, "Incomplete decomposition count")
    require(all(v != int(initial.counts[:, :3].max()) for v in search.excluded.values()),
            "An excluded decomposition needs a further isometry check")
    order = stabilizer.order * r
    types = (COORDINATE, DIAGONAL, SIMILARITY, QUADRATIC, BLOCK)
    counts = [search.types.count(kind) for kind in types]
    report = [
        f"{tested} spectra tested, {len(spectra)} retained",
        f"{stabilizer.candidate_count} possible actions, {len(stabilizer.actions)} liftable",
        f"kernel {8*len(stabilizer.kernel)}, stabilizer {stabilizer.order}",
        f"subspaces by trace triple {counts}",
        f"maximum difference counts {int(initial.counts[:, :3].max())}, "
        f"excluded triples {sorted(search.excluded.values())}",
        f"orbit size {r}, at most {t} triples, index <= {t}/{r} < 2",
        f"FULL, order {order}, {len(generators)} generators",
    ]
    return generators, order, report


def compute_file(task):
    path, directory = task
    generators, order, report = construct(matrix(ZZ, read_gram(path)))
    target = directory / (path.stem + ".json")
    # Keep one matrix row per line. Write only after all checks have succeeded.
    rows = [",\n".join("      " + json.dumps(list(map(int, row))) for row in g.rows())
            for g in generators]
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as out:
        out.write('{\n  "order": ' + str(order) + ',\n  "generators": [\n    [\n')
        out.write("\n    ],\n    [\n".join(rows))
        out.write("\n    ]\n  ]\n}\n")
    Path(out.name).replace(target)
    return path.name + "\n  " + "\n  ".join(report) + f"\n  {target}"


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Gram matrices (default: all four)")
    parser.add_argument("--output", type=Path, default=root / "groups")
    args = parser.parse_args()
    paths = args.files or [root / name for name in ("Gamma72.txt", "L1.txt", "L2.txt", "L3.txt")]
    if len({p.stem for p in paths}) < len(paths):
        parser.error("Input file stems must be distinct")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(p, args.output) for p in paths]
    if len(jobs) == 1:
        print(compute_file(jobs[0]))
    else:
        workers = min(os.cpu_count() or 1, len(jobs))
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            for result in pool.map(compute_file, jobs):
                print(result, flush=True)


if __name__ == "__main__":
    main()
