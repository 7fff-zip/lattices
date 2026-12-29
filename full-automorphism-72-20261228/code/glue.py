"""Exact isometries carrying one unordered triple of components to another."""
from collections import Counter, deque
from itertools import permutations, product

import numpy as np
from sage.all import ZZ, block_diagonal_matrix, block_matrix, diagonal_matrix

from leech import Component, PARTS, UNITS, binary, pack, require, sections, table

IDENTITY = (UNITS, PARTS)


def colours(sets):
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
        # Order by the size of the colour class over the current span.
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
    """Enumerate A with c(x) = d(xA). The unique colour at zero forces injectivity."""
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

    c = encode(S.colours)
    order = None
    cache = {}
    for p in permutations(PARTS):
        d = encode(T.colours[:, list(p) + [j+3 for j in p] + [6]])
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


def shears(S, T, X, Y):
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


class Frame:
    def __init__(self, G, B, forms):
        require(2*G == B*block_diagonal_matrix(forms)*B.T, "Frame does not reconstruct the input")
        self.G, self.B, self.F = G, B, forms
        self.Bi = B.inverse()
        self.D = sections(B)
        self.parts = [Component(f, d) for f, d in zip(forms, self.D)]
        self.P = self.parts[0].P
        require(all(c.P == self.P for c in self.parts), "Inconsistent glue pairings")
        self.Pi = self.P.inverse()
        a, b, c = [part.sets for part in self.parts]
        self.colours = colours([a, b, c])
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
            valid = shears(self.parts[i].sets, target.parts[j].sets, X, Y)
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
    """Full stabilizer of the unordered input frame, by finite coset enumeration."""
    def __init__(self, frame):
        self.frame = frame
        self.kernel = list(frame.lifts(frame, IDENTITY))
        require(bool(self.kernel), "Missing identity lift")
        self.actions = {IDENTITY}
        self.lifted = []
        rejected = []
        seen = self.actions.copy()
        self.candidate_count = 0
        for action in candidates(frame, frame):
            self.candidate_count += 1
            if action in seen:
                continue
            U = next(frame.lifts(frame, action), None)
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
        f = self.frame
        for i in PARTS:
            D = diagonal_matrix(ZZ, [-1 if j//24 == i else 1 for j in range(72)])
            yield (f.B * D * f.Bi).change_ring(ZZ)
        for U in self.kernel:
            g = f.isometry(f, PARTS, U)
            if not g.is_one():
                yield g
        for (_, p), U in self.lifted:
            yield f.isometry(f, p, U)
