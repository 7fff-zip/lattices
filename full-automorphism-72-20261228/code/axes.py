"""Enumerate the possible images of a scaled Leech summand.

An axis is represented by 24 rows in the ambient (F0 + F1 + F2)/2
coordinates. The case labels are the sorted traces of its three projection
operators. PROOF.md gives the completeness argument for each case.
"""
from collections import Counter
from itertools import combinations, product

import numpy as np
from sage.all import ZZ, block_diagonal_matrix, identity_matrix, matrix

from glue import Frame, Stabilizer, shears
from leech import (I, K, PARTS, UNITS, Component, binary, block, int_array, pack, preimage,
                   require, split, table)
from spectra import check_spectra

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
    f = H.frame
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
    for b in shears(source.sets, target.sets, identity, identity):
        V = source.lift(target, identity, identity, b)
        if V is not None:
            R = V*J
            require(R.change_ring(K) == r and R*f.F[i]*R.T == 2*f.F[j],
                    "Invalid multiplier-2 lift")
            yield R


def exchange_axes(H):
    f = H.frame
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
    # Identify the last two components with the first. The putative axis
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


def quadratic_axes(H):
    f = H.frame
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
    f = H.frame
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


def block_axes(H):
    f = H.frame
    for U in block_involutions(H):
        g = f.isometry(f, PARTS, U)
        X = (g + E).left_kernel().basis_matrix()
        h = (X*f.G*X.T/2).change_ring(ZZ)
        require(X.nrows() == 24 and h.det() == 1, "Unexpected block eigenspace")
        T = h.LLL_gram().T
        require(T.base_ring() == ZZ and abs(T.det()) == 1, "Invalid kernel basis change")
        yield BLOCK, T*X*f.B


def axes(H):
    for i in PARTS:
        yield COORDINATE, 2*E[24*i:24*(i+1), :]
    yield from exchange_axes(H)
    yield from quadratic_axes(H)
    yield from block_axes(H)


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


class AxisSearch:
    """List orthogonal triples, then determine the orbit of the starting triple."""

    def __init__(self, H):
        self.H = H
        f = H.frame
        F = block_diagonal_matrix(f.F)
        self.types, self.rows, self.forms, self.flips = [], [], [], []
        for kind, W in axes(H):
            # In the original coordinates the axis has basis X and Gram 2h.
            X = (W*f.Bi).change_ring(ZZ)
            h = (X*f.G*X.T/2).change_ring(ZZ)
            require(h.det() == 1 and X.change_ring(K).rank() == 24, "Nonprimitive axis")
            hi = h.inverse().change_ring(ZZ)
            traces = [(hi*block(W, i)*f.F[i]*block(W, i).T).trace() for i in PARTS]
            require(tuple(sorted(traces)) == kind, "Incorrect axis type")
            flip = E - f.G*X.T*hi*X
            require(flip*f.G*flip.T == f.G and X*flip == -X, "Invalid axis involution")
            if flip not in self.flips:
                self.types.append(kind)
                self.rows.append(W)
                self.forms.append(h)
                self.flips.append(flip)

        indices = range(len(self.rows))
        orthogonal = {(i, j) for i, j in combinations(indices, 2)
                      if (self.rows[i]*F*self.rows[j].T).is_zero()}
        self.triples = {w for w in combinations(indices, 3)
                        if all(pair in orthogonal for pair in combinations(w, 2))}
        self.excluded = {}
        # A missing axis with three 2*rank-16 projections would flip the
        # starting triple to a triple of the block axes just enumerated.
        for w in sorted(self.triples):
            if all(self.types[i] == BLOCK for i in w):
                target = self.target(w)
                require(f.transporter(target) is None,
                        "A block triple is reachable. The trace-32 case needs further analysis")
                self.exclude(w, target)

    def target(self, w):
        W = self.rows[w[0]].stack(self.rows[w[1]]).stack(self.rows[w[2]])
        f = self.H.frame
        B = (2*f.B*W.inverse()).change_ring(ZZ)
        return Frame(f.G, B, [self.forms[i] for i in w])

    def exclude(self, w, target):
        self.excluded[w] = int(target.colours[:, :3].max())

    def permutation(self, g):
        inv = g.inverse().change_ring(ZZ)
        p = tuple(self.flips.index(inv*s*g) for s in self.flips)
        require(sorted(p) == list(range(len(self.rows))), "Incomplete axis permutation")
        return p

    def solve(self):
        f = self.H.frame
        gens = list(self.H.generators())
        steps = [self.permutation(g) for g in gens]
        reached = orbit(steps)
        require(reached == {PARTS}, "Stabilizer moved the starting frame")
        for s in self.flips:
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
                    "Inconsistent frame orbit")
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
    """Return column-action generators and the finite-search counts."""
    tested, spectra = check_spectra()
    frame = Frame(G, *split(G))
    H = Stabilizer(frame)
    search = AxisSearch(H)
    gens = [g.T for g in search.solve()]
    for A in gens:
        require(A.base_ring() == ZZ and A.T*G*A == G and abs(A.det()) == 1,
                "Invalid output generator")
    counts = Counter(search.types)
    stats = {
        "order": H.order * len(search.reached),
        "stabilizer_order": H.order,
        "colour_actions": H.candidate_count,
        "liftable_actions": len(H.actions),
        "kernel_order": 8*len(H.kernel),
        "spectra_checked": tested,
        "spectra_retained": len(spectra),
        "axis_counts": {str(t): counts[t] for t in sorted(counts)},
        "orthogonal_triples": len(search.triples),
        "frame_orbit_size": len(search.reached),
        "start_max_difference_count": int(frame.colours[:, :3].max()),
        "excluded_max_difference_counts": sorted(search.excluded.values()),
        "generator_count": len(gens),
    }
    return gens, stats
