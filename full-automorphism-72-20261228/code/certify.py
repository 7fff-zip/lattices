"""Check the article's proof of fullness from the Gram matrices and generators.

Run with sage -python code/certify.py. This program does not call the group
constructor or GAP. It derives its own upper bounds before comparing with the
saved orders. See results/Full-automorphism-groups.pdf.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations
import json
from math import prod

from batch import prepare_sage, run
from direct import read_gram, triangular, vectors
from spectra import check_spectra

prepare_sage()
import numpy as np
from sage.all import ZZ, diagonal_matrix, identity_matrix, matrix, pari
from leech import K, pack, preimage, require, sections, split, table

# These labels select points at which to apply orbit-stabilizer. They are
# witnesses for short bounds, not asserted orbit lengths or group orders.
POINTS = {
    "Gamma72": (11, 1648, 245, 48, 2, 1),
    "L1": (2, 372, 9, 53, 145, 528, 1028, 2112, 1),
    "L2": (1, 50, 2, 4),
    "L3": (1, 14, 306, 530, 1202, 2292, 2),
}
PARTS = (0, 1, 2)
E = identity_matrix(ZZ, 72)
I = identity_matrix(K, 12)
IDENTITY = (pack(I), PARTS)
LABELS = np.arange(4096)
PARITY = np.array([(-1)**x.bit_count() for x in range(4096)], dtype=np.int64)


def block(M, i, j):
    return M[24*i:24*i+24, 24*j:24*j+24]


def frozen(M):
    M.set_immutable()
    return M


def array(M):
    return np.asarray(M.list(), dtype=np.int64).reshape(M.dimensions())


def small(M, bound):
    return np.all((M >= -bound) & (M <= bound))


@lru_cache(maxsize=3)
def shell(entries):
    """Prove minimum four and certify the entire shell by the quintic bound."""
    F = matrix(ZZ, 24, 24, entries)
    require(F == F.T and F.det() == 1 and all(a % 2 == 0 for a in F.diagonal()),
            "Invalid component")
    T = F.LLL_gram().T
    require(T.base_ring() == ZZ and abs(T.det()) == 1, "Invalid reduction")
    H = T*F*T.T
    # Positive pivots and an exhaustive integer search for norm 2.
    require(next(vectors(triangular(H), 2), None) is None, "Found a root")
    # PARI only supplies witnesses. An incomplete list cannot pass the test.
    X = np.asarray(pari(H).qfminim(4, 98280, 0)[2].python(), dtype=np.int64).T
    require(X.shape == (98280, 24) and small(X, 10**4) and small(array(T), 10**5),
            "Invalid witness list")
    V = X @ array(T)
    require(small(V, 10**4) and small(array(F), 10**6), "Unsafe integer bound")
    require(np.all(((V @ array(F))*V).sum(axis=1) == 4), "Wrong witness norm")
    residues = V % 2
    require(len(np.unique(residues @ (1 << np.arange(24)))) == 98280,
            "Repeated antipodal line")
    return residues


def fibres(F, D):
    """Labels of the 24 shortest lines above each nonzero quotient vector."""
    h = D*F.change_ring(K)*D.T
    P = h[:12, 12:]
    V = D[12:, :].change_ring(ZZ)
    require(P.is_invertible() and h[12:, 12:].is_zero()
            and all(a % 4 == 0 for a in (V*F*V.T).diagonal()), "Invalid pairing")
    R = shell(tuple(F.list()))
    labels = ((R @ array(D.inverse().change_ring(ZZ))) % 2) @ (1 << np.arange(24))
    x, y = labels % 4096, labels // 4096
    require(np.array_equal(np.bincount(x), [0] + [24]*4095), "Wrong fibre sizes")
    return P, np.vstack([np.zeros((1, 24), dtype=np.int64), y[np.argsort(x)].reshape(-1, 24)])


def differences(row):
    return {u ^ v for u, v in combinations(map(int, row), 2) if u != v}


def colours(S):
    """Triple of sizes, three opposite pair sizes, and the common size."""
    C = []
    for a, b, c in zip(*S):
        X, Y, Z = map(differences, (a, b, c))
        C.append(tuple(map(len, (X, Y, Z, Y & Z, X & Z, X & Y, X & Y & Z))))
    hist = Counter(C)
    permitted = []
    for p in permutations(PARTS):
        cols = p + tuple(i+3 for i in p) + (6,)
        if Counter(tuple(row[j] for j in cols) for row in C) == hist:
            permitted.append(p)
    return C, permitted


def period_rank(S):
    """Rank of necessary binary equations on the 144 entries of one shear."""
    def bits(x):
        return [(x >> j) & 1 for j in range(12)]
    equations = []
    for x in range(1, 4096):
        if x.bit_count() > 2:
            continue
        Y = set(map(int, S[x]))
        a = min(Y)
        shifts = [a ^ y for y in Y]
        periods = [bits(t) for t in shifts if {y ^ t for y in Y} == Y]
        for v in matrix(K, periods).right_kernel_matrix().rows():
            equations.append([a*b for a in bits(x) for b in v])
    return matrix(K, equations).rank()


def flag_bound(C, P, S, points):
    """Upper bound by successive stabilizers, using the signed character sum."""
    c = np.unique(C, axis=0, return_inverse=True)[1].ravel()
    dual = table(pack(P))
    factors = []
    for b in points:
        factors.append(int(np.count_nonzero(c == c[b])))
        # Products of three signed sums. The glue makes the signs cancel.
        forward = prod(PARITY[s[b] & dual[:, None]].sum(axis=1) for s in S)
        backward = prod(PARITY[s & dual[b]].sum(axis=1) for s in S)
        backward[0] = 0  # S_i(0) is empty. The rectangular arrays pad this row.
        refined = np.column_stack((c, c[LABELS ^ b], forward, backward))
        c = np.unique(refined, axis=0, return_inverse=True)[1].ravel()
    require(len(set(c)) == 4096, "Last point stabilizer not certified trivial")
    return factors


def projected(M, D, P):
    """Get the common quotient action and block permutation, when monomial."""
    targets = [[j for j in PARTS if not block(M, i, j).is_zero()] for i in PARTS]
    if any(len(row) != 1 for row in targets):
        return None
    p = tuple(row[0] for row in targets)
    shears, maps = [], []
    for i, j in enumerate(p):
        R = D[i]*block(M, i, j).change_ring(ZZ).change_ring(K)*D[j].inverse()
        require(R[12:, :12].is_zero(), "Vertical space not preserved")
        maps.append((R[:12, :12], R[12:, 12:]))
        shears.append(R[:12, 12:])
    Q, Y = maps[0]
    require(sorted(p) == list(PARTS) and maps == [(Q, Y)]*3 and Q*P*Y.T == P
            and sum(shears).is_zero(), "Inconsistent glue action")
    return pack(Q), p


def certify_stabilizer(matrices, D, P, S, points):
    """Match the upper bounds by words in the supplied monomial generators."""
    C, perms = colours(S)
    factors = flag_bound(C, P, S, points)
    ranks = [period_rank(s) for s in S]
    # Two shears determine the third. Use the tightest two bounds.
    emax = 8 * 2**sum(sorted(144-r for r in ranks)[:2])
    qmax = len(perms)*prod(factors)
    kernel_gens, steps, generators = [], [], []
    for M in matrices:
        action = projected(M, D, P)
        if action is None:
            continue
        M = M.change_ring(ZZ)
        generators.append(M)
        if action == IDENTITY:
            kernel_gens.append(M)
        else:
            a, p = action
            steps.append((table(a).tolist(), p, M))

    kernel = {frozen(E)}
    queue = [E]
    for g in queue:
        for t in kernel_gens:
            h = frozen(g*t)
            if h not in kernel:
                kernel.add(h)
                queue.append(h)
                require(len(queue) <= emax, "Kernel bound failed")
    require(len(kernel) == emax, "Kernel bound not attained")
    words = {IDENTITY: ()}
    queue = [IDENTITY]
    for g in queue:
        b, q = g
        for j, (values, p, _) in enumerate(steps):
            h = tuple(values[v] for v in b), tuple(p[i] for i in q)
            if h not in words:
                words[h] = words[g] + (j,)
                queue.append(h)
                require(len(queue) <= qmax, "Quotient bound failed")
    require(len(words) == qmax, "Quotient bound not attained")

    def lifts(key):
        g = E
        for j in words[key]:
            g = g*steps[j][2]
        require(projected(g, D, P) == key, "Word failed")
        for t in kernel:
            yield frozen(g*t)

    info = [f"permutations {len(perms)}, point factors {factors}, ranks {ranks}",
            f"projected group {qmax}, kernel {emax}, stabilizer {emax*qmax}"]
    return emax*qmax, generators, words, lifts, perms, ranks, info


def transposition(p):
    return p != PARTS and any(i == j for i, j in enumerate(p))


def flips_in_stabilizer(words, lifts, generators, perms):
    """All pure exchanges, eligible cycles and diagonal rank-eight flips."""
    graphs, blocks, cycles = set(), set(), 0
    tested = 0
    for a, p in words:
        if transposition(p) and a == IDENTITY[0]:
            i = next(j for j in PARTS if p[j] == j)
            for g in lifts((a, p)):
                if block(g, i, i).is_one() and g*g == E:
                    graphs.add(g)
        if p not in (PARTS, (1, 2, 0)):
            continue
        square = tuple(map(int, table(a)[list(a)]))
        if p == (1, 2, 0) and all((t ^ v) == (1 << i) for i, (t, v) in enumerate(zip(square, a))):
            cycles += 1
        if p == PARTS and square == IDENTITY[0]:
            tested += 1
            for g in lifts((a, p)):
                if all(block(g, i, i).trace() == 8 for i in PARTS) and g*g == E:
                    blocks.add(g)

    # A frame of diagonal rank-eight flips could open up the other
    # trace-32 case. On L2 a known symmetry transposes two members of
    # this unique triple. No such permutation is possible on the input.
    require(len(blocks) <= 3, "Too many diagonal flips for this certificate")
    witness = None
    if len(blocks) == 3:
        triple = list(blocks)
        require(all(((E-g)*(E-h)).is_zero() for g, h in combinations(triple, 2)),
                "Expected an orthogonal triple of diagonal flips")
        require(not any(map(transposition, perms)), "Input may admit transpositions")
        for j, g in enumerate(generators, 1):
            gi = g.inverse().change_ring(ZZ)
            image = [gi*s*g for s in triple]
            if all(t in triple for t in image) and transposition(tuple(triple.index(t) for t in image)):
                witness = j
                break
        require(witness is not None, "Diagonal triple not excluded")
    return graphs, blocks, cycles, tested, witness


def similarity_bound(graphs, D, F, S, P, ranks):
    """At most two choices per signed exchange, or a residue obstruction."""
    upper = 0
    tests = {}
    for g in graphs:
        i = next(i for i in PARTS if block(g, i, i).is_one())
        j, k = (i+1) % 3, (i+2) % 3
        if ranks[j] == 144:
            upper += 2
            continue
        U = block(g, j, k).change_ring(K)
        C = (D[j]*U*D[k].inverse())[:12, 12:]
        key = (i, pack(C))
        if key in tests:
            continue
        J = preimage(I.augment(C)*D[i])
        h = (J*F[i]*J.T / 2).change_ring(ZZ)
        R = shell(tuple(h.list()))
        X = (J.change_ring(K)*D[i].inverse())[:, :12]
        labels = ((R @ array(X.change_ring(ZZ))) % 2) @ (1 << np.arange(12))
        require(np.array_equal(np.bincount(labels), [0] + [24]*4095), "Bad projection")
        # Compare actual difference sets in the dual of the common quotient.
        # Pair a difference with arbitrary lifts of its twelve basis vectors.
        N = X.left_kernel_matrix()
        h2 = h.change_ring(K)
        require(N.nrows() == 12 and (N*h2*N.T).is_zero(), "Bad vertical space")
        dual = array((h2*X.solve_left(I).T).change_ring(ZZ))
        source_dual = table(pack(P.T))
        for x in range(1, 4096):
            target = ((R[labels == x] @ dual) % 2) @ (1 << np.arange(12))
            s, t = differences(source_dual[S[j][x]]), differences(target)
            if s != t:
                tests[key] = (x, len(s), len(t), len(s & t))
                break
        require(key in tests, "Multiplier-two case not excluded")
    return upper, sorted(tests.values())


def frame_orbit(gens, B, Bi):
    """Conjugate three involutions in the original basis, using row action."""
    signs = [diagonal_matrix(ZZ, [-1 if j//24 == i else 1 for j in range(72)]) for i in PARTS]
    start = frozenset(frozen((B*s*Bi).change_ring(ZZ)) for s in signs)
    steps = [(g.inverse().change_ring(ZZ), g) for g in gens]
    found, queue = {start}, [start]
    for triple in queue:
        for gi, g in steps:
            image = frozenset(frozen(gi*s*g) for s in triple)
            if image not in found:
                found.add(image)
                queue.append(image)
    return found


def frame_bound(orbit, B, Bi, graphs, blocks, sim, quadratic):
    reached = set().union(*orbit)
    kinds = Counter()
    for s in reached:
        M = Bi*s*B
        kind = tuple(sorted(48-2*block(M, i, i).trace() for i in PARTS))
        kinds[kind] += 1
    require(kinds[(24, 24, 48)] == sim and kinds[(24, 36, 36)] == quadratic,
            "Reached axes do not exhaust the two uniqueness bounds")
    # Coordinates are already present. Graph and block lists are exhaustive.
    axes = list(reached | {frozen((B*s*Bi).change_ring(ZZ)) for s in graphs | blocks})
    require(len(axes) == 3 + len(graphs) + sim + quadratic + len(blocks),
            "Inconsistent axis counts")
    orthogonal = {(i, j) for i, j in combinations(range(len(axes)), 2)
                  if ((E-axes[i])*(E-axes[j])).is_zero()}
    triples = {frozenset(axes[i] for i in ix) for ix in combinations(range(len(axes)), 3)
               if all(pair in orthogonal for pair in combinations(ix, 2))}
    require(orbit <= triples and len(triples) < 2*len(orbit), "Index bound failed")
    return len(triples), kinds


def certify(task):
    path, result = task
    record = json.loads(result.read_text())
    G = matrix(ZZ, read_gram(path))
    gens = []
    for rows in record["generators"]:
        require(all(type(a) is int for row in rows for a in row), "Noninteger entry")
        g = matrix(ZZ, rows).T
        require(g.dimensions() == (72, 72) and g*G*g.T == G and abs(g.det()) == 1,
                "Invalid generator")
        gens.append(g)

    B, F = split(G)
    Bi = B.inverse()
    D = sections(B)
    pairs, S = zip(*(fibres(h, d) for h, d in zip(F, D)))
    require(pairs[0] == pairs[1] == pairs[2], "Pairings differ")
    # Compare every possible sum of two labels with the third fibre.
    for a, b, c in zip(S[0][1:], S[1][1:], S[2][1:]):
        require(set(map(int, c)).isdisjoint((a[:, None] ^ b).ravel()), "Norm-six vector")
    tested_spectra, possible = check_spectra()
    matrices = [Bi*g*B for g in gens]
    k, stabilizing, words, lifts, perms, ranks, info = certify_stabilizer(
        matrices, D, pairs[0], S, POINTS[path.stem])
    graphs, blocks, cycles, tested, witness = flips_in_stabilizer(
        words, lifts, stabilizing, perms)
    sim, tests = similarity_bound(graphs, D, F, S, pairs[0], ranks)
    # Three choices of position and four choices of relative signs for
    # every eligible cycle modulo the independent component signs.
    quadratic = 3 * 4 * cycles * (k // len(words) // 8)
    orbit = frame_orbit(gens, B, Bi)
    t, kinds = frame_bound(orbit, B, Bi, graphs, blocks, sim, quadratic)
    r = len(orbit)
    info.append(f"spectra checked {tested_spectra}, retained {len(possible)}")
    info.append(f"tested {tested} ordered actions squaring to 1, eligible cycles {cycles}")
    if tests:
        info.append(f"multiplier-two obstruction (label, source, target, overlap) {tests}")
    if witness:
        info.append(f"diagonal triple transposed by stabilizing generator {witness}")
    types = ((0, 0, 96), (0, 48, 48), (24, 24, 48), (24, 36, 36), (32, 32, 32))
    require(set(kinds) <= set(types), "Unexpected projection traces")
    info.append(f"axis bounds [3, {len(graphs)}, {sim}, {quadratic}, {len(blocks)}], "
                f"reached {[kinds[kind] for kind in types]}")
    info.append(f"frame orbit {r}, at most {t} triples, index <= {t}/{r} < 2")
    order = k*r
    require(order == record["order"], "Proved order differs from file")
    return path.name + "\n  " + "\n  ".join(info) + f"\n  FULL, order {order}"


if __name__ == "__main__":
    run(certify, __doc__)
