"""Standard-library exhaustive search for A^T G A = G. Use compute.py for rank 72."""
from math import isqrt
from pathlib import Path
import sys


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


def vectors(R, norm):
    """All integer x of the requested squared norm. R = triangular(G)."""
    n = len(R)
    x = [0] * n

    def visit(i, budget):
        # budget = unspent norm times the current leading minor.
        if i < 0:
            if budget == 0:
                yield tuple(x)
            return
        pivot = R[i][i]
        previous = R[i-1][i-1] if i else 1
        shift = sum(R[i][j] * x[j] for j in range(i+1, n))
        cap = budget * previous
        bound = isqrt(cap)
        for t in range(-((bound + shift) // pivot), (bound - shift) // pivot + 1):
            x[i] = t
            rest = cap - (pivot * t + shift) ** 2
            yield from visit(i-1, rest // pivot)

    yield from visit(n-1, int(norm) * R[-1][-1])


def automorphisms(G):
    """Yield every integral automorphism, one matrix at a time, acting on columns."""
    R = triangular(G)
    n = len(G)
    columns, duals = [], []

    def extend(i):
        if i == n:
            yield tuple(zip(*columns))
            return
        for v in vectors(R, G[i][i]):
            if all(sum(a*b for a, b in zip(w, v)) == G[j][i] for j, w in enumerate(duals)):
                columns.append(v)
                duals.append(tuple(sum(a*b for a, b in zip(row, v)) for row in G))
                yield from extend(i+1)
                duals.pop()
                columns.pop()

    yield from extend(0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python code/direct.py gram.txt")
    count = 0
    for A in automorphisms(read_gram(sys.argv[1])):
        for row in A:
            print(*row)
        print()
        count += 1
    print(f"Order {count}", file=sys.stderr)
