"""Construct Aut(G) for the four supplied Gram matrices. Run with sage -python."""
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from batch import CONVENTION, prepare_sage, run, save
from direct import read_gram


def compute(path):
    """Return full integral column-action generators and the search statistics."""
    prepare_sage()
    from sage.all import ZZ, matrix
    from axes import construct
    return construct(matrix(ZZ, read_gram(path)))


def automorphism_group(path):
    """Construct a Sage matrix group over ZZ and return it with its order."""
    generators, stats = compute(path)
    from sage.all import MatrixGroup
    return MatrixGroup(generators), stats["order"]


def load_group(path):
    """Load a previously computed JSON result as a Sage matrix group and order."""
    prepare_sage()
    from sage.all import ZZ, matrix, MatrixGroup
    record = json.loads(Path(path).read_text())
    if record["convention"] != CONVENTION:
        raise ValueError("Unexpected action convention")
    return MatrixGroup([matrix(ZZ, A) for A in record["generators"]]), record["order"]


def write_one(task):
    path, destination = task
    start = monotonic()
    digest = sha256(path.read_bytes()).hexdigest()
    generators, stats = compute(path)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path} changed during computation")
    data = {"input": path.name, "input_sha256": digest, "convention": CONVENTION,
            **stats, "generators": [[list(map(int, row)) for row in g.rows()] for g in generators]}
    save(destination, data)
    return (f"{path.name}  |Aut| = {stats['stabilizer_order']} x {stats['frame_orbit_size']}"
            f" = {stats['order']}  ({len(generators)} generators, {monotonic()-start:.2f} s)"
            f"  {destination}")


if __name__ == "__main__":
    run(write_one, __doc__)
