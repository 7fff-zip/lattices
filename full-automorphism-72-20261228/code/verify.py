"""Independently check the generator matrices and the group they generate."""
from hashlib import sha256
import json
from time import monotonic

from batch import CONVENTION, prepare_sage, run
from direct import read_gram


def verify(task):
    path, result = task
    start = monotonic()
    prepare_sage()
    from sage.all import GF, ZZ, libgap, matrix
    data = json.loads(result.read_text())
    if data["input_sha256"] != sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"{result} does not match the input file")
    if data["convention"] != CONVENTION:
        raise ValueError("Unexpected action convention")
    G = matrix(ZZ, read_gram(path))
    if not G.is_symmetric() or not G.is_positive_definite():
        raise ValueError("Expected a positive-definite Gram matrix")
    images = []
    for i, rows in enumerate(data["generators"], 1):
        if not all(type(a) is int for row in rows for a in row):
            raise ValueError(f"Noninteger entries in generator {i}")
        A = matrix(ZZ, rows)
        if A.dimensions() != G.dimensions() or A.T*G*A != G or abs(A.det()) != 1:
            raise ValueError(f"Invalid generator {i} for {path}")
        images.append(libgap(A.change_ring(GF(3))))
    if not images or len(images) != data["generator_count"]:
        raise ValueError("Missing generators")
    # Reduction modulo 3 is injective on finite integral matrix groups.
    order = int(libgap.Size(libgap.Group(images)))
    if order != data["order"] or order != data["stabilizer_order"] * data["frame_orbit_size"]:
        raise ValueError(f"Order mismatch for {path}, GAP obtained {order}")
    return (f"{path.name}  verified {len(images)} integral isometries, "
            f"GAP order {order}  ({monotonic()-start:.2f} s)")


if __name__ == "__main__":
    run(verify, __doc__)
