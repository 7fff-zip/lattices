# Full integral automorphism groups in dimension 72

The [seven-page article](results/Full-automorphism-groups.pdf) proves that each computed group is the full integral automorphism group. Section 3 computes the setwise stabilizer of the orthogonal decomposition. Sections 4–6 bound its orbit under all automorphisms. The index comparison is on pages 1 and 7.

## Minimal distribution

The [archive](results/aut72.zip) contains the four original Gram matrices and [one self-contained program](code/aut72.py). With SageMath and NumPy, run the following in a directory containing the archive.

```sh
sage -python -m zipfile -e aut72.zip .
cd aut72
sage -python code/aut72.py
```

This computes the groups from the Gram matrices, checks the bounds in the article, and writes the orders and column-action generators to `groups/*.json`. To select one lattice use `sage -python code/aut72.py L2.txt`. The output directory can be changed with `--output DIR`.

The remaining sections describe the development workspace. The extra programs and the article source are kept outside the minimal archive.

## Additional checks in the development workspace

Run either command below from the workspace root. The first uses the complete saved results. The second uses the output of the standalone program run from this workspace.

```sh
sage -python code/certify.py
sage -python code/certify.py --output groups
```

The checker verifies the matrices and obtains the same upper bounds by an alternative calculation independent of the constructor and GAP. It uses a chain of point stabilizers on the binary quotient, recomputes every orbit bound and checks that the last stabilizer is trivial. It compares with the saved order only at the end. Each successful result ends with `FULL` and the group order.

Let `H` denote the supplied group and `A` the full group. The checker proves that `H` contains the full stabilizer of the starting decomposition. The index `[A:H]` is then the full orbit size divided by the orbit size under `H`. Its upper bounds are 14/14, 5/3, 6/5 and 5/5, respectively. All four indices must be one.

## Reconstruct the groups with the modular implementation

Run this in the directory containing the four original text files.

```sh
sage -python code/compute.py --output rebuilt
sage -python code/certify.py --output rebuilt
```

The first command constructs the full groups from the Gram matrices alone, writes the generators in the **original bases** to `rebuilt/`, and prints the orders. The second certifies those new files. Omitting `--output rebuilt` on the first command replaces the results in `results/`. The calculation was tested with SageMath 10.9 and NumPy. With `sage` on your PATH, `python3 code/compute.py --output rebuilt` also works by launching Sage Python.

| Input | Order | Generators | Result |
|---|---:|---:|---|
| Gamma72.txt | 5,241,600 | 12 | [Gamma72.json](results/Gamma72.json) |
| L1.txt | 115,200 | 12 | [L1.json](results/L1.json) |
| L2.txt | 57,600 | 12 | [L2.json](results/L2.json) |
| L3.txt | 3,600 | 7 | [L3.json](results/L3.json) |

Each JSON file contains `order`, `generators`, the input checksum, and search counts. Each generator is a 72 by 72 matrix given as a list of rows. It acts on a **column** of coefficients by `v -> A*v` and satisfies `A.transpose()*G*A == G`. For a right action on row vectors, use its transpose. The matrices generate all elements under products and inverses.

## Check the generated orders separately

```sh
sage -python code/verify.py
```

For the newly constructed groups run

```sh
sage -python code/verify.py --output rebuilt
```

The verifier checks every integral matrix against the original input and recomputes the generated order using Sage's GAP interface. This alone cannot establish fullness. All three commands accept a subset of filenames, `--output DIR` and `--jobs N`. The default processes the four inputs concurrently when cores are available. For example, to work on one lattice in a separate output directory, run

```sh
sage -python code/compute.py L2.txt --output results/test
sage -python code/certify.py L2.txt --output results/test
sage -python code/verify.py L2.txt --output results/test
```

Two optional test suites are available.

- `sage -python code/test_certificate.py` recomputes the spectra by cyclotomic minimal polynomials and a Vandermonde system. It also removes the generators moving the decomposition in each group. GAP verifies these four smaller groups at their correct orders and the proof checker rejects each of them.
- `sage -python code/test_solver.py` tests the integer bounds on small examples, checks the block involutions exhaustively without conjugacy pruning, and repeats all four constructions in different bases.

## Use the group in Sage Python

From the project directory, run the following in a Sage Python session or script.

```python
import sys
sys.path.insert(0, "code")
from compute import load_group, automorphism_group

H, order = load_group("results/L1.json")
print(order)
A = H.gens()[0].matrix()

# Alternatively, construct the group directly from its Gram matrix.
H, order = automorphism_group("L1.txt")
```

For just the integer matrices, any standard Python installation can read the results.

```python
import json
from pathlib import Path
data = json.loads(Path("results/L1.json").read_text())
print(data["order"], len(data["generators"]))
A = data["generators"][0]
```

## Scope and completeness

In the supplied bases the real span decomposes into three orthogonal subspaces of dimension 24. The sum of their intersections with the lattice has index `2^36` in the lattice. The constructor computes the stabilizer of the decomposition, exhausts its possible images and applies orbit–stabilizer. For example, the stabilizer for L1 has order 38,400. Exactly three of the five orthogonal triples can be reached, giving 115,200.

[PROOF.md](PROOF.md) describes the constructor. In the additional checker's output, `frame orbit` counts images of the unordered decomposition and `axis bounds` gives bounds for individual subspaces. [code/spectra.py](code/spectra.py) reproduces the projection calculation with standard Python. The programs check their structural assumptions and stop if a case is unsupported. Arbitrary basis changes may hide the initial decomposition. The simple exhaustive reference routine in [code/direct.py](code/direct.py) is only practical for small examples.

## Rebuild the article

Run pdfLaTeX twice from the project root to build the [article](code/article/Full-automorphism-groups.tex) with all cross-references.

```sh
mkdir -p build
pdflatex -halt-on-error -output-directory build code/article/Full-automorphism-groups.tex
pdflatex -halt-on-error -output-directory build code/article/Full-automorphism-groups.tex
```
