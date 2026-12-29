"""Common command-line handling. The mathematical routines run under Sage Python."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.util import find_spec
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
INPUTS = [ROOT / f"{n}.txt" for n in ("Gamma72", "L1", "L2", "L3")]
CONVENTION = "A^T G A = G"
_cache = None


def prepare_sage():
    """Give Sage a writable, temporary cache even if the home directory is read-only."""
    global _cache
    if not os.getenv("DOT_SAGE") or Path(os.environ["DOT_SAGE"]) == Path.home() / ".sage":
        _cache = tempfile.TemporaryDirectory(prefix="sage-aut72-")
        os.environ["DOT_SAGE"] = _cache.name


def run(worker, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("files", nargs="*", type=Path, default=INPUTS,
                        help="Gram matrices (default: all four project inputs)")
    parser.add_argument("--output", type=Path, default=ROOT / "results",
                        help="directory containing the generator JSON files")
    parser.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 1,
                        help="maximum number of files to process concurrently")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if len(set(p.stem for p in args.files)) != len(args.files):
        parser.error("input file stems must be distinct")
    if find_spec("sage") is None:
        sage = shutil.which("sage")
        if not sage or os.environ.get("AUT72_RELAUNCHED"):
            parser.error("SageMath is required. Run this script with sage -python")
        os.environ["AUT72_RELAUNCHED"] = "1"
        os.execv(sage, [sage, "-python", *sys.argv])
    tasks = [(p, args.output / (p.stem + ".json")) for p in args.files]
    start = monotonic()
    jobs = min(args.jobs, len(tasks))
    if jobs == 1:
        for task in tasks:
            print(worker(task), flush=True)
    else:
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
            from concurrent.futures import as_completed
            for result in as_completed([pool.submit(worker, task) for task in tasks]):
                print(result.result(), flush=True)
    print(f"Finished {len(tasks)} file(s) in {monotonic()-start:.2f} s")


def save(path, data):
    """Write complete JSON, with a single matrix row per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {k: v for k, v in data.items() if k != "generators"}
    generators = [",\n".join("      " + json.dumps(row) for row in A)
                  for A in data["generators"]]
    text = json.dumps(metadata, indent=2)[:-2] + ',\n  "generators": [\n    [\n'
    text += '\n    ],\n    [\n'.join(generators) + '\n    ]\n  ]\n}\n'
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        out.write(text)
    Path(out.name).replace(path)
