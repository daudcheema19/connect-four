"""Check the solver against Pascal Pons' six published test sets (1000 positions each).

The files carry no stated licence, so they are downloaded to data/external/ and
not committed. Results go to results/solver_check.json.
"""
import json, multiprocessing as mp, pathlib, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from c4.engine import from_moves
from c4.evaluation.solver import Solver

SETS = ["Test_L3_R1", "Test_L2_R1", "Test_L2_R2", "Test_L1_R1", "Test_L1_R2", "Test_L1_R3"]
URL = "http://blog.gamesolver.org/data/"
solver = None


def init():
    global solver
    solver = Solver(24)
    solver.solve(*from_moves([3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 4, 4]))  # load compiled code


def check(line):
    seq, want = line.split()
    cur, mask = from_moves([int(ch) - 1 for ch in seq])
    before, t = int(solver.nodes[0]), time.perf_counter()
    got = solver.solve(cur, mask)
    return got == int(want), time.perf_counter() - t, int(solver.nodes[0]) - before


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    d = ROOT / "data" / "external"
    d.mkdir(parents=True, exist_ok=True)
    out = {"source": URL, "sets": {}}
    with mp.Pool(5, init) as pool:
        for name in SETS:
            f = d / name
            if not f.exists():
                f.write_bytes(urllib.request.urlopen(URL + name).read())
            lines = f.read_text().split("\n")
            lines = [l for l in lines if l.strip()][:limit]
            t = time.time()
            res = pool.map(check, lines, chunksize=4)
            out["sets"][name] = {
                "positions": len(res), "correct": sum(r[0] for r in res),
                "mean_ms": round(1000 * sum(r[1] for r in res) / len(res), 4),
                "mean_nodes": round(sum(r[2] for r in res) / len(res))}
            print(name, out["sets"][name], f"{time.time()-t:.1f}s", flush=True)
    if limit >= 1000:
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / "solver_check.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
