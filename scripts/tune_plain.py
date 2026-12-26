"""Pick the exploration constant of the plain search on the dev positions, so the
baseline is not handicapped. Writes results/plain_tuning.json."""
import json, pathlib, sys
import multiprocessing as mp
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from c4 import mcts
from c4.engine import from_moves

rows = json.loads((ROOT / "data" / "dev_positions.json").read_text())


def score(job):
    c, sims = job
    mcts.seed(0)
    hit = 0
    for r in rows:
        cur, mask = from_moves([int(x) - 1 for x in r["moves"]])
        best = max(s for s in r["scores"] if s is not None)
        for _ in range(3):
            s = r["scores"][int(mcts.plain_search(cur, mask, sims, c)[0].argmax())]
            hit += np.sign(s) == np.sign(best)
    return dict(c=c, sims=sims, perfect=round(hit / (3 * len(rows)), 4))


if __name__ == "__main__":
    jobs = [(c, s) for s in (200, 2000, 20000) for c in (0.3, 0.5, 0.7, 1.0, 1.4, 2.0)]
    with mp.Pool(2) as p:
        out = p.map(score, jobs, chunksize=1)
    (ROOT / "results" / "plain_tuning.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in out:
        print(r)
