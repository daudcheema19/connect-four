"""Build the frozen dev and test positions, labelled by the exact solver.

Each position comes from its own game between two players drawn at random from
{random play, plain tree search with 30, 200 or 2000 simulations}. A position is
kept only if its legal moves do not all lead to the same result, so there is
always something to get wrong. Unique up to mirror image, across both sets.

Resumable: labelled candidates are appended to runs/positions.jsonl.
"""
import hashlib, json, multiprocessing as mp, pathlib, random, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from c4 import mcts
from c4.engine import W, can_play, from_moves, is_win_move, last_mover_won, mirror, play
from c4.evaluation.solver import ILLEGAL, Solver

STAGES = {"opening": (1, 8), "early middle": (9, 16), "late middle": (17, 24), "endgame": (25, 36)}
PER_STAGE = {"test": 250, "dev": 100}
PLAYERS = (0, 30, 200, 2000)
SEED = 20261225
solver = None


def init():
    global solver
    solver = Solver(24)


def candidate(args):
    stage, index = args
    seed = int(hashlib.sha256(f"{SEED}/{stage}/{index}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    mcts.seed(seed)
    ply = rng.randint(*STAGES[stage])
    sides = rng.choice(PLAYERS), rng.choice(PLAYERS)
    cur = mask = 0
    seq = []
    for n in range(ply):
        legal = [c for c in range(W) if can_play(mask, c)]
        sims = sides[n % 2]
        c = int(mcts.plain_search(cur, mask, sims, 1.0)[0].argmax()) if sims else rng.choice(legal)
        if is_win_move(cur, mask, c):
            return dict(stage=stage, index=index, skip="game ended")
        cur, mask = map(int, play(cur, mask, c))
        seq.append(c)
    t = time.time()
    scores = [int(s) for s in solver.moves(cur, mask)]
    results = {(s > 0) - (s < 0) for s in scores if s != ILLEGAL}
    rec = dict(stage=stage, index=index, ply=ply, moves="".join(str(c + 1) for c in seq),
               scores=[None if s == ILLEGAL else s for s in scores], seconds=round(time.time() - t, 2))
    if len(results) == 1:
        rec["skip"] = "all moves equal"
    return rec


def main():
    log = ROOT / "runs" / "positions.jsonl"
    log.parent.mkdir(exist_ok=True)
    seen = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            seen[r["stage"], r["index"]] = r
    need = sum(PER_STAGE.values())
    out = {"test": [], "dev": []}
    keys = set()
    with mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5, init) as pool, log.open("a") as f:
        for stage in reversed(STAGES):
            kept, start = [], 0
            while len(kept) < need:
                block = [(stage, i) for i in range(start, start + 50)]
                for r in pool.imap_unordered(candidate, [b for b in block if b not in seen]):
                    seen[stage, r["index"]] = r
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                for b in block:
                    r = seen[b]
                    if "skip" in r:
                        continue
                    cur, mask = from_moves([int(c) - 1 for c in r["moves"]])
                    key = min((cur, mask), (int(mirror(cur)), int(mirror(mask))))
                    if key not in keys and len(kept) < need:
                        keys.add(key)
                        kept.append({k: r[k] for k in ("stage", "ply", "moves", "scores")})
                start += 50
                print(time.strftime("%T"), stage, start, "tried", len(kept), "kept", flush=True)
            out["test"] += kept[:PER_STAGE["test"]]
            out["dev"] += kept[PER_STAGE["test"]:]
    for name, rows in out.items():
        rows.sort(key=lambda r: (r["ply"], r["moves"]))
        text = "[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n"
        (ROOT / "data" / f"{name}_positions.json").write_text(text)
        print(name, len(rows), "sha256", hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
