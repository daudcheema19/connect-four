"""Build the frozen dev and test positions, labelled by the exact solver.

Each position comes from its own game between two players drawn at random from
{random play, plain tree search with 30, 200 or 2000 simulations}. A position is
kept only if its legal moves do not all lead to the same result, so there is
always something to get wrong. Unique up to mirror image, across both sets.

Which positions are chosen depends only on SEED and this code, not on when the
solver gets to them, so the set is fixed before labelling finishes.

Resumable: solved positions are appended to runs/positions.jsonl. Repeats and
mirror images are recognised before solving, so none is solved twice.
"""
import hashlib, json, multiprocessing as mp, pathlib, random, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from c4 import mcts
from c4.engine import W, can_play, from_moves, is_win_move, mirror, play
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
    """Moves leading to the candidate position, or None if the game ended too early."""
    stage, index = args
    seed = int(hashlib.sha256(f"{SEED}/{stage}/{index}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    mcts.seed(seed)
    ply = rng.randint(*STAGES[stage])
    sides = rng.choice(PLAYERS), rng.choice(PLAYERS)
    cur = mask = 0
    seq = ""
    for n in range(ply):
        legal = [c for c in range(W) if can_play(mask, c)]
        sims = sides[n % 2]
        c = int(mcts.plain_search(cur, mask, sims, 1.0)[0].argmax()) if sims else rng.choice(legal)
        if is_win_move(cur, mask, c):
            return None
        cur, mask = map(int, play(cur, mask, c))
        seq += str(c + 1)
    return seq


def key_of(moves):
    """(key shared by mirror images, whether this one is the mirrored form)"""
    cur, mask = from_moves([int(c) - 1 for c in moves])
    a, b = (cur, mask), (int(mirror(cur)), int(mirror(mask)))
    return min(a, b), b < a


def label(moves):
    t = time.time()
    s = solver.moves(*from_moves([int(c) - 1 for c in moves]))
    return dict(moves=moves, scores=[None if x == ILLEGAL else int(x) for x in s],
                seconds=round(time.time() - t, 2))


def main():
    log = ROOT / "runs" / "positions.jsonl"
    log.parent.mkdir(exist_ok=True)
    solved = {}

    def remember(r):
        key, flipped = key_of(r["moves"])
        solved[key] = r["scores"][::-1] if flipped else r["scores"]

    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if "scores" in r:
                remember(r)
    need = sum(PER_STAGE.values())
    out = {"test": [], "dev": []}
    with mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5, init) as pool, log.open("a") as f:
        for stage in reversed(STAGES):
            kept, start, used = [], 0, set()
            while len(kept) < need:
                block = [m for m in pool.map(candidate, [(stage, i) for i in range(start, start + 50)]) if m]
                todo = {}
                for m in block:
                    if key_of(m)[0] not in solved:
                        todo.setdefault(key_of(m)[0], m)
                for r in pool.imap_unordered(label, todo.values()):
                    remember(r)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                for m in block:
                    key, flipped = key_of(m)
                    s = solved[key][::-1] if flipped else solved[key]
                    results = {(x > 0) - (x < 0) for x in s if x is not None}
                    if len(results) > 1 and key not in used and len(kept) < need:
                        used.add(key)
                        kept.append(dict(stage=stage, ply=len(m), moves=m, scores=s))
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
