"""Are the final agent's losses its own mistakes, or openings that were already lost?

Solves the 200 match openings (win/draw/loss), replays the final checkpoint against random
play and plain search, and follows each lost game to the move that gave the result away.
Writes results/losses.json.
"""
import json, multiprocessing as mp, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch
from c4.engine import CELLS, W, can_play, from_moves, is_win_move, play, popcount
from c4.evaluation.arena import NetPlayer, make_player
from c4.evaluation.solver import Solver

OPENINGS = json.loads((ROOT / "data" / "openings.json").read_text())
solver = None


def init():
    global solver
    torch.set_num_threads(1)
    solver = Solver(24)


def theory(o):
    return int(np.sign(solver.solve(*from_moves([int(c) - 1 for c in o]), weak=True)))


def replay(job):
    path, sims, spec, openings, seed = job
    a, b, out = NetPlayer(path, sims, slots=1), make_player(spec, seed), []
    for o in openings:
        for side in (0, 1):
            cur, mask = from_moves([int(c) - 1 for c in o])
            seq = o
            while True:
                mine = popcount(mask) % 2 == side
                c = int((a if mine else b).choose(np.array([cur]), np.array([mask]))[0])
                win = is_win_move(cur, mask, c)
                cur, mask = map(int, play(cur, mask, c))
                seq += str(c + 1)
                if win or popcount(mask) == CELLS:
                    out.append((o, side, seq, 0.5 if not win else float(mine)))
                    break
    return out


def blame(job):
    """For a lost game: result with best play before each agent move, and the first slip."""
    o, side, seq = job
    slip = None
    for n in range(4, len(seq)):
        if n % 2 != side:
            continue
        cur, mask = from_moves([int(c) - 1 for c in seq[:n]])
        best = np.sign(solver.solve(cur, mask, weak=True))
        c = int(seq[n]) - 1
        if is_win_move(cur, mask, c):
            continue
        nxt = play(cur, mask, c)
        got = -np.sign(solver.solve(int(nxt[0]), int(nxt[1]), weak=True))
        if got < best:
            slip = dict(stone=n + 1, had=int(best), got=int(got))
    return slip


def main():
    path = str(max((ROOT / sys.argv[1]).glob("net_*.pt")))
    out = {}
    with mp.get_context("spawn").Pool(6, init) as p:
        values = dict(zip(OPENINGS, p.map(theory, OPENINGS, chunksize=1)))
        v = list(values.values())
        out["openings"] = dict(first_player_wins=v.count(1), draws=v.count(0), second_player_wins=v.count(-1))
        print(out, flush=True)
        for name, spec in (("random", ["random"]), ("plain search 200", ["plain", 200]), ("plain search 20000", ["plain", 20000])):
            games = sum(p.map(replay, [(path, 200, spec, OPENINGS[i::24], 50 + i) for i in range(24)], chunksize=1), [])
            mine = lambda g: values[g[0]] if g[1] == 0 else -values[g[0]]
            table = {k: dict(games=sum(mine(g) == s for g in games), wins=sum(mine(g) == s and g[3] == 1 for g in games),
                             draws=sum(mine(g) == s and g[3] == .5 for g in games), losses=sum(mine(g) == s and g[3] == 0 for g in games))
                     for k, s in (("theory win", 1), ("theory draw", 0), ("theory loss", -1))}
            lost = [g for g in games if g[3] == 0]
            slips = p.map(blame, [g[:3] for g in lost], chunksize=1)
            out[name] = dict(by_theory=table, lost_games=[dict(opening=g[0], agent_first=g[1] == 0, moves=g[2],
                             opening_value=mine(g), last_slip=s) for g, s in zip(lost, slips)])
            print(name, table, "losses with a slip:", sum(s is not None for s in slips), "of", len(lost), flush=True)
    (ROOT / "results" / "losses.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
