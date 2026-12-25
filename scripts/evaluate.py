"""All reported measurements. Each part writes results/<part>.json.

    python scripts/evaluate.py runs/main moves|elo|baselines|time|first|perfect|all [--set dev]
"""
import argparse, json, multiprocessing as mp, pathlib, sys, time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch

from c4 import mcts
from c4.engine import CELLS, W, can_play, from_moves, is_win_move, play, popcount
from c4.evaluation.arena import NetPlayer, PlainPlayer, make_player, match
from c4.evaluation.stats import bootstrap_elo, mean_interval

SCHEDULE = [0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 100, 140, 200]
SIMS = 200
WORKERS = 6
STAGES = ["opening", "early middle", "late middle", "endgame"]
OPENINGS = json.loads((ROOT / "data" / "openings.json").read_text())


def init():
    torch.set_num_threads(1)


def pool():
    return mp.get_context("spawn").Pool(WORKERS, init)


def checkpoints(folder):
    last = max(int(p.stem[4:]) for p in folder.glob("net_*.pt"))
    return [g for g in SCHEDULE if g < last] + [last]


def net(folder, g, sims=SIMS):
    return ["net", str(folder / f"net_{g:03d}.pt"), sims]


def games_played(folder):
    log = [json.loads(l) for l in (folder / "log.jsonl").read_text().splitlines()]
    return np.cumsum([0] + [r["games"] for r in log]).tolist()


def write(name, obj):
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(obj, indent=1) + "\n")
    print("wrote", name, flush=True)


# ---- perfect-move rate ------------------------------------------------------------------

def load_positions(which):
    rows = json.loads((ROOT / "data" / f"{which}_positions.json").read_text())
    pos = [from_moves([int(c) - 1 for c in r["moves"]]) for r in rows]
    return rows, *(np.array(a, np.int64) for a in zip(*pos))


def grade(row, col):
    """(keeps the best achievable result, is also the fastest win / slowest loss)"""
    s = [x for x in row["scores"] if x is not None]
    mine = row["scores"][col]
    return np.sign(mine) == np.sign(max(s)), mine == max(s)


def by_stage(rows, ok):
    """ok: (positions, 2) of 0..1"""
    out = {}
    for stage in STAGES + ["all"]:
        i = [k for k, r in enumerate(rows) if stage in ("all", r["stage"])]
        out[stage] = {"n": len(i), "result": mean_interval(ok[i, 0]), "exact": mean_interval(ok[i, 1])}
    return out


def _moves(job):
    spec, which = job
    rows, curs, masks = load_positions(which)
    if spec[0] == "random":     # exact expectation, no sampling
        ok = np.array([np.mean([grade(r, c) for c in range(W) if r["scores"][c] is not None], 0) for r in rows])
    else:
        repeats = 5 if spec[0] == "plain" and spec[1] <= 2000 else 1
        p = make_player(spec, seed=1)
        ok = np.mean([[grade(r, int(c)) for r, c in zip(rows, p.choose(curs, masks))]
                      for _ in range(repeats)], 0).astype(float)
    return by_stage(rows, ok)


def moves(folder, which):
    gens, played = checkpoints(folder), games_played(folder)
    last = gens[-1]
    specs = [(f"gen {g}", g, s, net(folder, g, s)) for g in gens for s in (0, SIMS)]
    specs += [(f"gen {last}", last, s, net(folder, last, s)) for s in (50, 800, 3200)]
    specs += [("random", None, 0, ["random"])]
    specs += [("plain search", None, s, ["plain", s]) for s in (50, 200, 800, 3200, 20000, 100000)]
    with pool() as p:
        res = p.map(_moves, [(s[3], which) for s in specs], chunksize=1)
    write("moves" if which == "test" else f"moves_{which}",
          [dict(player=n, generation=g, games=None if g is None else played[g], sims=s, stages=r)
           for (n, g, s, _), r in zip(specs, res)])


# ---- matches ----------------------------------------------------------------------------

def _match(job):
    a, b, openings, seed = job
    return match(make_player(a, seed), make_player(b, seed + 1), openings)


def run_matches(pairs, openings=OPENINGS, chunk=50):
    """Splits each match into chunks of openings so that the pool stays busy."""
    jobs = [(a, b, openings[i:i + chunk], 1000 * k + i) for k, (a, b) in enumerate(pairs)
            for i in range(0, len(openings), chunk)]
    with pool() as p:
        out = p.map(_match, jobs, chunksize=1)
    n = -(-len(openings) // chunk)
    return [np.concatenate(out[k * n:(k + 1) * n]) for k in range(len(pairs))]


def summary(r):
    return dict(score=mean_interval(r.mean(1)), wins=int((r == 1).sum()), draws=int((r == .5).sum()),
                losses=int((r == 0).sum()), moving_first=round(float(r[:, 0].mean()), 4),
                moving_second=round(float(r[:, 1].mean()), 4))


def elo(folder, _):
    gens, played = checkpoints(folder), games_played(folder)
    players = [dict(name=f"gen {g}", games=played[g], spec=net(folder, g)) for g in gens]
    players += [dict(name="random", spec=["random"])]
    players += [dict(name=f"plain search {s}", spec=["plain", s]) for s in (200, 2000, 20000)]
    n = len(players)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    res = dict(zip(pairs, run_matches([(players[i]["spec"], players[j]["spec"]) for i, j in pairs])))
    anchor = [p["name"] for p in players].index("plain search 200")
    e, lo, hi = bootstrap_elo(res, n, anchor)
    for p, *v in zip(players, e, lo, hi):
        p.pop("spec")
        p["elo"], p["low"], p["high"] = (round(float(x)) for x in v)
    write("elo", dict(sims=SIMS, games_per_pair=2 * len(OPENINGS), anchor="plain search 200 = 0", players=players,
                      scores={f"{players[i]['name']} v {players[j]['name']}": round(float(r.mean()), 4)
                              for (i, j), r in res.items()}))


def baselines(folder, _):
    gens, played = checkpoints(folder), games_played(folder)
    specs = [(g, 0, "random", net(folder, g, 0), ["random"]) for g in gens]
    specs += [(g, SIMS, "random", net(folder, g), ["random"]) for g in gens]
    specs += [(g, SIMS, "plain, equal simulations", net(folder, g), ["plain", SIMS]) for g in gens]
    specs += [(gens[-1], s, "plain, equal simulations", net(folder, gens[-1], s), ["plain", s])
              for s in (25, 50, 100, 400, 800, 1600)]
    res = run_matches([(s[3], s[4]) for s in specs])
    write("baselines", [dict(generation=g, games=played[g], sims=s, opponent=o, **summary(r))
                        for (g, s, o, _, _), r in zip(specs, res)])


# ---- equal time -------------------------------------------------------------------------

class Timed:
    def __init__(self, player):
        self.p, self.t, self.n = player, 0.0, 0

    def choose(self, curs, masks):
        t = time.perf_counter()
        out = self.p.choose(curs, masks)
        self.t += time.perf_counter() - t
        self.n += len(curs)
        return out


def _timed_match(job):
    path, sims, plain_sims, openings, seed = job
    a, b = Timed(NetPlayer(path, sims, slots=1)), Timed(PlainPlayer(plain_sims, seed=seed))
    r = []
    for o in openings:              # one game at a time: no batching across games
        for side in (0, 1):
            r.append(_single(a, b, o, side))
    return np.array(r).reshape(-1, 2), a.t, a.n, b.t, b.n


def _single(a, b, opening, side):
    cur, mask = from_moves([int(c) - 1 for c in opening])
    while True:
        mine = popcount(mask) % 2 == side
        c = int((a if mine else b).choose(np.array([cur]), np.array([mask]))[0])
        if is_win_move(cur, mask, c):
            return 1.0 if mine else 0.0
        cur, mask = map(int, play(cur, mask, c))
        if popcount(mask) == CELLS:
            return 0.5


def equal_time(folder, _):
    """Plain search gets as many simulations as fit in the time the network agent uses.
    Both run on one thread. The ratio is set in a calibration match, then checked."""
    last = checkpoints(folder)[-1]
    out = []
    with pool() as p:
        for sims in (25, 50, 200, 800):
            plain = sims * 200
            path = net(folder, last)[1]
            def run(k, openings):
                parts = [openings[i::WORKERS] for i in range(WORKERS)]
                res = p.map(_timed_match, [(path, sims, k, o, 77 + i) for i, o in enumerate(parts)], chunksize=1)
                ta, na, tb, nb = (sum(r[j] for r in res) for j in (1, 2, 3, 4))
                return np.concatenate([r[0] for r in res]), 1000 * ta / na, 1000 * tb / nb
            for _ in range(2):
                _, a, b = run(plain, OPENINGS[-12:])
                plain = max(1, round(plain * a / b))
            r, a, b = run(plain, OPENINGS[:100])
            out.append(dict(generation=last, sims=sims, plain_sims=plain, net_ms_per_move=round(a, 2),
                            plain_ms_per_move=round(b, 2), **summary(r)))
            print(out[-1], flush=True)
    write("equal_time", out)


# ---- first-player advantage -------------------------------------------------------------

def _self_games(job):
    """Checkpoint against itself from the empty board. Moves are sampled in proportion to
    visits for the first `sample` plies so that games differ, then the best move is played."""
    path, sims, games, sample, seed = job
    p, rng = NetPlayer(path, sims, slots=games), np.random.default_rng(seed)
    live, res, seen = [(0, 0, ())] * games, [], set()
    while live:
        v = p.scores(np.array([g[0] for g in live]), np.array([g[1] for g in live]))
        nxt = []
        for (cur, mask, seq), n in zip(live, v):
            c = int(rng.choice(W, p=n / n.sum())) if len(seq) < sample else int(n.argmax())
            win = is_win_move(cur, mask, c)
            cur, mask = map(int, play(cur, mask, c))
            seq += (c,)
            if win or len(seq) == CELLS:
                res.append(0 if not win else 1 if len(seq) % 2 else -1)
                seen.add(seq)
            else:
                nxt.append((cur, mask, seq))
        live = nxt
    root = p.search.run([0], [0], max(sims, 1))
    return dict(first_wins=res.count(1), draws=res.count(0), second_wins=res.count(-1),
                distinct_games=len(seen), empty_board_value=round(float(root[1][0]), 4),
                empty_board_visits=root[0][0].tolist())


def first(folder, _):
    gens, played = checkpoints(folder), games_played(folder)
    with pool() as p:
        res = p.map(_self_games, [(net(folder, g)[1], SIMS, 400, 10, g) for g in gens], chunksize=1)
    log = [json.loads(l) for l in (folder / "log.jsonl").read_text().splitlines()]
    write("first_player", dict(
        head_to_head=[dict(generation=g, games=played[g], **r) for g, r in zip(gens, res)],
        self_play=[{k: r[k] for k in ("generation", "games", "first_wins", "draws", "second_wins", "mean_length")}
                   for r in log]))


# ---- against the perfect player -----------------------------------------------------------

def _versus_solver(job):
    """The agent moves first from the empty board, a theoretical win. The solver answers
    with a move that delays its loss the longest, chosen at random among equals."""
    from c4.evaluation.solver import ILLEGAL, Solver
    path, sims, seeds, agent_first = job
    p, solver, memo, out = NetPlayer(path, sims, slots=1), Solver(24), {}, []
    for seed in seeds:
        rng, cur, mask, n, seq = np.random.default_rng(seed), 0, 0, 0, ""
        while True:
            mine = (n % 2 == 0) == agent_first
            if mine:
                c = int(p.choose(np.array([cur]), np.array([mask]))[0])
            else:
                if (cur, mask) not in memo:
                    memo[cur, mask] = solver.moves(cur, mask)
                s = memo[cur, mask]
                c = int(rng.choice(np.flatnonzero(s == s.max())))
            seq += str(c + 1)
            win = is_win_move(cur, mask, c)
            cur, mask = map(int, play(cur, mask, c))
            n += 1
            if win or n == CELLS:
                out.append((seq, 0.5 if not win else float(mine)))
                break
    return out


def perfect(folder, _):
    gens = checkpoints(folder)
    jobs = [(g, s) for g in (gens[len(gens) // 2], gens[-1]) for s in (200, 800)]
    with pool() as p:
        res = p.map(_versus_solver, [(net(folder, g)[1], s, range(100), True) for g, s in jobs], chunksize=1)
    write("versus_perfect", [dict(generation=g, sims=s, games=len(r), wins=sum(x[1] == 1 for x in r),
                                  draws=sum(x[1] == .5 for x in r), losses=sum(x[1] == 0 for x in r),
                                  distinct_games=len({x[0] for x in r}), example=r[0][0])
                             for (g, s), r in zip(jobs, res)])


PARTS = dict(moves=moves, elo=elo, baselines=baselines, time=equal_time, first=first, perfect=perfect)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("part", choices=[*PARTS, "all"])
    ap.add_argument("--set", default="test", choices=["test", "dev"])
    a = ap.parse_args()
    for name in PARTS if a.part == "all" else [a.part]:
        t = time.time()
        PARTS[name](a.folder, a.set)
        print(f"{name}: {time.time() - t:.0f}s", flush=True)
