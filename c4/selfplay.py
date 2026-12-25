"""Self-play: many games in lockstep, one network batch per search step."""
import time

import numpy as np
import torch

from . import mcts
from .engine import CELLS, W, can_play, is_win_move, play, popcount
from .net import Evaluator, load


def play_games(evaluate, games, slots, sims, seed, random_start=0.3, max_random=6,
               sample_plies=12, late_temperature=0.3, alpha=1.0, noise=0.25):
    """Play `games` games against itself.

    Returns arrays (cur, mask, policy, z, q) with one row per searched position,
    plus a stats dict. z is the final result and q the search's own estimate,
    both from the view of the player to move.

    A fraction `random_start` of the games opens with 1..max_random uniformly
    random stones, so that the network also sees unusual positions.
    """
    rng = np.random.default_rng(seed)
    mcts.seed(int(rng.integers(2 ** 31)))
    slots = min(slots, games)
    search = mcts.Search(evaluate, slots, sims)
    started, results, lengths = 0, [], []
    rows = []
    t0 = time.perf_counter()

    def new_game():
        nonlocal started
        started += 1
        while True:
            cur = mask = 0
            n = int(rng.integers(1, max_random + 1)) if rng.random() < random_start else 0
            for _ in range(n):
                c = int(rng.integers(W))
                if is_win_move(cur, mask, c):
                    break
                cur, mask = play(cur, mask, c)
            else:
                return [int(cur), int(mask), []]

    live = [new_game() for _ in range(slots)]
    while live:
        curs = np.array([g[0] for g in live], np.int64)
        masks = np.array([g[1] for g in live], np.int64)
        visits, root, _ = search.run(curs, masks, sims, alpha, noise)
        nxt = []
        for i, g in enumerate(live):
            cur, mask, hist = g
            pi = visits[i] / visits[i].sum()
            hist.append((cur, mask, pi, root[i]))
            n = popcount(mask)
            p = pi if n < sample_plies else pi ** (1 / late_temperature)
            c = int(rng.choice(W, p=p / p.sum()))
            win = is_win_move(cur, mask, c)
            cur, mask = play(cur, mask, c)
            if win or n + 1 == CELLS:
                z = 1.0 if win else 0.0
                results.append(0 if not win else (1 if n % 2 == 0 else -1))
                lengths.append(n + 1)
                for a, b, pi_, q in reversed(hist):
                    rows.append((a, b, pi_, z, q))
                    z = -z
                if started < games:
                    nxt.append(new_game())
            else:
                g[0], g[1] = int(cur), int(mask)
                nxt.append(g)
        live = nxt
    dt = time.perf_counter() - t0
    data = dict(cur=np.array([r[0] for r in rows], np.int64),
                mask=np.array([r[1] for r in rows], np.int64),
                pi=np.array([r[2] for r in rows], np.float32),
                z=np.array([r[3] for r in rows], np.float32),
                q=np.array([r[4] for r in rows], np.float32))
    res = np.array(results)
    stats = dict(games=len(res), positions=len(rows), seconds=dt, evals=search.evals,
                 batches=search.batches, sims=search.sims, first_wins=int((res == 1).sum()),
                 draws=int((res == 0).sum()), second_wins=int((res == -1).sum()),
                 mean_length=float(np.mean(lengths)))
    return data, stats


class Bf16Evaluator(Evaluator):
    """bfloat16 inference: about 1.6x faster on CPUs with AVX512-BF16. Self-play only."""

    @torch.inference_mode()
    def __call__(self, x):
        with torch.autocast("cpu", torch.bfloat16):
            logits, v = self.net(torch.from_numpy(x).to(memory_format=torch.channels_last))
        return torch.softmax(logits.float(), 1).numpy(), v.float().numpy()


def worker(job):
    torch.set_num_threads(1)
    net = load(job["net"])
    return play_games(Bf16Evaluator(net), **job["args"])
