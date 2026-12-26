"""Players and matches. Every opening is played twice, once from each side."""
import numpy as np

from .. import mcts
from ..engine import CELLS, W, can_play, from_moves, is_win_move, play, popcount
from ..net import Evaluator, load


class NetPlayer:
    """Most visited move after a network-guided search; sims=0 plays the raw policy."""

    def __init__(self, path, sims, slots=400):
        self.ev = Evaluator(load(path))
        self.sims = sims
        self.search = mcts.Search(self.ev, slots, max(sims, 1))

    def scores(self, curs, masks):
        n = self.search.games
        if len(curs) > n:
            return np.concatenate([self.scores(curs[i:i + n], masks[i:i + n])
                                   for i in range(0, len(curs), n)])
        if self.sims == 0:
            return self.search.run(curs, masks, 1)[2]
        return self.search.run(curs, masks, self.sims)[0]

    def choose(self, curs, masks):
        return self.scores(curs, masks).argmax(1)


class PlainPlayer:
    """UCT with random playouts, no network."""

    def __init__(self, sims, c=1.0, seed=0):
        self.sims, self.c = sims, c
        mcts.seed(seed)

    def choose(self, curs, masks):
        return np.array([mcts.plain_search(int(a), int(b), self.sims, self.c)[0].argmax()
                         for a, b in zip(curs, masks)])


class RandomPlayer:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def choose(self, curs, masks):
        return np.array([self.rng.choice([c for c in range(W) if can_play(int(m), c)])
                         for m in masks])


def make_player(spec, seed=0):
    """spec: ["random"], ["plain", sims] or ["net", path, sims]."""
    kind, *a = spec
    if kind == "random":
        return RandomPlayer(seed)
    if kind == "plain":
        return PlainPlayer(*a, seed=seed)
    return NetPlayer(*a)


def match(a, b, openings):
    """Returns an array (openings, 2): a's result (1, 0.5, 0) when a moves first in the
    full game (column 0) and when b does (column 1)."""
    games = []
    for i, seq in enumerate(openings):
        cur, mask = from_moves([int(c) - 1 for c in seq])
        for side in (0, 1):
            games.append([cur, mask, i, side])
    out = np.full((len(openings), 2), np.nan)
    while games:
        # a is to move when the parity of stones equals its side
        turn = [popcount(g[1]) % 2 == g[3] for g in games]
        nxt = []
        for player, mine in ((a, True), (b, False)):
            group = [g for g, t in zip(games, turn) if t == mine]
            if not group:
                continue
            cols = player.choose(np.array([g[0] for g in group], np.int64),
                                 np.array([g[1] for g in group], np.int64))
            for g, c in zip(group, cols):
                c = int(c)
                win = is_win_move(g[0], g[1], c)
                g[0], g[1] = map(int, play(g[0], g[1], c))
                if win:
                    out[g[2], g[3]] = 1.0 if mine else 0.0
                elif popcount(g[1]) == CELLS:
                    out[g[2], g[3]] = 0.5
                else:
                    nxt.append(g)
        games = nxt
    return out
