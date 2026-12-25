"""Exact Connect Four solver. For evaluation only; training code must not import it.

Null-window alpha-beta over bitboards with a transposition table, following the
well-known recipe (forced-move detection, threat-count move ordering). The
score convention matches Pascal Pons' public test sets: a win is worth 22 minus
the number of stones the winner has used when the game ends, a loss is the
negative of that, a draw is 0.
"""
import numpy as np
from numba import int64, int8, njit

from ..engine import BOARD, BOTTOM, CELLS, H, W, can_play, has_four, mirror, play, popcount

ORDER = (3, 2, 4, 1, 5, 0, 6)
MIRROR_BELOW = 14   # share mirror images in the table while few stones are down
ILLEGAL = -100


def new_table(bits=23):
    return np.full(1 << bits, -1, np.int64), np.zeros(1 << bits, np.int8)


@njit(cache=True)
def winning_cells(p, mask):
    """Empty cells that would complete four in a row for stones p."""
    r = (p << 1) & (p << 2) & (p << 3)
    for s in (7, 6, 8):
        q = (p << s) & (p << (2 * s))
        r |= q & (p << (3 * s))
        r |= q & (p >> s)
        q = (p >> s) & (p >> (2 * s))
        r |= q & (p << s)
        r |= q & (p >> (3 * s))
    return r & (BOARD ^ mask)


@njit(cache=True)
def safe_moves(cur, mask):
    """Moves (as cell bits) that do not lose at once. Assumes no immediate win exists."""
    opp_win = winning_cells(cur ^ mask, mask)
    moves = (mask + BOTTOM) & BOARD
    forced = moves & opp_win
    if forced:
        if forced & (forced - 1):
            return 0
        moves = forced
    return moves & ~(opp_win >> 1)


@njit(cache=True)
def slot(key, size):
    x = key ^ (key >> 25)
    x = x * 0x1E3779B97F4A7C15
    return (x ^ (x >> 31)) & (size - 1)


@njit(int64(int64, int64, int64, int64, int64, int64[::1], int8[::1], int64[::1]), cache=True)
def _negamax(cur, mask, n, alpha, beta, keys, vals, nodes):
    nodes[0] += 1
    moves = safe_moves(cur, mask)
    if moves == 0:
        return -((CELLS - n) // 2)
    if n >= CELLS - 2:
        return 0
    lo = -((CELLS - 2 - n) // 2)
    if alpha < lo:
        alpha = lo
        if alpha >= beta:
            return alpha
    hi = (CELLS - 1 - n) // 2
    if beta > hi:
        beta = hi
        if alpha >= beta:
            return beta

    key = cur + mask + BOTTOM
    if n < MIRROR_BELOW:
        key = min(key, mirror(cur) + mirror(mask) + BOTTOM)
    s = slot(key, len(keys))
    if keys[s] == key:
        v = vals[s]
        if v >= 50:             # stored as lower bound
            v -= 80
            if alpha < v:
                alpha = v
                if alpha >= beta:
                    return alpha
        else:                   # stored as upper bound
            if beta > v:
                beta = v
                if alpha >= beta:
                    return beta

    # try moves that create the most threats first, centre columns first on ties
    count = popcount(moves)
    opp = cur ^ mask
    score_pack = 0
    for i in range(W):
        mv = moves & (((1 << H) - 1) << (7 * ORDER[i]))
        if mv:
            score_pack |= (popcount(winning_cells(cur | mv, mask)) + 1) << (5 * i)
    for _ in range(count):
        best, bi = 0, 0
        for i in range(W):
            t = (score_pack >> (5 * i)) & 31
            if t > best:
                best, bi = t, i
        score_pack &= ~(31 << (5 * bi))
        mv = moves & (((1 << H) - 1) << (7 * ORDER[bi]))
        # the opponent cannot win at once, because only safe moves are generated
        v = -_negamax(opp, mask | mv, n + 1, -beta, -alpha, keys, vals, nodes)
        if v >= beta:
            keys[s] = key
            vals[s] = v + 80
            return v
        if v > alpha:
            alpha = v
    keys[s] = key
    vals[s] = alpha
    return alpha


@njit(cache=True)
def solve(cur, mask, keys, vals, nodes, weak=False):
    """Exact score for the player to move; only its sign is exact if weak."""
    if has_four(cur ^ mask):
        return -((CELLS + 2 - popcount(mask)) // 2)
    n = popcount(mask)
    if n == CELLS:
        return 0
    if winning_cells(cur, mask) & (mask + BOTTOM):
        return (CELLS + 1 - n) // 2
    lo, hi = -((CELLS - n) // 2), (CELLS + 1 - n) // 2
    if weak:
        lo, hi = max(lo, -1), min(hi, 1)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if mid <= 0 and lo // 2 < mid:
            mid = int(lo / 2)
        elif mid >= 0 and hi // 2 > mid:
            mid = hi // 2
        r = _negamax(cur, mask, n, mid, mid + 1, keys, vals, nodes)
        if r <= mid:
            hi = r
        else:
            lo = r
    return lo


@njit(cache=True)
def solve_moves(cur, mask, keys, vals, nodes, out):
    """Exact score of every move from the mover's side; ILLEGAL for full columns."""
    for i in range(W):
        c = ORDER[i]
        if can_play(mask, c):
            a, b = play(cur, mask, c)
            out[c] = -solve(a, b, keys, vals, nodes, False)
        else:
            out[c] = ILLEGAL


class Solver:
    def __init__(self, bits=23):
        self.keys, self.vals = new_table(bits)
        self.nodes = np.zeros(1, np.int64)

    def solve(self, cur, mask, weak=False):
        return int(solve(int(cur), int(mask), self.keys, self.vals, self.nodes, weak))

    def moves(self, cur, mask):
        out = np.zeros(W, np.int64)
        solve_moves(int(cur), int(mask), self.keys, self.vals, self.nodes, out)
        return out
