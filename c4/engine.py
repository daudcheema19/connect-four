"""Connect Four rules on bitboards.

Each column uses 7 bits: 6 playable cells from the bottom up, then one bit that
stays empty so that shifts never run from one column into the next. Cell
(column c, row r) is bit 7*c + r.

A position is the pair (cur, mask): stones of the player to move, and stones of
both players. Everything is int64 because Numba turns mixed int64/uint64
arithmetic into floats; 49 bits fit comfortably.
"""
import numpy as np
from numba import njit

W, H, CELLS = 7, 6, 42
BOTTOM = sum(1 << (7 * c) for c in range(W))
BOARD = BOTTOM * ((1 << H) - 1)
COLUMN = ((1 << H) - 1)


@njit(cache=True)
def can_play(mask, col):
    return (mask >> (7 * col + H - 1)) & 1 == 0


@njit(cache=True)
def play(cur, mask, col):
    """Drop a stone and swap sides. The column must have room."""
    return cur ^ mask, mask | (mask + (1 << (7 * col)))


@njit(cache=True)
def has_four(b):
    m = b & (b >> 7)
    if m & (m >> 14):
        return True
    m = b & (b >> 6)
    if m & (m >> 12):
        return True
    m = b & (b >> 8)
    if m & (m >> 16):
        return True
    m = b & (b >> 1)
    return m & (m >> 2) != 0


@njit(cache=True)
def popcount(x):
    n = 0
    while x:
        x &= x - 1
        n += 1
    return n


@njit(cache=True)
def last_mover_won(cur, mask):
    return has_four(cur ^ mask)


@njit(cache=True)
def is_win_move(cur, mask, col):
    return has_four(cur | ((mask + (1 << (7 * col))) & (((1 << H) - 1) << (7 * col))))


@njit(cache=True)
def mirror(b):
    out = 0
    for c in range(W):
        out |= ((b >> (7 * c)) & 127) << (7 * (W - 1 - c))
    return out


@njit(cache=True)
def encode(cur, mask, out):
    """Write the network input: plane 0 own stones, plane 1 opponent stones, (row, col)."""
    opp = cur ^ mask
    for r in range(H):
        for c in range(W):
            bit = 7 * c + r
            out[0, r, c] = (cur >> bit) & 1
            out[1, r, c] = (opp >> bit) & 1


def from_moves(moves):
    """Position after a sequence of 0-based columns, e.g. [3, 3, 2]. Rejects illegal play."""
    cur = mask = 0
    for col in moves:
        if not 0 <= col < W or not can_play(mask, col):
            raise ValueError(f"illegal move {col}")
        if last_mover_won(cur, mask):
            raise ValueError("game already over")
        cur, mask = play(cur, mask, col)
    return int(cur), int(mask)


def encode_batch(curs, masks):
    x = np.zeros((len(curs), 2, H, W), np.float32)
    for i, (c, m) in enumerate(zip(curs, masks)):
        encode(int(c), int(m), x[i])
    return x
