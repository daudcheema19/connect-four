"""Tree search: PUCT guided by a network (batched over many games) and a plain
UCT search with random playouts, used as the no-network baseline.

Both count simulations the same way: one descent from the root that ends in a
new or terminal position. Values are always from the view of the player to move
at the node where they are stored.
"""
import numpy as np
from numba import njit

from .engine import CELLS, W, can_play, encode, has_four, is_win_move, play, popcount

C_PUCT = 2.0
FPU_DROP = 0.2      # unvisited moves are assumed this much worse than their parent
CACHE_BITS = 18


@njit(cache=True)
def _slot(cur, mask, size):
    x = (cur + mask) * 0x1E3779B97F4A7C15
    return (x ^ (x >> 29)) & (size - 1)


@njit(cache=True)
def _set_priors(P, mask, probs):
    total = 0.0
    for c in range(W):
        if can_play(mask, c):
            P[c] = probs[c] + 1e-6
            total += P[c]
        else:
            P[c] = -1.0
    for c in range(W):
        if P[c] >= 0:
            P[c] /= total


@njit(cache=True)
def _backup(N, Q, path, moves, depth, value):
    """value is from the view of the player to move at the leaf."""
    for d in range(depth - 1, -1, -1):
        value = -value
        n, c = path[d], moves[d]
        N[n, c] += 1
        Q[n, c] += value


@njit(cache=True)
def _pick(N, Q, P, V, c_puct, fpu_drop):
    """PUCT choice at one node. Q holds summed values."""
    total, wsum = 0, 0.0
    for c in range(W):
        total += N[c]
        wsum += Q[c]
    parent = (V + wsum) / (1 + total)
    scale = c_puct * np.sqrt(total + 1.0)
    best, bc = -1e30, -1
    for c in range(W):
        if P[c] < 0:
            continue
        q = Q[c] / N[c] if N[c] else parent - fpu_drop
        u = q + scale * P[c] / (1 + N[c])
        if u > best:
            best, bc = u, c
    return bc


@njit(cache=True)
def _noise(P, alpha, frac):
    total, g = 0.0, np.zeros(W)
    for c in range(W):
        if P[c] >= 0:
            g[c] = np.random.gamma(alpha, 1.0) + 1e-12
            total += g[c]
    for c in range(W):
        if P[c] >= 0:
            P[c] = (1 - frac) * P[c] + frac * g[c] / total


@njit(cache=True)
def _collect(cur, mask, term, V, child, N, Q, P, used, done, target, paths, moves, depth,
             ck, cp, cv, x, owner, alpha, frac, c_puct, fpu_drop):
    """Advance every unfinished tree until it needs a network evaluation.

    Returns the number of positions written to x; owner[k] says which tree asked.
    """
    k = 0
    for g in range(len(used)):
        while done[g] < target[g]:
            if used[g] == 0:
                node, d = 0, 0          # the root itself still needs evaluating
                used[g] = 1
            else:
                node, d = 0, 0
                while True:
                    c = _pick(N[g, node], Q[g, node], P[g, node], V[g, node], c_puct, fpu_drop)
                    paths[g, d], moves[g, d] = node, c
                    d += 1
                    nxt = child[g, node, c]
                    if nxt < 0:
                        nxt = used[g]
                        used[g] += 1
                        child[g, node, c] = nxt
                        a, b = play(cur[g, node], mask[g, node], c)
                        cur[g, nxt], mask[g, nxt] = a, b
                        if has_four(a ^ b):
                            term[g, nxt], V[g, nxt] = 1, -1.0
                        elif popcount(b) == CELLS:
                            term[g, nxt], V[g, nxt] = 1, 0.0
                        node = nxt
                        break
                    node = nxt
                    if term[g, node]:
                        break
                if term[g, node]:
                    _backup(N[g], Q[g], paths[g], moves[g], d, V[g, node])
                    done[g] += 1
                    continue
            a, b = cur[g, node], mask[g, node]
            s = _slot(a, b, len(ck))
            if ck[s] == a + b:
                _set_priors(P[g, node], b, cp[s])
                V[g, node] = cv[s]
                if d == 0:
                    if frac > 0:
                        _noise(P[g, 0], alpha, frac)
                else:
                    _backup(N[g], Q[g], paths[g], moves[g], d, cv[s])
                    done[g] += 1
                continue
            encode(a, b, x[k])
            owner[k], depth[g] = g, d
            paths[g, d] = node
            k += 1
            break
    return k


@njit(cache=True)
def _deliver(k, probs, values, cur, mask, V, N, Q, P, done, paths, moves, depth, ck, cp, cv,
             owner, alpha, frac):
    for i in range(k):
        g = owner[i]
        d = depth[g]
        node = paths[g, d]
        a, b = cur[g, node], mask[g, node]
        s = _slot(a, b, len(ck))
        ck[s], cv[s] = a + b, values[i]
        cp[s] = probs[i]
        _set_priors(P[g, node], b, probs[i])
        V[g, node] = values[i]
        if d == 0:
            if frac > 0:
                _noise(P[g, 0], alpha, frac)
        else:
            _backup(N[g], Q[g], paths[g], moves[g], d, values[i])
            done[g] += 1


class Search:
    """Runs one search per position, all in lockstep, sharing network batches."""

    def __init__(self, evaluate, games, max_sims, c_puct=C_PUCT, fpu_drop=FPU_DROP,
                 cache_bits=CACHE_BITS):
        cap = max_sims + 2
        self.evaluate, self.games, self.max_sims = evaluate, games, max_sims
        self.c_puct, self.fpu_drop = c_puct, fpu_drop
        self.cur = np.zeros((games, cap), np.int64)
        self.mask = np.zeros((games, cap), np.int64)
        self.term = np.zeros((games, cap), np.int8)
        self.V = np.zeros((games, cap), np.float32)
        self.child = np.zeros((games, cap, W), np.int32)
        self.N = np.zeros((games, cap, W), np.int32)
        self.Q = np.zeros((games, cap, W), np.float32)
        self.P = np.zeros((games, cap, W), np.float32)
        self.paths = np.zeros((games, CELLS + 2), np.int32)
        self.moves = np.zeros((games, CELLS + 2), np.int32)
        self.depth = np.zeros(games, np.int32)
        self.x = np.zeros((games, 2, 6, 7), np.float32)
        self.owner = np.zeros(games, np.int32)
        self.ck = np.full(1 << cache_bits, -1, np.int64)
        self.cp = np.zeros((1 << cache_bits, W), np.float32)
        self.cv = np.zeros(1 << cache_bits, np.float32)
        self.evals = self.batches = self.sims = 0

    def run(self, curs, masks, sims, alpha=1.0, frac=0.0):
        """Search non-terminal positions. Returns (visits, root value, priors)."""
        g = len(curs)
        assert 0 < g <= self.games
        target = np.broadcast_to(np.asarray(sims, np.int64), (g,)).copy()
        assert target.max() <= self.max_sims
        for a in (self.term, self.N, self.Q):
            a[:g] = 0
        self.child[:g] = -1
        self.cur[:g, 0], self.mask[:g, 0] = curs, masks
        used, done = np.zeros(g, np.int64), np.zeros(g, np.int64)
        t = (self.cur, self.mask)
        while True:
            k = _collect(*t, self.term, self.V, self.child, self.N, self.Q, self.P, used, done,
                         target, self.paths, self.moves, self.depth, self.ck, self.cp, self.cv,
                         self.x, self.owner, alpha, frac, self.c_puct, self.fpu_drop)
            if k == 0:
                break
            probs, values = self.evaluate(self.x[:k])
            self.evals += k
            self.batches += 1
            _deliver(k, probs, values, *t, self.V, self.N, self.Q, self.P, done, self.paths,
                     self.moves, self.depth, self.ck, self.cp, self.cv, self.owner, alpha, frac)
        self.sims += int(target.sum())
        visits = self.N[:g, 0].copy()
        root = (self.Q[:g, 0].sum(1) + self.V[:g, 0]) / (1 + visits.sum(1))
        return visits, root, self.P[:g, 0].copy()


@njit(cache=True)
def _playout(cur, mask, n):
    """Random play to the end. Result for the player to move at the start."""
    sign = 1.0
    while n < CELLS:
        c = np.random.randint(0, W)
        while not can_play(mask, c):
            c = np.random.randint(0, W)
        cur, mask = play(cur, mask, c)
        n += 1
        if has_four(cur ^ mask):
            return sign
        sign = -sign
    return 0.0


@njit(cache=True)
def seed(s):
    np.random.seed(s)


@njit(cache=True)
def plain_search(cur0, mask0, sims, c_uct):
    """UCT with random playouts. Returns visit counts and summed values per root move."""
    cap = sims + 2
    cur, mask = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
    term = np.zeros(cap, np.int8)
    child = np.full((cap, W), -1, np.int32)
    N, Q = np.zeros((cap, W), np.int32), np.zeros((cap, W), np.float32)
    path, moves = np.zeros(CELLS + 2, np.int32), np.zeros(CELLS + 2, np.int32)
    cur[0], mask[0] = cur0, mask0
    n0 = popcount(mask0)
    used = 1
    for _ in range(sims):
        node = d = 0
        while True:
            total = 0
            for c in range(W):
                total += N[node, c]
            best, bc, ties = -1e30, -1, 0
            logt = np.log(total + 1.0)
            for c in range(W):
                if not can_play(mask[node], c):
                    continue
                if N[node, c] == 0:
                    u = 1e20
                else:
                    u = Q[node, c] / N[node, c] + c_uct * np.sqrt(logt / N[node, c])
                if u > best:
                    best, bc, ties = u, c, 1
                elif u == best:
                    ties += 1
                    if np.random.randint(0, ties) == 0:
                        bc = c
            path[d], moves[d] = node, bc
            d += 1
            nxt = child[node, bc]
            fresh = nxt < 0
            if fresh:
                nxt = used
                used += 1
                child[node, bc] = nxt
                cur[nxt], mask[nxt] = play(cur[node], mask[node], bc)
                if has_four(cur[nxt] ^ mask[nxt]):
                    term[nxt] = 1
                elif n0 + d == CELLS:
                    term[nxt] = 2
            node = nxt
            if fresh or term[node]:
                break
        if term[node] == 1:
            v = -1.0
        elif term[node] == 2:
            v = 0.0
        else:
            v = _playout(cur[node], mask[node], n0 + d)
        _backup(N, Q, path, moves, d, v)
    return N[0].copy(), Q[0].copy()
