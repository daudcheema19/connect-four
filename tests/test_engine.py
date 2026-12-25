import random

import numpy as np
import pytest

from c4 import engine as e
from tests.reference import Board


def test_random_games_match_reference():
    rng = random.Random(1)
    wins = draws = 0
    for _ in range(1500):
        b, cur, mask = Board(), 0, 0
        while True:
            legal = [c for c in range(7) if e.can_play(mask, c)]
            assert legal == b.legal()
            if not legal:
                draws += 1
                break
            col = rng.choice(legal)
            win = e.is_win_move(cur, mask, col)
            b.play(col)
            cur, mask = e.play(cur, mask, col)
            assert e.last_mover_won(cur, mask) == (b.winner() != 0) == win
            x = np.zeros((2, 6, 7), np.float32)
            e.encode(cur, mask, x)
            g = np.array(b.g)
            assert (x[0] == (g == b.turn)).all() and (x[1] == (g == 3 - b.turn)).all()
            if win:
                wins += 1
                break
    assert wins > 1000 and draws > 0


def test_every_line_is_detected_and_nothing_else():
    lines = set()
    for r in range(6):
        for c in range(7):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + i * dr, c + i * dc) for i in range(4)]
                if all(0 <= a < 6 and 0 <= b < 7 for a, b in cells):
                    lines.add(sum(1 << (7 * b + a) for a, b in cells))
    assert len(lines) == 69
    rng = random.Random(2)
    for line in lines:
        assert e.has_four(line)
    for _ in range(20000):
        b = rng.getrandbits(49) & rng.getrandbits(49) & e.BOARD
        assert e.has_four(b) == any(b & l == l for l in lines)


def test_no_wrap_between_columns():
    # three at the top of one column plus the bottom of the next is not a line
    assert not e.has_four(0b111000 | (1 << 7))


def test_mirror():
    cur, mask = e.from_moves([0, 1, 1, 6])
    mcur, mmask = e.from_moves([6, 5, 5, 0])
    assert (e.mirror(cur), e.mirror(mask)) == (mcur, mmask)


def test_from_moves_rejects_illegal():
    with pytest.raises(ValueError):
        e.from_moves([0] * 7)
    with pytest.raises(ValueError):
        e.from_moves([0, 1, 0, 1, 0, 1, 0, 1])
