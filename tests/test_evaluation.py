import json
import pathlib

import numpy as np
import pytest

from c4.engine import from_moves, last_mover_won, mirror
from c4.evaluation.arena import PlainPlayer, RandomPlayer, match
from c4.evaluation.stats import bootstrap_elo, fit_elo
from c4.evaluation.solver import Solver

OPENINGS = json.loads(pathlib.Path("data/openings.json").read_text())


def test_match_scores_are_symmetric_and_stronger_player_wins():
    r = match(PlainPlayer(300), RandomPlayer(1), OPENINGS[:30])
    assert r.shape == (30, 2) and not np.isnan(r).any()
    assert r.mean() > 0.9
    r = match(RandomPlayer(1), PlainPlayer(300), OPENINGS[:30])
    assert r.mean() < 0.1


def test_elo_recovers_known_gaps():
    true = np.array([0, 100, 300.0])
    p = 1 / (1 + 10 ** ((true[None, :] - true[:, None]) / 400))
    g = 1000.0 * (1 - np.eye(3))
    assert np.allclose(fit_elo(p * g, g, 0), true, atol=1)


def test_elo_intervals_cover_the_truth_about_95_percent_of_the_time():
    true = np.array([0, 100, 300.0])
    p = 1 / (1 + 10 ** ((true[None, :] - true[:, None]) / 400))
    rng = np.random.default_rng(0)
    hits = []
    for t in range(150):
        res = {(i, j): (rng.random((100, 2)) < p[i, j]).astype(float)
               for i in range(3) for j in range(i + 1, 3)}
        _, lo, hi = bootstrap_elo(res, 3, 0, draws=100, seed=t)
        hits += list((lo <= true)[1:] & (true <= hi)[1:])
    assert 0.90 <= np.mean(hits) <= 0.98, np.mean(hits)


def test_openings_are_distinct():
    keys = set()
    for o in OPENINGS:
        c, m = from_moves([int(x) - 1 for x in o])
        assert not last_mover_won(c, m)
        keys.add(min((c, m), (int(mirror(c)), int(mirror(m)))))
    assert len(keys) == 200


def test_frozen_positions():
    files = [pathlib.Path(f"data/{n}_positions.json") for n in ("test", "dev")]
    if not all(f.exists() for f in files):
        pytest.skip("positions not built")
    keys, solver = set(), Solver(20)
    for f, size in zip(files, (1000, 400)):
        rows = json.loads(f.read_text())
        assert len(rows) == size
        for r in rows:
            c, m = from_moves([int(x) - 1 for x in r["moves"]])
            assert len(r["moves"]) == r["ply"]
            keys.add(min((c, m), (int(mirror(c)), int(mirror(m)))))
            if r["ply"] >= 20:
                assert [None if s < -50 else s for s in solver.moves(c, m).tolist()] == r["scores"]
    assert len(keys) == 1400
