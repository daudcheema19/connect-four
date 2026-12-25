import numpy as np
import pytest

from c4 import engine as e
from c4 import mcts


def uniform(x):
    return np.full((len(x), 7), 1 / 7, np.float32), np.zeros(len(x), np.float32)


def asymmetric(x):
    """Deterministic stand-in network that depends on the whole board."""
    w = np.random.default_rng(0).normal(size=(84, 8)).astype(np.float32)
    y = x.reshape(len(x), 84) @ w
    p = np.exp(y[:, :7])
    return p / p.sum(1, keepdims=True), np.tanh(y[:, 7] / 3)


POSITIONS = [[], [3], [3, 3, 2], [0, 6, 0, 6, 1], [3, 3, 3, 3, 3, 3, 2, 4]]


def positions():
    return tuple(np.array(a, np.int64) for a in zip(*(e.from_moves(p) for p in POSITIONS)))


@pytest.mark.parametrize("sims", [1, 7, 150])
def test_visit_counts_equal_simulations(sims):
    s = mcts.Search(asymmetric, 8, 200)
    curs, masks = positions()
    visits, root, priors = s.run(curs, masks, sims)
    assert (visits.sum(1) == sims).all()
    assert (np.abs(root) <= 1.0001).all()
    assert visits[4, 3] == 0 and priors[4, 3] == -1     # full column
    assert np.allclose(np.where(priors < 0, 0, priors).sum(1), 1)


def test_batching_and_cache_do_not_change_the_search():
    curs, masks = positions()
    together = mcts.Search(asymmetric, 8, 200).run(curs, masks, 150)
    s = mcts.Search(asymmetric, 1, 200)
    for i in range(len(curs)):
        for _ in range(2):      # the second run answers from the cache
            alone = s.run(curs[i:i + 1], masks[i:i + 1], 150)
            assert (alone[0][0] == together[0][i]).all()
            assert np.isclose(alone[1][0], together[1][i], atol=1e-6)


def test_per_game_simulation_targets():
    curs, masks = positions()
    v, _, _ = mcts.Search(uniform, 8, 100).run(curs, masks, [5, 10, 20, 40, 80])
    assert v.sum(1).tolist() == [5, 10, 20, 40, 80]


WIN_IN_1 = ([3, 0, 3, 0, 3, 0], 3)
MUST_BLOCK = ([0, 3, 1, 3, 6, 3], 3)


@pytest.mark.parametrize("seq,best", [WIN_IN_1, MUST_BLOCK])
def test_finds_forced_moves_without_knowledge(seq, best):
    cur, mask = e.from_moves(seq)
    v, _, _ = mcts.Search(uniform, 1, 400).run([cur], [mask], 400)
    assert v[0].argmax() == best
    mcts.seed(0)
    n, _ = mcts.plain_search(cur, mask, 2000, 1.4)
    assert n.argmax() == best and n.sum() == 2000


def test_root_value_sign():
    s = mcts.Search(uniform, 1, 400)
    cur, mask = e.from_moves(WIN_IN_1[0])
    assert s.run([cur], [mask], 400)[1][0] > 0.5
    # double-ended three: the player to move is lost
    cur, mask = e.from_moves([2, 2, 3, 3, 4])
    assert s.run([cur], [mask], 400)[1][0] < -0.2


def test_noise_changes_priors_but_keeps_them_normalised():
    curs, masks = positions()
    mcts.seed(1)
    s = mcts.Search(uniform, 8, 50)
    a, b = s.run(curs, masks, 10)[2], s.run(curs, masks, 10, 1.0, 0.25)[2]
    assert not np.allclose(a, b)
    assert np.allclose(np.where(b < 0, 0, b).sum(1), 1)
