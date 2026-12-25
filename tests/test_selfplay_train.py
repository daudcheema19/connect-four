import numpy as np
import pytest
import torch

from c4 import engine as e
from c4 import train
from c4.net import Evaluator, Net
from c4.selfplay import play_games


def test_games_are_legal_and_targets_have_the_right_sign():
    torch.manual_seed(0)
    data, st = play_games(Evaluator(Net(8, 1).eval()), 12, 5, 20, seed=0)
    assert st["games"] == 12 == st["first_wins"] + st["draws"] + st["second_wins"]
    assert len(data["cur"]) == st["positions"]
    assert np.allclose(data["pi"].sum(1), 1, atol=1e-5)
    for cur, mask, pi in zip(data["cur"], data["mask"], data["pi"]):
        assert not e.last_mover_won(cur, mask)
        assert all(pi[c] == 0 for c in range(7) if not e.can_play(mask, c))
    # rows run backwards through each game: the last mover's position comes first
    n = np.array([bin(int(m)).count("1") for m in data["mask"]])
    starts = np.flatnonzero(np.r_[True, n[1:] >= n[:-1]])
    assert len(starts) == 12
    for s in starts:
        won = any(e.can_play(int(data["mask"][s]), c)
                  and e.is_win_move(int(data["cur"][s]), int(data["mask"][s]), c) for c in range(7))
        assert data["z"][s] in (0, 1) and (data["z"][s] == 0 or won)


def test_vectorised_planes_match_engine():
    cur, mask = zip(*(e.from_moves(m) for m in ([3, 3, 2], [0, 6, 5, 5, 5], [])))
    assert (train.planes(np.array(cur), np.array(mask)) == e.encode_batch(cur, mask)).all()


def test_resume_gives_the_same_network(tmp_path):
    small = dict(ch=8, blocks=1, workers=1, train_threads=1, games=6, slots=6, sims=8, batch=32,
                 generations=2)
    train.run(tmp_path / "a", small)

    class Stop(Exception):
        pass

    real, calls = train.update, []

    def interrupted(*args):
        calls.append(1)
        if len(calls) == 2:
            raise Stop
        return real(*args)

    train.update = interrupted
    try:
        with pytest.raises(Stop):
            train.run(tmp_path / "b", small)
    finally:
        train.update = real
    assert not (tmp_path / "b" / "net_002.pt").exists()
    train.run(tmp_path / "b", {})
    a, b = (torch.load(tmp_path / f / "net_002.pt")["state"] for f in "ab")
    assert all(torch.equal(a[k], b[k]) for k in a)
