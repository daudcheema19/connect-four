import ast
import pathlib
import random
import subprocess
import sys

import pytest

from c4 import engine as e
from c4.evaluation.solver import ILLEGAL, Solver
from tests.reference import Board


@pytest.fixture(scope="module")
def solver():
    return Solver(20)


def test_matches_plain_minimax_near_the_end(solver):
    rng = random.Random(3)
    checked = 0
    while checked < 150:
        b, seq = Board(), []
        while len(seq) < 33 and not b.winner():
            c = rng.choice(b.legal())
            b.play(c)
            seq.append(c)
        if b.winner():
            continue
        cur, mask = e.from_moves(seq)
        want = b.result_by_search()
        assert solver.solve(cur, mask) == want
        weak = solver.solve(cur, mask, weak=True)
        assert (weak > 0) - (weak < 0) == (want > 0) - (want < 0)
        scores = solver.moves(cur, mask)
        assert max(scores) == want
        assert all((scores[c] == ILLEGAL) == (not e.can_play(mask, c)) for c in range(7))
        checked += 1


def test_examples_published_by_pons(solver):
    for seq, score in (("4455", 18), ("44455554221", -15)):
        assert solver.solve(*e.from_moves([int(c) - 1 for c in seq])) == score


def test_published_sets_if_downloaded(solver):
    f = pathlib.Path("data/external/Test_L2_R1")
    if not f.exists():
        pytest.skip("run scripts/verify_solver.py first")
    for line in f.read_text().splitlines()[:300]:
        seq, score = line.split()
        assert solver.solve(*e.from_moves([int(c) - 1 for c in seq])) == int(score)


def test_training_code_never_loads_the_solver():
    """Import everything training uses, in a fresh interpreter, and look at what got loaded."""
    code = ("import sys, c4.train, c4.selfplay, c4.mcts, c4.net, c4.engine;"
            "print([m for m in sys.modules if m.startswith('c4.evaluation')])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
    for f in pathlib.Path("c4").glob("*.py"):       # nor through a late import
        for node in ast.walk(ast.parse(f.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] + [a.name for a in node.names]
                     if isinstance(node, ast.ImportFrom) else [])
            assert not any("evaluation" in n or "solver" in n for n in names), f
