"""Frozen match openings: 200 random four-stone positions, unique up to mirror image."""
import json, pathlib, random, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from c4.engine import from_moves, mirror

rng, seen, rows = random.Random(7), set(), []
while len(rows) < 200:
    seq = [rng.randrange(7) for _ in range(4)]
    cur, mask = from_moves(seq)
    key = min((cur, mask), (int(mirror(cur)), int(mirror(mask))))
    if key not in seen:
        seen.add(key)
        rows.append("".join(str(c + 1) for c in seq))
(ROOT / "data" / "openings.json").write_text(json.dumps(rows) + "\n")
print(len(rows), "openings")
