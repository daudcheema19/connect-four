"""Write checkpoints as float16 weight files for the browser, plus reference outputs
for the JS/Python comparison.

    python scripts/export_demo.py runs/main 0:Untrained 5:Beginner 100:Final
"""
import json, pathlib, sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from c4 import mcts
from c4.engine import encode_batch, from_moves
from c4.net import Evaluator, fuse, load


def weights(net):
    n = fuse(net)
    layers = [n.stem] + [c for b in n.blocks for c in (b.c1, b.c2)] + [n.head]
    parts = []
    for c in layers:
        # (out, in, y, x) -> (out, y, x, in): the order the JS convolution reads
        parts += [c.weight.permute(0, 2, 3, 1).reshape(-1), c.bias]
    for l in (n.policy, n.value1, n.value2):
        parts += [l.weight.reshape(-1), l.bias]
    return torch.cat([p.detach().reshape(-1) for p in parts]).numpy().astype("<f2")


def reference(net, rows, sims=200):
    """Network outputs and search visits from Python for fixed positions."""
    pos = [from_moves([int(c) - 1 for c in r["moves"]]) for r in rows]
    curs, masks = map(np.array, zip(*pos))
    ev = Evaluator(net)
    p, v = ev(encode_batch(curs, masks))
    visits, root, _ = mcts.Search(ev, len(rows), sims).run(curs, masks, sims)
    return [dict(moves=r["moves"], p=[round(float(a), 6) for a in p[i]], v=round(float(v[i]), 6),
                 sims=sims, visits=visits[i].tolist(), root=round(float(root[i]), 6))
            for i, r in enumerate(rows)]


def main(folder, gens):
    out = ROOT / "demo" / "models"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.bin"):
        f.unlink()
    log = [json.loads(l) for l in (folder / "log.jsonl").read_text().splitlines()]
    rows = json.loads((ROOT / "data" / "dev_positions.json").read_text())[::10]
    models, refs = [], {}
    for g, label in gens:
        net = load(folder / f"net_{g:03d}.pt")
        w = weights(net)
        name = f"gen{g:03d}.bin"
        (out / name).write_bytes(w.tobytes())
        models.append(dict(label=label, file=f"models/{name}", generation=g, bytes=w.nbytes,
                           games=sum(r["games"] for r in log[:g]), **net.config))
        refs[name] = reference(net, rows)
    (out / "models.json").write_text(json.dumps(models, indent=1) + "\n")
    (ROOT / "tests" / "js_reference.json").write_text(json.dumps(refs) + "\n")
    print(json.dumps(models, indent=1))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), [(int(g), l) for g, l in (a.split(":") for a in sys.argv[2:])])
