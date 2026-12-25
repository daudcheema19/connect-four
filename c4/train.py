"""Training loop: generate games with the current network, train on recent games, repeat.

    python -m c4.train runs/main                 start or resume
    python -m c4.train runs/pilot --set generations=8 games=2000

Everything needed to resume is in the run folder: config.json, one checkpoint
and one data file per generation, and log.jsonl.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import selfplay
from .engine import H, W
from .net import Net, save

DEFAULTS = dict(
    seed=1, ch=48, blocks=4, workers=6, train_threads=4,
    generations=80, games=4000, slots=256, sims=200,
    window_min=4, window_max=20,        # generations of data trained on
    reuse=3.0,                          # average number of times a position is seen
    batch=512, lr=2e-3, lr_end=1e-4, weight_decay=1e-4,
    ema=0.999, value_mix=0.5,           # value target = mix * search value + (1 - mix) * result
)


def planes(cur, mask):
    """Vectorised version of engine.encode."""
    bits = np.array([[7 * c + r for c in range(W)] for r in range(H)], np.int64)
    own = (cur[:, None, None] >> bits) & 1
    opp = ((cur ^ mask)[:, None, None] >> bits) & 1
    return np.stack([own, opp], 1).astype(np.float32)


def window(cfg, gen):
    """How many generations of data to use: grows from window_min to window_max."""
    return min(gen + 1, cfg["window_max"], cfg["window_min"] + gen // 2)


def update(net, ema, opt, data, cfg, gen, rng):
    n = len(data["cur"])
    steps = max(1, round(cfg["reuse"] * cfg["new_positions"] / cfg["batch"]))
    frac = gen / max(1, cfg["generations"] - 1)
    lr = cfg["lr_end"] + (cfg["lr"] - cfg["lr_end"]) * 0.5 * (1 + math.cos(math.pi * frac))
    for g in opt.param_groups:
        g["lr"] = lr
    target_v = cfg["value_mix"] * data["q"] + (1 - cfg["value_mix"]) * data["z"]
    net.train()
    tot = np.zeros(2)
    for _ in range(steps):
        i = rng.integers(n, size=cfg["batch"])
        x = torch.from_numpy(planes(data["cur"][i], data["mask"][i]))
        pi, tv = torch.from_numpy(data["pi"][i]), torch.from_numpy(target_v[i])
        flip = torch.from_numpy(rng.random(len(i)) < 0.5)       # mirror half the batch
        x[flip], pi[flip] = x[flip].flip(-1), pi[flip].flip(-1)
        with torch.autocast("cpu", torch.bfloat16):     # about 1.4x faster here
            logits, v = net(x.to(memory_format=torch.channels_last))
        logits, v = logits.float(), v.float()
        lp = -(pi * F.log_softmax(logits, 1)).sum(1).mean()
        lv = F.mse_loss(v, tv)
        opt.zero_grad(set_to_none=True)
        (lp + lv).backward()
        opt.step()
        tot += lp.item(), lv.item()
        with torch.no_grad():
            for a, b in zip(ema.state_dict().values(), net.state_dict().values()):
                if a.dtype.is_floating_point:
                    a.lerp_(b, 1 - cfg["ema"])
                else:
                    a.copy_(b)
    return dict(steps=steps, lr=lr, policy_loss=tot[0] / steps, value_loss=tot[1] / steps)


def atomic(path, write):
    tmp = path.with_name("tmp_" + path.name)
    write(tmp)
    os.replace(tmp, path)


def run(folder, overrides):
    folder.mkdir(parents=True, exist_ok=True)
    cfg_file = folder / "config.json"
    if cfg_file.exists():
        cfg = json.loads(cfg_file.read_text())
    else:
        cfg = {**DEFAULTS, **overrides}
        cfg_file.write_text(json.dumps(cfg, indent=1) + "\n")
    torch.set_num_threads(cfg["train_threads"])
    torch.manual_seed(cfg["seed"])
    net, ema = Net(cfg["ch"], cfg["blocks"]), Net(cfg["ch"], cfg["blocks"])
    ema.load_state_dict(net.state_dict())
    net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    ckpts = sorted(folder.glob("net_*.pt"))
    if ckpts:
        done = int(ckpts[-1].stem[4:])
        d = torch.load(folder / "trainer.pt", weights_only=True)
        assert d["generation"] == done, "trainer.pt and the last checkpoint disagree"
        net.load_state_dict(d["net"])
        ema.load_state_dict(d["ema"])
        opt.load_state_dict(d["opt"])
    else:
        done = 0
        atomic(folder / "net_000.pt", lambda p: save(p, ema, generation=0))
        atomic(folder / "trainer.pt", lambda p: torch.save(
            dict(generation=0, net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict()), p))

    ctx = mp.get_context("spawn")
    with ctx.Pool(cfg["workers"]) as pool:
        for gen in range(done, cfg["generations"]):
            t = time.time()
            share = [cfg["games"] // cfg["workers"] + (i < cfg["games"] % cfg["workers"])
                     for i in range(cfg["workers"])]
            jobs = [dict(net=str(folder / f"net_{gen:03d}.pt"),
                         args=dict(games=g, slots=cfg["slots"], sims=cfg["sims"],
                                   seed=[cfg["seed"], gen, i])) for i, g in enumerate(share)]
            parts = pool.map(selfplay.worker, jobs, chunksize=1)
            new = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
            st = {k: sum(p[1][k] for p in parts) for k in
                  ("games", "positions", "evals", "sims", "first_wins", "draws", "second_wins")}
            st["mean_length"] = sum(p[1]["mean_length"] * p[1]["games"] for p in parts) / st["games"]
            atomic(folder / f"data_{gen:03d}.npz", lambda p: np.savez(p, **new))
            t_play = time.time() - t

            files = [folder / f"data_{g:03d}.npz" for g in range(gen - window(cfg, gen) + 1, gen + 1)]
            loaded = [dict(np.load(f)) for f in files]
            data = {k: np.concatenate([d[k] for d in loaded]) for k in new}
            cfg["new_positions"] = len(new["cur"])
            rng = np.random.default_rng([cfg["seed"], gen, 999])
            tr = update(net, ema, opt, data, cfg, gen, rng)

            # trainer state first: a crash between the two writes is caught by the assert above
            atomic(folder / "trainer.pt", lambda p: torch.save(
                dict(generation=gen + 1, net=net.state_dict(), ema=ema.state_dict(),
                     opt=opt.state_dict()), p))
            atomic(folder / f"net_{gen+1:03d}.pt", lambda p: save(p, ema, generation=gen + 1))
            for old in folder.glob("data_*.npz"):
                if int(old.stem[5:]) <= gen - cfg["window_max"]:
                    old.unlink()
            rec = dict(generation=gen + 1, play_seconds=round(t_play, 1),
                       seconds=round(time.time() - t, 1), window=len(files), **st, **tr)
            with (folder / "log.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    run(a.folder, {k: type(DEFAULTS[k])(v) for k, v in (s.split("=") for s in a.set)})
