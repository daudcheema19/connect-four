"""Inference speed of candidate network sizes on one thread."""
import pathlib, sys, time
import numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from c4.net import Evaluator, Net, fuse
torch.set_num_threads(1)
def rate(f, x):
    for _ in range(3): f(x)
    t = time.perf_counter(); n = 0
    while time.perf_counter() - t < 1.0:
        f(x); n += len(x)
    return n / (time.perf_counter() - t)
for ch, bl in ((32, 4), (48, 4), (64, 4), (64, 5)):
    net = Net(ch, bl); p = sum(a.numel() for a in net.parameters())
    for b in (1, 32, 128, 256):
        x = np.random.randint(0, 2, (b, 2, 6, 7)).astype(np.float32)
        e = Evaluator(net)
        r = {"channels_last": rate(e, x)}
        m = fuse(net)
        with torch.inference_mode():
            r["nchw"] = rate(lambda a: m(torch.from_numpy(a)), x)
        def bf(a):
            with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
                m(torch.from_numpy(a))
        r["bf16"] = rate(bf, x)
        print(ch, bl, f"{p/1e3:.0f}k params", "batch", b, {k: round(v) for k, v in r.items()}, flush=True)
