"""Milliseconds per training step by thread count and memory layout."""
import pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import torch, torch.nn.functional as F
from c4.net import Net
for th in (1, 2, 4):
    torch.set_num_threads(th)
    for fmt in ("nchw", "channels_last"):
        for bf in (False, True):
            net = Net()
            if fmt == "channels_last": net = net.to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(net.parameters())
            x = torch.randint(0, 2, (512, 2, 6, 7)).float()
            if fmt == "channels_last": x = x.to(memory_format=torch.channels_last)
            pi, tv = torch.full((512, 7), 1 / 7), torch.zeros(512)
            def step():
                with torch.autocast("cpu", torch.bfloat16, enabled=bf):
                    l, v = net(x)
                loss = -(pi * F.log_softmax(l.float(), 1)).sum(1).mean() + F.mse_loss(v.float(), tv)
                opt.zero_grad(); loss.backward(); opt.step()
            for _ in range(5): step()
            t = time.perf_counter()
            for _ in range(25): step()
            print(th, fmt, "bf16" if bf else "f32", f"{40*(time.perf_counter()-t):.1f} ms", flush=True)
