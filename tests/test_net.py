import numpy as np
import torch

from c4.net import Evaluator, Net, load, save


def test_fused_network_matches_and_round_trips(tmp_path):
    torch.manual_seed(0)
    net = Net(16, 2)
    x = torch.randint(0, 2, (64, 2, 6, 7)).float()
    for _ in range(5):
        net(x)                  # move the batch-norm statistics off their defaults
    net.eval()
    with torch.no_grad():
        logits, v = net(x)
    p, fv = Evaluator(net)(x.numpy())
    assert np.allclose(p, torch.softmax(logits, 1), atol=1e-5) and np.allclose(fv, v, atol=1e-5)
    save(tmp_path / "n.pt", net, generation=3)
    with torch.no_grad():
        assert torch.equal(load(tmp_path / "n.pt")(x)[0], logits)


def test_small_enough_for_the_browser():
    assert sum(p.numel() for p in Net().parameters()) * 4 < 2_000_000
