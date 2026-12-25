"""Policy/value network: a small residual convnet on a 2x6x7 board."""
import copy

import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

HEAD = 8
HIDDEN = 32


class Block(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        return torch.relu(x + self.b2(self.c2(y)))


class Net(nn.Module):
    """Returns move logits (7) and the expected result for the player to move, in [-1, 1]."""

    def __init__(self, ch=48, blocks=4):
        super().__init__()
        self.config = {"ch": ch, "blocks": blocks}
        self.stem = nn.Conv2d(2, ch, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(ch)
        self.blocks = nn.ModuleList(Block(ch) for _ in range(blocks))
        self.head = nn.Conv2d(ch, 2 * HEAD, 1, bias=False)   # first half policy, second half value
        self.head_bn = nn.BatchNorm2d(2 * HEAD)
        self.policy = nn.Linear(HEAD * 42, 7)
        self.value1 = nn.Linear(HEAD * 42, HIDDEN)
        self.value2 = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        x = torch.relu(self.stem_bn(self.stem(x)))
        for b in self.blocks:
            x = b(x)
        x = torch.relu(self.head_bn(self.head(x)))
        p, v = x[:, :HEAD].flatten(1), x[:, HEAD:].flatten(1)
        v = torch.tanh(self.value2(torch.relu(self.value1(v))))
        return self.policy(p), v.squeeze(1)


def fuse(net):
    """Copy of the network with every batch norm folded into the convolution before it."""
    net = copy.deepcopy(net).eval()
    net.stem, net.stem_bn = fuse_conv_bn_eval(net.stem, net.stem_bn), nn.Identity()
    net.head, net.head_bn = fuse_conv_bn_eval(net.head, net.head_bn), nn.Identity()
    for b in net.blocks:
        b.c1, b.b1 = fuse_conv_bn_eval(b.c1, b.b1), nn.Identity()
        b.c2, b.b2 = fuse_conv_bn_eval(b.c2, b.b2), nn.Identity()
    return net


class Evaluator:
    """Fast inference on numpy batches. Returns (move probabilities before masking, value)."""

    def __init__(self, net):
        self.net = fuse(net).to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def __call__(self, x):
        logits, v = self.net(torch.from_numpy(x).to(memory_format=torch.channels_last))
        return torch.softmax(logits, 1).numpy(), v.numpy()


def save(path, net, **extra):
    torch.save({"config": net.config, "state": net.state_dict(), **extra}, path)


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    net = Net(**d["config"])
    net.load_state_dict(d["state"])
    return net.eval()
