"""The learned maps. Each one exposes `endpoint(x)` (full transport) and `transport(x, tau)` (partial transport)."""
import math

import torch
import torch.nn as nn

from .geometry import normalize, slerp


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1, self.fc1 = nn.LayerNorm(width, eps=1e-6), nn.Linear(width, width)
        self.norm2, self.fc2 = nn.LayerNorm(width, eps=1e-6), nn.Linear(width, width)
        self.act = nn.SiLU()

    def forward(self, x):
        h = self.fc1(self.act(self.norm1(x)))
        return x + self.fc2(self.act(self.norm2(h)))


class ResidualMap(nn.Module):
    """TAP's map: x -> normalize(x + MLP(x)). The output layer starts at zero, so the untrained map is the identity.

    depth=0 gives the single residual linear layer of the capacity ablation.
    """

    def __init__(self, dim, width=1536, depth=2):
        super().__init__()
        if depth == 0:
            out = nn.Linear(dim, dim)
            self.mlp = out
        else:
            out = nn.Linear(width, dim)
            self.mlp = nn.Sequential(nn.Linear(dim, width), *[Block(width) for _ in range(depth)],
                                     nn.LayerNorm(width, eps=1e-6), nn.SiLU(), out)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)

    def forward(self, x):
        return normalize(x + self.mlp(x))

    endpoint = forward

    def transport(self, x, tau):
        return x if tau == 0 else slerp(x, self(x), tau)


class ModulatedBlock(nn.Module):
    """Residual block whose two norms are scaled and shifted by the time embedding."""

    def __init__(self, width, emb):
        super().__init__()
        self.norm1, self.fc1 = nn.LayerNorm(width, elementwise_affine=False), nn.Linear(width, width)
        self.norm2, self.fc2 = nn.LayerNorm(width, elementwise_affine=False), nn.Linear(width, width)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(emb, 4 * width))
        self.act = nn.SiLU()
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x, emb):
        g1, b1, g2, b2 = self.mod(emb).chunk(4, dim=-1)
        h = self.fc1(self.act(self.norm1(x) * (1 + g1) + b1))
        return x + self.fc2(self.act(self.norm2(h) * (1 + g2) + b2))


class FlowMap(nn.Module):
    """Objective control: a velocity field trained by flow matching along the geodesic or the straight line.

    The network has TAP's width and depth plus conditioning on the time and on the source feature. Transport by `tau`
    integrates the field from 0 to tau with two midpoint steps.
    """

    def __init__(self, dim, width=1536, depth=2, geodesic=True, emb=256):
        super().__init__()
        self.geodesic = geodesic
        self.register_buffer("freqs", torch.randn(width // 2) * 16.0)
        self.time = nn.Sequential(nn.Linear(width, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.source = nn.Sequential(nn.Linear(dim, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.Linear(dim, width)
        self.blocks = nn.ModuleList([ModulatedBlock(width, emb) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width, eps=1e-6), nn.SiLU(), nn.Linear(width, dim))
        for layer in (self.source[-1], self.out[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def velocity(self, x, t, source):
        x = normalize(x) if self.geodesic else x
        phase = 2 * math.pi * t[:, None] * self.freqs[None]
        emb = self.time(torch.cat([phase.cos(), phase.sin()], -1)) + self.source(source)
        h = self.inp(x)
        for block in self.blocks:
            h = block(h, emb)
        v = self.out(h)
        return v - (v * x).sum(-1, keepdim=True) * x if self.geodesic else v      # tangent to the sphere

    def loss(self, x0, x1):
        t = torch.rand(len(x0), device=x0.device)
        s = t[:, None]
        if self.geodesic:
            angle = torch.acos((x0 * x1).sum(-1, keepdim=True).clamp(-1 + 1e-7, 1 - 1e-7))
            xt = (torch.sin((1 - s) * angle) * x0 + torch.sin(s * angle) * x1) / torch.sin(angle)
            target = angle * (torch.cos(s * angle) * x1 - torch.cos((1 - s) * angle) * x0) / torch.sin(angle)
        else:
            xt, target = (1 - s) * x0 + s * x1, x1 - x0
        return (self.velocity(xt, t, x0) - target).pow(2).mean()

    def transport(self, x, tau, steps=2):
        if tau == 0:
            return x
        project = normalize if self.geodesic else (lambda z: z)
        z, dt = x, tau / steps
        for i in range(steps):
            t = torch.full((len(x),), i * dt, device=x.device)
            mid = project(z + 0.5 * dt * self.velocity(z, t, x))
            z = project(z + dt * self.velocity(mid, t + 0.5 * dt, x))
        return normalize(z)

    def endpoint(self, x):
        return self.transport(x, 1.0)
