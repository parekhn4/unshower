"""Conditional normalizing flow with a token (transformer) conditioner.

z = f(y; c(x)), with c(x) the TokenEncoder embedding of the reco tokens mapped to cond_width, and f a stack of RQS
coupling blocks with fixed permutations (identical to the cINN's). Trained by weighted maximum likelihood.
"""
import torch
import torch.nn as nn

from .backbone import TokenEncoder
from .flow import Permutation, RQSCouplingBlock


class TokenCINN(nn.Module):
    def __init__(self, target_dim, n_blocks=32, cond_width=256, subnet_width=256, spline_bins=16, spline_tail=6.0,
                 encoder=None):
        super().__init__()
        self.encoder = TokenEncoder(**(encoder or {}))
        self.cond = nn.Sequential(nn.Linear(self.encoder.d, cond_width), nn.GELU(), nn.Linear(cond_width, cond_width), nn.GELU())
        self.blocks = nn.ModuleList([RQSCouplingBlock(target_dim, cond_width, subnet_width, K=spline_bins, tail=spline_tail)
                                     for _ in range(n_blocks)])
        self.perms = nn.ModuleList([Permutation(target_dim, seed=k) for k in range(n_blocks)])
        self.target_dim = target_dim

    def context(self, p4, types, mask):
        return self.cond(self.encoder(p4, types, mask))

    def forward(self, y, p4, types, mask, c=None):
        c = self.context(p4, types, mask) if c is None else c
        ld = torch.zeros(y.shape[0], device=y.device)
        for blk, perm in zip(self.blocks, self.perms):
            y, l = blk(y, c)
            ld = ld + l
            y = perm(y)
        return y, ld

    def nll(self, y, p4, types, mask):
        z, ld = self(y, p4, types, mask)
        return 0.5 * (z ** 2).sum(1) - ld

    @torch.no_grad()
    def sample(self, p4, types, mask, n):
        """n posterior draws per event: returns (B, n, target_dim)."""
        c = self.context(p4, types, mask)
        B = c.shape[0]
        c = c.repeat_interleave(n, 0)
        z = torch.randn(B * n, self.target_dim, device=c.device)
        for blk, perm in zip(reversed(self.blocks), reversed(self.perms)):
            z = perm.inverse(z)
            z = blk.inverse(z, c)
        return z.view(B, n, -1)
