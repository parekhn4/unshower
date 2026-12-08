"""Rational-quadratic-spline coupling blocks and fixed permutations.

Copied unchanged from HiggsPlus2Jets core/model.py (HPCC branch hpcc, commit a8e53b7), including its numerical floors,
so the flow part of the transformer unfolder is identical to the cINN it is compared with.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_subnet(in_dim: int, out_dim: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, width),
        nn.GELU(),
        nn.Dropout(p=0.1),
        nn.Linear(width, width),
        nn.GELU(),
        nn.Dropout(p=0.1),
        nn.Linear(width, out_dim),
    )


def _rqs_forward_batched(x, widths, heights, derivatives, tail):
    cum_w = F.pad(torch.cumsum(widths, dim=-1), (1, 0), value=0.0) - tail
    cum_h = F.pad(torch.cumsum(heights, dim=-1), (1, 0), value=0.0) - tail

    bin_idx = (x.unsqueeze(-1) >= cum_w[..., :-1]).sum(dim=-1) - 1
    bin_idx = bin_idx.clamp(0, widths.shape[-1] - 1)

    idx = bin_idx.unsqueeze(-1)
    w_k = widths.gather(-1, idx).squeeze(-1).clamp(min=1e-30)
    h_k = heights.gather(-1, idx).squeeze(-1).clamp(min=1e-30)
    d_k = derivatives[..., :-1].gather(-1, idx).squeeze(-1)
    d_k1 = derivatives[..., 1:].gather(-1, idx).squeeze(-1)
    x_k = cum_w[..., :-1].gather(-1, idx).squeeze(-1)
    y_k = cum_h[..., :-1].gather(-1, idx).squeeze(-1)

    s_k = h_k / w_k
    xi = ((x - x_k) / w_k).clamp(0.0, 1.0)

    num = h_k * (s_k * xi ** 2 + d_k * xi * (1 - xi))
    den = s_k + ((d_k + d_k1 - 2 * s_k) * xi * (1 - xi))
    z = y_k + num / den

    dnum = 2 * s_k * xi * (1 - xi) + d_k * (1 - xi) ** 2 + d_k1 * xi ** 2
    log_dz = torch.log((s_k ** 2 * dnum).clamp(min=1e-30, max=1e30)) - 2 * torch.log(den.abs() + 1e-8)
    return z, log_dz


def _rqs_inverse_batched(z, widths, heights, derivatives, tail):
    cum_w = F.pad(torch.cumsum(widths, dim=-1), (1, 0), value=0.0) - tail
    cum_h = F.pad(torch.cumsum(heights, dim=-1), (1, 0), value=0.0) - tail

    bin_idx = (z.unsqueeze(-1) >= cum_h[..., :-1]).sum(dim=-1) - 1
    bin_idx = bin_idx.clamp(0, widths.shape[-1] - 1)

    idx = bin_idx.unsqueeze(-1)
    w_k = widths.gather(-1, idx).squeeze(-1)
    h_k = heights.gather(-1, idx).squeeze(-1)
    d_k = derivatives[..., :-1].gather(-1, idx).squeeze(-1)
    d_k1 = derivatives[..., 1:].gather(-1, idx).squeeze(-1)
    x_k = cum_w[..., :-1].gather(-1, idx).squeeze(-1)
    y_k = cum_h[..., :-1].gather(-1, idx).squeeze(-1)

    s_k = h_k / w_k
    zeta = z - y_k
    a = h_k * (s_k - d_k) + zeta * (d_k + d_k1 - 2 * s_k)
    b = h_k * d_k - zeta * (d_k + d_k1 - 2 * s_k)
    c = -s_k * zeta
    disc = (b ** 2 - 4 * a * c).clamp(min=0.0)
    xi = (2 * c / (-b - torch.sqrt(disc))).clamp(0.0, 1.0)
    return xi * w_k + x_k


class RQSCouplingBlock(nn.Module):
    def __init__(self, x_dim, context_dim, width, K=16, tail=6.0):
        super().__init__()
        self.x1_dim = x_dim // 2
        self.x2_dim = x_dim - self.x1_dim
        self.K = K
        self.tail = tail
        self.n_params_per_dim = 3 * K + 1
        self.subnet = make_subnet(self.x1_dim + context_dim, self.x2_dim * self.n_params_per_dim, width=width)

    def _params(self, x1, context):
        raw = self.subnet(torch.cat([x1, context], dim=-1))
        raw = raw.view(*raw.shape[:-1], self.x2_dim, self.n_params_per_dim)
        W, H, D = raw[..., :self.K], raw[..., self.K:2 * self.K], raw[..., 2 * self.K:]
        return F.softmax(W, dim=-1) * 2 * self.tail, F.softmax(H, dim=-1) * 2 * self.tail, F.softplus(D)

    def forward(self, x, context):
        x1, x2 = x[:, :self.x1_dim], x[:, self.x1_dim:]
        widths, heights, derivatives = self._params(x1, context)
        inside = (x2 >= -self.tail) & (x2 <= self.tail)
        x2_safe = torch.where(inside, x2, torch.zeros_like(x2))
        z2_in, ld_in = _rqs_forward_batched(x2_safe, widths, heights, derivatives, self.tail)
        z2 = torch.where(inside, z2_in, x2)
        log_det = torch.where(inside, ld_in, torch.zeros_like(ld_in)).sum(dim=-1)
        return torch.cat([x1, z2], dim=-1), log_det

    def inverse(self, z, context):
        z1, z2 = z[:, :self.x1_dim], z[:, self.x1_dim:]
        widths, heights, derivatives = self._params(z1, context)
        inside = ((z2 >= -self.tail) & (z2 <= self.tail)).float()
        x2_in = _rqs_inverse_batched(z2, widths, heights, derivatives, self.tail)
        return torch.cat([z1, inside * x2_in + (1.0 - inside) * z2], dim=-1)


class Permutation(nn.Module):
    def __init__(self, dim: int, seed: int):
        super().__init__()
        rng = np.random.RandomState(seed)
        perm = rng.permutation(dim).astype(np.int64)
        self.register_buffer("perm", torch.tensor(perm))
        self.register_buffer("inv", torch.tensor(np.argsort(perm).astype(np.int64)))

    def forward(self, x):
        return x[:, self.perm]

    def inverse(self, x):
        return x[:, self.inv]
