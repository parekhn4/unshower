"""Token conditioner: a Particle-Transformer-style encoder of the reco event.

Design follows Pratik's cplr ParT backbone (models/featurize.py, models/part.py; Qu, Li, Qian, arXiv:2202.03772):
- tokens are raw 4-vectors (px, py, pz, E) with an integer type; all features are computed inside the network;
- every event is rotated so the diphoton token sits at phi = 0, so the features are exactly invariant under rotations
  about the beam;
- pairwise features (Delta y, sin/cos Delta phi, ln Delta R, ln kT, ln z, ln m_ij^2) give one additive attention bias
  per head; the signed sin(Delta phi) and sin(phi) are the P-odd inputs that let the conditioner see the CP-odd
  structure;
- a learned class token attends to the encoded set and gives the event embedding.
P-odd features (sin phi, sin Delta phi) and the antisymmetric Delta y are only scaled, never shifted, so the scaled
features of the mirrored event P x (py -> -py) are the mirror of those of x.
"""
import math

import torch
import torch.nn as nn

TYPES = {"pad": 0, "photon": 8, "jet": 9, "diphoton": 12}
N_TYPES = 16
N_TOK = 6
N_PAIR = 7
EPS = 1e-8
NEG = -1e9


def _pt(p):
    return torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + EPS)


def _rap(p):
    e, pz = p[..., 3], p[..., 2]
    return 0.5 * torch.log(((e + pz).clamp(min=EPS)) / ((e - pz).clamp(min=EPS)))


def _m2(p):
    return p[..., 3] ** 2 - (p[..., :3] ** 2).sum(-1)


def rotate_to_diphoton(p4, types):
    """Rotate each event about the beam so the diphoton token has phi = 0."""
    ref = (types == TYPES["diphoton"]).float()
    idx = ref.argmax(1)
    pr = p4[torch.arange(p4.shape[0], device=p4.device), idx]
    phi = torch.atan2(pr[:, 1], pr[:, 0])
    c, s = torch.cos(-phi)[:, None], torch.sin(-phi)[:, None]
    px, py = p4[..., 0], p4[..., 1]
    return torch.stack([c * px - s * py, s * px + c * py, p4[..., 2], p4[..., 3]], -1)


def mirror(p4):
    """Parity mirror P: py -> -py (phi -> -phi)."""
    return p4 * p4.new_tensor([1.0, -1.0, 1.0, 1.0])


def token_features(p4, mask):
    pt = _pt(p4)
    phi = torch.atan2(p4[..., 1], p4[..., 0])
    m = torch.sqrt(_m2(p4).clamp(min=0.0))
    f = torch.stack([torch.log1p(pt), _rap(p4), torch.sin(phi), torch.cos(phi), torch.log1p(p4[..., 3].clamp(min=0.0)),
                     torch.log1p(m)], -1)
    return f * mask[..., None].float()


def pair_features(p4, mask):
    pt, y = _pt(p4), _rap(p4)
    phi = torch.atan2(p4[..., 1], p4[..., 0])
    dy = y[:, :, None] - y[:, None, :]
    dphi = phi[:, :, None] - phi[:, None, :]
    sdp, cdp = torch.sin(dphi), torch.cos(dphi)
    dr = torch.sqrt(dy ** 2 + torch.atan2(sdp, cdp) ** 2 + EPS)
    ptmin = torch.minimum(pt[:, :, None], pt[:, None, :])
    lnkt = torch.log((ptmin * dr).clamp(min=EPS))
    lnz = torch.log((ptmin / (pt[:, :, None] + pt[:, None, :])).clamp(min=EPS))
    lnm2 = torch.log1p(_m2(p4[:, :, None, :] + p4[:, None, :, :]).clamp(min=0.0))
    pm = (mask[:, :, None] & mask[:, None, :]).float()
    return torch.stack([dy, sdp, cdp, torch.log(dr), lnkt, lnz, lnm2], -1) * pm[..., None]


class Scaler(nn.Module):
    TOK_ODD = (1, 2)      # rapidity (sign under the beam swap, kept centred) and sin phi: scaled only
    PAIR_ODD = (0, 1)     # Delta y, sin Delta phi: antisymmetric, scaled only

    def __init__(self):
        super().__init__()
        for n, k in (("tok", N_TOK), ("pair", N_PAIR)):
            self.register_buffer(f"{n}_mu", torch.zeros(k))
            self.register_buffer(f"{n}_sd", torch.ones(k))

    @torch.no_grad()
    def fit(self, p4, types, mask):
        p4 = rotate_to_diphoton(p4, types)
        tf = token_features(p4, mask)[mask]
        self.tok_mu.copy_(tf.mean(0)); self.tok_sd.copy_(tf.std(0).clamp(min=1e-3))
        pm = mask[:, :, None] & mask[:, None, :]
        pf = pair_features(p4, mask)[pm]
        self.pair_mu.copy_(pf.mean(0)); self.pair_sd.copy_(pf.std(0).clamp(min=1e-3))
        for k in self.TOK_ODD:
            self.tok_mu[k] = 0.0
        for k in self.PAIR_ODD:
            self.pair_mu[k] = 0.0

    def forward(self, p4, types, mask):
        p4 = rotate_to_diphoton(p4, types)
        m = mask[..., None].float()
        tf = (token_features(p4, mask) - self.tok_mu) / self.tok_sd * m
        pm = (mask[:, :, None] & mask[:, None, :])[..., None].float()
        pf = (pair_features(p4, mask) - self.pair_mu) / self.pair_sd * pm
        return tf, pf


class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, xq, xkv, key_mask, bias=None):
        B, Tq, D = xq.shape
        Tk = xkv.shape[1]
        q = self.q(xq).view(B, Tq, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(xkv).view(B, Tk, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        att = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        if bias is not None:
            att = att + bias
        att = att.masked_fill(~key_mask[:, None, None, :], NEG)
        out = (self.drop(torch.softmax(att, -1)) @ v).transpose(1, 2).reshape(B, Tq, D)
        return self.o(out)


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attention(d, heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_mask, bias=None, kv=None):
        h = self.n1(x)
        hk = h if kv is None else self.n1(kv)
        x = x + self.drop(self.att(h, hk, key_mask, bias))
        return x + self.drop(self.ffn(self.n2(x)))


class TokenEncoder(nn.Module):
    """(p4, types, mask) -> event embedding of size d_model."""

    def __init__(self, d_model=128, heads=8, n_blocks=4, n_cls_blocks=2, pair_hidden=64, dropout=0.0):
        super().__init__()
        self.scaler = Scaler()
        self.d = d_model
        self.tok = nn.Sequential(nn.Linear(N_TOK, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.type_emb = nn.Embedding(N_TYPES, d_model)
        self.pair = nn.Sequential(nn.Linear(N_PAIR, pair_hidden), nn.GELU(), nn.Linear(pair_hidden, pair_hidden), nn.GELU(),
                                  nn.Linear(pair_hidden, heads))
        self.blocks = nn.ModuleList([Block(d_model, heads, dropout) for _ in range(n_blocks)])
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.cls_blocks = nn.ModuleList([Block(d_model, heads, dropout) for _ in range(n_cls_blocks)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, p4, types, mask):
        tf, pf = self.scaler(p4, types, mask)
        x = (self.tok(tf) + self.type_emb(types.long())) * mask[..., None].float()
        bias = self.pair(pf).permute(0, 3, 1, 2)
        for b in self.blocks:
            x = b(x, mask, bias)
        c = self.cls.expand(x.shape[0], -1, -1)
        km = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        for b in self.cls_blocks:
            c = b(c, km, kv=torch.cat([c, x], 1))
        return self.norm(c[:, 0])
