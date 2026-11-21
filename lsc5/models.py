"""Arquitecturas temporales sobre features de landmarks."""
from __future__ import annotations

import torch
import torch.nn as nn

from .data import K, O_LH, O_RH
from .features import frame_features


class Standardize(nn.Module):
    """Normalización por feature con media/desvío estimados SOLO en el fold de entrenamiento."""

    def __init__(self, n: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("std", torch.ones(n))

    @torch.no_grad()
    def fit(self, X: torch.Tensor):
        X = X.reshape(-1, X.shape[-1])
        self.mean.copy_(X.mean(0))
        self.std.copy_(X.std(0).clamp_min(1e-2))

    def forward(self, x):
        return ((x - self.mean) / self.std).clamp(-8, 8)


def smooth_time(P: torch.Tensor, M: torch.Tensor, passes: int = 1) -> torch.Tensor:
    """Suavizado temporal [1, 2, 1] de los puntos (B, T, K, 3), sin mezclar fotogramas sin mano.

    Reduce el temblor (jitter) de MediaPipe sin parámetros entrenables; es parte del modelo, así que
    se aplica igual en entrenamiento, validación e inferencia.
    """
    w = torch.ones(P.shape[:3], dtype=P.dtype, device=P.device)
    w[:, :, O_LH:O_RH] = M[:, :, :1]
    w[:, :, O_RH:K] = M[:, :, 1:2]
    for _ in range(passes):
        pw = P * w[..., None]
        pad = lambda z: torch.cat([z[:, :1], z, z[:, -1:]], 1)  # noqa: E731
        a, ww = pad(pw), pad(w)
        num = a[:, :-2] + 2 * a[:, 1:-1] + a[:, 2:]
        den = ww[:, :-2] + 2 * ww[:, 1:-1] + ww[:, 2:]
        P = torch.where((w > 0)[..., None], num / den.clamp_min(1e-6)[..., None], P)
    return P


class Base(nn.Module):
    def __init__(self, n_in: int, groups=None, smooth: int = 0):
        super().__init__()
        self.groups = groups
        self.smooth = int(smooth or 0)
        self.norm = Standardize(n_in)

    def features(self, P, M):
        if self.smooth:
            P = smooth_time(P, M, self.smooth)
        return self.norm(frame_features(P, M, self.groups))

    def forward(self, P, M):
        return self.head(self.encode(self.features(P, M)))


class GRUNet(Base):
    def __init__(self, n_in: int, n_cls: int = 5, d: int = 192, h: int = 128, p: float = 0.3, groups=None,
                 layers: int = 2, bidir: bool = True, smooth: int = 0):
        super().__init__(n_in, groups, smooth)
        k = 2 if bidir else 1
        self.inp = nn.Sequential(nn.Dropout(0.1), nn.Linear(n_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(p))
        self.rnn = nn.GRU(d, h, num_layers=layers, batch_first=True, bidirectional=bidir,
                          dropout=p if layers > 1 else 0.0)
        self.att = nn.Linear(k * h, 1)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(2 * k * h, n_cls))

    def encode(self, x):
        z, _ = self.rnn(self.inp(x))
        w = torch.softmax(self.att(z), 1)
        return torch.cat([(w * z).sum(1), z.max(1).values], -1)


class ConvBlock(nn.Module):
    def __init__(self, d: int, k: int = 5, p: float = 0.2):
        super().__init__()
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.bn = nn.BatchNorm1d(d)
        self.pw = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
        self.ln = nn.LayerNorm(d)

    def forward(self, x):  # (B,T,d)
        y = self.bn(self.dw(x.transpose(1, 2))).transpose(1, 2)
        return x + self.pw(self.ln(y))


class ConvTransformer(Base):
    def __init__(self, n_in: int, n_cls: int = 5, d: int = 160, T: int = 40, p: float = 0.3, groups=None):
        super().__init__(n_in, groups)
        self.inp = nn.Sequential(nn.Dropout(0.1), nn.Linear(n_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(p))
        self.pos = nn.Parameter(torch.zeros(1, T, d))
        self.convs = nn.Sequential(ConvBlock(d, 5, p), ConvBlock(d, 5, p))
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, p, batch_first=True, norm_first=True, activation="gelu")
        self.tr = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(2 * d, n_cls))

    def encode(self, x):
        z = self.inp(x) + self.pos[:, : x.shape[1]]
        z = self.ln(self.tr(self.convs(z)))
        return torch.cat([z.mean(1), z.max(1).values], -1)


class TCNBlock(nn.Module):
    def __init__(self, d: int, k: int, dil: int, p: float):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, padding=dil * (k // 2), dilation=dil)
        self.bn = nn.BatchNorm1d(d)
        self.drop = nn.Dropout(p)

    def forward(self, x):  # (B,d,T)
        return x + self.drop(nn.functional.gelu(self.bn(self.conv(x))))


class TCN(Base):
    """Red convolucional temporal con dilataciones 1-2-4-8 (campo receptivo de toda la seña)."""

    def __init__(self, n_in: int, n_cls: int = 5, d: int = 96, p: float = 0.4, groups=None, **_):
        super().__init__(n_in, groups)
        self.inp = nn.Sequential(nn.Dropout(0.1), nn.Linear(n_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(p))
        self.blocks = nn.Sequential(*[TCNBlock(d, 5, dl, p) for dl in (1, 2, 4, 8)])
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(2 * d, n_cls))

    def encode(self, x):
        z = self.blocks(self.inp(x).transpose(1, 2))
        return torch.cat([z.mean(2), z.max(2).values], -1)


ARCHS = {"gru": GRUNet, "convtr": ConvTransformer, "tcn": TCN}
