"""Features por fotograma y aumentaciones geométricas en el espacio de landmarks."""
from __future__ import annotations

import math

import numpy as np
import torch

from .data import (FACE_MID, FACE_PAIRS, I_CHIN, I_FOREHEAD, I_MOUTH, I_NOSE, K, MIRROR_PERM,
                   O_FACE, O_LH, O_RH, N_POSE, resample)

FACE_NOSE = O_FACE + FACE_MID.index(1)
FACE_EYE_L = O_FACE + len(FACE_MID) + [a for a, _ in FACE_PAIRS].index(33)
FACE_EYE_R = O_FACE + len(FACE_MID) + len(FACE_PAIRS) + [b for _, b in FACE_PAIRS].index(263)
FINGERTIPS = [4, 8, 12, 16, 20]
FACE_REFS = [I_NOSE, I_MOUTH, I_CHIN, I_FOREHEAD]


GROUPS = ["pose", "face_abs", "face_local", "lh_pos", "lh_shape", "rh_pos", "rh_shape",
          "lh_dist", "rh_dist", "vel", "mask"]
# grupos opcionales (no incluidos por defecto, para no alterar modelos ya entrenados)
EXTRA_GROUPS = ["lh_angles", "rh_angles"]
FINGER_CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def hand_angles(hand: torch.Tensor) -> torch.Tensor:
    """hand (B,T,21,3) -> (B,T,22): flexión de cada articulación (coseno entre huesos
    consecutivos, 15), apertura entre dedos vecinos (4) y normal de la palma (3)."""
    out = []
    for ch in FINGER_CHAINS:
        bones = _unit(hand[:, :, ch[1:]] - hand[:, :, ch[:-1]])            # (B,T,4,3)
        out.append((bones[:, :, 1:] * bones[:, :, :-1]).sum(-1))            # (B,T,3)
    dirs = _unit(hand[:, :, [4, 8, 12, 16, 20]] - hand[:, :, [2, 5, 9, 13, 17]])
    out.append((dirs[:, :, 1:] * dirs[:, :, :-1]).sum(-1))                  # (B,T,4)
    normal = _unit(torch.cross(hand[:, :, 5] - hand[:, :, 0], hand[:, :, 17] - hand[:, :, 0], dim=-1))
    out.append(normal)
    return torch.cat(out, -1)


def feature_groups(P: torch.Tensor, M: torch.Tensor) -> dict:
    """P (B,T,K,3), M (B,T,2) -> {grupo: (B,T,f)}."""
    B, T = P.shape[:2]
    xy = P[..., :2]
    G = {}
    # 1) pose superior y rostro en el marco corporal (posición absoluta)
    G["pose"] = xy[:, :, :N_POSE].reshape(B, T, -1)
    G["face_abs"] = xy[:, :, O_FACE:O_LH].reshape(B, T, -1)
    # 2) rostro local (expresión facial): relativo a la nariz y escalado por distancia entre ojos
    face = xy[:, :, O_FACE:O_LH]
    eye = (xy[:, :, FACE_EYE_L] - xy[:, :, FACE_EYE_R]).norm(dim=-1, keepdim=True).clamp_min(1e-3)
    G["face_local"] = ((face - xy[:, :, FACE_NOSE:FACE_NOSE + 1]) / eye[..., None]).reshape(B, T, -1)
    hands_xy = []
    for h, (a, b) in enumerate(((O_LH, O_RH), (O_RH, K))):
        side = "lh" if h == 0 else "rh"
        m = M[:, :, h:h + 1]
        hand = P[:, :, a:b]
        # 3) posición global de la mano
        hands_xy.append(hand[..., :2])
        G[f"{side}_pos"] = hand[..., :2].reshape(B, T, -1)
        # 4) forma de la mano: relativa a la muñeca y normalizada por tamaño de palma
        rel = hand - hand[:, :, :1]
        size = rel[:, :, 9].norm(dim=-1, keepdim=True).clamp_min(1e-3)
        G[f"{side}_shape"] = (rel / size[..., None]).reshape(B, T, -1) * m
        # 5) distancias punta de dedos / muñeca -> referencias faciales
        pts = hand[:, :, [0] + FINGERTIPS, :2]
        refs = xy[:, :, FACE_REFS]
        d = (pts[:, :, :, None] - refs[:, :, None]).norm(dim=-1)  # (B,T,6,4)
        G[f"{side}_dist"] = d.reshape(B, T, -1) * m
        # 5b) ángulos de los dedos y orientación de la palma (opcional)
        G[f"{side}_angles"] = hand_angles(hand) * m
    # 6) velocidades de pose y manos
    g = torch.cat([xy[:, :, :N_POSE]] + hands_xy, 2)
    v = torch.zeros_like(g)
    v[:, 1:] = g[:, 1:] - g[:, :-1]
    hv = torch.cat([torch.ones_like(M[:, :, :1]).expand(B, T, N_POSE),
                    M[:, :, :1].expand(B, T, 21), M[:, :, 1:].expand(B, T, 21)], 2)
    hv = hv * torch.cat([hv[:, :1], hv[:, :-1]], 1)
    G["vel"] = (v * hv[..., None]).reshape(B, T, -1) * 4.0
    G["mask"] = M
    return G


def frame_features(P: torch.Tensor, M: torch.Tensor, groups=None) -> torch.Tensor:
    """P (B,T,K,3), M (B,T,2) -> (B,T,F) concatenando los grupos elegidos (todos por defecto)."""
    G = feature_groups(P, M)
    return torch.cat([G[g] for g in (groups or GROUPS)], -1)


def n_features(groups=None) -> int:
    return frame_features(torch.zeros(1, 2, K, 3), torch.ones(1, 2, 2), groups).shape[-1]


# --------------------------------------------------------------------------------
# Aumentaciones (sólo entrenamiento)
# --------------------------------------------------------------------------------
def _rot(theta: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)  # (B,2,2)


def augment(P: torch.Tensor, M: torch.Tensor, p_mirror=0.0, strength: float = 1.0, p_ghost: float = 0.0,
            noise: float = 0.008, p_drop: float = 0.15, drop_frac: float = 0.25):
    """Aumentaciones espaciales en el marco corporal. P (B,T,K,3), M (B,T,2).

    p_mirror: probabilidad de espejo, escalar o tensor (B,) por muestra.
    """
    B, T = P.shape[:2]
    P, M = P.clone(), M.clone()
    dev = P.device
    # espejo: con canonicalización se aplica sólo a señas bimanuales (ver train.py)
    p_mirror = torch.as_tensor(p_mirror, dtype=torch.float32, device=dev).expand(B)
    if (p_mirror > 0).any():
        flip = torch.rand(B, device=dev) < p_mirror
        if flip.any():
            Q = P[flip][:, :, torch.as_tensor(MIRROR_PERM, device=dev)]
            Q[..., 0] *= -1
            P[flip] = Q
            M[flip] = M[flip].flip(-1)
    # rotación, escala anisotrópica y traslación global
    th = (torch.rand(B, device=dev) * 2 - 1) * math.radians(12) * strength
    sc = 1 + (torch.rand(B, 1, device=dev) * 2 - 1) * 0.15 * strength
    asp = 1 + (torch.rand(B, 1, device=dev) * 2 - 1) * 0.10 * strength
    S = torch.diag_embed(torch.cat([sc * asp, sc], 1))
    A = _rot(th) @ S
    sh = torch.randn(B, 1, 1, 2, device=dev) * 0.06 * strength
    xy = torch.einsum("bij,btkj->btki", A, P[..., :2]) + sh
    P = torch.cat([xy, P[..., 2:] * sc[:, None, None]], -1)
    # perturbación local de cada mano alrededor de la muñeca
    for h, (a, b) in enumerate(((O_LH, O_RH), (O_RH, K))):
        th_h = (torch.rand(B, device=dev) * 2 - 1) * math.radians(10) * strength
        sc_h = 1 + (torch.rand(B, 1, 1, device=dev) * 2 - 1) * 0.1 * strength
        hand = P[:, :, a:b, :2]
        wr = hand[:, :, :1]
        hand = torch.einsum("bij,btkj->btki", _rot(th_h), hand - wr) * sc_h[:, None] + wr
        P[:, :, a:b, :2] = hand * M[:, :, h, None, None]
    # mano fantasma: mano no dominante estática (en reposo) que no aporta información
    if p_ghost > 0:
        absent = M[:, :, 0].mean(1) < 0.3
        ghost = absent & (torch.rand(B, device=dev) < p_ghost) & (M[:, :, 1].sum(1) > 0)
        for i in torch.nonzero(ghost).flatten().tolist():
            ts = torch.nonzero(M[i, :, 1] > 0).flatten()
            t = int(ts[torch.randint(0, len(ts), (1,))])
            shape = P[i, t, O_RH:K] - P[i, t, O_RH]
            shape[:, 0] *= -1
            pos = torch.tensor([float(torch.empty(1).uniform_(-0.9, 0.9)),
                                float(torch.empty(1).uniform_(0.3, 1.3)), 0.0], device=dev)
            L = int(torch.randint(T // 2, T + 1, (1,)))
            s = int(torch.randint(0, T - L + 1, (1,)))
            P[i, s:s + L, O_LH:O_RH] = shape + pos + torch.randn(L, 1, 3, device=dev) * 0.02
            M[i, s:s + L, 0] = 1
    # ruido
    P = P + torch.randn_like(P) * noise * strength  # unidades: ancho de hombros
    # pérdida aleatoria de detección de una mano en un tramo
    # (p_drop: probabilidad por muestra; drop_frac: largo máximo del tramo, en fracción de T)
    drop = torch.rand(B, device=dev) < p_drop * strength
    for i in torch.nonzero(drop).flatten().tolist():
        h = int(torch.randint(0, 2, (1,)))
        L = int(torch.randint(1, max(2, int(T * drop_frac)), (1,)))
        s = int(torch.randint(0, T - L + 1, (1,)))
        M[i, s:s + L, h] = 0
        a, b = (O_LH, O_RH) if h == 0 else (O_RH, K)
        P[i, s:s + L, a:b] = 0
    return P, M


class SeqDataset(torch.utils.data.Dataset):
    """Remuestrea cada secuencia a T fotogramas; en entrenamiento recorta extremos al azar."""

    def __init__(self, Ps, Ms, labels, T: int = 40, train: bool = False, crop: float = 0.12, warp: float = 0.0):
        self.Ps, self.Ms, self.y = Ps, Ms, np.asarray(labels)
        self.T, self.train, self.crop, self.warp = T, train, crop, warp

    def __len__(self):
        return len(self.Ps)

    def __getitem__(self, i):
        if self.train:
            s = np.random.uniform(0, self.crop)
            e = 1 - np.random.uniform(0, self.crop)
        else:
            s, e = 0.0, 1.0
        g = float(np.exp(np.random.uniform(-self.warp, self.warp))) if (self.train and self.warp > 0) else 1.0
        P, M = resample(self.Ps[i], self.Ms[i], self.T, s, e, g)
        return torch.from_numpy(P), torch.from_numpy(M), int(self.y[i])


def stack_fixed(Ps, Ms, T: int = 40, start: float = 0.0, end: float = 1.0):
    out = [resample(P, M, T, start, end) for P, M in zip(Ps, Ms)]
    return (torch.from_numpy(np.stack([o[0] for o in out])),
            torch.from_numpy(np.stack([o[1] for o in out])))
