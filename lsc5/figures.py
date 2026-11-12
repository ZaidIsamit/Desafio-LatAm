"""Figuras del reporte (matplotlib, PNG). Paleta categórica y secuencial validadas (CVD-safe)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .data import K, O_LH, O_RH  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"  # slots categóricos 1-3 (validados all-pairs)
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
POSE_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]  # hombros, codos, muñecas (índices del subconjunto)


def _style(ax, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _fig(w, h):
    fig = plt.figure(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    return fig


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def pareto(points: list[dict], path: Path, final: str):
    """points: [{name, acc (0-100), gflops}] -> precisión vs GFLOPs (escala log)."""
    fig = _fig(7.2, 4.2); ax = fig.add_subplot(111); _style(ax, "both")
    for p in points:
        is_final = p["name"] == final
        ax.scatter(p["gflops"], p["acc"], s=110 if is_final else 60, color=S2 if is_final else S1,
                   edgecolor=SURFACE, linewidth=2, zorder=3)
        dx, dy, ha = p.get("label", (8, -3, "left"))
        ax.annotate(p["name"], (p["gflops"], p["acc"]), xytext=(dx, dy), ha=ha,
                    textcoords="offset points", fontsize=9, color=INK if is_final else INK2,
                    fontweight="bold" if is_final else "normal")
    ax.set_xscale("log")
    ax.set_xlabel("GFLOPs por muestra (escala log, menos es mejor)", color=INK2, fontsize=9)
    ax.set_ylabel("Accuracy, validación exigente (%)", color=INK2, fontsize=9)
    ax.set_title("Precisión vs. costo de inferencia por versión", loc="left", color=INK, fontsize=11, fontweight="bold")
    return _save(fig, path)


def confusion(cm: np.ndarray, labels, path: Path, title: str):
    fig = _fig(5.6, 4.6); ax = fig.add_subplot(111)
    ax.set_facecolor(SURFACE)
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap=SEQ, vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                    color="#ffffff" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right", fontsize=9, color=INK2)
    ax.set_yticks(range(len(labels)), labels, fontsize=9, color=INK2)
    ax.set_xlabel("Predicho", color=INK2, fontsize=9); ax.set_ylabel("Real", color=INK2, fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    return _save(fig, path)


def importance(imp: dict, signs, path: Path):
    """Mapa de calor: caída de recall (pp) por seña al desordenar cada parámetro fonológico."""
    params = list(imp.keys())
    cols = list(signs) + ["Todas"]
    M = np.array([[imp[p][c] for c in cols] for p in params])
    fig = _fig(8.6, 3.9); ax = fig.add_subplot(111); ax.set_facecolor(SURFACE)
    vmax = max(1.0, float(np.nanmax(M)))
    ax.imshow(np.clip(M, 0, None), cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if M[i, j] > 0.55 * vmax else INK)
    ax.set_xticks(range(len(cols)), cols, fontsize=9, color=INK2)
    ax.set_yticks(range(len(params)), params, fontsize=9, color=INK2)
    ax.axvline(len(signs) - 0.5, color=SURFACE, linewidth=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Caída de acierto (puntos %) al ocultar cada parámetro de la seña", loc="left",
                 color=INK, fontsize=11, fontweight="bold")
    return _save(fig, path)


ROB_TITLES = {"manos_perdidas": ("Manos no detectadas", "fracción de fotogramas", lambda v: f"{100*v:.0f}%"),
              "ruido": ("Ruido en los puntos", "desvío (% del ancho de imagen)", lambda v: f"{100*v:.1f}%"),
              "velocidad": ("Velocidad de ejecución", "factor (1 = original)", lambda v: f"×{v:g}"),
              "rotacion": ("Cámara inclinada", "grados", lambda v: f"{v:g}°")}


def robustness(rob: dict, path: Path):
    fig = _fig(10, 2.9)
    for k, (kind, vals) in enumerate(rob.items()):
        ax = fig.add_subplot(1, len(rob), k + 1); _style(ax)
        xs = [float(v) for v in vals]; ys = list(vals.values())
        ax.plot(range(len(xs)), ys, color=S1, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        title, xlabel, fmt = ROB_TITLES[kind]
        ax.set_xticks(range(len(xs)), [fmt(v) for v in xs], fontsize=8)
        ax.set_ylim(min(80, min(ys) - 3), 100.5)
        ax.set_title(title, loc="left", color=INK, fontsize=10, fontweight="bold")
        ax.set_xlabel(xlabel, color=INK2, fontsize=8)
        if k == 0:
            ax.set_ylabel("Accuracy LOSO (%)", color=INK2, fontsize=9)
        ax.annotate(f"{ys[-1]:.1f}%", (len(xs) - 1, ys[-1]), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    return _save(fig, path)


def _draw_skeleton(ax, P, M, t, title, ghost_left=False):
    """Dibuja pose superior y manos de un fotograma (sin rostro) + trayectoria de la muñeca dominante."""
    ax.set_facecolor(SURFACE)
    xy = P[t, :, :2]
    for a, b in POSE_EDGES:
        ax.plot(*zip(xy[a], xy[b]), color=MUTED, linewidth=2.5, solid_capstyle="round")
    ax.scatter(*xy[0], s=40, color=MUTED)  # nariz como referencia de la cabeza
    for h, (o, color) in enumerate(((O_LH, S3 if ghost_left else S2), (O_RH, S1))):
        if M[t, h] > 0:
            hand = P[t, o:o + 21, :2]
            for a, b in HAND_EDGES:
                ax.plot(*zip(hand[a], hand[b]), color=color, linewidth=1.6)
    rw = P[:, O_RH, :2][M[:, 1] > 0]
    if len(rw):
        ax.plot(rw[:, 0], rw[:, 1], color=S1, linewidth=1, alpha=0.45, linestyle="--")
    ax.set_xlim(-1.7, 1.7); ax.set_ylim(1.5, -2.3); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=INK, fontsize=9, fontweight="bold")


def canonicalization(raw_left, canon_left, ref_right, ghost_example, path: Path):
    """(P, M) de: firmante zurdo sin/con canonicalizar, firmante diestro, y un ejemplo de mano fantasma."""
    fig = _fig(11, 3.6)
    panels = [(raw_left, "Zurdo, original"), (canon_left, "Zurdo, canonicalizado (espejo)"),
              (ref_right, "Diestro, original"), (ghost_example, "Aumentación «mano fantasma»")]
    for k, (pm, title) in enumerate(panels):
        ax = fig.add_subplot(1, 4, k + 1)
        P, M = pm[:2]
        dom = 0 if (M[:, 0].sum() > M[:, 1].sum() and len(pm) == 2 and k == 0) else 1
        o = O_LH if dom == 0 else O_RH
        h_y = np.where(M[:, dom] > 0, P[:, o, 1], np.inf)
        t = int(np.argmin(h_y)) if np.isfinite(h_y).any() else len(P) // 2  # mano dominante en su punto más alto
        _draw_skeleton(ax, P, M, t, title, ghost_left=len(pm) > 2)
    fig.text(0.01, -0.02, "Azul: mano dominante (canónica)   Naranja: otra mano   Verde: mano fantasma estática   "
             "Línea discontinua: trayectoria de la muñeca dominante", color=INK2, fontsize=8)
    return _save(fig, path)


def face_finding(with_face: list, without_face: list, path: Path):
    """Accuracy (validación exigente) por semilla: misma red con y sin features del rostro."""
    fig = _fig(6.4, 3.4); ax = fig.add_subplot(111); _style(ax)
    x = np.arange(len(with_face)); w = 0.36
    ax.bar(x - w / 2 - 0.01, with_face, w, color=S1, label="Con rostro")
    ax.bar(x + w / 2 + 0.01, without_face, w, color=S2, label="Sin rostro")
    for i, (a, b) in enumerate(zip(with_face, without_face)):
        ax.text(i - w / 2, a + 0.08, f"{a:.1f}", ha="center", fontsize=8, color=INK2)
        ax.text(i + w / 2, b + 0.08, f"{b:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [f"Semilla {i}" for i in x], fontsize=9)
    lo = min(with_face + without_face)
    ax.set_ylim(max(90, lo - 1.5), 100.6)
    ax.set_ylabel("Accuracy, validación exigente (%)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Quitar el rostro mejora la generalización a personas nuevas", loc="left",
                 color=INK, fontsize=11, fontweight="bold")
    return _save(fig, path)
