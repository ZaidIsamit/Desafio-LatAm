HARD = Path("pruebas") / "experimentos" / "hard"
HARD_SIGNERS = ["M02", "M03", "M04"]


def _load(part):
    """'nombre' = promedio de sus semillas; 'nombre@0' = sólo la semilla 0."""
    name, _, seed = part.partition("@")
    files = [HARD / f"{name}_s{seed}.npz"] if seed else sorted(HARD.glob(f"{name}_s*.npz"))
    return np.mean([np.load(f)["notta"] for f in files], 0)


def hard_eval(expr):
    """expr = 'a+b+...': promedio de los modelos."""
    pr = np.mean([_load(p) for p in expr.split("+")], 0)
    accs, low = [], 0
    for k, s in enumerate(HARD_SIGNERS):
        va = signers != s
        p = pr[k, va]
        accs.append((p.argmax(1) == y[va]).mean())
        srt = np.sort(p, 1); low += int((srt[:, -1] - srt[:, -2] < 0.3).sum())
    return dict(**{f"train={s}": a for s, a in zip(HARD_SIGNERS, accs)}, media=np.mean(accs), dudosos=low)


if HARD.exists():
    candidatos = {
        "ExtraTrees": "et_f01",
        "GRU mano fantasma (v1, miembro 1)": "gru_ghost",
        "GRU + mixup (v1, miembro 2)": "gru_ghost_mix",
        "GRU + deformación temporal": "gru_ghost_warp",
        "GRU + mixup + deformación temporal": "gru_ghost_mix_warp",
        "ENSAMBLE v1 (GRU + GRU-mixup)": "gru_ghost+gru_ghost_mix",
        "GRU-mixup + ExtraTrees": "gru_ghost_mix+et_f01",
        "ENSAMBLE v2 (GRU mixup+warp + ExtraTrees)": "gru_ghost_mix_warp+et_f01",
        "ENSAMBLE v3 (3 GRU fuertes + 3 ExtraTrees aumentados)": "gru_mw_strong+et_angles_aug4",
        "ENSAMBLE v4 (1 GRU 2 capas + 1 ExtraTrees compacto)": "gru_mw_strong@0+et_small_aug4@0",
        "ENSAMBLE v5 (1 GRU 1 capa + 1 ExtraTrees compacto)": "gru_l1@0+et_small_aug4@0",
        "GRU 1 capa con rostro (ensamble de 3 semillas)": "gru_l1",
        "v6: GRU 1 capa SIN rostro (semilla 0, entorno de desarrollo)": "gru_l1_noface@0",
        "v6 reentrenada con las versiones de Cronos (semilla 0)": "noface_v6@0",
        "MODELO v7 FINAL: v6 + mano dominante por centroide (semilla 0)": "noface_v7@0",
    }
    tabla = pd.DataFrame({k: hard_eval(v) for k, v in candidatos.items()}).T
    display(tabla.round(4)) if "display" in globals() else print(tabla.round(4).to_string())

    # Selección por eficiencia: media sobre las 9 combinaciones de semillas (red x árboles)
    from itertools import product
    MFLOPS = {"gru_mw_strong": 16.2, "gru_l1": 10.2, "gru_uni": 9.7, "gru_l1_T30": 7.9}  # + ExtraTrees
    filas = {}
    for g, mf in MFLOPS.items():
        accs = [hard_eval(f"{g}@{a}+et_small_aug4@{b}")["media"] for a, b in product(range(3), range(3))]
        filas[g] = dict(media=np.mean(accs), minimo=np.min(accs), MFLOPs_por_muestra=mf)
    print("\nRed (+ ExtraTrees compacto), media y mínimo sobre semillas:")
    print(pd.DataFrame(filas).T.round(4).to_string())

    # Hallazgo de la v6: la misma red sin features del rostro, sola (media y por semilla)
    for g in ("gru_l1", "gru_l1_noface", "noface_v6", "noface_v7"):
        accs = [hard_eval(f"{g}@{i}")["media"] for i in range(3)]
        print(f"{g:15s} sola: media {np.mean(accs):.4f}  por semilla {np.round(accs, 4)}")
    if Path("documentos/figuras/rostro.png").exists():
        from IPython.display import Image, display as _show
        _show(Image(filename="documentos/figuras/rostro.png"))
