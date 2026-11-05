from sklearn.metrics import confusion_matrix

# --- Ensamble final elegido por LOSO ---------------------------------------------
GHOST = dict(epochs=40, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, d=96)
MEMBERS = [
    dict(name="gru_ghost", kind="nn", cfg=dict(arch="gru", h=64, **GHOST), seeds=[0, 1, 2], weight=1.0),
    dict(name="gru_ghost_mixup", kind="nn", cfg=dict(arch="gru", h=64, mixup=0.4, **GHOST), seeds=[0, 1, 2], weight=1.0),
]
# El ConvTransformer con mano fantasma (LOSO 98,5 % con 3 semillas, inestable en M02) se evaluó
# como tercer miembro y se descartó: añadía errores y casos de baja confianza al ensamble.
# experimentos LOSO (semilla 0 y semillas 1-2) correspondientes a cada miembro
OOF_FILES = {"gru_ghost": [("gru_small_ghost", 1), ("gru_small_ghost_s12", 2)],
             "gru_ghost_mixup": [("gru_small_ghost_mix", 1)],
             "convtr_ghost": [("convtr_small_ghost", 1), ("convtr_small_ghost_s12", 2)]}
CANDIDATES = MEMBERS + [dict(name="convtr_ghost", weight=1.0)]  # candidato descartado, se muestra para comparar

# --- Bitácora de experimentos ---------------------------------------------------------
if RESULTS.exists():
    rows = []
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text())["results"]
        rows.append(dict(experimento=f.stem, **{k: r[k]["acc"] for k in ("M02", "M03", "M04")},
                         acc_media=r["mean"]["acc"], f1_media=r["mean"]["f1"], acc_min=r["mean"]["min_acc"]))
    log = pd.DataFrame(rows).sort_values("acc_media", ascending=False).reset_index(drop=True)
    display(log.round(4)) if "display" in globals() else print(log.round(4).to_string())


def member_oof(mem):
    """Probabilidades fuera de fold del miembro (promedio de semillas)."""
    if RUN_LOSO:
        oof, _ = loso(Ps, Ms, y, signers, nn_fit_predict(Ps, Ms, y, {**DEFAULT, **mem["cfg"]}, mem["seeds"]))
        return oof
    tot, n = 0, 0
    for name, k in OOF_FILES[mem["name"]]:
        tot = tot + np.load(RESULTS / f"{name}_oof.npy") * k; n += k
    return tot / n


oofs = {m["name"]: member_oof(m) for m in (MEMBERS if RUN_LOSO else CANDIDATES)}
ens = sum(m["weight"] * oofs[m["name"]] for m in MEMBERS) / sum(m["weight"] for m in MEMBERS)
if "convtr_ghost" in oofs:
    oofs["ENSAMBLE+convtr"] = (sum(oofs[m["name"]] for m in MEMBERS) + oofs["convtr_ghost"]) / (len(MEMBERS) + 1)
for name, p in {**oofs, "ENSAMBLE": ens}.items():
    accs = [(p.argmax(1) == y)[signers == s].mean() for s in ("M02", "M03", "M04")]
    print(f"{name:14s} M02 {accs[0]:.4f}  M03 {accs[1]:.4f}  M04 {accs[2]:.4f}  | media {np.mean(accs):.4f}  "
          f"macro-F1 {f1_score(y, p.argmax(1), average='macro'):.4f}")
print("\nMatriz de confusión LOSO del ensamble (filas = real, columnas = predicho):")
print(pd.DataFrame(confusion_matrix(y, ens.argmax(1)), index=CLASS_NAMES, columns=CLASS_NAMES))
