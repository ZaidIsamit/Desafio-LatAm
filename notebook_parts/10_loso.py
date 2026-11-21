from sklearn.metrics import confusion_matrix

# --- Modelo final (versión 7): UNA BiGRU de 1 capa sin features del rostro ------------------
# Idéntica a la v6; solo cambia la canonicalización de la mano dominante (centroide de la mano).
GHOST = dict(epochs=40, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, d=96)
NO_FACE = ["pose", "lh_pos", "lh_shape", "rh_pos", "rh_shape", "lh_dist", "rh_dist", "vel"]
MEMBERS = [
    dict(name="gru_noface_v7", kind="nn",
         cfg=dict(arch="gru", h=64, layers=1, mixup=0.4, warp=0.3, strength=1.5, groups=NO_FACE, **GHOST,
                  canon=CANON),
         seeds=[0], weight=1.0),
]
# experimento LOSO guardado que corresponde exactamente al modelo final
OOF_FILES = {"gru_noface_v7": "gru_v7_s0"}

# --- Bitácora de experimentos LOSO ----------------------------------------------------
if RESULTS.exists():
    rows = []
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text())["results"]
        rows.append(dict(experimento=f.stem, **{k: r[k]["acc"] for k in ("M02", "M03", "M04")},
                         acc_media=r["mean"]["acc"], f1_media=r["mean"]["f1"], acc_min=r["mean"]["min_acc"]))
    log = pd.DataFrame(rows).sort_values("acc_media", ascending=False).reset_index(drop=True)
    display(log.round(4)) if "display" in globals() else print(log.round(4).to_string())


def member_oof(mem):
    """Probabilidades LOSO fuera de fold del miembro (promedio de semillas).

    Usa el resultado guardado si existe; si no (por ejemplo, el notebook se ejecuta fuera del
    repositorio), lo calcula: entrena los 3 modelos LOSO (~3-4 min en CPU).
    """
    guardado = RESULTS / f"{OOF_FILES[mem['name']]}_oof.npy"
    if not RUN_LOSO and not guardado.exists():
        print(f"No se encontró {guardado}: se calcula la validación LOSO ahora (~3-4 min en CPU).")
    if RUN_LOSO or not guardado.exists():
        if mem["kind"] == "nn":
            fp = nn_fit_predict(Ps, Ms, y, {**DEFAULT, **mem["cfg"]}, mem["seeds"])
        else:
            X = summarize(Ps, Ms, groups=mem.get("groups"))

            def fp(tr, va):
                out = 0
                for sd in mem["seeds"]:
                    Xt, yt = summarize_augmented([Ps[i] for i in tr], [Ms[i] for i in tr], y[tr],
                                                 mem.get("groups"), mem.get("aug", 0), seed=sd)
                    out = out + make_tabular(mem["tab"], seed=sd).fit(Xt, yt).predict_proba(X[va])
                return out / len(mem["seeds"])
        return loso(Ps, Ms, y, signers, fp, verbose=False)[0]
    return np.load(guardado)


oofs = {m["name"]: member_oof(m) for m in MEMBERS}
ens = sum(m["weight"] * oofs[m["name"]] for m in MEMBERS) / sum(m["weight"] for m in MEMBERS)
print("\nLOSO (entrena con 2 firmantes, valida con el tercero):")
for name, p in {**oofs, "MODELO v7": ens}.items():
    accs = [(p.argmax(1) == y)[signers == s].mean() for s in ("M02", "M03", "M04")]
    print(f"  {name:14s} M02 {accs[0]:.4f}  M03 {accs[1]:.4f}  M04 {accs[2]:.4f}  | media {np.mean(accs):.4f}  "
          f"macro-F1 {f1_score(y, p.argmax(1), average='macro'):.4f}")
print("\nMatriz de confusión LOSO del modelo final (filas = real, columnas = predicho):")
print(pd.DataFrame(confusion_matrix(y, ens.argmax(1)), index=CLASS_NAMES, columns=CLASS_NAMES))
