from sklearn.metrics import confusion_matrix

# --- Ensamble final (versión 5): 1 BiGRU de 1 capa + 1 ExtraTrees compacto ------------------
GHOST = dict(epochs=40, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, d=96)
MEMBERS = [
    dict(name="gru_strong", kind="nn",
         cfg=dict(arch="gru", h=64, layers=1, mixup=0.4, warp=0.3, strength=1.5, **GHOST), seeds=[0], weight=1.0),
    dict(name="extratrees_small", kind="tab", tab="extratrees_small", groups=GROUPS + EXTRA_GROUPS, aug=4,
         seeds=[0], weight=1.0),
]
# experimentos LOSO guardados que corresponden exactamente a cada miembro
OOF_FILES = {"gru_strong": "gru_l1_s0", "extratrees_small": "et_small_s0"}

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
    """Probabilidades LOSO fuera de fold del miembro (promedio de semillas)."""
    if RUN_LOSO:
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
    return np.load(RESULTS / f"{OOF_FILES[mem['name']]}_oof.npy")


oofs = {m["name"]: member_oof(m) for m in MEMBERS}
ens = sum(m["weight"] * oofs[m["name"]] for m in MEMBERS) / sum(m["weight"] for m in MEMBERS)
print("\nLOSO (entrena con 2 firmantes, valida con el tercero):")
for name, p in {**oofs, "ENSAMBLE v5": ens}.items():
    accs = [(p.argmax(1) == y)[signers == s].mean() for s in ("M02", "M03", "M04")]
    print(f"  {name:14s} M02 {accs[0]:.4f}  M03 {accs[1]:.4f}  M04 {accs[2]:.4f}  | media {np.mean(accs):.4f}  "
          f"macro-F1 {f1_score(y, p.argmax(1), average='macro'):.4f}")
print("\nMatriz de confusión LOSO del ensamble (filas = real, columnas = predicho):")
print(pd.DataFrame(confusion_matrix(y, ens.argmax(1)), index=CLASS_NAMES, columns=CLASS_NAMES))
