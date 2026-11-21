import collections
import pandas as pd

S = list_train(TRAIN_DIR)
y = np.array([s.label for s in S])
signers = np.array([s.signer for s in S])
print(f"{len(S)} muestras de entrenamiento; firmantes: {sorted(set(signers.tolist()))}")
print(pd.crosstab(pd.Series([CLASSES[i] for i in y], name="seña"), pd.Series(signers, name="firmante")))

lens, rows = [], []
for s in S:
    x = np.load(s.path, allow_pickle=False)
    assert x.ndim == 2 and x.shape[1] == 1662 and np.isfinite(x).all()
    lens.append(len(x))
    rows.append(dict(firmante=s.signer, seña=CLASSES[s.label],
                     mano_izq=(np.abs(x[:, LH_SL]).sum(1) > 0).mean(),
                     mano_der=(np.abs(x[:, RH_SL]).sum(1) > 0).mean()))
lens = np.array(lens)
print(f"\nFotogramas por video: min {lens.min()}, mediana {np.median(lens):.0f}, max {lens.max()} (24 fps, 1920x1080)")
print("Sin NaN/inf; forma (n_fotogramas, 1662) en todos los archivos.")
print("\nFracción de fotogramas con cada mano detectada (MediaPipe):")
print(pd.DataFrame(rows).groupby(["firmante", "seña"]).mean().round(2).unstack(0))

# Verificación de la canonicalización: M02 firma con la izquierda, M03/M04 con la derecha.
# v7 decide la mano dominante con el recorrido del CENTROIDE de cada mano (v6 usaba la muñeca).
CANON = "centroide"
truth = signers == "M02"
for metodo in ("muneca", "centroide"):
    _, _, mir_m = load_all(S, metodo=metodo)
    print(f"\nCanonicalización '{metodo}': lateralidad correcta en {(mir_m == truth).sum()}/{len(S)} muestras; "
          "errores por seña:", dict(collections.Counter(CLASSES[i] for i in y[mir_m != truth])))
Ps, Ms, mirrored = load_all(S, metodo=CANON)
