# Análisis con modelos LOSO del modelo final (sólo datos de entrenamiento).
# Con RUN_ANALYSIS=False se muestran los resultados guardados por pruebas/experimentos/run_analysis.py;
# si no existen (por ejemplo, el notebook se ejecuta fuera del repositorio), se calculan (~4 min en CPU).
from IPython.display import Image, display as _show
RUN_ANALYSIS = False
AN = Path("pruebas") / "experimentos" / "analysis"
_faltan = not ((AN / "phonological_importance.json").exists() and (AN / "robustness.json").exists())
if _faltan and not RUN_ANALYSIS:
    print("No se encontraron los resultados guardados del análisis: se calculan ahora (~4 min en CPU).")
if RUN_ANALYSIS or _faltan:
    AN.mkdir(parents=True, exist_ok=True)
    fit_fold_models(Ps, Ms, y, signers, MEMBERS, AN / "folds")
    imp = phonological_importance(Ps, Ms, y, signers, AN / "folds")
    rob = robustness(S, y, signers, AN / "folds", metodo=CANON)
    (AN / "phonological_importance.json").write_text(json.dumps(imp, indent=1, ensure_ascii=False), encoding="utf-8")
    (AN / "robustness.json").write_text(json.dumps(rob, indent=1))
imp = json.loads((AN / "phonological_importance.json").read_text(encoding="utf-8"))
rob = json.loads((AN / "robustness.json").read_text())
print(pd.DataFrame(imp).T.round(1).to_string())
for f in ["parametros_lsc.png", "canonicalizacion.png"]:
    if (Path("documentos") / "figuras" / f).exists():
        _show(Image(filename=str(Path("documentos") / "figuras" / f)))
