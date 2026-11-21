# Resultados guardados por pruebas/experimentos/robustez_variantes.py (LOSO, semilla 0, solo entrenamiento) y
# pruebas/experimentos/barrido_cronos.py (validación exigente, 3 semillas). Para recalcular:
#   python pruebas/experimentos/robustez_variantes.py v6 v7 ...     y     python pruebas/experimentos/barrido_cronos.py
ROB = Path("pruebas") / "experimentos" / "robustez" / "resultados.json"
BARRIDO = Path("pruebas") / "experimentos" / "barrido" / "tabla.json"
if ROB.exists():
    rob_v = json.loads(ROB.read_text(encoding="utf-8"))
    tabla_rob = pd.DataFrame(rob_v).round(2)
    display(tabla_rob) if "display" in globals() else print(tabla_rob.to_string())
if BARRIDO.exists():
    filas = json.loads(BARRIDO.read_text(encoding="utf-8"))["filas"]
    ex = pd.DataFrame(filas).set_index("variante")[["acc_media", "acc_peor", "acc_mejor", "gflops", "parametros"]]
    ex = ex[[("_ens" not in v) for v in ex.index]].sort_values("acc_media", ascending=False)
    print("\nValidación exigente (media sobre 3 semillas), una red por variante:")
    print((ex.assign(acc_media=100 * ex.acc_media, acc_peor=100 * ex.acc_peor, acc_mejor=100 * ex.acc_mejor)).round(4).to_string())
