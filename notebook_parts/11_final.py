t0 = time.time()
weights_ready = (MODELS / "members.json").exists() and all(
    (MODELS / f"{m['name']}_s{sd}.{'pt' if m['kind'] == 'nn' else 'pkl'}").exists()
    for m in MEMBERS for sd in m["seeds"])
if RETRAIN or not weights_ready:
    print("Entrenando ensamble final con", len(S), "muestras...")
    fit_members(Ps, Ms, y, MEMBERS, MODELS, reuse=False, track_energy=True)
else:
    print("Usando pesos guardados en", MODELS)

TEMPLATE = TEST_DIR / "submission_template.csv"
test_probs, test_mirrored = predict_test(TEST_DIR, TEMPLATE, MODELS)
np.save(OUT / "test_probs.npy", test_probs)
write_submission(TEST_DIR, TEMPLATE, test_probs, OUT / "submission.csv")
print(f"Listo en {time.time() - t0:.0f}s ->", (OUT / "submission.csv").as_posix())
print(pd.read_csv(OUT / "submission.csv").head())
