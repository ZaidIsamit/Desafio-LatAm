eff_file = MODELS / "efficiency.json"
if RETRAIN or not eff_file.exists():
    eff = efficiency_report(MODELS, S[::11][:100])  # medido con muestras de ENTRENAMIENTO
    eff_file.write_text(json.dumps(eff, indent=1, default=float))
eff = json.loads(eff_file.read_text())
print(f"GFLOPs por muestra (batch 1, con preprocesamiento): {eff['gflops_per_sample']:.4f}")
print(f"Parámetros: red {eff['nn_params']:,} + árboles {eff['tree_params']:,} = {eff['total_params']:,}")
print(f"Latencia por muestra (CPU, 1 hilo, desde el .npy): {eff['latency_ms_batch1_cpu_1thread']:.1f} ms")
energy_file = MODELS / "energy.json"
if energy_file.exists():
    en = json.loads(energy_file.read_text())
    where = f"{en['duration_s']:.0f} s · CPU {en.get('cpu_model') or en.get('cpu')} · {en.get('threads', '?')} hilos · host {en.get('host', '?')}"
    if en.get("energy_kwh") is not None:
        print(f"Energía de entrenamiento (CodeCarbon, modo {en.get('tracking_mode') or 'machine'}): "
              f"{en['energy_kwh']:.5f} kWh · {1000 * en['emissions_kg']:.2f} g CO2eq · {where}")
    elif en.get("energy_kwh_estimado") is not None:
        print(f"Energía de entrenamiento ESTIMADA (sin CodeCarbon): {en['energy_kwh_estimado']:.5f} kWh "
              f"[{en['estimacion']}] · {where}")
    else:
        print(f"Energía no medida (CodeCarbon no disponible) · {where}")
