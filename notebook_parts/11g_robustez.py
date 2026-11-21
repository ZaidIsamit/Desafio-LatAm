for kind, vals in rob.items():
    print(f"{kind:15s}", "  ".join(f"{k}: {v:.2f}%" for k, v in vals.items()))
for f in ["robustez.png", "confusion_loso.png", "pareto.png"]:
    if (Path("documentos") / "figuras" / f).exists():
        _show(Image(filename=str(Path("documentos") / "figuras" / f)))
