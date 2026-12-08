def scenarios(X):
    """Biais additifs sur les seules mesures disponibles, avant transformation."""
    yield "Référence", X
    for name, steps in [("Glucose", [15, 30]), ("IMC", [3, 6])]:
        for step in steps:
            shifted = X.copy()
            shifted[name] += step
            yield f"{name} +{step}", shifted
