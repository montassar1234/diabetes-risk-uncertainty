"""Entrée publique du projet, indépendante du répertoire courant."""
import argparse
import os

# Dans ce processus uniquement. Un moteur NumPy suffit sur un poste sans compilateur.
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"


def run(mode="full", stage="all"):
    from src.experiment import fit
    if stage in ("all", "fit"):
        print(fit(mode), flush=True)
    if stage in ("all", "evaluate"):
        from src.analysis import evaluate
        evaluate(mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--stage", choices=["all", "fit", "evaluate"], default="all")
    args = parser.parse_args()
    run(args.mode, args.stage)
